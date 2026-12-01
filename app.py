"""Hosted AADD inference server: Project Webpage (/), Gradio UI (/demo), and REST API (/api/*)."""

from __future__ import annotations

import argparse
import base64
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import gradio as gr
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

from aadd.config import IMG_SIZE
from aadd.evaluation.metrics import evaluate_image_pair
from aadd.evaluation.siftflow import is_siftflow_built
from aadd.evaluation.visualize import overlay_heatmap, warp_map_to_dewarped
from aadd.inference import AADDDewarper
from aadd.models import load_model

ROOT_DIR = Path(__file__).resolve().parent
DOCS_DIR = ROOT_DIR / "docs"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
CHECKPOINT_PATHS: Dict[str, Path] = {
    "full": ROOT_DIR / "checkpoints" / "aadd_full.pkl",
    "wo_al": ROOT_DIR / "checkpoints" / "aadd_wo_al.pkl",
}

AP_PRESETS: Dict[str, List[float]] = {
    "DocUNet (1-pass: 0.06)": [0.06],
    "DIR300 (2-pass: 0.01, 0.03)": [0.01, 0.03],
    "UVDoc (1-pass: 0.03)": [0.03],
    "No AP": [],
}


def parse_ap_margins(raw: str) -> List[float]:
    """Parse AP preset names or comma/space-separated margin ratios."""
    text = (raw or "").strip()
    if text in AP_PRESETS:
        return list(AP_PRESETS[text])
    if not text or text.lower() in {"none", "off", "false", "[]", "no ap"}:
        return []
    tokens = text.replace("[", "").replace("]", "").replace(",", " ").split()
    margins: List[float] = []
    for tok in tokens:
        val = float(tok)
        if not 0.0 <= val <= 0.5:
            raise ValueError(f"AP margin {val} out of range [0.0, 0.5].")
        margins.append(val)
    return margins


def decode_uploaded_bgr(raw_bytes: bytes, composite_rgba_black: bool = False) -> np.ndarray:
    """Decode uploaded image bytes into a 3-channel uint8 BGR array."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    flag = cv2.IMREAD_UNCHANGED if composite_rgba_black else cv2.IMREAD_COLOR
    img = cv2.imdecode(arr, flag)
    if img is None:
        raise ValueError("Could not decode image bytes.")
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 4:
        bgr = img[:, :, :3].astype(np.float64)
        alpha = img[:, :, 3:4].astype(np.float64) / 255.0
        return np.clip(np.round(bgr * alpha), 0, 255).astype(np.uint8)
    return img[:, :, :3]


def _ensure_bgr_from_rgb_array(image: np.ndarray, composite_rgba_black: bool = False) -> np.ndarray:
    """Convert a Gradio RGB/RGBA/grayscale numpy array safely to 3-channel uint8 BGR."""
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0 if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.0 else arr, 0, 255).astype(
            np.uint8
        )
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 4:
        rgb = arr[:, :, :3].astype(np.float64)
        alpha = arr[:, :, 3:4].astype(np.float64) / 255.0
        bg = 0.0 if composite_rgba_black else 255.0
        comp = np.clip(np.round(rgb * alpha + bg * (1.0 - alpha)), 0, 255).astype(np.uint8)
        return cv2.cvtColor(comp, cv2.COLOR_RGB2BGR)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
    raise ValueError(f"Unsupported image shape: {arr.shape}")


def encode_png_bytes(img_bgr: np.ndarray) -> bytes:
    """Encode a BGR numpy array to PNG bytes."""
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise RuntimeError("PNG encoding failed.")
    return buf.tobytes()


def bgr_to_base64_png(img_bgr: np.ndarray) -> str:
    """Encode a BGR image as a base64 PNG data string (without prefix)."""
    return base64.b64encode(encode_png_bytes(img_bgr)).decode("ascii")


class ModelManager:
    """Thread-safe lazy cache of AADDDewarper instances on the target device."""

    def __init__(self, device: Optional[str] = None) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._lock = threading.Lock()
        self._dewarpers: Dict[str, AADDDewarper] = {}

    def get(self, model_key: str = "full") -> AADDDewarper:
        key = model_key.lower()
        if key not in CHECKPOINT_PATHS:
            raise KeyError(f"Unknown model {model_key!r}; expected one of {list(CHECKPOINT_PATHS)}")
        with self._lock:
            if key not in self._dewarpers:
                ckpt = CHECKPOINT_PATHS[key]
                if not ckpt.is_file():
                    raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
                net = load_model(ckpt, device=self.device)
                self._dewarpers[key] = AADDDewarper(net, device=self.device, img_size=IMG_SIZE)
            return self._dewarpers[key]

    def dewarp_bgr(
        self,
        img_bgr: np.ndarray,
        ap_margins: Sequence[float],
        model_key: str = "full",
    ) -> Tuple[np.ndarray, float]:
        dewarper = self.get(model_key)
        with self._lock:
            t0 = time.perf_counter()
            out_bgr = dewarper.dewarp(img_bgr, ap_margins=list(ap_margins))
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return out_bgr, elapsed_ms

    def health(self) -> Dict[str, object]:
        gpu_name = (
            torch.cuda.get_device_name(self.device)
            if self.device.type == "cuda"
            else "CPU"
        )
        return {
            "status": "ok",
            "device": str(self.device),
            "gpu": gpu_name,
            "cv2_version": cv2.__version__,
            "siftflow_built": is_siftflow_built(),
            "checkpoints": [k for k, p in CHECKPOINT_PATHS.items() if p.is_file()],
        }


MANAGER = ModelManager()


def build_gradio_demo(manager: ModelManager) -> gr.Blocks:
    """Create the interactive Gradio demo interface."""
    example_rows = [
        [str(ROOT_DIR / "examples" / "docunet" / "crop" / "1_1 copy.png"), "DocUNet (1-pass: 0.06)", "0.06", "full"],
        [str(ROOT_DIR / "examples" / "docunet" / "crop" / "24_1 copy.png"), "DocUNet (1-pass: 0.06)", "0.06", "full"],
        [str(ROOT_DIR / "examples" / "dir300" / "dist" / "1.png"), "DIR300 (2-pass: 0.01, 0.03)", "0.01, 0.03", "full"],
        [str(ROOT_DIR / "examples" / "uvdoc" / "img" / "00000.png"), "UVDoc (1-pass: 0.03)", "0.03", "full"],
    ]
    available_examples = [row for row in example_rows if Path(row[0]).is_file()]

    def _on_preset_change(preset: str, current_custom: str) -> str:
        if preset in AP_PRESETS:
            return ", ".join(str(x) for x in AP_PRESETS[preset])
        return current_custom

    def _run_dewarp_ui(image: np.ndarray, preset: str, custom_margins: str, model_key: str):
        if image is None:
            raise gr.Error("Please upload a distorted document image first.")
        margins = AP_PRESETS[preset] if preset in AP_PRESETS else parse_ap_margins(custom_margins)
        img_bgr = _ensure_bgr_from_rgb_array(image, composite_rgba_black=False)
        out_bgr, elapsed_ms = manager.dewarp_bgr(img_bgr, margins, model_key=model_key)
        out_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
        h, w = out_bgr.shape[:2]
        info = (
            f"Checkpoint: `{model_key}` | AP margins: `{margins}` | "
            f"Resolution: `{w} x {h}` | Time: `{elapsed_ms:.1f} ms` ({manager.device})"
        )
        return out_rgb, info

    def _run_eval_ui(gt_img: np.ndarray, pred_img: np.ndarray):
        if gt_img is None or pred_img is None:
            raise gr.Error("Please provide both a ground-truth scan and a dewarped image.")
        gt_bgr = _ensure_bgr_from_rgb_array(gt_img, composite_rgba_black=True)
        pred_bgr = _ensure_bgr_from_rgb_array(pred_img, composite_rgba_black=True)
        backend = "siftflow" if is_siftflow_built() else "deepflow"
        res = evaluate_image_pair(gt_bgr, pred_bgr, flow_backend=backend, return_maps=True)
        warped_aad = warp_map_to_dewarped(
            np.asarray(res["vx"]), np.asarray(res["vy"]), np.asarray(res["aad_map"])
        )
        ov_bgr = overlay_heatmap(pred_bgr, warped_aad)
        ov_rgb = cv2.cvtColor(ov_bgr, cv2.COLOR_BGR2RGB)
        summary = (
            f"**Backend:** `{backend}`  \n"
            f"**MS-SSIM ↑:** `{float(res['ms_ssim']):.4f}` | "
            f"**LD ↓:** `{float(res['ld']):.4f}` | "
            f"**AD ↓:** `{float(res['ad']):.4f}`  \n"
            f"**AAD ↓:** `{float(res['aad']):.4f}` "
            f"(AAD_H = `{float(res['aad_h']):.4f}`, AAD_V = `{float(res['aad_v']):.4f}`)"
        )
        return ov_rgb, summary

    with gr.Blocks(title="AADD — Axis-Aligned Document Dewarping Demo") as demo:
        gr.Markdown(
            "# Axis-Aligned Document Dewarping (AAAI 2026 · Oral)\n"
            "Upload a distorted document image to run real-time GPU rectification with optional "
            "Axis-Alignment Preprocessing (`AP`), or inspect `AAD` distortion heatmaps."
        )
        with gr.Tab("Document Dewarping"):
            with gr.Row():
                with gr.Column(scale=1):
                    in_img = gr.Image(label="Input Distorted Document", type="numpy")
                    preset = gr.Dropdown(
                        choices=[*AP_PRESETS.keys(), "Custom"],
                        value="DocUNet (1-pass: 0.06)",
                        label="AP Preprocessing Preset",
                    )
                    custom_margins = gr.Textbox(
                        value="0.06",
                        label="AP Margin Ratios (comma-separated, empty = No AP)",
                    )
                    model_choice = gr.Radio(
                        choices=["full", "wo_al"],
                        value="full",
                        label="Model Checkpoint (`full` = AADD Full, `wo_al` = w/o AL)",
                    )
                    run_btn = gr.Button("Dewarp Document", variant="primary")
                with gr.Column(scale=1):
                    out_img = gr.Image(label="Dewarped Output", type="numpy", format="png")
                    status_md = gr.Markdown("Ready.")
            if available_examples:
                gr.Examples(
                    examples=available_examples,
                    inputs=[in_img, preset, custom_margins, model_choice],
                )
            preset.change(_on_preset_change, inputs=[preset, custom_margins], outputs=custom_margins)
            run_btn.click(
                _run_dewarp_ui,
                inputs=[in_img, preset, custom_margins, model_choice],
                outputs=[out_img, status_md],
            )

        with gr.Tab("AAD Distortion Evaluator"):
            with gr.Row():
                gt_input = gr.Image(label="Ground-Truth Scan", type="numpy")
                pred_input = gr.Image(label="Dewarped Image", type="numpy")
                aad_vis = gr.Image(label="AAD Error Heatmap Overlay", type="numpy", format="png")
            eval_btn = gr.Button("Compute MS-SSIM / LD / AD / AAD", variant="primary")
            eval_md = gr.Markdown("Upload a `(scan, dewarped)` pair to compute metrics.")
            eval_btn.click(_run_eval_ui, inputs=[gt_input, pred_input], outputs=[aad_vis, eval_md])

    return demo


def create_app(manager: ModelManager = MANAGER) -> FastAPI:
    """Create the combined FastAPI + REST API + Gradio + static project page app."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        manager.get("full")
        yield

    app = FastAPI(title="AADD Inference & Project Server", version="1.0.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def api_health() -> JSONResponse:
        return JSONResponse(manager.health())

    @app.post("/api/dewarp")
    async def api_dewarp(
        file: UploadFile = File(...),
        ap_margins: str = Form("0.06"),
        model: str = Form("full"),
        response_type: str = Form("json"),
    ):
        try:
            margins = parse_ap_margins(ap_margins)
            raw = await file.read()
            if len(raw) > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="Uploaded image exceeds 25 MB limit.")
            img_bgr = decode_uploaded_bgr(raw, composite_rgba_black=False)
            out_bgr, elapsed_ms = manager.dewarp_bgr(img_bgr, margins, model_key=model)
        except HTTPException:
            raise
        except (ValueError, KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if response_type.lower() == "png":
            return Response(content=encode_png_bytes(out_bgr), media_type="image/png")

        h, w = out_bgr.shape[:2]
        return JSONResponse(
            {
                "image_base64": bgr_to_base64_png(out_bgr),
                "width": w,
                "height": h,
                "elapsed_ms": round(elapsed_ms, 2),
                "ap_margins": margins,
                "model": model,
            }
        )

    @app.post("/api/evaluate")
    async def api_evaluate(
        gt: UploadFile = File(...),
        pred: UploadFile = File(...),
    ):
        try:
            gt_raw = await gt.read()
            pred_raw = await pred.read()
            if len(gt_raw) > MAX_UPLOAD_BYTES or len(pred_raw) > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="Uploaded image exceeds 25 MB limit.")
            gt_bgr = decode_uploaded_bgr(gt_raw, composite_rgba_black=True)
            pred_bgr = decode_uploaded_bgr(pred_raw, composite_rgba_black=True)
            backend = "siftflow" if is_siftflow_built() else "deepflow"
            res = evaluate_image_pair(gt_bgr, pred_bgr, flow_backend=backend, return_maps=True)
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Evaluation failed: {exc}") from exc
        warped_aad = warp_map_to_dewarped(
            np.asarray(res["vx"]), np.asarray(res["vy"]), np.asarray(res["aad_map"])
        )
        ov_bgr = overlay_heatmap(pred_bgr, warped_aad)
        return JSONResponse(
            {
                "backend": backend,
                "ms_ssim": float(res["ms_ssim"]),
                "ld": float(res["ld"]),
                "ad": float(res["ad"]),
                "aad": float(res["aad"]),
                "aad_h": float(res["aad_h"]),
                "aad_v": float(res["aad_v"]),
                "aad_overlay_base64": bgr_to_base64_png(ov_bgr),
            }
        )

    demo = build_gradio_demo(manager)
    app = gr.mount_gradio_app(app, demo, path="/demo")
    if DOCS_DIR.is_dir():
        app.mount("/", StaticFiles(directory=str(DOCS_DIR), html=True), name="project_page")
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the AADD hosted web demo & API server.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 7860)))
    parser.add_argument("--mode", choices=["auto", "fastapi", "gradio"], default="auto")
    args = parser.parse_args()

    mode = args.mode
    if mode == "auto":
        mode = "gradio" if os.environ.get("SPACE_ID") else "fastapi"

    if mode == "gradio":
        MANAGER.get("full")
        demo = build_gradio_demo(MANAGER)
        demo.launch(server_name=args.host, server_port=args.port)
    else:
        app = create_app(MANAGER)
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
