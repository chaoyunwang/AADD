"""OCR evaluation utilities (CER, ED, and block-aligned ACER/AED via Tesseract)."""

from __future__ import annotations

import os
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

OCR_FILES_UVDOC: Tuple[str, ...] = (
    "00001", "00002", "00003", "00009", "00010",
    "00017", "00018", "00019", "00021", "00023",
    "00029", "00032", "00033", "00034", "00036",
    "00037", "00041", "00045", "00046", "00048",
)

OCR_FILES_DIR300: Tuple[int, ...] = (
    5, 7, 8, 10, 12, 27, 28, 29, 31, 36, 53, 55, 60, 61, 62, 63, 64, 65, 66, 67,
    68, 69, 70, 71, 72, 73, 74, 85, 94, 96, 103, 107, 108, 111, 115, 126, 128, 129,
    130, 133, 135, 139, 140, 148, 149, 151, 159, 160, 161, 162, 163, 164, 165, 166,
    167, 169, 170, 173, 174, 177, 201, 202, 203, 205, 217, 218, 222, 223, 225, 227,
    228, 237, 238, 239, 264, 265, 266, 271, 273, 277, 278, 285, 286, 288, 291, 294,
    295, 296, 298, 300,
)


def _load_docunet_ocr_list(list_path: Path) -> List[str]:
    with list_path.open("r", encoding="utf-8") as f:
        return [line.strip().split("/")[-1] for line in f if line.strip()]


def _compute_cer_ed(gt_text: str, ocr_text: str) -> Tuple[float, int]:
    """Compute CER and Levenshtein ED with safe handling for empty reference strings."""
    import Levenshtein as lv
    from jiwer import cer

    ed = int(lv.distance(gt_text, ocr_text))
    if not gt_text.strip():
        return (0.0 if not ocr_text.strip() else 1.0), ed
    return float(cer(gt_text, ocr_text)), ed


def _imread_color_unicode(path: str) -> np.ndarray:
    if path.isascii():
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is not None:
            return img
    buf = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not decode image: {path}")
    return img


def _compute_dense_flow_fullres(scan_gray: np.ndarray, dewarp_gray: np.ndarray) -> np.ndarray:
    """Compute full-resolution ``(H, W, 2)`` flow using DeepFlow or upscaled C++ SIFT-flow."""
    h, w = scan_gray.shape[:2]
    if hasattr(cv2, "optflow") and hasattr(cv2.optflow, "createOptFlow_DeepFlow"):
        deep_flow = cv2.optflow.createOptFlow_DeepFlow()
        return deep_flow.calc(scan_gray, dewarp_gray, None)

    from aadd.evaluation.siftflow import compute_sift_flow, is_siftflow_built

    if is_siftflow_built():
        vx, vy = compute_sift_flow(scan_gray, dewarp_gray)
        vx_full = cv2.resize(vx, (w, h), interpolation=cv2.INTER_LINEAR) * (w / float(vx.shape[1]))
        vy_full = cv2.resize(vy, (w, h), interpolation=cv2.INTER_LINEAR) * (h / float(vy.shape[0]))
        return np.stack([vx_full, vy_full], axis=-1).astype(np.float32)

    # Pure-OpenCV fallback when neither opencv-contrib nor compiled SIFT-flow is present.
    return cv2.calcOpticalFlowFarneback(
        scan_gray, dewarp_gray, None, 0.5, 3, 21, 3, 5, 1.2, 0
    )


def _ocr_eval_pair(
    pred_path: str,
    scan_path: str,
    input_path: str,
    lang: str = "eng",
) -> Tuple[float, int]:
    """Compute standard full-page CER and ED matching the UVDoc/AADD OCR protocol."""
    import pytesseract

    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    with Image.open(input_path) as inp_img:
        target_size = inp_img.size
    with Image.open(pred_path) as pred_img:
        ocr_text = pytesseract.image_to_string(
            pred_img.resize(target_size), config="--oem 1", lang=lang
        )
    with Image.open(scan_path) as scan_img:
        gt_text = pytesseract.image_to_string(
            scan_img.resize(target_size), config="--oem 1", lang=lang
        )
    return _compute_cer_ed(gt_text, ocr_text)


def _ocr_eval_pair_aligned(
    pred_path: str,
    scan_path: str,
    input_path: str,
    border: int = 0,
    pad: int = 4,
    lang: str = "eng",
) -> Tuple[float, int]:
    """Compute reading-order-aligned ACER and AED via flow-mapped layout blocks."""
    import pytesseract

    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    input_img = _imread_color_unicode(input_path)
    dewarp_img = _imread_color_unicode(pred_path)
    scan_img = _imread_color_unicode(scan_path)

    pixel_count = min(1.4e6, float(input_img.shape[1] * input_img.shape[0]))
    aspect_ratio = scan_img.shape[1] / float(scan_img.shape[0])
    new_w = max(16, int(np.sqrt(pixel_count * aspect_ratio)))
    new_h = max(16, int(np.sqrt(pixel_count / aspect_ratio)))
    new_size = (new_w, new_h)

    scan_res = cv2.resize(scan_img, new_size, interpolation=cv2.INTER_AREA)
    dewarp_res = cv2.resize(dewarp_img, new_size, interpolation=cv2.INTER_AREA)
    scan_gray = cv2.cvtColor(scan_res, cv2.COLOR_BGR2GRAY)
    dewarp_gray = cv2.cvtColor(dewarp_res, cv2.COLOR_BGR2GRAY)

    flow = _compute_dense_flow_fullres(scan_gray, dewarp_gray)
    data = pytesseract.image_to_data(
        scan_gray, output_type=pytesseract.Output.DICT, config="--oem 1 --psm 3", lang=lang
    )
    blocks = [
        (data["left"][i], data["top"][i], data["width"][i], data["height"][i])
        for i in range(len(data["level"]))
        if data["level"][i] == 2
    ]

    gt_all = ""
    ocr_all = ""
    for x1, y1, w1, h1 in blocks:
        if w1 <= 0 or h1 <= 0:
            continue
        x = max(x1 - pad, 0)
        y = max(y1 - pad, 0)
        w = min(w1 + 2 * pad, new_w - x)
        h = min(h1 + 2 * pad, new_h - y)
        if w <= 0 or h <= 0:
            continue

        gt_block = pytesseract.image_to_string(
            scan_gray[y : y + h, x : x + w], config="--oem 1 --psm 6", lang=lang
        )
        if not gt_block.strip():
            continue
        gt_all += gt_block + "\n"

        flow_block = flow[y : y + h, x : x + w]
        y_coords, x_coords = np.indices(flow_block.shape[:2])
        mapped_x = (x_coords + x + flow_block[..., 0]).astype(np.int32)
        mapped_y = (y_coords + y + flow_block[..., 1]).astype(np.int32)
        valid = (mapped_x >= 0) & (mapped_x < new_w) & (mapped_y >= 0) & (mapped_y < new_h)
        mapped_pts = np.column_stack((mapped_x[valid].ravel(), mapped_y[valid].ravel()))
        if len(mapped_pts) < 3:
            continue

        hull_pts = cv2.convexHull(mapped_pts).squeeze()
        if hull_pts.ndim != 2 or hull_pts.shape[0] < 3:
            continue

        min_x = max(0, int(np.min(hull_pts[:, 0])))
        min_y = max(0, int(np.min(hull_pts[:, 1])))
        max_x = min(new_w - 1, int(np.max(hull_pts[:, 0])))
        max_y = min(new_h - 1, int(np.max(hull_pts[:, 1])))
        if max_x <= min_x or max_y <= min_y:
            continue

        dewarp_block = dewarp_gray[min_y:max_y, min_x:max_x]
        if dewarp_block.size == 0:
            continue

        mask = np.zeros((max_y - min_y, max_x - min_x), dtype=np.uint8)
        adjusted = (hull_pts - [min_x, min_y]).astype(np.int32)
        cv2.fillPoly(mask, [adjusted], 255)
        bg_pixels = dewarp_block[mask == 0]
        bg_val = (
            int(round(float(np.mean(bg_pixels))))
            if bg_pixels.size > 0
            else int(round(float(np.percentile(dewarp_block, 85))))
        )
        masked = np.where(mask == 255, dewarp_block, bg_val).astype(np.uint8)
        if border > 0:
            masked = cv2.copyMakeBorder(
                masked, border, border, border, border, cv2.BORDER_CONSTANT, value=bg_val
            )
        ocr_block = pytesseract.image_to_string(masked, config="--oem 1 --psm 6", lang=lang)
        ocr_all += ocr_block + "\n"

    return _compute_cer_ed(gt_all, ocr_all)


def _ocr_worker(
    task: Tuple[str, str, str, str, str, bool]
) -> Tuple[str, Dict[str, float]]:
    # Restrict Tesseract OpenMP threads per worker to prevent CPU contention in pools.
    os.environ["OMP_THREAD_LIMIT"] = "1"
    key, pred_p, scan_p, inp_p, lang, compute_aligned = task
    c, e = _ocr_eval_pair(pred_p, scan_p, inp_p, lang=lang)
    entry: Dict[str, float] = {"CER": float(c), "ED": float(e)}
    if compute_aligned:
        ac, ae = _ocr_eval_pair_aligned(pred_p, scan_p, inp_p, border=0, lang=lang)
        entry["ACER"] = float(ac)
        entry["AED"] = float(ae)
    return key, entry


def _ensure_tesseract_lang(lang: str) -> None:
    if shutil.which("tesseract") is None:
        raise RuntimeError(
            "The `tesseract` binary is not on PATH. Install tesseract-ocr (or conda-forge tesseract) to run OCR evaluation."
        )
    if lang == "eng":
        return
    try:
        out = subprocess.check_output(["tesseract", "--list-langs"], stderr=subprocess.STDOUT, text=True)
        langs = {line.strip() for line in out.splitlines() if line.strip() and not line.startswith("List of")}
        if lang not in langs:
            raise RuntimeError(
                f"Tesseract language pack {lang!r} is missing (installed: {sorted(langs)}). "
                f"Install {lang}.traineddata into TESSDATA_PREFIX before running OCR."
            )
    except FileNotFoundError as exc:
        raise RuntimeError("`tesseract` binary not found on PATH.") from exc


def evaluate_ocr(
    benchmark: str,
    dataset_root: str | Path,
    preds_dir: str | Path,
    crop_subdir: str = "crop",
    max_samples: int | None = None,
    num_workers: int = 1,
    compute_aligned: bool = False,
) -> Dict[str, object]:
    """Run OCR evaluation for ``docunet``, ``dir300``, ``uvdoc``, or ``docreal``."""
    dataset_root = Path(dataset_root)
    preds_dir = Path(preds_dir)
    bench = benchmark.lower()
    lang = "chi_sim" if bench == "docreal" else "eng"
    _ensure_tesseract_lang(lang)

    tasks: List[Tuple[str, str, str, str, str, bool]] = []
    docunet_25_keys: set[str] = set()
    docunet_30_keys: set[str] = set()

    if bench == "docunet":
        ocr_lists_dir = Path(__file__).resolve().parents[3] / "eval" / "ocr_lists"
        ids_25 = _load_docunet_ocr_list(ocr_lists_dir / "docunet_ocr_25.txt")
        list_30_path = ocr_lists_dir / "docunet_ocr_30.txt"
        ids_30 = _load_docunet_ocr_list(list_30_path) if list_30_path.is_file() else []
        if max_samples is not None:
            ids_25 = ids_25[:max_samples]
            ids_30 = ids_30[:max_samples]
        for doc_id in ids_25:
            for view in (1, 2):
                docunet_25_keys.add(f"{doc_id}_{view}")
        for doc_id in ids_30:
            for view in (1, 2):
                docunet_30_keys.add(f"{doc_id}_{view}")

        union_ids: List[str] = []
        seen_ids: set[str] = set()
        for doc_id in ids_25 + ids_30:
            if doc_id not in seen_ids:
                seen_ids.add(doc_id)
                union_ids.append(doc_id)

        for doc_id in union_ids:
            for view in (1, 2):
                key = f"{doc_id}_{view}"
                pred_p = preds_dir / f"{doc_id}_{view}.png"
                scan_p = dataset_root / "scan" / f"{doc_id}.png"
                inp_p = dataset_root / crop_subdir / f"{doc_id}_{view} copy.png"
                if pred_p.is_file() and scan_p.is_file() and inp_p.is_file():
                    tasks.append((key, str(pred_p), str(scan_p), str(inp_p), lang, compute_aligned))
    elif bench == "dir300":
        ids: Sequence[int] = OCR_FILES_DIR300[:max_samples] if max_samples is not None else OCR_FILES_DIR300
        for doc_id in ids:
            pred_p = preds_dir / f"{doc_id}.png"
            scan_p = dataset_root / "gt" / f"{doc_id}.png"
            inp_p = dataset_root / "dist" / f"{doc_id}.png"
            if pred_p.is_file() and scan_p.is_file() and inp_p.is_file():
                tasks.append((str(doc_id), str(pred_p), str(scan_p), str(inp_p), lang, compute_aligned))
    elif bench == "uvdoc":
        ids_uv: Sequence[str] = OCR_FILES_UVDOC[:max_samples] if max_samples is not None else OCR_FILES_UVDOC
        for sample_id in ids_uv:
            pred_p = preds_dir / f"{sample_id}.png"
            scan_p = dataset_root / "texture_sample" / f"{sample_id}.png"
            inp_p = dataset_root / "warped_textures" / f"{sample_id}.png"
            if pred_p.is_file() and scan_p.is_file() and inp_p.is_file():
                tasks.append((sample_id, str(pred_p), str(scan_p), str(inp_p), lang, compute_aligned))
    elif bench == "docreal":
        for k in range(1, 51):
            for view in (1, 2, 3, 4):
                key = f"{k}_{view}"
                pred_p = preds_dir / f"{key}.png"
                scan_p = dataset_root / "scanned" / f"{k}.png"
                inp_p = dataset_root / "distorted" / f"{key}.png"
                if pred_p.is_file() and scan_p.is_file() and inp_p.is_file():
                    tasks.append((key, str(pred_p), str(scan_p), str(inp_p), lang, compute_aligned))
        if max_samples is not None:
            tasks = tasks[:max_samples]
    else:
        raise ValueError(f"Unsupported OCR benchmark {benchmark!r}.")

    per_sample: Dict[str, Dict[str, float]] = {}
    if tasks:
        if num_workers <= 1:
            for t in tqdm(tasks, desc=f"OCR {benchmark}"):
                key, entry = _ocr_worker(t)
                per_sample[key] = entry
        else:
            results: List[Tuple[str, Dict[str, float]]] = []
            with ProcessPoolExecutor(max_workers=num_workers) as ex:
                futs = [ex.submit(_ocr_worker, t) for t in tasks]
                for fut in tqdm(as_completed(futs), total=len(futs), desc=f"OCR {benchmark}"):
                    results.append(fut.result())
            order = {t[0]: idx for idx, t in enumerate(tasks)}
            results.sort(key=lambda item: order[item[0]])
            per_sample = {k: v for k, v in results}

    primary_entries = (
        [v for k, v in per_sample.items() if k in docunet_25_keys]
        if bench == "docunet"
        else list(per_sample.values())
    )

    out: Dict[str, object] = {
        "cer": float(np.nanmean([v["CER"] for v in primary_entries])) if primary_entries else float("nan"),
        "ed": float(np.nanmean([v["ED"] for v in primary_entries])) if primary_entries else float("nan"),
        "n_ocr_samples": len(primary_entries),
        "per_sample": per_sample,
    }
    if compute_aligned:
        out["acer"] = float(np.nanmean([v["ACER"] for v in primary_entries])) if primary_entries else float("nan")
        out["aed"] = float(np.nanmean([v["AED"] for v in primary_entries])) if primary_entries else float("nan")

    if bench == "docunet" and docunet_30_keys:
        entries_30 = [v for k, v in per_sample.items() if k in docunet_30_keys]
        if entries_30:
            out["cer_30"] = float(np.nanmean([v["CER"] for v in entries_30]))
            out["ed_30"] = float(np.nanmean([v["ED"] for v in entries_30]))
            out["n_ocr_samples_30"] = len(entries_30)
            if compute_aligned:
                out["acer_30"] = float(np.nanmean([v["ACER"] for v in entries_30]))
                out["aed_30"] = float(np.nanmean([v["AED"] for v in entries_30]))

    return out
