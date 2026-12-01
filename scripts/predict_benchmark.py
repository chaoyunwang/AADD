"""Run AADD inference on DocUNet, DIR300, UVDoc, or DocReal benchmarks."""

from __future__ import annotations

import argparse
import os
import platform
import re
import subprocess
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
from tqdm import tqdm

from aadd.config import IMG_SIZE, imread_bgr, imwrite_image, load_config
from aadd.inference import AADDDewarper
from aadd.models import count_parameters, load_model

DEFAULT_BENCHMARK_SETTINGS: Dict[str, Dict[str, object]] = {
    "docunet": {"crop_subdir": "crop", "ap_margins": [0.06]},
    "dir300": {"crop_subdir": "dist", "ap_margins": [0.01, 0.03]},
    "uvdoc": {"crop_subdir": "img", "ap_margins": [0.03]},
    "docreal": {"crop_subdir": "distorted", "ap_margins": [0.01, 0.03]},
}


def get_processor_name() -> str:
    if platform.system() == "Windows":
        return platform.processor()
    if platform.system() == "Linux":
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
                for line in f:
                    if "model name" in line:
                        return re.sub(r".*model name.*:", "", line, count=1).strip()
        except OSError:
            pass
    try:
        return subprocess.check_output(["uname", "-m"]).decode().strip()
    except Exception:
        return platform.machine()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run benchmark inference with AADD.")
    parser.add_argument("--benchmark", required=True, choices=["docunet", "dir300", "uvdoc", "docreal"])
    parser.add_argument("--dataset-path", required=True, help="Root directory of the benchmark dataset.")
    parser.add_argument("--output-dir", required=True, help="Directory to save unwarped predictions.")
    parser.add_argument("--config", default=None, help="Optional YAML inference config.")
    parser.add_argument("--ckpt", default="checkpoints/aadd_full.pkl", help="Checkpoint path.")
    parser.add_argument("--crop-subdir", default=None, help="Subdirectory containing input images.")
    parser.add_argument("--ap-margins", type=float, nargs="+", default=None, help="AP margin ratios.")
    parser.add_argument("--no-ap", action="store_true", help="Disable axis-alignment preprocessing.")
    parser.add_argument("--max-samples", type=int, default=None, help="Limit number of images (smoke test).")
    parser.add_argument("--device", default=None, help="Torch device (default: cuda if available else cpu).")
    parser.add_argument(
        "--no-tf32",
        action="store_true",
        help="Disable TF32 on CUDA matmul and cuDNN for strict FP32 reproducibility.",
    )
    args = parser.parse_args()

    if args.no_tf32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    defaults = DEFAULT_BENCHMARK_SETTINGS[args.benchmark]
    cfg = load_config(args.config) if args.config else {}

    ckpt_path = args.ckpt if args.ckpt else cfg.get("ckpt_path", "checkpoints/aadd_full.pkl")
    crop_subdir = args.crop_subdir or cfg.get("crop_subdir", defaults["crop_subdir"])
    if args.no_ap:
        margins: List[float] = []
    elif args.ap_margins is not None:
        margins = list(args.ap_margins)
    else:
        margins = list(cfg.get("ap_margins", defaults["ap_margins"]))

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = load_model(ckpt_path, device=device)
    dewarper = AADDDewarper(model, device=device, img_size=IMG_SIZE)
    n_params = count_parameters(model)

    dataset_root = Path(args.dataset_path)
    in_dir = dataset_root / str(crop_subdir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.benchmark == "uvdoc":
        (out_dir / "uwp_img").mkdir(parents=True, exist_ok=True)
        (out_dir / "uwp_texture").mkdir(parents=True, exist_ok=True)
        (out_dir / "bm").mkdir(parents=True, exist_ok=True)
        import hdf5storage as h5

    im_files = sorted(f for f in os.listdir(in_dir) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    if args.max_samples is not None:
        im_files = im_files[: args.max_samples]

    times: List[float] = []
    for fname in tqdm(im_files, desc=f"Infer {args.benchmark}"):
        img_path = in_dir / fname
        img_bgr = imread_bgr(img_path)
        if img_bgr is None:
            continue

        t0 = time.perf_counter()
        dewarped_bgr, grid_2d = dewarper.dewarp(img_bgr, ap_margins=margins, return_grid=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        times.append(t1 - t0)

        out_stem = fname.split(" ")[0].rsplit(".", 1)[0]
        if args.benchmark == "uvdoc":
            imwrite_image(out_dir / "uwp_img" / f"{out_stem}.png", dewarped_bgr)
            warp_tex_path = dataset_root / "warped_textures" / fname
            if warp_tex_path.is_file():
                tex_bgr = imread_bgr(warp_tex_path)
                unw_tex = dewarper.unwarp_image(tex_bgr, grid_2d)
                imwrite_image(out_dir / "uwp_texture" / f"{out_stem}.png", unw_tex)
            h5.savemat(
                str(out_dir / "bm" / f"{out_stem}.mat"),
                {"bm": grid_2d[0].detach().cpu().numpy().transpose(1, 2, 0)},
            )
        else:
            imwrite_image(out_dir / f"{out_stem}.png", dewarped_bgr)

    avg_t = float(np.mean(times)) if times else 0.0
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    info_txt = (
        "\n---Model and Hardware Information---\n"
        f"Checkpoint        : {ckpt_path}\n"
        f"AP Margins        : {margins}\n"
        f"Samples           : {len(times)}\n"
        f"Inference Time    : {avg_t:.5f}s\n"
        f"  FPS             : {(1.0 / avg_t) if avg_t > 0 else 0.0:.1f}\n"
        "Using :\n"
        f"  CPU             : {get_processor_name()}\n"
        f"  GPU             : {gpu_name}\n"
        f"Number of Parameters : {n_params:,}\n"
    )
    (out_dir / "model_info.txt").write_text(info_txt, encoding="utf-8")
    print(info_txt)


if __name__ == "__main__":
    main()
