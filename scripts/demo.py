"""CLI demo script for dewarping a single image or a directory of images."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from aadd.config import IMG_SIZE, imread_bgr, imwrite_image
from aadd.inference import AADDDewarper
from aadd.models import load_model

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def _clean_output_stem(path: Path) -> str:
    """Strip only DocUNet's trailing ``' copy'`` suffix without truncating filenames with spaces."""
    stem = path.stem
    if stem.lower().endswith(" copy"):
        return stem[:-5]
    return stem


def main() -> None:
    parser = argparse.ArgumentParser(description="Dewarp document images with AADD.")
    parser.add_argument("--input", required=True, help="Path to an input image or directory.")
    parser.add_argument("--output", required=True, help="Output file path or output directory.")
    parser.add_argument("--ckpt", default="checkpoints/aadd_full.pkl", help="Model checkpoint path.")
    parser.add_argument(
        "--ap-margins",
        type=float,
        nargs="+",
        default=[0.03],
        help="Axis-alignment preprocessing expansion ratio(s), e.g. 0.06 or 0.01 0.03.",
    )
    parser.add_argument("--no-ap", action="store_true", help="Disable axis-alignment preprocessing.")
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

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = load_model(args.ckpt, device=device)
    dewarper = AADDDewarper(model, device=device, img_size=IMG_SIZE)
    margins = [] if args.no_ap else args.ap_margins

    in_path = Path(args.input)
    out_path = Path(args.output)

    if in_path.is_file():
        img = imread_bgr(in_path)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {in_path}")
        dewarped = dewarper.dewarp(img, ap_margins=margins)
        if out_path.suffix.lower() in IMAGE_EXTS:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            target = out_path
        else:
            out_path.mkdir(parents=True, exist_ok=True)
            target = out_path / f"{_clean_output_stem(in_path)}.png"
        imwrite_image(target, dewarped)
        print(f"Saved dewarped image to {target}")
    elif in_path.is_dir():
        out_path.mkdir(parents=True, exist_ok=True)
        files = sorted(p for p in in_path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        for fp in files:
            img = imread_bgr(fp)
            if img is None:
                continue
            dewarped = dewarper.dewarp(img, ap_margins=margins)
            imwrite_image(out_path / f"{_clean_output_stem(fp)}.png", dewarped)
        print(f"Dewarped {len(files)} images into {out_path}")
    else:
        raise FileNotFoundError(f"Input path does not exist: {in_path}")


if __name__ == "__main__":
    main()
