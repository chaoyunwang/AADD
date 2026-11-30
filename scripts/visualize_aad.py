"""Compute and visualize AAD / AD error heatmaps for a (GT, dewarped) pair."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from aadd.config import imread_matlab_bgr
from aadd.evaluation import evaluate_image_pair, render_aad_comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize AAD and AD heatmaps on a dewarped image.")
    parser.add_argument("--gt", required=True, help="Ground-truth scan image path.")
    parser.add_argument("--pred", required=True, help="Dewarped prediction image path.")
    parser.add_argument("--output", required=True, help="Output directory for overlay visualizations.")
    parser.add_argument("--backend", default="siftflow", choices=["siftflow", "deepflow"])
    args = parser.parse_args()

    gt_bgr = imread_matlab_bgr(args.gt)
    pred_bgr = imread_matlab_bgr(args.pred)
    if gt_bgr is None:
        raise FileNotFoundError(f"Could not read GT image: {args.gt}")
    if pred_bgr is None:
        raise FileNotFoundError(f"Could not read predicted image: {args.pred}")

    res = evaluate_image_pair(gt_bgr, pred_bgr, flow_backend=args.backend, return_maps=True)
    overlays = render_aad_comparison(pred_bgr, res, Path(args.output))

    print(
        f"MS-SSIM={res['ms_ssim']:.4f}  LD={res['ld']:.4f}  AD={res['ad']:.4f}  "
        f"AAD={res['aad']:.4f} (H={res['aad_h']:.4f}, V={res['aad_v']:.4f})"
    )
    for k, p in overlays.items():
        print(f"  saved {k}: {p}")


if __name__ == "__main__":
    main()
