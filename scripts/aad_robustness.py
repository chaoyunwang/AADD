"""AAD metric robustness analysis under geometric and illumination disturbances (Supplement Sec. 3)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt
import numpy as np

from aadd.config import imread_matlab_bgr
from aadd.evaluation.metrics import (
    _rgb2gray_matlab,
    compute_aad,
    compute_ad,
    compute_ld,
    resize_to_target_area,
)
from aadd.evaluation.siftflow import compute_flow


def generate_disturbed_pair(
    gt_bgr: np.ndarray,
    scale: float,
    rng: np.random.Generator,
    add_color: bool = False,
    add_shadow: bool = False,
):
    """Apply smooth 2D displacement field + optional photometric perturbations to ``gt_bgr``."""
    h, w = gt_bgr.shape[:2]
    coarse_h, coarse_w = max(4, h // 20 + 1), max(4, w // 20 + 1)
    dx_c = rng.uniform(-1.0, 1.0, size=(coarse_h, coarse_w)).astype(np.float32)
    dy_c = rng.uniform(-1.0, 1.0, size=(coarse_h, coarse_w)).astype(np.float32)
    dx = cv2.GaussianBlur(cv2.resize(dx_c, (w, h)), (0, 0), sigmaX=15) * scale
    dy = cv2.GaussianBlur(cv2.resize(dy_c, (w, h)), (0, 0), sigmaX=15) * scale

    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    distorted = cv2.remap(gt_bgr, xx + dx, yy + dy, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    if add_color:
        alpha = float(rng.uniform(0.85, 1.15))
        beta = float(rng.uniform(-18.0, 18.0))
        distorted = np.clip(distorted.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if add_shadow:
        x1, x2 = sorted(rng.integers(0, w, size=2).tolist())
        shadow = np.ones((h, w, 1), dtype=np.float32)
        shadow[:, x1:x2, :] = float(rng.uniform(0.55, 0.8))
        distorted = np.clip(distorted.astype(np.float32) * shadow, 0, 255).astype(np.uint8)

    return distorted, dx.astype(np.float64), dy.astype(np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AAD robustness against geometric/photometric noise.")
    parser.add_argument("--gt", required=True, help="Clean reference document image.")
    parser.add_argument("--output", default="outputs/aad_robustness", help="Output directory.")
    parser.add_argument("--n-samples", type=int, default=20, help="Number of perturbation levels.")
    parser.add_argument("--max-scale", type=float, default=12.0, help="Maximum displacement amplitude in pixels.")
    parser.add_argument("--backend", default="siftflow", choices=["siftflow", "deepflow"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    gt_bgr = imread_matlab_bgr(args.gt)
    if gt_bgr is None:
        raise FileNotFoundError(f"Could not read GT image: {args.gt}")
    gt_gray = _rgb2gray_matlab(gt_bgr)

    rng = np.random.default_rng(args.seed)
    scales = np.linspace(0.5, args.max_scale, args.n_samples)
    settings = [
        ("geo_only", False, False),
        ("geo_color", True, False),
        ("geo_color_shadow", True, True),
    ]

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Dict[str, List[float]]] = {}

    for name, use_color, use_shadow in settings:
        est_ld, est_ad, est_aad = [], [], []
        gt_ld, gt_ad, gt_aad = [], [], []
        for sc in scales:
            dist_bgr, dx, dy = generate_disturbed_pair(gt_bgr, float(sc), rng, use_color, use_shadow)
            dist_gray = _rgb2gray_matlab(dist_bgr)
            r_r, p_r = resize_to_target_area(gt_gray, dist_gray)
            vx, vy = compute_flow(r_r, p_r, backend=args.backend)

            est_ld.append(compute_ld(vx, vy))
            est_ad.append(float(compute_ad(r_r, vx, vy)))
            est_aad.append(float(compute_aad(r_r, vx, vy)["aad"]))

            fh, fw = vx.shape
            dx_f = cv2.resize(dx, (fw, fh), interpolation=cv2.INTER_LINEAR) * (fw / float(gt_gray.shape[1]))
            dy_f = cv2.resize(dy, (fw, fh), interpolation=cv2.INTER_LINEAR) * (fh / float(gt_gray.shape[0]))
            gt_ld.append(compute_ld(dx_f, dy_f))
            gt_ad.append(float(compute_ad(r_r, dx_f, dy_f)))
            gt_aad.append(float(compute_aad(r_r, dx_f, dy_f)["aad"]))

        results[name] = {
            "est_ld": est_ld, "est_ad": est_ad, "est_aad": est_aad,
            "gt_ld": gt_ld, "gt_ad": gt_ad, "gt_aad": gt_aad,
            "r2_ld": float(np.corrcoef(gt_ld, est_ld)[0, 1] ** 2),
            "r2_ad": float(np.corrcoef(gt_ad, est_ad)[0, 1] ** 2),
            "r2_aad": float(np.corrcoef(gt_aad, est_aad)[0, 1] ** 2),
        }

    # Normalized standard deviation across the 3 photometric conditions
    norm_std = {}
    for metric_key in ("ld", "ad", "aad"):
        mat = np.vstack([results[s[0]][f"est_{metric_key}"] for s in settings])
        means = np.mean(mat, axis=0)
        stds = np.std(mat, axis=0, ddof=1)
        ratio = np.divide(stds, np.abs(means), out=np.zeros_like(stds), where=means != 0)
        norm_std[metric_key] = float(np.mean(ratio))

    summary = {
        "r2": {s[0]: {k: results[s[0]][f"r2_{k}"] for k in ("ld", "ad", "aad")} for s in settings},
        "mean_normalized_std": norm_std,
    }
    (out_dir / "robustness_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, metric_key, title in zip(axes, ("ld", "ad", "aad"), ("LD", "AD", "AAD")):
        x = np.asarray(results["geo_only"][f"gt_{metric_key}"])
        y = np.asarray(results["geo_only"][f"est_{metric_key}"])
        ax.scatter(x, y, alpha=0.75)
        ax.set_xlabel(f"GT {title}")
        ax.set_ylabel(f"Estimated {title}")
        ax.set_title(f"{title} (R2={results['geo_only'][f'r2_{metric_key}']:.3f}, NStd={norm_std[metric_key]:.4f})")
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(str(out_dir / "robustness_plot.png"), dpi=150)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
