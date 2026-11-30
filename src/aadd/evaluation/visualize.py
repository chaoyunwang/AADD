"""Headless AAD and AD heatmap visualization utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib

from aadd.config import imread_bgr, imwrite_image

matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import map_coordinates


def warp_map_to_dewarped(
    vx: np.ndarray,
    vy: np.ndarray,
    error_map: np.ndarray,
) -> np.ndarray:
    """Warp a metric map computed in reference coordinates onto the dewarped image space."""
    h, w = vx.shape
    i_idx, j_idx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    i_new = np.clip(i_idx - vy, 0, h - 1)
    j_new = np.clip(j_idx - vx, 0, w - 1)
    warped = map_coordinates(error_map, [i_new.ravel(), j_new.ravel()], order=3, mode="nearest")
    return warped.reshape(h, w)


def overlay_heatmap(
    base_bgr: np.ndarray,
    heatmap_2d: np.ndarray,
    alpha: float = 0.45,
    percentile: float = 99.0,
    vmax: float | None = None,
) -> np.ndarray:
    """Overlay a scalar error map onto a BGR image using the ``jet`` colormap."""
    h, w = base_bgr.shape[:2]
    hm_resized = cv2.resize(heatmap_2d.astype(np.float64), (w, h), interpolation=cv2.INTER_CUBIC)
    hm_min = float(np.min(hm_resized))
    if vmax is None:
        vmax = float(np.percentile(hm_resized, percentile))
    if vmax <= hm_min:
        norm = np.zeros_like(hm_resized, dtype=np.float64)
    else:
        norm = np.clip((hm_resized - hm_min) / (vmax - hm_min), 0.0, 1.0)

    base_rgb = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
    hm_rgb = plt.cm.jet(norm)[:, :, :3]
    blended = np.clip(base_rgb * (1.0 - alpha) + hm_rgb * alpha, 0.0, 1.0)
    return cv2.cvtColor((blended * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)


def render_aad_comparison(
    pred_bgr: np.ndarray,
    eval_result: Dict[str, object],
    out_dir: str | Path,
) -> Dict[str, str]:
    """Save individual AD/AAD/AAD_H/AAD_V overlays and a summary panel image."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    vx = np.asarray(eval_result["vx"])
    vy = np.asarray(eval_result["vy"])

    overlays = {}
    for key, filename in [
        ("aad_map", "aad_overlay.png"),
        ("aad_h_map", "aad_h_overlay.png"),
        ("aad_v_map", "aad_v_overlay.png"),
        ("ad_map", "ad_overlay.png"),
    ]:
        warped = warp_map_to_dewarped(vx, vy, np.asarray(eval_result[key]))
        ov = overlay_heatmap(pred_bgr, warped)
        save_p = out_path / filename
        imwrite_image(save_p, ov)
        overlays[key] = str(save_p)

    # Save 2x2 summary panel
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    panels = [
        ("Dewarped", pred_bgr),
        (f"AAD ({eval_result['aad']:.4f})", imread_bgr(overlays["aad_map"])),
        (f"AAD_H ({eval_result['aad_h']:.4f})", imread_bgr(overlays["aad_h_map"])),
        (f"AAD_V ({eval_result['aad_v']:.4f})", imread_bgr(overlays["aad_v_map"])),
    ]
    for ax, (title, bgr) in zip(axes.ravel(), panels):
        ax.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    panel_path = out_path / "summary_panel.png"
    fig.savefig(str(panel_path), dpi=150)
    plt.close(fig)
    overlays["panel"] = str(panel_path)
    return overlays
