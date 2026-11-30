"""UVDoc benchmark horizontal/vertical line straightness metric."""

from __future__ import annotations

import json
import os
from os.path import join as pjoin
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from aadd.inference.unwarp import bilinear_unwarping_from_numpy

WIDTH = 1000
HEIGHT = 1000


def create_vertical_stripe_texture(width: int, height: int, stripe_width: int = 1, position: int = 0) -> np.ndarray:
    im = np.ones((height, width, 3), dtype=np.uint8) * 255
    im[:, position : position + stripe_width] = 0
    return im


def create_horizontal_stripe_texture(width: int, height: int, stripe_width: int = 1, position: int = 0) -> np.ndarray:
    im = np.ones((height, width, 3), dtype=np.uint8) * 255
    im[position : position + stripe_width, :] = 0
    return im


def warp_texture(texture: np.ndarray, uvmap: np.ndarray) -> np.ndarray:
    from skimage.morphology import binary_erosion

    torch_texture = torch.from_numpy(np.expand_dims(texture.transpose(2, 0, 1), axis=0)).float()
    uvmap_torch = torch.from_numpy(np.expand_dims(uvmap * 2 - 1, axis=0)).float()
    warped = F.grid_sample(torch_texture, uvmap_torch, align_corners=False)
    warped_np = np.clip(warped[0].numpy().transpose(1, 2, 0), 0, 255) / 255.0

    grey = np.all(warped_np == 0.5, axis=-1)
    warped_np[grey] = np.nan
    mask = 1 - np.all(np.isnan(warped_np), axis=-1).astype(int)
    mask_small = np.expand_dims(binary_erosion(mask).astype(int), axis=-1)
    warped_np[np.repeat(~mask_small.astype(bool), 3, axis=-1)] = 1
    return (warped_np * 255).astype(np.uint8)


def compute_metric_single_line(uvmap: np.ndarray, bm: np.ndarray, pos: int, direction: str = "horizontal") -> float:
    if direction == "horizontal":
        stripe = create_horizontal_stripe_texture(WIDTH, HEIGHT, stripe_width=1, position=pos)
    elif direction == "vertical":
        stripe = create_vertical_stripe_texture(WIDTH, HEIGHT, stripe_width=1, position=pos)
    else:
        raise ValueError("Direction must be 'horizontal' or 'vertical'")

    warped_stripe = warp_texture(stripe, uvmap)
    unwarped_stripe = bilinear_unwarping_from_numpy(warped_stripe.astype(float) / 255.0, bm, (WIDTH, HEIGHT))
    unwarped_bin = unwarped_stripe[:, :, 0]
    unwarped_bin = (unwarped_bin >= 0.5).astype(np.uint8)

    xs, ys = np.where(unwarped_bin == 0)
    if len(xs) == 0 or len(ys) == 0:
        return float("nan")
    return float(np.std(xs) if direction == "horizontal" else np.std(ys))


def compute_line_metric(uvdoc_path: str, bm_dir: str, n_lines: int = 25) -> Tuple[float, float]:
    """Compute mean horizontal and vertical line-straightness deviation over the UVDoc benchmark."""
    import hdf5storage as h5

    all_samples = sorted(x[:-4] for x in os.listdir(pjoin(uvdoc_path, "img")) if x.endswith(".png"))
    hor_all, ver_all = [], []
    for sample in tqdm(all_samples, desc="Line metric"):
        with open(pjoin(uvdoc_path, "metadata_sample", f"{sample}.json"), "r", encoding="utf-8") as f:
            metadata = json.load(f)
        uvmap = h5.loadmat(pjoin(uvdoc_path, "uvmap", f"{metadata['geom_name']}.mat"))["uv"]
        bm = h5.loadmat(pjoin(bm_dir, f"{sample}.mat"))["bm"]
        stds_h = [compute_metric_single_line(uvmap, bm, int(pos), "horizontal") for pos in np.linspace(50, 950, n_lines, dtype=int)]
        stds_v = [compute_metric_single_line(uvmap, bm, int(pos), "vertical") for pos in np.linspace(50, 950, n_lines, dtype=int)]
        hor_all.append(float(np.nanmean(stds_h)))
        ver_all.append(float(np.nanmean(stds_v)))

    with open(os.path.join(bm_dir, "line_metric.json"), "w", encoding="utf-8") as f:
        json.dump({s: {"hor": hor_all[i], "ver": ver_all[i]} for i, s in enumerate(all_samples)}, f, indent=2)
    with open(os.path.join(bm_dir, "line_metric_mean.json"), "w", encoding="utf-8") as f:
        json.dump({"hor": float(np.mean(hor_all)), "ver": float(np.mean(ver_all))}, f, indent=2)

    return float(np.mean(hor_all)), float(np.mean(ver_all))
