"""Image quality and geometric distortion metrics (MS-SSIM, LD, AD, AAD)."""

from __future__ import annotations

import math
from typing import Dict, Tuple, Union

import cv2
import numpy as np

from aadd.evaluation.siftflow import compute_flow, matlab_imresize_bicubic


def _rgb2gray_matlab(bgr: np.ndarray) -> np.ndarray:
    """Convert BGR uint8 image to grayscale matching MATLAB ``rgb2gray``."""
    if bgr.ndim == 2:
        return bgr.astype(np.uint8)
    gray = (
        0.298936021293775 * bgr[:, :, 2].astype(np.float64)
        + 0.587043074451121 * bgr[:, :, 1].astype(np.float64)
        + 0.114020904255103 * bgr[:, :, 0].astype(np.float64)
    )
    return np.clip(np.floor(gray + 0.5), 0, 255).astype(np.uint8)


def resize_to_target_area(
    ref_gray: np.ndarray,
    pred_gray: np.ndarray,
    target_area: float = 598400.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Resize reference and predicted grayscale images to ``target_area`` pixels (DocUNet protocol)."""
    rh, rw = ref_gray.shape[:2]
    scale = math.sqrt(target_area / float(rh * rw))
    r_resized = matlab_imresize_bicubic(ref_gray, scale=scale)
    p_resized = matlab_imresize_bicubic(pred_gray, out_hw=r_resized.shape[:2])
    return r_resized, p_resized


def _matlab_ssim_single_scale(x: np.ndarray, y: np.ndarray) -> float:
    """Single-scale SSIM matching MATLAB ``ssim(uint8, uint8)``."""
    x_f = x.astype(np.float64)
    y_f = y.astype(np.float64)
    coords = np.arange(-5, 6, dtype=np.float64)
    g = np.exp(-(coords ** 2) / (2.0 * (1.5 ** 2)))
    g /= g.sum()

    mu_x = cv2.sepFilter2D(x_f, -1, g, g, borderType=cv2.BORDER_REPLICATE)
    mu_y = cv2.sepFilter2D(y_f, -1, g, g, borderType=cv2.BORDER_REPLICATE)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    # Clamp small floating-point negatives to 0 matching MATLAB ssimalgo.m.
    sigma_x2 = np.maximum(cv2.sepFilter2D(x_f * x_f, -1, g, g, borderType=cv2.BORDER_REPLICATE) - mu_x2, 0.0)
    sigma_y2 = np.maximum(cv2.sepFilter2D(y_f * y_f, -1, g, g, borderType=cv2.BORDER_REPLICATE) - mu_y2, 0.0)
    sigma_xy = cv2.sepFilter2D(x_f * y_f, -1, g, g, borderType=cv2.BORDER_REPLICATE) - mu_xy

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    ssim_map = ((2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)) / (
        (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    )
    return float(np.mean(ssim_map))


def _impyramid_reduce(img: np.ndarray) -> np.ndarray:
    """Burt-Adelson pyramid reduction matching MATLAB ``impyramid(..., 'reduce')``."""
    k = np.array([0.0625, 0.25, 0.375, 0.25, 0.0625], dtype=np.float64)
    filtered = cv2.sepFilter2D(img.astype(np.float64), -1, k, k, borderType=cv2.BORDER_REFLECT)
    reduced = filtered[0::2, 0::2]
    return np.clip(np.floor(reduced + 0.5), 0, 255).astype(np.uint8)


def compute_ms_ssim(pred_gray: np.ndarray, ref_gray: np.ndarray) -> float:
    """Compute 5-scale MS-SSIM with weights ``[0.0448, 0.2856, 0.3001, 0.2363, 0.1333]``."""
    weights = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)
    x = pred_gray.astype(np.uint8)
    y = ref_gray.astype(np.uint8)
    total = 0.0
    for w in weights:
        total += w * _matlab_ssim_single_scale(x, y)
        x = _impyramid_reduce(x)
        y = _impyramid_reduce(y)
    return float(total)


def compute_ld(vx: np.ndarray, vy: np.ndarray) -> float:
    """Compute Local Distortion (LD) as mean L2 flow magnitude."""
    return float(np.mean(np.sqrt(vx ** 2 + vy ** 2)))


def _gradient_magnitude_norm(img_gray: np.ndarray) -> np.ndarray:
    img_f = img_gray.astype(np.float64)
    gx = cv2.Sobel(img_f, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE)
    gy = cv2.Sobel(img_f, cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE)
    g = np.sqrt(gx ** 2 + gy ** 2)
    g_max = float(np.max(g))
    if g_max > 0.0:
        g = g / g_max
    return g


def align_ld(g: np.ndarray, vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
    """Fit global diagonal-affine transformation from high-gradient SIFT-flow matches (``alignLD.m``)."""
    h, w = vx.shape
    g_resized = matlab_imresize_bicubic(g, (h, w))
    xx, yy = np.meshgrid(np.arange(1, w + 1, dtype=np.float64), np.arange(1, h + 1, dtype=np.float64))
    xx2 = xx + vx
    yy2 = yy + vy

    mask = g_resized > 0.5
    xx1_m = xx[mask]
    yy1_m = yy[mask]
    xx2_m = xx2[mask]
    yy2_m = yy2[mask]

    if xx1_m.size < 2:
        return np.eye(3, dtype=np.float64)

    ax = np.stack([xx2_m, np.ones_like(xx2_m)], axis=1)
    sx, tx = np.linalg.lstsq(ax, xx1_m, rcond=None)[0]
    ay = np.stack([yy2_m, np.ones_like(yy2_m)], axis=1)
    sy, ty = np.linalg.lstsq(ay, yy1_m, rcond=None)[0]
    return np.array(
        [
            [sx, 0.0, tx],
            [0.0, sy, ty],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def compute_ad(
    ref_gray: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    return_map: bool = False,
) -> Union[float, Tuple[float, np.ndarray]]:
    """Compute Aligned Distortion (AD) matching ``evalAlignedUnwarp.m``."""
    g = _gradient_magnitude_norm(ref_gray)
    T = align_ld(g, vx, vy)

    h, w = vx.shape
    xx, yy = np.meshgrid(np.arange(1, w + 1, dtype=np.float64), np.arange(1, h + 1, dtype=np.float64))
    vx_T = T[0, 0] * (xx + vx) + T[0, 2] - xx
    vy_T = T[1, 1] * (yy + vy) + T[1, 2] - yy

    g_resized = matlab_imresize_bicubic(g, (h, w))
    ad_map = np.sqrt((g_resized * vx_T) ** 2 + (g_resized * vy_T) ** 2)
    ad = float(np.mean(ad_map))
    if return_map:
        return ad, ad_map
    return ad


def compute_aad(
    ref_gray: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    return_maps: bool = False,
    eps: float = 1e-8,
) -> Dict[str, Union[float, np.ndarray]]:
    """Compute Axis-Aligned Distortion (AAD) and directional components (Paper Eq. 10-13 / ``evalSd.m``)."""
    y_f = ref_gray.astype(np.float64)
    gx = cv2.Sobel(y_f, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE)
    gy = cv2.Sobel(y_f, cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE)

    h, w = vx.shape
    gx = matlab_imresize_bicubic(gx, (h, w))
    gy = matlab_imresize_bicubic(gy, (h, w))

    gx = np.abs(gx)
    max_gx = float(np.max(gx))
    if max_gx > 0.0:
        gx = gx / max_gx

    gy = np.abs(gy)
    max_gy = float(np.max(gy))
    if max_gy > 0.0:
        gy = gy / max_gy

    row_mean = np.sum(vy * gy, axis=1, keepdims=True) / (np.sum(gy, axis=1, keepdims=True) + eps)
    d_row = gy * np.abs(vy - row_mean)

    col_mean = np.sum(vx * gx, axis=0, keepdims=True) / (np.sum(gx, axis=0, keepdims=True) + eps)
    d_col = gx * np.abs(vx - col_mean)

    aad_map = np.sqrt(d_row ** 2 + d_col ** 2)
    result: Dict[str, Union[float, np.ndarray]] = {
        "aad": float(np.mean(aad_map)),
        "aad_h": float(np.mean(d_row)),
        "aad_v": float(np.mean(d_col)),
    }
    if return_maps:
        result["aad_map"] = aad_map
        result["aad_h_map"] = d_row
        result["aad_v_map"] = d_col
        result["gx"] = gx
        result["gy"] = gy
    return result


def evaluate_image_pair(
    ref_bgr: np.ndarray,
    pred_bgr: np.ndarray,
    flow_backend: str = "siftflow",
    return_maps: bool = False,
) -> Dict[str, Union[float, np.ndarray]]:
    """Compute MS-SSIM, LD, AD, AAD, AAD_H, and AAD_V for a single ``(ref, pred)`` image pair."""
    ref_gray = _rgb2gray_matlab(ref_bgr)
    pred_gray = _rgb2gray_matlab(pred_bgr)

    ref_r, pred_r = resize_to_target_area(ref_gray, pred_gray)
    vx, vy = compute_flow(ref_r, pred_r, backend=flow_backend)

    ms_ssim = compute_ms_ssim(pred_r, ref_r)
    ld = compute_ld(vx, vy)
    ad_res = compute_ad(ref_r, vx, vy, return_map=return_maps)
    if return_maps:
        ad, ad_map = ad_res  # type: ignore[misc]
    else:
        ad = ad_res  # type: ignore[assignment]
        ad_map = None

    aad_res = compute_aad(ref_r, vx, vy, return_maps=return_maps)
    out: Dict[str, Union[float, np.ndarray]] = {
        "ms_ssim": ms_ssim,
        "ld": ld,
        "ad": float(ad),
        "aad": float(aad_res["aad"]),
        "aad_h": float(aad_res["aad_h"]),
        "aad_v": float(aad_res["aad_v"]),
    }
    if return_maps:
        out["vx"] = vx
        out["vy"] = vy
        out["ad_map"] = ad_map  # type: ignore[assignment]
        out["aad_map"] = aad_res["aad_map"]
        out["aad_h_map"] = aad_res["aad_h_map"]
        out["aad_v_map"] = aad_res["aad_v_map"]
    return out
