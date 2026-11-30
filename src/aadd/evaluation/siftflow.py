"""Optical flow backends for AADD evaluation (native C++ SIFT-flow, MATLAB, DeepFlow)."""

from __future__ import annotations

import ctypes
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


def _find_siftflow_dir() -> Path:
    env_dir = os.environ.get("AADD_SIFTFLOW_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parents[3] / "third_party" / "siftflow_cpp"


def _lib_names() -> Tuple[str, str]:
    if os.name == "nt":
        return "dense_sift.dll", "discrete_flow.dll"
    return "libdense_sift.so", "libdiscrete_flow.so"


def is_siftflow_built() -> bool:
    """Return True if the compiled native C++ SIFT-flow libraries exist."""
    base = _find_siftflow_dir()
    dense_name, flow_name = _lib_names()
    return (base / dense_name).is_file() and (base / flow_name).is_file()


@lru_cache(maxsize=1)
def _load_siftflow_libs():
    base = _find_siftflow_dir()
    dense_name, flow_name = _lib_names()
    dense_path = base / dense_name
    flow_path = base / flow_name
    if not dense_path.is_file() or not flow_path.is_file():
        raise FileNotFoundError(
            f"Compiled SIFT-flow libraries not found in {base}. "
            f"Build them with: bash third_party/siftflow_cpp/build.sh"
        )

    lib_dense = ctypes.CDLL(str(dense_path))
    lib_dense.compute_dense_sift.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_ubyte),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib_dense.compute_dense_sift.restype = ctypes.c_int

    lib_flow = ctypes.CDLL(str(flow_path))
    lib_flow.compute_discrete_flow.argtypes = [
        ctypes.POINTER(ctypes.c_ubyte),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_ubyte),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib_flow.compute_discrete_flow.restype = ctypes.c_int
    return lib_dense, lib_flow


def _gaussian_kernel_1d(ksize: int, sigma: float) -> np.ndarray:
    radius = ksize // 2
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    g = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    return g / g.sum()


def _gaussian_blur_replicate(arr: np.ndarray, ksize: int, sigma: float) -> np.ndarray:
    """Apply a 2D separable Gaussian blur with replicate padding (matches MATLAB ``imfilter``)."""
    k = _gaussian_kernel_1d(ksize, sigma)
    is_uint8 = arr.dtype == np.uint8
    blurred = cv2.sepFilter2D(arr.astype(np.float64), -1, k, k, borderType=cv2.BORDER_REPLICATE)
    if is_uint8:
        return np.clip(np.round(blurred), 0, 255).astype(np.uint8)
    return blurred


def _matlab_imresize_bicubic_1d(
    arr: np.ndarray,
    out_len: int,
    axis: int,
    scale: Optional[float] = None,
) -> np.ndarray:
    """1D separable MATLAB ``imresize(..., 'bicubic', 'Antialiasing', true)`` on a 3D float64 array."""
    in_len = arr.shape[axis]
    eff_scale = (out_len / float(in_len)) if scale is None else float(scale)
    if out_len == in_len and eff_scale == 1.0:
        return arr

    kernel_width = 4.0 / eff_scale if eff_scale < 1.0 else 4.0

    # Match MATLAB's 1-based pixel-center coordinate mapping.
    x = np.arange(1, out_len + 1, dtype=np.float64)
    u = x / eff_scale + 0.5 * (1.0 - 1.0 / eff_scale)
    left = np.floor(u - kernel_width / 2.0).astype(np.int64)
    p = int(math.ceil(kernel_width)) + 2
    indices = left[:, None] + np.arange(p, dtype=np.int64)[None, :]
    dist = u[:, None] - indices
    t = np.abs(dist * eff_scale) if eff_scale < 1.0 else np.abs(dist)

    # Keys cubic kernel with a = -0.5.
    t2 = t * t
    t3 = t2 * t
    weights = np.where(
        t <= 1.0,
        1.5 * t3 - 2.5 * t2 + 1.0,
        np.where(t <= 2.0, -0.5 * t3 + 2.5 * t2 - 4.0 * t + 2.0, 0.0),
    )
    if eff_scale < 1.0:
        weights *= eff_scale
    w_sum = weights.sum(axis=1, keepdims=True)
    weights = np.divide(weights, w_sum, out=np.zeros_like(weights), where=w_sum != 0.0)

    # MATLAB imresize clamps out-of-range indices to [1, in_len].
    idx0 = np.clip(indices - 1, 0, in_len - 1)

    nonzero = np.any(weights != 0.0, axis=0)
    weights = weights[:, nonzero]
    idx0 = idx0[:, nonzero]

    if axis == 0:
        out = np.zeros((out_len, arr.shape[1], arr.shape[2]), dtype=np.float64)
        for j in range(weights.shape[1]):
            out += weights[:, j : j + 1, None] * arr[idx0[:, j], :, :]
        return out

    out = np.zeros((arr.shape[0], out_len, arr.shape[2]), dtype=np.float64)
    for j in range(weights.shape[1]):
        out += weights[None, :, j, None] * arr[:, idx0[:, j], :]
    return out


def matlab_imresize_bicubic(
    img: np.ndarray,
    out_hw: Optional[Tuple[int, int]] = None,
    scale: Optional[float] = None,
) -> np.ndarray:
    """Resize a 2D or 3D image using MATLAB's antialiased Keys bicubic interpolation."""
    in_h, in_w = img.shape[:2]
    if out_hw is None:
        if scale is None:
            raise ValueError("Either `out_hw` or `scale` must be provided.")
        sh = float(scale)
        sw = float(scale)
        out_h = int(math.ceil(in_h * sh))
        out_w = int(math.ceil(in_w * sw))
    else:
        out_h, out_w = int(out_hw[0]), int(out_hw[1])
        if in_h == out_h and in_w == out_w:
            return img.copy()
        sh = out_h / float(in_h)
        sw = out_w / float(in_w)

    is_uint8 = img.dtype == np.uint8
    is_2d = img.ndim == 2
    arr = img.astype(np.float64)
    if is_2d:
        arr = arr[:, :, None]

    # Resize the axis with smaller scale factor first, matching MATLAB imresize.
    if sh <= sw:
        arr = _matlab_imresize_bicubic_1d(arr, out_h, axis=0, scale=sh)
        arr = _matlab_imresize_bicubic_1d(arr, out_w, axis=1, scale=sw)
    else:
        arr = _matlab_imresize_bicubic_1d(arr, out_w, axis=1, scale=sw)
        arr = _matlab_imresize_bicubic_1d(arr, out_h, axis=0, scale=sh)

    if is_2d:
        arr = arr[:, :, 0]
    if is_uint8:
        return np.clip(np.round(arr), 0, 255).astype(np.uint8)
    return arr


def _imresize_half_bicubic(arr: np.ndarray) -> np.ndarray:
    return matlab_imresize_bicubic(arr, scale=0.5)


def _imresize_shape_bicubic(arr: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    return matlab_imresize_bicubic(arr, out_hw=target_hw)


def _compute_dense_sift_c(
    img_double: np.ndarray,
    cell_size: int = 3,
    step_size: int = 1,
    boundary_included: bool = True,
) -> np.ndarray:
    lib_dense, _ = _load_siftflow_libs()
    if img_double.ndim == 2:
        img_hwc = np.ascontiguousarray(img_double[:, :, None], dtype=np.float64)
    else:
        img_hwc = np.ascontiguousarray(img_double, dtype=np.float64)
    h, w, ch = img_hwc.shape
    if boundary_included:
        out_h_est = h // step_size
        out_w_est = w // step_size
    else:
        out_h_est = (h - 4 * cell_size) // step_size
        out_w_est = (w - 4 * cell_size) // step_size

    out = np.empty((out_h_est, out_w_est, 128), dtype=np.uint8)
    out_h = ctypes.c_int(0)
    out_w = ctypes.c_int(0)
    rc = lib_dense.compute_dense_sift(
        img_hwc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int(h),
        ctypes.c_int(w),
        ctypes.c_int(ch),
        ctypes.c_int(cell_size),
        ctypes.c_int(step_size),
        ctypes.c_int(1 if boundary_included else 0),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)),
        ctypes.byref(out_h),
        ctypes.byref(out_w),
    )
    if rc != 0:
        raise RuntimeError(f"compute_dense_sift failed with code {rc}")
    return out[: out_h.value, : out_w.value, :]


def _compute_discrete_flow_c(
    im1: np.ndarray,
    im2: np.ndarray,
    alpha: float,
    d: float,
    gamma: float,
    n_iterations: int,
    n_hierarchy: int,
    wsize: int,
    offset_x: np.ndarray,
    offset_y: np.ndarray,
    win_x: np.ndarray,
    win_y: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    _, lib_flow = _load_siftflow_libs()
    im1_c = np.ascontiguousarray(im1, dtype=np.uint8)
    im2_c = np.ascontiguousarray(im2, dtype=np.uint8)
    h1, w1, ch = im1_c.shape
    h2, w2, _ = im2_c.shape

    ox = np.ascontiguousarray(offset_x, dtype=np.int32)
    oy = np.ascontiguousarray(offset_y, dtype=np.int32)
    wx = np.ascontiguousarray(win_x, dtype=np.int32)
    wy = np.ascontiguousarray(win_y, dtype=np.int32)

    out_flow = np.empty((h1, w1, 2), dtype=np.float64)
    rc = lib_flow.compute_discrete_flow(
        im1_c.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)),
        ctypes.c_int(h1),
        ctypes.c_int(w1),
        ctypes.c_int(ch),
        im2_c.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)),
        ctypes.c_int(h2),
        ctypes.c_int(w2),
        ctypes.c_double(alpha),
        ctypes.c_double(d),
        ctypes.c_double(gamma),
        ctypes.c_int(n_iterations),
        ctypes.c_int(n_hierarchy),
        ctypes.c_int(wsize),
        ox.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        oy.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        wx.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        wy.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        out_flow.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc != 0:
        raise RuntimeError(f"compute_discrete_flow failed with code {rc}")
    return out_flow[:, :, 0], out_flow[:, :, 1]


def _downsample_sift_pyramid_level(sift_img: np.ndarray) -> np.ndarray:
    """Downsample a ``(H, W, 128)`` uint8 SIFT feature cube matching ``SIFTflowc2f.m``."""
    h, w, c = sift_img.shape
    dst_h = int(math.ceil(h * 0.5))
    dst_w = int(math.ceil(w * 0.5))
    out = np.empty((dst_h, dst_w, c), dtype=np.uint8)
    # Process in channel chunks so sepFilter2D + matlab_imresize_bicubic matches MATLAB imfilter/imresize.
    for start in range(0, c, 32):
        chunk = sift_img[:, :, start : start + 32]
        blurred = _gaussian_blur_replicate(chunk, 5, 0.67)
        out[:, :, start : start + 32] = _imresize_half_bicubic(blurred)
    return out


def compute_sift_flow(ref_gray: np.ndarray, pred_gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute dense SIFT-flow ``(vx, vy)`` from ``ref_gray`` to ``pred_gray``.

    Directly mirrors ``eval/matlab/siftFlow.m`` and ``SIFTflowc2f.m``.
    """
    im1 = _imresize_half_bicubic(_gaussian_blur_replicate(ref_gray.astype(np.uint8), 7, 1.0)).astype(np.float64) / 255.0
    im2 = _imresize_half_bicubic(_gaussian_blur_replicate(pred_gray.astype(np.uint8), 7, 1.0)).astype(np.float64) / 255.0

    sift1 = _compute_dense_sift_c(im1, cell_size=3, step_size=1, boundary_included=True)
    sift2 = _compute_dense_sift_c(im2, cell_size=3, step_size=1, boundary_included=True)

    alpha = 2.0 * 255.0
    d = 40.0 * 255.0
    gamma = 0.005 * 255.0
    nlevels = 4
    wsize = 2
    topwsize = 10
    n_top_iters = 60
    n_iters = 30

    pyrd_im1 = [sift1]
    pyrd_im2 = [sift2]
    for _ in range(1, nlevels):
        pyrd_im1.append(_downsample_sift_pyramid_level(pyrd_im1[-1]))
        pyrd_im2.append(_downsample_sift_pyramid_level(pyrd_im2[-1]))

    pyrd_xx = []
    pyrd_yy = []
    for lvl in range(nlevels):
        h1, w1 = pyrd_im1[lvl].shape[:2]
        h2, w2 = pyrd_im2[lvl].shape[:2]
        xx, yy = np.meshgrid(np.arange(1, w1 + 1), np.arange(1, h1 + 1))
        ox = np.round((xx - 1) * (w2 - 1) / max(1, w1 - 1) + 1 - xx).astype(np.int32)
        oy = np.round((yy - 1) * (h2 - 1) / max(1, h1 - 1) + 1 - yy).astype(np.int32)
        pyrd_xx.append(ox)
        pyrd_yy.append(oy)

    vx: Optional[np.ndarray] = None
    vy: Optional[np.ndarray] = None
    for lvl in range(nlevels - 1, -1, -1):
        im1_l = pyrd_im1[lvl]
        im2_l = pyrd_im2[lvl]
        h1, w1 = im1_l.shape[:2]
        if lvl == nlevels - 1:
            vx_init = pyrd_xx[lvl]
            vy_init = pyrd_yy[lvl]
            win_x = np.full((h1, w1), topwsize, dtype=np.int32)
            win_y = np.full((h1, w1), topwsize, dtype=np.int32)
            iters = n_top_iters
            hierarchy = 2
            cur_wsize = topwsize
        else:
            assert vx is not None and vy is not None
            vx_up = _imresize_shape_bicubic((vx - pyrd_xx[lvl + 1]).astype(np.float64), (h1, w1))
            vy_up = _imresize_shape_bicubic((vy - pyrd_yy[lvl + 1]).astype(np.float64), (h1, w1))
            vx_init = np.round(pyrd_xx[lvl] + vx_up * 2.0).astype(np.int32)
            vy_init = np.round(pyrd_yy[lvl] + vy_up * 2.0).astype(np.int32)
            win_x = np.full((h1, w1), wsize + lvl, dtype=np.int32)
            win_y = np.full((h1, w1), wsize + lvl, dtype=np.int32)
            iters = n_iters
            hierarchy = (nlevels - 1) - lvl
            cur_wsize = wsize

        vx, vy = _compute_discrete_flow_c(
            im1_l,
            im2_l,
            alpha=alpha,
            d=d,
            gamma=gamma * (2 ** lvl),
            n_iterations=iters,
            n_hierarchy=hierarchy,
            wsize=cur_wsize,
            offset_x=vx_init,
            offset_y=vy_init,
            win_x=win_x,
            win_y=win_y,
        )

    assert vx is not None and vy is not None
    return vx, vy


def compute_deepflow(ref_gray: np.ndarray, pred_gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fallback dense optical flow via OpenCV DeepFlow."""
    if not hasattr(cv2, "optflow"):
        raise RuntimeError("cv2.optflow is unavailable (install opencv-contrib-python).")
    r_pre = np.clip(
        np.rint(_imresize_half_bicubic(_gaussian_blur_replicate(ref_gray.astype(np.float64), 7, 1.0))),
        0,
        255,
    ).astype(np.uint8)
    p_pre = np.clip(
        np.rint(_imresize_half_bicubic(_gaussian_blur_replicate(pred_gray.astype(np.float64), 7, 1.0))),
        0,
        255,
    ).astype(np.uint8)
    deep_flow = cv2.optflow.createOptFlow_DeepFlow()
    flow = deep_flow.calc(r_pre, p_pre, None)
    return flow[..., 0].astype(np.float64), flow[..., 1].astype(np.float64)


def compute_flow(
    ref_gray: np.ndarray,
    pred_gray: np.ndarray,
    backend: str = "siftflow",
) -> Tuple[np.ndarray, np.ndarray]:
    """Dispatch optical flow calculation to ``'siftflow'``, ``'deepflow'``, or ``'matlab'``."""
    backend_l = backend.lower()
    if backend_l == "siftflow":
        return compute_sift_flow(ref_gray, pred_gray)
    if backend_l == "deepflow":
        return compute_deepflow(ref_gray, pred_gray)
    raise ValueError(f"Unsupported flow backend {backend!r}; expected 'siftflow' or 'deepflow'.")
