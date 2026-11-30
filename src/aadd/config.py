"""Shared constants, YAML config helpers, and Unicode-safe OpenCV image I/O."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import cv2
import numpy as np
import yaml

# Network input spatial dimensions in (width, height) order for cv2.resize / F.interpolate.
IMG_SIZE: Tuple[int, int] = (488, 712)
# Predicted 2D / 3D coarse grid resolution (height, width).
GRID_SIZE: Tuple[int, int] = (45, 31)


def load_config(path: str | Path) -> Dict[str, Any]:
    """Load a YAML configuration file into a dictionary."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in config {cfg_path}, got {type(data).__name__}.")
    return data


def imread_bgr(path: str | Path) -> np.ndarray | None:
    """Read a BGR image from disk, supporting non-ASCII paths on Windows."""
    p = str(path)
    if p.isascii():
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is not None:
            return img
    try:
        buf = np.fromfile(p, dtype=np.uint8)
        if buf.size == 0:
            return None
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except OSError:
        return None


def imread_matlab_bgr(path: str | Path) -> np.ndarray | None:
    """Read a BGR image matching MATLAB ``imread`` (RGBA composited onto black)."""
    p = str(path)
    img = cv2.imread(p, cv2.IMREAD_UNCHANGED) if p.isascii() else None
    if img is None:
        try:
            buf = np.fromfile(p, dtype=np.uint8)
            if buf.size == 0:
                return None
            img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        except OSError:
            return None
    if img is None:
        return None
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 4:
        bgr = img[:, :, :3].astype(np.float64)
        alpha = img[:, :, 3:4].astype(np.float64) / 255.0
        return np.clip(np.round(bgr * alpha), 0, 255).astype(np.uint8)
    return img[:, :, :3]


def imwrite_image(path: str | Path, img: np.ndarray) -> bool:
    """Write an image to disk, supporting non-ASCII paths on Windows."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p_str = str(p)
    ext = p.suffix or ".png"
    if p_str.isascii():
        try:
            if cv2.imwrite(p_str, img):
                return True
        except Exception:
            pass
    ok, encoded = cv2.imencode(ext, img)
    if not ok:
        return False
    encoded.tofile(p_str)
    return True
