"""Bilinear grid-based unwarping utilities."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F


def bilinear_unwarping(
    warped_img: torch.Tensor,
    point_positions: torch.Tensor,
    img_size: Tuple[int, int],
) -> torch.Tensor:
    """Unwarp ``warped_img`` using a coarse 2D backward grid ``point_positions``.

    Args:
        warped_img: Tensor of shape ``(B, C, H, W)`` in float format.
        point_positions: Tensor of shape ``(B, 2, Gh, Gw)`` in normalized ``[-1, 1]`` coords.
        img_size: Target output spatial size as ``(width, height)``.
    """
    upsampled_grid = F.interpolate(
        point_positions,
        size=(img_size[1], img_size[0]),
        mode="bilinear",
        align_corners=True,
    )
    return F.grid_sample(
        warped_img,
        upsampled_grid.transpose(1, 2).transpose(2, 3),
        align_corners=True,
    )


def bilinear_unwarping_from_numpy(
    warped_img: np.ndarray,
    point_positions: np.ndarray,
    img_size: Tuple[int, int],
) -> np.ndarray:
    """NumPy wrapper around :func:`bilinear_unwarping` for ``(H, W, C)`` images."""
    warped_t = torch.from_numpy(warped_img.transpose(2, 0, 1)).float().unsqueeze(0)
    points_t = torch.from_numpy(point_positions.transpose(2, 0, 1)).float().unsqueeze(0)
    unwarped = bilinear_unwarping(warped_t, points_t, img_size)
    return unwarped[0].numpy().transpose(1, 2, 0)
