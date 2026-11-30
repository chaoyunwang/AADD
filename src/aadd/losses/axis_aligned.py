"""Axis-Aligned Geometric Constraint Loss and composite training loss (Paper Sec. 3.1-3.2)."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torchrbf import RBFInterpolator as _TorchRBFInterpolator
except ImportError:  # pragma: no cover - pure-PyTorch fallback tested explicitly
    _TorchRBFInterpolator = None

try:
    from pytorch_msssim import SSIM as _LibSSIM
except ImportError:  # pragma: no cover - pure-PyTorch fallback tested explicitly
    _LibSSIM = None


def _pure_torch_linear_rbf(
    sparse_coords: torch.Tensor,
    sparse_values: torch.Tensor,
    query_coords: torch.Tensor,
    reg: float = 1e-6,
) -> torch.Tensor:
    """Differentiable 2D->D linear-kernel RBF interpolation with affine polynomial terms.

    Matches ``RBFInterpolator(kernel='linear', degree=1)``:
        f(q) = sum_i w_i * ||q - x_i||_2 + c_0 + c_1 * q_x + c_2 * q_y.
    """
    n = sparse_coords.shape[0]
    d_in = sparse_coords.shape[1]
    d_out = sparse_values.shape[1]
    dtype = sparse_coords.dtype
    device = sparse_coords.device

    phi = torch.cdist(sparse_coords, sparse_coords, p=2)
    phi = phi + reg * torch.eye(n, dtype=dtype, device=device)

    ones = torch.ones((n, 1), dtype=dtype, device=device)
    poly = torch.cat([ones, sparse_coords], dim=1)  # (N, 1 + d_in)

    lhs = torch.zeros((n + 1 + d_in, n + 1 + d_in), dtype=dtype, device=device)
    lhs[:n, :n] = phi
    lhs[:n, n:] = poly
    lhs[n:, :n] = poly.T

    rhs = torch.zeros((n + 1 + d_in, d_out), dtype=dtype, device=device)
    rhs[:n, :] = sparse_values

    coeffs = torch.linalg.solve(lhs, rhs)
    weights = coeffs[:n, :]
    poly_coeffs = coeffs[n:, :]

    q_phi = torch.cdist(query_coords, sparse_coords, p=2)
    q_ones = torch.ones((query_coords.shape[0], 1), dtype=dtype, device=device)
    q_poly = torch.cat([q_ones, query_coords], dim=1)
    return q_phi @ weights + q_poly @ poly_coeffs


def interpolate_to_uv(
    sparse_coords: torch.Tensor,
    query_coords: torch.Tensor,
    use_torchrbf: bool = True,
) -> torch.Tensor:
    """Map predicted 2D grid points from image space into UV space via RBF interpolation.

    Args:
        sparse_coords: Ground-truth 2D grid in image space, shape ``(B, 2, H, W)``.
        query_coords: Predicted 2D grid in image space, shape ``(B, 2, H, W)``.
        use_torchrbf: Use ``torchrbf.RBFInterpolator`` when installed.

    Returns:
        UV-space mapped grid ``Q`` of shape ``(B, 2, H, W)``.
    """
    batch_size, _, height, width = sparse_coords.shape
    device = query_coords.device

    uv_grid = torch.stack(
        torch.meshgrid(
            torch.linspace(-1.0, 1.0, height, device=device),
            torch.linspace(-1.0, 1.0, width, device=device),
            indexing="ij",
        ),
        dim=-1,
    )  # (H, W, 2)
    sparse_values = uv_grid.reshape(-1, 2).float()

    query_uv = torch.empty((batch_size, 2, height, width), dtype=torch.float32, device=device)
    for b in range(batch_size):
        src_pts = sparse_coords[b].permute(1, 2, 0).reshape(-1, 2).float()
        qry_pts = query_coords[b].permute(1, 2, 0).reshape(-1, 2).float()
        if use_torchrbf and _TorchRBFInterpolator is not None:
            rbf = _TorchRBFInterpolator(src_pts, sparse_values, kernel="linear", device=device)
            mapped = rbf(qry_pts)
        else:
            mapped = _pure_torch_linear_rbf(src_pts, sparse_values, qry_pts)
        query_uv[b] = mapped.reshape(height, width, 2).permute(2, 0, 1)
    return query_uv


class AxisAlignedLoss(nn.Module):
    """Axis-aligned geometric constraint loss ``L_AL`` in UV space (Paper Eq. 5-6)."""

    def __init__(self, mode: str = "std", eps: float = 1e-12, use_torchrbf: bool = True) -> None:
        super().__init__()
        if mode not in ("std", "var"):
            raise ValueError(f"Unsupported AxisAlignedLoss mode {mode!r}; expected 'std' or 'var'.")
        self.mode = mode
        self.eps = eps
        self.use_torchrbf = use_torchrbf

    def forward(self, grid2d_gt: torch.Tensor, grid2d_pred: torch.Tensor) -> torch.Tensor:
        batch_size = grid2d_gt.shape[0]
        q_uv = interpolate_to_uv(grid2d_gt, grid2d_pred, use_torchrbf=self.use_torchrbf)

        # Channel 0 is meshgrid coordinate along H (constant across columns dim=2).
        # Channel 1 is meshgrid coordinate along W (constant across rows dim=1).
        q_row = q_uv[:, 0, :, :]
        q_col = q_uv[:, 1, :, :]

        var_row = torch.var(q_row, dim=2, unbiased=True)
        var_col = torch.var(q_col, dim=1, unbiased=True)

        if self.mode == "std":
            loss_row = torch.sum(torch.sqrt(var_row + self.eps)) / batch_size
            loss_col = torch.sum(torch.sqrt(var_col + self.eps)) / batch_size
        else:
            loss_row = torch.sum(var_row) / batch_size
            loss_col = torch.sum(var_col) / batch_size

        return 0.5 * (loss_row + loss_col)


def boundary_edge_loss(grid2d_gt: torch.Tensor, grid2d_pred: torch.Tensor) -> torch.Tensor:
    """L1 boundary supervision along all four grid edges (optional Bitahub regularization)."""
    return (
        F.l1_loss(grid2d_pred[:, :, 0, :], grid2d_gt[:, :, 0, :])
        + F.l1_loss(grid2d_pred[:, :, -1, :], grid2d_gt[:, :, -1, :])
        + F.l1_loss(grid2d_pred[:, :, :, 0], grid2d_gt[:, :, :, 0])
        + F.l1_loss(grid2d_pred[:, :, :, -1], grid2d_gt[:, :, :, -1])
    )


class _PureTorchSSIM(nn.Module):
    """Differentiable 2D SSIM matching ``pytorch_msssim.SSIM(win_size=11, win_sigma=1.5, data_range=1)``."""

    def __init__(self, win_size: int = 11, win_sigma: float = 1.5, channels: int = 3) -> None:
        super().__init__()
        coords = torch.arange(win_size, dtype=torch.float32) - win_size // 2
        g = torch.exp(-(coords ** 2) / (2.0 * win_sigma ** 2))
        g = g / g.sum()
        window_2d = (g[:, None] @ g[None, :]).unsqueeze(0).unsqueeze(0)
        self.register_buffer("window", window_2d.repeat(channels, 1, 1, 1))
        self.win_size = win_size
        self.channels = channels

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        window = self.window.to(dtype=x.dtype, device=x.device)
        c1 = 0.01 ** 2
        c2 = 0.03 ** 2
        mu_x = F.conv2d(x, window, groups=self.channels)
        mu_y = F.conv2d(y, window, groups=self.channels)
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y

        sigma_x2 = F.conv2d(x * x, window, groups=self.channels) - mu_x2
        sigma_y2 = F.conv2d(y * y, window, groups=self.channels) - mu_y2
        sigma_xy = F.conv2d(x * y, window, groups=self.channels) - mu_xy

        num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
        den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
        return (num / den).mean()


class AADDLoss(nn.Module):
    """Composite AADD training loss (Paper Eq. 7-9):

    ``L_all = alpha * L_2D + beta * L_3D + gamma * L_AL + lambda_ssim * L_SSIM``
    plus optional ``edge_weight * L_edge`` and ``recon_weight * L_recon``.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 1.0,
        gamma: float = 0.2,
        lambda_ssim: float = 0.05,
        edge_weight: float = 0.0,
        recon_weight: float = 0.0,
        al_mode: str = "std",
        use_torchrbf: bool = True,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.lambda_ssim = lambda_ssim
        self.edge_weight = edge_weight
        self.recon_weight = recon_weight

        self.l1 = nn.L1Loss()
        self.al_loss = AxisAlignedLoss(mode=al_mode, use_torchrbf=use_torchrbf)
        if _LibSSIM is not None:
            self.ssim_module = _LibSSIM(win_size=11, win_sigma=1.5, data_range=1.0, size_average=True, channel=3)
        else:
            self.ssim_module = _PureTorchSSIM(win_size=11, win_sigma=1.5, channels=3)

    def forward(
        self,
        grid2d_pred: torch.Tensor,
        grid2d_gt: torch.Tensor,
        grid3d_pred: torch.Tensor,
        grid3d_gt: torch.Tensor,
        unwarped_pred: torch.Tensor,
        unwarped_gt: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        loss_2d = self.l1(grid2d_pred, grid2d_gt)
        loss_3d = self.l1(grid3d_pred, grid3d_gt)
        loss_ssim = 1.0 - self.ssim_module(unwarped_pred, unwarped_gt)

        total = self.alpha * loss_2d + self.beta * loss_3d + self.lambda_ssim * loss_ssim

        loss_al = torch.zeros((), device=grid2d_pred.device, dtype=grid2d_pred.dtype)
        if self.gamma != 0.0:
            loss_al = self.al_loss(grid2d_gt, grid2d_pred)
            total = total + self.gamma * loss_al

        loss_edge = torch.zeros((), device=grid2d_pred.device, dtype=grid2d_pred.dtype)
        if self.edge_weight != 0.0:
            loss_edge = boundary_edge_loss(grid2d_gt, grid2d_pred)
            total = total + self.edge_weight * loss_edge

        loss_recon = torch.zeros((), device=grid2d_pred.device, dtype=grid2d_pred.dtype)
        if self.recon_weight != 0.0:
            loss_recon = self.l1(unwarped_pred, unwarped_gt)
            total = total + self.recon_weight * loss_recon

        metrics = {
            "total": float(total.item()),
            "l2d": float(loss_2d.item()),
            "l3d": float(loss_3d.item()),
            "lal": float(loss_al.item()),
            "lssim": float(loss_ssim.item()),
            "ledge": float(loss_edge.item()),
            "lrecon": float(loss_recon.item()),
        }
        return total, metrics
