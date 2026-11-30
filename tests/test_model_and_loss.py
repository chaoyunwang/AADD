import torch

from aadd.inference.unwarp import bilinear_unwarping
from aadd.losses import AADDLoss, AxisAlignedLoss, interpolate_to_uv
from aadd.models import UVDocnet, count_parameters


def test_uvdocnet_forward_and_param_count():
    net = UVDocnet(num_filter=32, kernel_size=5)
    assert count_parameters(net) == 8_003_463
    x = torch.randn(1, 3, 712, 488)
    g2d, g3d = net(x)
    assert g2d.shape == (1, 2, 45, 31)
    assert g3d.shape == (1, 3, 45, 31)
    unw = bilinear_unwarping(x, g2d, (488, 712))
    assert unw.shape == (1, 3, 712, 488)


def test_axis_aligned_loss_zero_on_identity_and_differentiable():
    h, w = 15, 11
    gi, gj = torch.meshgrid(
        torch.linspace(-0.9, 0.9, h),
        torch.linspace(-0.9, 0.9, w),
        indexing="ij",
    )
    gt_grid = torch.stack([gi, gj], dim=0).unsqueeze(0)  # (1, 2, H, W)
    al = AxisAlignedLoss(mode="std", use_torchrbf=False)

    loss_id = al(gt_grid, gt_grid)
    assert loss_id.item() < 1e-4

    # Cross-axis shear/curvature perturbation breaks row/col alignment
    pert = torch.zeros_like(gt_grid)
    pert[:, 0] = 0.08 * torch.sin(gt_grid[:, 1] * 3.0)
    pert[:, 1] = 0.08 * torch.cos(gt_grid[:, 0] * 3.0)
    pred_grid = (gt_grid + pert).detach().requires_grad_(True)
    loss_perturbed = al(gt_grid, pred_grid)
    assert loss_perturbed.item() > loss_id.item() + 1e-2
    loss_perturbed.backward()
    assert pred_grid.grad is not None
    assert torch.isfinite(pred_grid.grad).all()


def test_composite_aadd_loss():
    b, h, w = 2, 15, 11
    gi, gj = torch.meshgrid(
        torch.linspace(-0.8, 0.8, h),
        torch.linspace(-0.8, 0.8, w),
        indexing="ij",
    )
    g2d_gt = torch.stack([gi, gj], dim=0).unsqueeze(0).repeat(b, 1, 1, 1)
    g2d_pred = (g2d_gt + 0.02).detach().requires_grad_(True)
    g3d_gt = torch.zeros(b, 3, h, w)
    g3d_pred = torch.full((b, 3, h, w), 0.1, requires_grad=True)
    img_gt = torch.rand(b, 3, 64, 64)
    img_pred = (img_gt * 0.9 + 0.05).detach().requires_grad_(True)

    crit = AADDLoss(alpha=1.0, beta=1.0, gamma=0.2, lambda_ssim=0.05, use_torchrbf=False)
    total, items = crit(g2d_pred, g2d_gt, g3d_pred, g3d_gt, img_pred, img_gt)
    assert torch.isfinite(total)
    total.backward()
    assert g2d_pred.grad is not None and g3d_pred.grad is not None and img_pred.grad is not None
    assert items["l2d"] > 0 and items["l3d"] > 0
