import numpy as np
import pytest
import torch

from aadd.inference.preprocessor import (
    AADDDewarper,
    crop_rotated_image,
    map_points_back,
    rec_img,
)
from aadd.models import UVDocnet


def test_ap_roundtrip_and_dewarper():
    h, w = 240, 180
    img_bgr = np.full((h, w, 3), 128, dtype=np.uint8)
    # Create a clean tilted rectangular grid in normalized coords
    gi, gj = np.meshgrid(np.linspace(-0.6, 0.6, 45), np.linspace(-0.6, 0.6, 31), indexing="ij")
    theta = np.deg2rad(15.0)
    x_rot = gi * np.cos(theta) - gj * np.sin(theta)
    y_rot = gi * np.sin(theta) + gj * np.cos(theta)
    grid_np = np.stack([x_rot, y_rot], axis=0).astype(np.float32)
    grid_t = torch.from_numpy(grid_np).unsqueeze(0)

    rot_img, M, bpts = rec_img(grid_t, img_bgr)
    assert M is not None and bpts is not None
    cropped, bbox = crop_rotated_image(rot_img, bpts, M, margin_ratio=0.03)
    assert cropped.size > 0

    # Map center (0, 0) back through map_points_back -> should stay finite and near (0, 0)
    center_grid = torch.zeros(1, 2, 5, 5)
    mapped = map_points_back(center_grid, M, bbox, (h, w), device="cpu")
    assert mapped.shape == (1, 2, 5, 5)
    assert torch.isfinite(mapped).all()

    net = UVDocnet(num_filter=32, kernel_size=5)
    dewarper = AADDDewarper(net, device="cpu")
    out_0 = dewarper.dewarp(img_bgr, ap_margins=[])
    out_1 = dewarper.dewarp(img_bgr, ap_margins=[0.03])
    assert out_0.shape == img_bgr.shape
    assert out_1.shape == img_bgr.shape


def test_safe_perspective_and_crop_tight():
    pytest.importorskip("albumentations")
    from aadd.data.augmentations import crop_image_tight, get_geometric_transform

    h, w = 712, 488
    img = np.full((h, w, 3), 180, dtype=np.uint8)
    grid_y, grid_x = np.meshgrid(
        np.linspace(40.0, 672.0, 9),
        np.linspace(40.0, 448.0, 7),
        indexing="ij",
    )
    grid2d = np.stack([grid_x, grid_y], axis=0)
    keypoints = grid2d.transpose(1, 2, 0).reshape(-1, 2)
    geo = get_geometric_transform(["rotate", "perspective"], gridsize=(9, 7))

    for _ in range(20):
        transformed = geo(image=img, keypoints=keypoints)
        im_out = transformed["image"]
        grid_out = np.asarray(transformed["keypoints"]).reshape(9, 7, 2).transpose(2, 0, 1)
        crop, top, bot, left, right = crop_image_tight(im_out, grid_out)
        assert crop.shape[0] >= 2 and crop.shape[1] >= 2
        assert im_out.shape[0] - top - bot == crop.shape[0]
        assert im_out.shape[1] - left - right == crop.shape[1]


def test_safe_perspective_and_crop_tight():
    import random
    from aadd.data.augmentations import crop_image_tight, get_geometric_transform

    alb = pytest.importorskip("albumentations")
    _ = alb

    h, w = 712, 488
    img = np.full((h, w, 3), 200, dtype=np.uint8)
    gy, gx = np.meshgrid(np.linspace(40.0, 672.0, 9), np.linspace(40.0, 448.0, 7), indexing="ij")
    kps = np.stack([gx, gy], axis=-1).reshape(-1, 2)

    pipe = get_geometric_transform(["rotate", "perspective"], gridsize=(9, 7))
    random.seed(0)
    np.random.seed(0)
    for _ in range(20):
        res = pipe(image=img, keypoints=kps)
        im_t = res["image"]
        g2d = np.asarray(res["keypoints"], dtype=np.float64)[:, :2].reshape(9, 7, 2).transpose(2, 0, 1)
        crop, top, bot, left, right = crop_image_tight(im_t, g2d)
        assert crop.shape[0] >= 2 and crop.shape[1] >= 2
        assert im_t.shape[0] - top - bot == crop.shape[0]
        assert im_t.shape[1] - left - right == crop.shape[1]
