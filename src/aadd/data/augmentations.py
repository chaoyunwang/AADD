"""Dataset augmentations and tight-cropping utilities."""

from __future__ import annotations

import inspect
import random
from typing import List, Sequence, Tuple

import albumentations as A
import cv2
import numpy as np
import torch

from aadd.config import GRID_SIZE, IMG_SIZE


class SafeHorizontalFlip(A.HorizontalFlip):
    """Horizontal flip that preserves top-left-to-bottom-right keypoint grid ordering."""

    def __init__(self, gridsize: Tuple[int, int] = GRID_SIZE, always_apply: bool = False, p: float = 0.5) -> None:
        sig = inspect.signature(A.HorizontalFlip.__init__)
        if "always_apply" in sig.parameters:
            super().__init__(always_apply=always_apply, p=p)
        else:
            super().__init__(p=p)
        self.gridsize = gridsize

    def apply_to_keypoints(self, keypoints, **params):
        keypoints = super().apply_to_keypoints(keypoints, **params)
        keypoints = np.array(keypoints).reshape(*self.gridsize, -1)[:, ::-1, :]
        keypoints = keypoints.reshape(int(np.prod(self.gridsize)), -1)
        return keypoints

    def get_transform_init_args_names(self):
        return ("gridsize",)


def _order_points_4(points: np.ndarray) -> np.ndarray:
    """Order 4 corner points as ``[top_left, top_right, bottom_right, bottom_left]``."""
    pts = np.asarray(points, dtype=np.float32)
    x_sorted = pts[np.argsort(pts[:, 0]), :]
    left_pair = x_sorted[:2, :]
    right_pair = x_sorted[2:, :]
    tl, bl = left_pair[np.argsort(left_pair[:, 1]), :]
    tr, br = right_pair[np.argsort(right_pair[:, 1]), :]
    return np.array([tl, tr, br, bl], dtype=np.float32)


class SafePerspective(A.Perspective):
    """Perspective augmentation that keeps all document keypoints inside the frame."""

    def __init__(
        self,
        scale=(0.05, 0.1),
        keep_size=True,
        pad_mode=cv2.BORDER_CONSTANT,
        pad_val=0,
        mask_pad_val=0,
        fit_output=False,
        interpolation=cv2.INTER_LINEAR,
        always_apply=False,
        p=0.5,
    ) -> None:
        sig = inspect.signature(A.Perspective.__init__)
        kwargs = dict(
            scale=scale,
            keep_size=keep_size,
            fit_output=fit_output,
            interpolation=interpolation,
            p=p,
        )
        if "pad_mode" in sig.parameters:
            kwargs["pad_mode"] = pad_mode
        if "pad_val" in sig.parameters:
            kwargs["pad_val"] = pad_val
        if "mask_pad_val" in sig.parameters:
            kwargs["mask_pad_val"] = mask_pad_val
        if "always_apply" in sig.parameters:
            kwargs["always_apply"] = always_apply
        super().__init__(**kwargs)

    @property
    def targets_as_params(self):
        return ["image", "keypoints"]

    def _compute_safe_params(self, h: int, w: int, keypoints: np.ndarray) -> dict:
        kp = np.asarray(keypoints, dtype=np.float64)[:, :2] / np.array([float(w), float(h)])
        left = float(np.clip(np.min(kp[:, 0]), 0.0, 0.98))
        right = float(np.clip(np.max(kp[:, 0]), left + 0.01, 1.0))
        top = float(np.clip(np.min(kp[:, 1]), 0.0, 0.98))
        bottom = float(np.clip(np.max(kp[:, 1]), top + 0.01, 1.0))

        points = np.zeros([4, 2], dtype=np.float64)
        points[0, 0] = random.uniform(0.0, max(left - 0.01, left / 2.0))
        points[0, 1] = random.uniform(0.0, max(top - 0.01, top / 2.0))
        points[1, 0] = random.uniform(min(right + 0.01, (right + 1.0) / 2.0), 1.0)
        points[1, 1] = random.uniform(0.0, max(top - 0.01, top / 2.0))
        points[2, 0] = random.uniform(min(right + 0.01, (right + 1.0) / 2.0), 1.0)
        points[2, 1] = random.uniform(min(bottom + 0.01, (bottom + 1.0) / 2.0), 1.0)
        points[3, 0] = random.uniform(0.0, max(left - 0.01, left / 2.0))
        points[3, 1] = random.uniform(min(bottom + 0.01, (bottom + 1.0) / 2.0), 1.0)

        points[:, 0] *= w
        points[:, 1] *= h

        points = _order_points_4(points)
        tl, tr, br, bl = points

        min_width = None
        max_width = None
        while min_width is None or min_width < 2:
            width_top = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
            width_bottom = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
            max_width = int(max(width_top, width_bottom))
            min_width = int(min(width_top, width_bottom))
            if min_width < 2:
                step_size = (2 - min_width) / 2.0
                tl[0] -= step_size
                tr[0] += step_size
                bl[0] -= step_size
                br[0] += step_size

        min_height = None
        max_height = None
        while min_height is None or min_height < 2:
            height_right = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
            height_left = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
            max_height = int(max(height_right, height_left))
            min_height = int(min(height_right, height_left))
            if min_height < 2:
                step_size = (2 - min_height) / 2.0
                tl[1] -= step_size
                tr[1] -= step_size
                bl[1] += step_size
                br[1] += step_size

        dst = np.array(
            [[0, 0], [max_width, 0], [max_width, max_height], [0, max_height]],
            dtype=np.float32,
        )
        m = cv2.getPerspectiveTransform(points.astype(np.float32), dst)
        return {
            "matrix": m,
            "max_height": int(max_height),
            "max_width": int(max_width),
            "matrix_bbox": m,
            "interpolation": self.interpolation,
        }

    def get_params_dependent_on_data(self, params, data):
        h, w = params["shape"][:2]
        kp = data.get("keypoints")
        if kp is None or len(kp) == 0:
            return super().get_params_dependent_on_data(params, data)
        return self._compute_safe_params(h, w, kp)

    def get_params_dependent_on_targets(self, params):
        h, w = params["image"].shape[:2]
        kp = params.get("keypoints")
        if kp is None or len(kp) == 0:
            return super().get_params_dependent_on_targets(params)
        return self._compute_safe_params(h, w, kp)


def get_appearance_transform(transform_types: Sequence[str]) -> A.Compose:
    """Return an Albumentations compose transform for appearance augmentations."""
    transforms: List[A.BasicTransform] = []
    if "shadow" in transform_types:
        transforms.append(A.RandomShadow(p=0.1))
    if "blur" in transform_types:
        downscale_sig = inspect.signature(A.Downscale.__init__)
        if "interpolation" in downscale_sig.parameters:
            downscale_t = A.Downscale(p=0.15, interpolation=cv2.INTER_LINEAR)
        else:
            downscale_t = A.Downscale(p=0.15)
        transforms.append(
            A.OneOf(
                transforms=[
                    A.Defocus(p=0.05),
                    downscale_t,
                    A.GaussianBlur(p=0.65),
                    A.MedianBlur(p=0.15),
                ],
                p=0.75,
            )
        )
    if "visual" in transform_types:
        transforms.append(
            A.OneOf(
                transforms=[
                    A.ToSepia(p=0.15),
                    A.ToGray(p=0.20),
                    A.Equalize(p=0.15),
                    A.Sharpen(p=0.20),
                ],
                p=0.5,
            )
        )
    if "noise" in transform_types:
        gn_sig = inspect.signature(A.GaussNoise.__init__)
        gn_t = (
            A.GaussNoise(var_limit=(10.0, 20.0), p=0.70)
            if "var_limit" in gn_sig.parameters
            else A.GaussNoise(p=0.70)
        )
        iso_sig = inspect.signature(A.ISONoise.__init__)
        iso_t = (
            A.ISONoise(intensity=(0.1, 0.25), p=0.30)
            if "intensity" in iso_sig.parameters
            else A.ISONoise(p=0.30)
        )
        transforms.append(A.OneOf(transforms=[gn_t, iso_t], p=0.6))
    if "color" in transform_types:
        transforms.append(
            A.OneOf(
                transforms=[
                    A.ColorJitter(p=0.05),
                    A.HueSaturationValue(p=0.10),
                    A.RandomBrightnessContrast(brightness_limit=[-0.05, 0.25], p=0.85),
                ],
                p=0.95,
            )
        )
    return A.Compose(transforms=transforms)


def get_geometric_transform(transform_types: Sequence[str], gridsize: Tuple[int, int]) -> A.ReplayCompose:
    """Return an Albumentations ReplayCompose transform for geometric augmentations."""
    transforms = []
    if "rotate" in transform_types:
        transforms.append(
            A.SafeRotate(
                limit=[-30, 30],
                interpolation=cv2.INTER_LINEAR,
                border_mode=cv2.BORDER_REPLICATE,
                p=0.5,
            )
        )
    if "flip" in transform_types:
        transforms.append(SafeHorizontalFlip(gridsize=gridsize, p=0.25))
    if "perspective" in transform_types:
        transforms.append(SafePerspective(p=0.5))

    return A.ReplayCompose(
        transforms=transforms,
        keypoint_params=A.KeypointParams(format="xy", remove_invisible=False),
    )


def crop_image_tight(img: np.ndarray, grid2D: np.ndarray):
    """Crop the image tightly around the document keypoints in ``grid2D``."""
    h, w = img.shape[:2]
    minx = max(0, min(w - 2, int(np.floor(np.amin(grid2D[0, :, :])))))
    maxx = max(minx + 2, min(w - 1, int(np.ceil(np.amax(grid2D[0, :, :])))))
    miny = max(0, min(h - 2, int(np.floor(np.amin(grid2D[1, :, :])))))
    maxy = max(miny + 2, min(h - 1, int(np.ceil(np.amax(grid2D[1, :, :])))))
    s = max(0, min(20, minx, miny, w - 1 - maxx, h - 1 - maxy))

    y0, y1 = miny - s, maxy + s
    x0, x1 = minx - s, maxx + s
    crop_h, crop_w = y1 - y0, x1 - x0
    max_cx = max(0, min(max(s - 5, 1), (crop_w - 2) // 2))
    max_cy = max(0, min(max(s - 5, 1), (crop_h - 2) // 2))

    cx1 = random.randint(0, max_cx)
    cx2 = random.randint(0, max_cx)
    cy1 = random.randint(0, max_cy)
    cy2 = random.randint(0, max_cy)

    img_crop = img[y0 + cy1 : y1 - cy2, x0 + cx1 : x1 - cx2, :]
    top = y0 + cy1
    bot = h - (y1 - cy2)
    left = x0 + cx1
    right = w - (x1 - cx2)
    return img_crop, top, bot, left, right


class BaseDataset(torch.utils.data.Dataset):
    """Base PyTorch dataset for document unwarping."""

    def __init__(
        self,
        data_path: str,
        appearance_augmentation: Sequence[str] = (),
        img_size: Tuple[int, int] = IMG_SIZE,
        grid_size: Tuple[int, int] = GRID_SIZE,
    ) -> None:
        super().__init__()
        self.dataroot = data_path
        self.img_size = img_size
        self.grid_size = grid_size
        self.normalize_3Dgrid = True
        self.appearance_transform = get_appearance_transform(appearance_augmentation)
        self.all_samples: List[str] = []

    def __len__(self) -> int:
        return len(self.all_samples)

    def crop_tight(self, img_RGB: np.ndarray, grid2D: np.ndarray):
        size = img_RGB.shape
        img, top, bot, left, right = crop_image_tight(img_RGB, grid2D)
        img = cv2.resize(img, self.img_size)
        img = img.transpose(2, 0, 1)
        img_t = torch.from_numpy(img).float()

        grid2D = grid2D.copy()
        grid2D[0, :, :] = (grid2D[0, :, :] - left) / (size[1] - left - right)
        grid2D[1, :, :] = (grid2D[1, :, :] - top) / (size[0] - top - bot)
        grid2D = (grid2D * 2.0) - 1.0
        return img_t, grid2D
