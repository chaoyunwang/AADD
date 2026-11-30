"""Axis-alignment preprocessing (AP) and iterative inference wrapper (Paper Sec. 3.3)."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch

from aadd.config import IMG_SIZE
from aadd.inference.unwarp import bilinear_unwarping


def rec_img(
    grid_2d: torch.Tensor,
    img_bgr: np.ndarray,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Rotate ``img_bgr`` so the minimum-area bounding box of ``grid_2d`` is axis-aligned.

    Args:
        grid_2d: Predicted 2D unwarping grid of shape ``(1, 2, H, W)``.
        img_bgr: Input BGR image array of shape ``(H_img, W_img, 3)``.

    Returns:
        ``(rotated_img, M, boundary_points)`` where ``M`` is the ``2x3`` affine matrix
        (or ``None`` if no valid contour could be formed).
    """
    grid_2d_np = grid_2d[0].detach().cpu().numpy().transpose(1, 2, 0)
    width, height = img_bgr.shape[1], img_bgr.shape[0]

    boundary_points = np.vstack(
        [
            grid_2d_np[0, :, :],
            grid_2d_np[-1, :, :],
            grid_2d_np[:, 0, :],
            grid_2d_np[:, -1, :],
        ]
    )
    boundary_points = np.unique(boundary_points, axis=0)

    boundary_points[:, 0] = ((boundary_points[:, 0] + 1.0) / 2.0 * (width - 1)).astype(int)
    boundary_points[:, 1] = ((boundary_points[:, 1] + 1.0) / 2.0 * (height - 1)).astype(int)

    hull = cv2.convexHull(boundary_points).astype(np.int32)
    mask = np.zeros_like(img_bgr[:, :, 0], dtype=np.uint8)
    cv2.fillPoly(mask, [hull], 255)

    dilated_mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=5)
    contours, _ = cv2.findContours(dilated_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return img_bgr, None, None

    largest_contour = max(contours, key=cv2.contourArea)
    (center_x, center_y), (_, _), angle = cv2.minAreaRect(largest_contour)

    if angle < -45:
        angle += 90
    elif angle > 45:
        angle -= 90

    M = cv2.getRotationMatrix2D((center_x, center_y), angle, 1.0)
    cos_theta = np.abs(M[0, 0])
    sin_theta = np.abs(M[0, 1])
    new_width = int((height * sin_theta) + (width * cos_theta))
    new_height = int((height * cos_theta) + (width * sin_theta))

    M[0, 2] += (new_width / 2) - center_x
    M[1, 2] += (new_height / 2) - center_y

    rotated_img = cv2.warpAffine(
        img_bgr,
        M,
        (new_width, new_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated_img, M, boundary_points


def crop_rotated_image(
    rotated_img: np.ndarray,
    boundary_points: np.ndarray,
    M: np.ndarray,
    margin_ratio: float = 0.03,
) -> Tuple[np.ndarray, List[int]]:
    """Crop the rotated image around the transformed boundary points with expansion ratio."""
    ones = np.ones((boundary_points.shape[0], 1))
    boundary_points_homo = np.hstack([boundary_points, ones])

    rotated_points = (M @ boundary_points_homo.T).T

    x_min, y_min = np.floor(rotated_points.min(axis=0)).astype(int)
    x_max, y_max = np.ceil(rotated_points.max(axis=0)).astype(int)

    x_margin = int((x_max - x_min) * margin_ratio)
    y_margin = int((y_max - y_min) * margin_ratio)

    x_min = max(0, x_min - x_margin)
    y_min = max(0, y_min - y_margin)
    x_max = min(rotated_img.shape[1], x_max + x_margin)
    y_max = min(rotated_img.shape[0], y_max + y_margin)

    cropped_img = rotated_img[y_min:y_max, x_min:x_max]
    return cropped_img, [y_min, y_max, x_min, x_max]


def map_points_back(
    point_positions2d: torch.Tensor,
    M: np.ndarray,
    bbox: Sequence[int],
    orig_hw: Tuple[int, int],
    device: Union[str, torch.device],
) -> torch.Tensor:
    """Map predicted 2D grid coordinates from the rotated/cropped view back to original normalized coords."""
    y_min, y_max, x_min, x_max = bbox
    ori_height, ori_width = orig_hw
    cropped_width = x_max - x_min
    cropped_height = y_max - y_min

    _, _, H, W = point_positions2d.shape
    points = point_positions2d[0].reshape(2, -1).T.detach().cpu().numpy()

    points[:, 0] = ((points[:, 0] + 1.0) / 2.0) * cropped_width + x_min
    points[:, 1] = ((points[:, 1] + 1.0) / 2.0) * cropped_height + y_min

    M_padded = np.eye(3)
    M_padded[:2, :] = M
    M_inv = np.linalg.inv(M_padded)

    points_homogeneous = np.hstack((points, np.ones((points.shape[0], 1))))
    points_original = (points_homogeneous @ M_inv.T)[:, :2]

    points_original = points_original.reshape(H, W, 2)
    points_tensor = torch.from_numpy(points_original).unsqueeze(0).permute(0, 3, 1, 2).float().to(device)

    points_tensor[:, 0, :, :] = 2.0 * points_tensor[:, 0, :, :] / ori_width - 1.0
    points_tensor[:, 1, :, :] = 2.0 * points_tensor[:, 1, :, :] / ori_height - 1.0
    return points_tensor


class AADDDewarper:
    """High-level dewarping wrapper supporting 0, 1, or N axis-alignment preprocessing passes."""

    def __init__(
        self,
        model: torch.nn.Module,
        device: Union[str, torch.device] = "cpu",
        img_size: Tuple[int, int] = IMG_SIZE,
    ) -> None:
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.img_size = tuple(img_size)

    def _preprocess_tensor(self, img_bgr: np.ndarray) -> torch.Tensor:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        resized = cv2.resize(img_rgb, self.img_size)
        return torch.from_numpy(resized.transpose(2, 0, 1)).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def predict_grid(
        self,
        img_bgr: np.ndarray,
        ap_margins: Sequence[float] = (0.03,),
    ) -> torch.Tensor:
        """Predict normalized 2D unwarping grid ``(1, 2, 45, 31)`` with optional AP refinement."""
        inp = self._preprocess_tensor(img_bgr)
        grid_2d, _ = self.model(inp)

        orig_hw = (img_bgr.shape[0], img_bgr.shape[1])
        for margin in ap_margins:
            rotated_img, M, boundary_points = rec_img(grid_2d, img_bgr)
            if M is None or boundary_points is None:
                break
            cropped_img, bbox = crop_rotated_image(
                rotated_img, boundary_points, M, margin_ratio=float(margin)
            )
            if cropped_img.size == 0 or (bbox[1] - bbox[0]) < 8 or (bbox[3] - bbox[2]) < 8:
                break
            rot_inp = self._preprocess_tensor(cropped_img)
            grid_rot, _ = self.model(rot_inp)
            grid_2d = map_points_back(grid_rot, M, bbox, orig_hw, self.device)
        return grid_2d

    @torch.no_grad()
    def unwarp_image(self, img_bgr: np.ndarray, grid_2d: torch.Tensor) -> np.ndarray:
        """Bilinearly unwarp a BGR image using a predicted 2D grid."""
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        warped = torch.from_numpy(img_rgb.transpose(2, 0, 1)).float().unsqueeze(0).to(self.device)
        unwarped = bilinear_unwarping(
            warped_img=warped,
            point_positions=grid_2d,
            img_size=(img_bgr.shape[1], img_bgr.shape[0]),
        )
        out_rgb = (unwarped[0].detach().cpu().numpy().transpose(1, 2, 0) * 255.0).astype(np.uint8)
        return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)

    @torch.no_grad()
    def dewarp(
        self,
        img_bgr: np.ndarray,
        ap_margins: Sequence[float] = (0.03,),
        return_grid: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, torch.Tensor]]:
        """Run end-to-end document dewarping on a BGR image."""
        grid_2d = self.predict_grid(img_bgr, ap_margins=ap_margins)
        dewarped_bgr = self.unwarp_image(img_bgr, grid_2d)
        if return_grid:
            return dewarped_bgr, grid_2d
        return dewarped_bgr
