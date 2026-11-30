import cv2
import numpy as np
import pytest

from aadd.config import imread_matlab_bgr
from aadd.evaluation.metrics import compute_aad, compute_ad, compute_ld, compute_ms_ssim, resize_to_target_area
from aadd.evaluation.siftflow import compute_sift_flow, is_siftflow_built


def test_metrics_zero_flow_identity():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, size=(160, 120), dtype=np.uint8)
    # Add strong horizontal and vertical lines
    img[40:44, 10:110] = 255
    img[20:140, 60:64] = 0

    vx = np.zeros((80, 60), dtype=np.float64)
    vy = np.zeros((80, 60), dtype=np.float64)

    ms = compute_ms_ssim(img, img)
    # Standard Wang et al. weights [0.0448, 0.2856, 0.3001, 0.2363, 0.1333] sum to 1.0001
    assert abs(ms - 1.0001) < 1e-6

    ld = compute_ld(vx, vy)
    assert ld == 0.0

    ad = compute_ad(img, vx, vy)
    assert ad < 1e-4

    aad_res = compute_aad(img, vx, vy, return_maps=True)
    assert aad_res["aad"] < 1e-9
    assert aad_res["aad_h"] < 1e-9
    assert aad_res["aad_v"] < 1e-9

    # Constant shift should still yield zero AAD
    vx_shift = np.full_like(vx, 3.5)
    vy_shift = np.full_like(vy, -2.0)
    aad_shift = compute_aad(img, vx_shift, vy_shift)
    assert aad_shift["aad"] < 1e-9


def test_aad_detects_non_axis_aligned_row_distortion():
    img = np.zeros((160, 120), dtype=np.uint8)
    img[80, :] = 255  # horizontal line
    vx = np.zeros((80, 60), dtype=np.float64)
    vy = np.zeros((80, 60), dtype=np.float64)
    vy[40, :] = np.linspace(-5.0, 5.0, 60)  # curved horizontal line
    aad_res = compute_aad(img, vx, vy)
    assert aad_res["aad_h"] > 0.0
    assert aad_res["aad"] > 0.0


def test_resize_to_target_area():
    r = np.zeros((1000, 800), dtype=np.uint8)
    p = np.zeros((500, 400), dtype=np.uint8)
    rr, pr = resize_to_target_area(r, p, target_area=598400.0)
    assert rr.shape == pr.shape
    assert abs(rr.shape[0] * rr.shape[1] - 598400) < 3000


def test_siftflow_when_built():
    if not is_siftflow_built():
        pytest.skip("Native C++ SIFT-flow shared libraries are not built.")

    # Construct a textured 128x128 reference and shift by (dx=4, dy=-2) at full res
    # so half-scale SIFT-flow recovers approximately (vx=2.0, vy=-1.0).
    yy, xx = np.mgrid[0:128, 0:128]
    base = (
        127.0
        + 60.0 * np.sin(xx / 5.0) * np.cos(yy / 6.0)
        + 40.0 * ((xx // 16 + yy // 16) % 2 - 0.5)
    )
    dx, dy = 4, -2
    xs = np.clip(xx - dx, 0, 127)
    ys = np.clip(yy - dy, 0, 127)
    shifted = (
        127.0
        + 60.0 * np.sin(xs / 5.0) * np.cos(ys / 6.0)
        + 40.0 * ((xs // 16 + ys // 16) % 2 - 0.5)
    )

    ref = np.clip(base, 0, 255).astype(np.uint8)
    pred = np.clip(shifted, 0, 255).astype(np.uint8)
    vx, vy = compute_sift_flow(ref, pred)

    assert vx.shape == (64, 64)
    assert vy.shape == (64, 64)
    assert np.all(np.isfinite(vx))
    assert np.all(np.isfinite(vy))
    # Interior region avoids boundary clipping artifacts.
    assert abs(float(np.mean(vx[8:56, 8:56])) - 2.0) < 0.75
    assert abs(float(np.mean(vy[8:56, 8:56])) - (-1.0)) < 0.75


def test_imread_matlab_bgr_rgba_composites_black(tmp_path):
    bgra = np.zeros((16, 16, 4), dtype=np.uint8)
    bgra[:8, :, :] = [255, 255, 255, 0]
    bgra[8:, :, :] = [100, 150, 200, 255]
    out_path = tmp_path / "rgba_sample.png"
    ok, buf = cv2.imencode(".png", bgra)
    assert ok
    buf.tofile(str(out_path))

    loaded = imread_matlab_bgr(out_path)
    assert loaded is not None
    assert loaded.shape == (16, 16, 3)
    assert np.all(loaded[:8] == 0)
    assert np.all(loaded[8:] == np.array([100, 150, 200], dtype=np.uint8))
