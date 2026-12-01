import sys
from pathlib import Path

import cv2
import numpy as np

from aadd.evaluation.ocr import OCR_FILES_DIR300, _compute_cer_ed, _load_docunet_ocr_list


def test_compute_cer_ed_handles_empty_gt():
    cer0, ed0 = _compute_cer_ed("", "")
    assert cer0 == 0.0
    assert ed0 == 0

    cer1, ed1 = _compute_cer_ed("   \n", "hello")
    assert cer1 == 1.0
    assert ed1 == 5

    cer2, ed2 = _compute_cer_ed("hello world", "hello word")
    assert 0.0 < cer2 < 0.25
    assert ed2 == 1


def test_docunet_ocr_lists_present():
    ocr_dir = Path(__file__).resolve().parents[1] / "eval" / "ocr_lists"
    ids_25 = _load_docunet_ocr_list(ocr_dir / "docunet_ocr_25.txt")
    ids_30 = _load_docunet_ocr_list(ocr_dir / "docunet_ocr_30.txt")
    assert len(ids_25) == 25
    assert len(ids_30) == 30
    assert len(OCR_FILES_DIR300) == 90


def test_demo_clean_output_stem():
    root = Path(__file__).resolve().parents[1]
    scripts_dir = str(root / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from demo import _clean_output_stem

    assert _clean_output_stem(Path("1_1 copy.png")) == "1_1"
    assert _clean_output_stem(Path("my doc 1.png")) == "my doc 1"
    assert _clean_output_stem(Path("scan COPY.png")) == "scan"


def test_app_helpers_and_rgba_handling():
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    import app as aadd_app

    assert aadd_app.parse_ap_margins("DocUNet (1-pass: 0.06)") == [0.06]
    assert aadd_app.parse_ap_margins("0.01, 0.03") == [0.01, 0.03]
    assert aadd_app.parse_ap_margins("none") == []

    bgra = np.zeros((10, 12, 4), dtype=np.uint8)
    bgra[:5, :, :] = [255, 255, 255, 0]
    bgra[5:, :, :] = [10, 20, 30, 255]
    ok, buf = cv2.imencode(".png", bgra)
    assert ok
    dec_black = aadd_app.decode_uploaded_bgr(buf.tobytes(), composite_rgba_black=True)
    assert dec_black.shape == (10, 12, 3)
    assert np.all(dec_black[:5] == 0)
    assert np.all(dec_black[5:] == np.array([10, 20, 30], dtype=np.uint8))

    rgba_rgb = np.zeros((10, 12, 4), dtype=np.uint8)
    rgba_rgb[:5, :, :] = [200, 100, 50, 0]
    rgba_rgb[5:, :, :] = [10, 20, 30, 255]
    bgr_white = aadd_app._ensure_bgr_from_rgb_array(rgba_rgb, composite_rgba_black=False)
    assert bgr_white.shape == (10, 12, 3)
    assert np.all(bgr_white[:5] == 255)
    assert np.all(bgr_white[5:] == np.array([30, 20, 10], dtype=np.uint8))
