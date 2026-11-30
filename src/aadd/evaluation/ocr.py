"""OCR evaluation utilities (CER and ED via Tesseract + PyTesseract)."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

OCR_FILES_UVDOC: Tuple[str, ...] = (
    "00001", "00002", "00003", "00009", "00010",
    "00017", "00018", "00019", "00021", "00023",
    "00029", "00032", "00033", "00034", "00036",
    "00037", "00041", "00045", "00046", "00048",
)

OCR_FILES_DIR300: Tuple[int, ...] = (
    5, 7, 8, 10, 12, 27, 28, 29, 31, 36, 53, 55, 60, 61, 62, 63, 64, 65, 66, 67,
    68, 69, 70, 71, 72, 73, 74, 85, 94, 96, 103, 107, 108, 111, 115, 126, 128, 129,
    130, 133, 135, 139, 140, 148, 149, 151, 159, 160, 161, 162, 163, 164, 165, 166,
    167, 169, 170, 173, 174, 177, 201, 202, 203, 205, 217, 218, 222, 223, 225, 227,
    228, 237, 238, 239, 264, 265, 266, 271, 273, 277, 278, 285, 286, 288, 291, 294,
    295, 296, 298, 300,
)


def _load_docunet_ocr_list(list_path: Path) -> List[str]:
    with list_path.open("r", encoding="utf-8") as f:
        return [line.strip().split("/")[-1] for line in f if line.strip()]


def _ocr_eval_pair(
    pred_path: str,
    scan_path: str,
    input_path: str,
    lang: str = "eng",
) -> Tuple[float, int]:
    import Levenshtein as lv
    import pytesseract
    from jiwer import cer

    with Image.open(input_path) as inp_img:
        target_size = inp_img.size
    with Image.open(pred_path) as pred_img:
        ocr_text = pytesseract.image_to_string(pred_img.resize(target_size), config="--oem 1", lang=lang)
    with Image.open(scan_path) as scan_img:
        gt_text = pytesseract.image_to_string(scan_img.resize(target_size), config="--oem 1", lang=lang)

    return float(cer(gt_text, ocr_text)), int(lv.distance(gt_text, ocr_text))


def evaluate_ocr(
    benchmark: str,
    dataset_root: str | Path,
    preds_dir: str | Path,
    crop_subdir: str = "crop",
    max_samples: int | None = None,
) -> Dict[str, object]:
    """Run OCR CER/ED evaluation for ``'docunet'``, ``'dir300'``, or ``'uvdoc'``."""
    if shutil.which("tesseract") is None:
        raise RuntimeError(
            "The `tesseract` binary is not on PATH. Install tesseract-ocr (or conda-forge tesseract) to run OCR evaluation."
        )

    dataset_root = Path(dataset_root)
    preds_dir = Path(preds_dir)
    bench = benchmark.lower()
    cers: List[float] = []
    eds: List[int] = []
    per_sample: Dict[str, Dict[str, float]] = {}

    if bench == "docunet":
        list_file = Path(__file__).resolve().parents[3] / "eval" / "ocr_lists" / "docunet_ocr_25.txt"
        doc_ids = _load_docunet_ocr_list(list_file)
        if max_samples is not None:
            doc_ids = doc_ids[:max_samples]
        for doc_id in tqdm(doc_ids, desc="OCR DocUNet"):
            for view in (1, 2):
                pred_p = preds_dir / f"{doc_id}_{view}.png"
                scan_p = dataset_root / "scan" / f"{doc_id}.png"
                inp_p = dataset_root / crop_subdir / f"{doc_id}_{view} copy.png"
                if not pred_p.is_file():
                    continue
                c, e = _ocr_eval_pair(str(pred_p), str(scan_p), str(inp_p))
                cers.append(c)
                eds.append(e)
                per_sample[f"{doc_id}_{view}"] = {"CER": c, "ED": float(e)}
    elif bench == "dir300":
        ids: Sequence[int] = OCR_FILES_DIR300[:max_samples] if max_samples is not None else OCR_FILES_DIR300
        for doc_id in tqdm(ids, desc="OCR DIR300"):
            pred_p = preds_dir / f"{doc_id}.png"
            scan_p = dataset_root / "gt" / f"{doc_id}.png"
            inp_p = dataset_root / "dist" / f"{doc_id}.png"
            if not pred_p.is_file():
                continue
            c, e = _ocr_eval_pair(str(pred_p), str(scan_p), str(inp_p))
            cers.append(c)
            eds.append(e)
            per_sample[str(doc_id)] = {"CER": c, "ED": float(e)}
    elif bench == "uvdoc":
        ids_uv: Sequence[str] = OCR_FILES_UVDOC[:max_samples] if max_samples is not None else OCR_FILES_UVDOC
        for sample_id in tqdm(ids_uv, desc="OCR UVDoc"):
            pred_p = preds_dir / f"{sample_id}.png"
            scan_p = dataset_root / "texture_sample" / f"{sample_id}.png"
            inp_p = dataset_root / "warped_textures" / f"{sample_id}.png"
            if not pred_p.is_file():
                continue
            c, e = _ocr_eval_pair(str(pred_p), str(scan_p), str(inp_p))
            cers.append(c)
            eds.append(e)
            per_sample[sample_id] = {"CER": c, "ED": float(e)}
    else:
        raise ValueError(f"Unsupported OCR benchmark {benchmark!r}.")

    return {
        "cer": float(np.nanmean(cers)) if cers else float("nan"),
        "ed": float(np.nanmean(eds)) if eds else float("nan"),
        "n_ocr_samples": len(cers),
        "per_sample": per_sample,
    }
