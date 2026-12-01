"""Evaluate predicted document images on DocUNet, DIR300, UVDoc, or DocReal benchmarks."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from tqdm import tqdm

from aadd.config import imread_matlab_bgr
from aadd.evaluation.metrics import evaluate_image_pair
from aadd.evaluation.ocr import evaluate_ocr


def _eval_one_pair(task: Tuple[Tuple[int, ...], str, str, str]) -> Tuple[Tuple[int, ...], Dict[str, float]]:
    ids, ref_path, pred_path, backend = task
    ref_bgr = imread_matlab_bgr(ref_path)
    pred_bgr = imread_matlab_bgr(pred_path)
    if ref_bgr is None or pred_bgr is None:
        return ids, {"ms_ssim": -1.0, "ld": -1.0, "ad": -1.0, "aad": -1.0, "aad_h": -1.0, "aad_v": -1.0}
    res = evaluate_image_pair(ref_bgr, pred_bgr, flow_backend=backend, return_maps=False)
    return ids, {k: float(v) for k, v in res.items()}


def _build_tasks(
    benchmark: str,
    dataset_root: Path,
    preds_dir: Path,
    pred_type: str,
    backend: str,
    max_samples: int | None,
) -> List[Tuple[Tuple[int, ...], str, str, str]]:
    tasks: List[Tuple[Tuple[int, ...], str, str, str]] = []
    if benchmark == "docunet":
        for k in range(1, 66):
            ref_p = dataset_root / "scan" / f"{k}.png"
            for m in (1, 2):
                pred_p = preds_dir / f"{k}_{m}.png"
                if ref_p.is_file() and pred_p.is_file():
                    tasks.append(((k, m), str(ref_p), str(pred_p), backend))
    elif benchmark == "dir300":
        for k in range(1, 301):
            ref_p = dataset_root / "gt" / f"{k}.png"
            pred_p = preds_dir / f"{k}.png"
            if ref_p.is_file() and pred_p.is_file():
                tasks.append(((k,), str(ref_p), str(pred_p), backend))
    elif benchmark == "uvdoc":
        ref_dir = dataset_root / "texture_sample"
        pred_sub = preds_dir / pred_type
        for k in range(50):
            ref_p = ref_dir / f"{k:05d}.png"
            pred_p = pred_sub / f"{k:05d}.png"
            if ref_p.is_file() and pred_p.is_file():
                tasks.append(((k,), str(ref_p), str(pred_p), backend))
    elif benchmark == "docreal":
        for k in range(1, 51):
            ref_p = dataset_root / "scanned" / f"{k}.png"
            for m in (1, 2, 3, 4):
                pred_p = preds_dir / f"{k}_{m}.png"
                if ref_p.is_file() and pred_p.is_file():
                    tasks.append(((k, m), str(ref_p), str(pred_p), backend))
    else:
        raise ValueError(f"Unsupported benchmark {benchmark!r}")

    if max_samples is not None:
        tasks = tasks[:max_samples]
    return tasks


def _run_matlab_eval(benchmark: str, dataset_root: Path, preds_dir: Path, pred_type: str, verbose: bool):
    import matlab.engine

    eng = matlab.engine.start_matlab()
    matlab_dir = Path(__file__).resolve().parents[1] / "eval" / "matlab"
    eng.cd(str(matlab_dir), nargout=0)
    if benchmark == "docunet":
        ms, ld, ad, _adw, aad, aad_h, aad_v = eng.evalScriptDocUNet(
            str(dataset_root / "scan"), str(preds_dir) + "/", verbose, nargout=7
        )
    elif benchmark == "dir300":
        ms, ld, ad, _adw, aad, aad_h, aad_v = eng.evalScriptDIR300(
            str(dataset_root / "gt"), str(preds_dir) + "/", verbose, nargout=7
        )
    elif benchmark == "uvdoc":
        ms, ld, ad, _adw, aad, aad_h, aad_v = eng.evalScriptUVDoc(
            str(dataset_root / "texture_sample"), str(preds_dir / pred_type) + "/", verbose, nargout=7
        )
    elif benchmark == "docreal":
        ms, ld, ad, aad = eng.evalScriptDocReal(
            str(dataset_root / "scanned"), str(preds_dir) + "/", verbose, nargout=4
        )
        aad_h, aad_v = float("nan"), float("nan")
    else:
        raise ValueError(f"Unsupported benchmark {benchmark!r}")
    return {
        "ms_ssim": float(ms),
        "ld": float(ld),
        "ad": float(ad),
        "aad": float(aad),
        "aad_h": float(aad_h),
        "aad_v": float(aad_v),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AADD predictions on benchmarks.")
    parser.add_argument("--benchmark", required=True, choices=["docunet", "dir300", "uvdoc", "docreal"])
    parser.add_argument("--dataset-path", required=True, help="Root directory of the benchmark dataset.")
    parser.add_argument("--preds-dir", required=True, help="Directory with predicted images.")
    parser.add_argument("--pred-type", default="uwp_texture", choices=["uwp_texture", "uwp_img"])
    parser.add_argument("--crop-subdir", default="crop", help="Input crop subdir for DocUNet OCR.")
    parser.add_argument("--backend", default="siftflow", choices=["siftflow", "deepflow", "matlab"])
    parser.add_argument("--num-workers", type=int, default=min(16, max(1, (os.cpu_count() or 4) // 2)))
    parser.add_argument("--run-ocr", action="store_true", help="Run Tesseract OCR evaluation (CER/ED).")
    parser.add_argument(
        "--run-aligned-ocr",
        action="store_true",
        help="Also compute reading-order-aligned ACER/AED via block flow mapping (implies --run-ocr).",
    )
    parser.add_argument(
        "--ocr-only",
        action="store_true",
        help="Skip SIFT-flow visual metrics and only run OCR, preserving existing summary visual metrics if present.",
    )
    parser.add_argument("--max-samples", type=int, default=None, help="Evaluate first N pairs only.")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    run_ocr = bool(args.run_ocr or args.run_aligned_ocr or args.ocr_only)
    dataset_root = Path(args.dataset_path)
    preds_dir = Path(args.preds_dir)
    save_dir = preds_dir / args.pred_type if args.benchmark == "uvdoc" else preds_dir
    save_dir.mkdir(parents=True, exist_ok=True)
    summary_path = save_dir / "summary.json"

    if args.ocr_only:
        if summary_path.is_file():
            summary: Dict[str, object] = json.loads(summary_path.read_text(encoding="utf-8"))
        else:
            summary = {"backend": args.backend}
    elif args.backend == "matlab":
        summary = _run_matlab_eval(args.benchmark, dataset_root, preds_dir, args.pred_type, args.verbose)
    else:
        tasks = _build_tasks(args.benchmark, dataset_root, preds_dir, args.pred_type, args.backend, args.max_samples)
        if not tasks:
            raise FileNotFoundError(f"No matching prediction/reference image pairs found in {preds_dir}")

        rows = []
        if args.num_workers <= 1:
            for t in tqdm(tasks, desc=f"Eval {args.benchmark} ({args.backend})"):
                rows.append(_eval_one_pair(t))
        else:
            with ProcessPoolExecutor(max_workers=args.num_workers) as ex:
                futs = [ex.submit(_eval_one_pair, t) for t in tasks]
                for fut in tqdm(as_completed(futs), total=len(futs), desc=f"Eval {args.benchmark} ({args.backend})"):
                    rows.append(fut.result())

        rows.sort(key=lambda x: x[0])
        valid = [r for _, r in rows if r["ms_ssim"] > 0]
        summary = {
            "ms_ssim": float(np.mean([r["ms_ssim"] for r in valid])),
            "ld": float(np.mean([r["ld"] for r in valid])),
            "ad": float(np.mean([r["ad"] for r in valid])),
            "aad": float(np.mean([r["aad"] for r in valid])),
            "aad_h": float(np.mean([r["aad_h"] for r in valid])),
            "aad_v": float(np.mean([r["aad_v"] for r in valid])),
            "n_evaluated": len(valid),
            "backend": args.backend,
        }

        ind_path = save_dir / "individual_res.txt"
        with ind_path.open("w", encoding="utf-8") as f:
            for ids, r in rows:
                id_str = " ".join(str(x) for x in ids)
                f.write(
                    f"{id_str} {r['ms_ssim']:.6f} {r['ld']:.6f} {r['ad']:.6f} "
                    f"{r['aad']:.6f} {r['aad_h']:.6f} {r['aad_v']:.6f}\n"
                )

    if run_ocr:
        ocr_in_dir = preds_dir / args.pred_type if args.benchmark == "uvdoc" else preds_dir
        ocr_res = evaluate_ocr(
            args.benchmark,
            dataset_root,
            ocr_in_dir,
            crop_subdir=args.crop_subdir,
            max_samples=args.max_samples,
            num_workers=args.num_workers,
            compute_aligned=args.run_aligned_ocr,
        )
        for key in ("ed", "cer", "n_ocr_samples", "aed", "acer", "ed_30", "cer_30", "n_ocr_samples_30", "aed_30", "acer_30"):
            if key in ocr_res:
                summary[key] = ocr_res[key]
        (save_dir / "ocr_res.json").write_text(json.dumps(ocr_res["per_sample"], indent=2), encoding="utf-8")

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        f"Benchmark         : {args.benchmark}",
        f"Backend           : {summary.get('backend', args.backend)}",
    ]
    if "ms_ssim" in summary:
        lines.extend(
            [
                f"Mean MS-SSIM      : {float(summary['ms_ssim']):.6f}",
                f"Mean LD           : {float(summary['ld']):.6f}",
                f"Mean AD           : {float(summary['ad']):.6f}",
                f"Mean AAD          : {float(summary['aad']):.6f}",
                f"Mean AAD_H        : {float(summary['aad_h']):.6f}",
                f"Mean AAD_V        : {float(summary['aad_v']):.6f}",
            ]
        )
    if "ed" in summary:
        lines.append(f"Mean ED           : {float(summary['ed']):.4f}")
        lines.append(f"Mean CER          : {float(summary['cer']):.6f}")
    if "ed_30" in summary:
        lines.append(f"Mean ED (30-doc)  : {float(summary['ed_30']):.4f}")
        lines.append(f"Mean CER (30-doc) : {float(summary['cer_30']):.6f}")
    if "aed" in summary:
        lines.append(f"Mean AED          : {float(summary['aed']):.4f}")
        lines.append(f"Mean ACER         : {float(summary['acer']):.6f}")

    model_info_p = preds_dir / "model_info.txt"
    if model_info_p.is_file():
        lines.append(model_info_p.read_text(encoding="utf-8"))

    res_text = "\n".join(lines) + "\n"
    (save_dir / "res.txt").write_text(res_text, encoding="utf-8")
    print("\n--- Evaluation Results ---")
    print(res_text)


if __name__ == "__main__":
    main()
