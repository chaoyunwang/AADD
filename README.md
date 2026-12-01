# Axis-Aligned Document Dewarping (AAAI 2026 Oral)

[![AAAI 2026](https://img.shields.io/badge/AAAI%202026-Oral%20(Vol.%2040%20No.%2012)-red.svg)](https://ojs.aaai.org/index.php/AAAI/article/view/37933)
[![DOI](https://img.shields.io/badge/DOI-10.1609%2Faaai.v40i12.37933-1B4DFF.svg)](https://doi.org/10.1609/aaai.v40i12.37933)
[![arXiv](https://img.shields.io/badge/arXiv-2507.15000-b31b1b.svg)](https://arxiv.org/abs/2507.15000)
[![Project Page & Live Demo](https://img.shields.io/badge/Live%20Demo-HF%20Space-FFD21E.svg)](https://chao-yun-aadd.static.hf.space/)
[![HF Models](https://img.shields.io/badge/%F0%9F%A4%97%20Models%20%26%20Results-Chao--Yun%2FAADD-blue.svg)](https://huggingface.co/Chao-Yun/AADD)
[![GitHub Pages](https://img.shields.io/badge/Project-GitHub%20Pages-0F7B6C.svg)](https://chaoyunwang.github.io/AADD/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official codebase, pretrained weights (PyTorch & ONNX), benchmark predictions, evaluation suite, and interactive web demo for **"Axis-Aligned Document Dewarping" (AADD)**, accepted to **AAAI 2026 (<font color="red">Oral Presentation</font>)** (*Proceedings of the AAAI Conference on Artificial Intelligence*, Vol. 40, No. 12, pp. 9702–9710).

> **Authors**: Chaoyun Wang¹, I-Chao Shen², Takeo Igarashi², Caigui Jiang¹\*  
> **Affiliations**: ¹Xi'an Jiaotong University · ²The University of Tokyo  
> **Official Paper**: [AAAI 2026 Proceedings (OJS)](https://ojs.aaai.org/index.php/AAAI/article/view/37933) · [arXiv:2507.15000](https://arxiv.org/abs/2507.15000) · [PDF](https://arxiv.org/pdf/2507.15000)  
> **Live Interactive Project Page**: [HF Static Space (`chao-yun-aadd.static.hf.space`)](https://chao-yun-aadd.static.hf.space/) · [Space Card](https://huggingface.co/spaces/Chao-Yun/AADD) · [GitHub Pages](https://chaoyunwang.github.io/AADD/)  
> **Pretrained Weights & Benchmark Results**: [Hugging Face Hub (`Chao-Yun/AADD`)](https://huggingface.co/Chao-Yun/AADD) · [Baidu Cloud Results (`j68u`)](https://pan.baidu.com/s/1tNYoC3yeM8dRJvEQzGTPWQ?pwd=j68u)

## Table of Contents

- [News](#news)
- [Overview](#overview)
- [Released Models & Results (Model Zoo)](#released-models--results-model-zoo)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Quickstart (Single Image, Heatmap, Robustness, ONNX)](#quickstart)
- [Live Web Demo & Self-Hosted GPU Server](#live-web-demo--self-hosted-gpu-server)
- [Dataset Preparation](#dataset-preparation)
- [Training](#training)
- [Benchmark & Ablation Reproduction](#benchmark--ablation-reproduction)
- [Quantitative Results (Table 1, Table S1 & Reproduction)](#quantitative-results)
- [Citation & Acknowledgments](#citation--acknowledgments)

## News

* **2026-12**: Full clean codebase, pretrained PyTorch/ONNX weights (`Chao-Yun/AADD`), headless C++ SIFT-flow evaluation suite, interactive project page (`12` benchmark showcase cases + in-browser WASM ONNX studio), and benchmark result archives released!
* **IEEE TMM 2026**: Check out our follow-up work *"Cascaded Robust Rectification for Arbitrary Document Images"* — [ArbDR](https://github.com/chaoyunwang/ArbDR).
* **AAAI 2026 (Oral)**: Accepted to AAAI 2026 as an **Oral Presentation** (Vol. 40, No. 12, pp. 9702–9710).

## Overview

Document dewarping restores planar documents from camera-captured distorted photographs. Our core geometric insight is that a well-dewarped planar document aligns its feature lines (text lines, table rules, page margins) with the horizontal and vertical coordinate axes—the **axis-aligned property**. We integrate this principle across all three stages:

1. **Training — Axis-Aligned Geometric Constraint Loss ($\mathcal{L}_{\mathrm{AL}}$)**: Maps the predicted 2D unwarping grid back into canonical UV space via differentiable linear RBF interpolation and penalizes row-wise vertical spread ($\sigma_y$) and column-wise horizontal spread ($\sigma_x$) (`src/aadd/losses/axis_aligned.py`).
2. **Inference — Self-Contained Axis-Alignment Preprocessing (`AP`)**: Fits a minimum-area rotated rectangle around the coarse 2D grid boundary, de-rotates and crops with expansion margin ratio (`margin_ratio`), and re-predicts using the same single network (`src/aadd/inference/preprocessor.py`).
3. **Evaluation — Axis-Aligned Distortion (`AAD`)**: Measures gradient-weighted directional deviation of dense SIFT-flow along rows ($\mathrm{AAD}_H$) and columns ($\mathrm{AAD}_V$), capturing perceptible line distortion cleanly without global affine-fit sensitivity (`src/aadd/evaluation/metrics.py`, `eval/matlab/evalAAD.m`).

## Released Models & Results (Model Zoo)

All **3 PyTorch checkpoints** are included directly inside [`checkpoints/`](checkpoints/) and **all 5 PyTorch + ONNX weights** plus benchmark prediction archives are mirrored on Hugging Face at [`Chao-Yun/AADD`](https://huggingface.co/Chao-Yun/AADD):

| File | Role | Location | Size | SHA256 (prefix) |
| --- | --- | --- | --- | --- |
| `aadd_full.pkl` | Full AADD model trained with $\mathcal{L}_{\mathrm{AL}}$ (epoch 20) | [`checkpoints/aadd_full.pkl`](checkpoints/aadd_full.pkl) · [HF](https://huggingface.co/Chao-Yun/AADD/resolve/main/aadd_full.pkl) | 32.14 MB | `4c1370302f31` |
| `aadd_wo_al.pkl` | Ablation baseline without $\mathcal{L}_{\mathrm{AL}}$ (epoch 11) | [`checkpoints/aadd_wo_al.pkl`](checkpoints/aadd_wo_al.pkl) · [HF](https://huggingface.co/Chao-Yun/AADD/resolve/main/aadd_wo_al.pkl) | 32.14 MB | `977b4c4bf611` |
| `uvdoc_pretrained.pkl` | Official UVDoc initialization weights | [`checkpoints/uvdoc_pretrained.pkl`](checkpoints/uvdoc_pretrained.pkl) · [HF](https://huggingface.co/Chao-Yun/AADD/resolve/main/uvdoc_pretrained.pkl) | 32.16 MB | `7e90861b8a51` |
| `aadd_full.onnx` | 2D-grid ONNX export of `aadd_full.pkl` (`max_abs_diff=2.98e-7`) | [HF Hub](https://huggingface.co/Chao-Yun/AADD/resolve/main/aadd_full.onnx) | 31.60 MB | `4147438c382a` |
| `aadd_wo_al.onnx` | 2D-grid ONNX export of `aadd_wo_al.pkl` (`max_abs_diff=2.98e-7`) | [HF Hub](https://huggingface.co/Chao-Yun/AADD/resolve/main/aadd_wo_al.onnx) | 31.60 MB | `354e0f82239a` |

Verify local `.pkl` hashes or download any model (including ONNX weights) via [`scripts/download_models.py`](scripts/download_models.py):

```bash
# Verify SHA256 hashes of checkpoints already in checkpoints/
python scripts/download_models.py --verify-only

# Download ONNX weights (or all 5 models) from Hugging Face
python scripts/download_models.py --files onnx
python scripts/download_models.py --files all --mirror   # optional hf-mirror.com
```

See [`checkpoints/README.md`](checkpoints/README.md) for full SHA256 digests and exact ablation checkpoint mapping.

### Released Benchmark Predictions & Evaluation Logs

| Artifact | Scope | Download |
| --- | --- | --- |
| **DocUNet Predictions + Logs** | 130 rectified PNGs + `individual_res.txt`, `ocr_res.json`, `summary.json` | [HF (`results/docunet_full_preds.zip`)](https://huggingface.co/Chao-Yun/AADD/tree/main/results) |
| **UVDoc Predictions + Logs** | 50 `uwp_img` / `uwp_texture` PNGs + `line_metric_mean.json`, `ocr_res.json` | [HF (`results/uvdoc_full_preds.zip`)](https://huggingface.co/Chao-Yun/AADD/tree/main/results) |
| **Per-Benchmark Metric Logs** | DocUNet, DIR300, UVDoc, DocReal metric & OCR JSONs | [HF (`results/metrics/`)](https://huggingface.co/Chao-Yun/AADD/tree/main/results/metrics) |
| **Full Ablation Metric Logs** | All 4 ablation rows (`Baseline`, `+AL`, `+AP`, `Full`) across DocUNet / DIR300 / UVDoc | [HF (`results/ablation_metrics/`)](https://huggingface.co/Chao-Yun/AADD/tree/main/results/ablation_metrics) |
| **Complete Multi-GB Archive** | Full DocUNet, DIR300 (3.7 GB), UVDoc, DocReal (2.3 GB) predictions | [Baidu Cloud (`pwd=j68u`)](https://pan.baidu.com/s/1tNYoC3yeM8dRJvEQzGTPWQ?pwd=j68u) |

## Repository Structure

```text
├── checkpoints/                  # Pretrained weights (.pkl) + inventory & SHA256 docs
├── configs/                      # YAML configs (train_aadd.yaml, infer_{docunet,dir300,uvdoc}.yaml)
├── docs/                         # Static project homepage + 12 curated demo assets + JS ONNX engine
├── eval/
│   ├── matlab/                   # Official MATLAB SIFT-flow + MS-SSIM/LD/AD/AAD scripts
│   └── ocr_lists/                # Official OCR sample lists (DocUNet 25/30 subsets)
├── examples/                     # Bundled sample inputs & ground truths (DocUNet, DIR300, UVDoc)
├── scripts/                      # All CLI entrypoints:
│   ├── download_models.py        #   Download & SHA256-verify .pkl / .onnx weights from HF
│   ├── demo.py                   #   Dewarp a single image or image directory
│   ├── visualize_aad.py          #   Render AAD / AAD_H / AAD_V / AD error heatmaps
│   ├── aad_robustness.py         #   Run synthetic distortion robustness analysis (Supp. Sec. 3)
│   ├── export_onnx.py            #   Export .pkl to 2D-grid ONNX and verify PyTorch parity
│   ├── train.py                  #   Train / fine-tune AADD (Accelerate multi-GPU or single-GPU)
│   ├── predict_benchmark.py      #   Run batch inference on DocUNet, DIR300, UVDoc, or DocReal
│   ├── evaluate_benchmark.py     #   Evaluate MS-SSIM, LD, AD, AAD (+ OCR ED/CER/AED/ACER)
│   └── verify_server.sh          #   End-to-end Linux server verification suite
├── src/aadd/                     # Installable Python package (`aadd`)
├── tests/                        # Unit tests (`pytest tests/ -v`)
├── third_party/siftflow_cpp/     # Ce Liu's C++ SIFT-flow with C-ABI shims & build.sh
├── app.py                        # Unified FastAPI + Gradio (/demo) + REST (/api/*) server
├── Dockerfile                    # Container build for self-hosting / HF Docker Spaces
├── requirements.txt              # Core training, inference & evaluation dependencies
├── requirements_app.txt          # Full web server dependencies (FastAPI + Gradio + core)
└── requirements_spaces.txt       # Lightweight CPU web inference dependencies (used by Dockerfile)
```

## Installation

```bash
conda create -n aadd python=3.10 -y
conda activate aadd

pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .

# Build native C++ SIFT-flow backend (Linux / macOS, requires g++)
bash third_party/siftflow_cpp/build.sh
```

> **Important Version & Platform Notes**:
> - **OpenCV Version (`<5.0`)**: `requirements.txt` pins `opencv-contrib-python-headless>=4.7,<5.0` (verified with `4.12.0.88`). OpenCV `5.x` shifts `minAreaRect`/`warpAffine` sub-pixel center conventions during AP pass-2; keep OpenCV `<5.0` for exact paper parity.
> - **Headless Linux / No-MATLAB Evaluation**: Building `third_party/siftflow_cpp` enables `--backend siftflow` to execute Ce Liu's C++ SIFT-flow and MATLAB-equivalent `MS-SSIM`, `LD`, `AD`, and `AAD` natively without MATLAB.
> - **Windows**: C++ SIFT-flow `.so` build targets Linux/macOS (`g++`). On Windows, inference works out of the box on GPU/CPU, and metric evaluation supports `--backend deepflow` or `--backend matlab` (with MATLAB Engine).
> - **Optional Extras**:
>   - **OCR Evaluation (`ED`/`CER`/`AED`/`ACER`)**: install Tesseract OCR (`conda install -c conda-forge tesseract -y` or `sudo apt install tesseract-ocr libtesseract-dev`).
>   - **ONNX Export**: `pip install onnx onnxruntime`.
>   - **Self-Hosted Web Demo / API**: `pip install -r requirements_app.txt`.

Verify your installation with the unit test suite (`14` tests):

```bash
pytest tests/ -v
```

## Quickstart

### 1. Single-Image or Folder Dewarping (`demo.py`)

```bash
# Tightly framed documents (DocUNet-style): 1 AP pass (margin 0.06)
python scripts/demo.py \
  --input "examples/docunet/crop/1_1 copy.png" \
  --output outputs/demo_docunet \
  --ckpt checkpoints/aadd_full.pkl \
  --ap-margins 0.06

# Small-target / wide-background / rotated photos (DIR300 & DocReal): 2 AP passes (0.01, 0.03)
python scripts/demo.py \
  --input examples/dir300/dist/1.png \
  --output outputs/demo_dir300 \
  --ckpt checkpoints/aadd_full.pkl \
  --ap-margins 0.01 0.03

# Synthetic / UVDoc-style scenes: 1 AP pass (margin 0.03)
python scripts/demo.py \
  --input examples/uvdoc/img/00000.png \
  --output outputs/demo_uvdoc \
  --ckpt checkpoints/aadd_full.pkl \
  --ap-margins 0.03

# Disable AP preprocessing (e.g., to reproduce "+ AL only" or Baseline)
python scripts/demo.py \
  --input "examples/docunet/crop/1_1 copy.png" \
  --output outputs/demo_noap \
  --ckpt checkpoints/aadd_full.pkl \
  --no-ap
```

Pass a directory to `--input` to dewarp every image inside it in batch. Add `--no-tf32` on Ampere/Ada GPUs if you want strict FP32 parity.

### 2. AAD Metric & Error Heatmap Visualization (`visualize_aad.py`)

```bash
python scripts/visualize_aad.py \
  --gt examples/docunet/scan/1.png \
  --pred outputs/demo_docunet/1_1.png \
  --output outputs/vis_1_1 \
  --backend siftflow
```

Saves `aad_overlay.png`, `aad_h_overlay.png`, `aad_v_overlay.png`, `ad_overlay.png`, and a 2×2 `summary_panel.png`.

### 3. AAD Metric Robustness Analysis (`aad_robustness.py`)

Reproduces the synthetic perturbation vs. photometric noise stability check from Supplement Sec. 3:

```bash
python scripts/aad_robustness.py \
  --gt examples/docunet/scan/1.png \
  --output outputs/aad_robustness \
  --n-samples 20 \
  --backend siftflow
```

### 4. Export PyTorch Weights to ONNX (`export_onnx.py`)

```bash
python scripts/export_onnx.py \
  --ckpt checkpoints/aadd_full.pkl \
  --out outputs/onnx/aadd_full.onnx
```

## Live Web Demo & Self-Hosted GPU Server

- **Zero-Install Hosted Demo**: Visit [`https://chao-yun-aadd.static.hf.space/`](https://chao-yun-aadd.static.hf.space/) to run `aadd_full.onnx` or `aadd_wo_al.onnx` directly in your browser via ONNX Runtime Web (WASM) with full iterative `AP` preprocessing.
- **Self-Hosted GPU Server (`app.py`)**: Serves the academic project page (`/`), interactive Gradio UI (`/demo`), and REST endpoints (`/api/health`, `/api/dewarp`, `/api/evaluate`):

```bash
pip install -r requirements_app.txt
python app.py --host 0.0.0.0 --port 7865
```

Example REST API calls:

```bash
# Health check
curl http://127.0.0.1:7865/api/health

# Dewarp an image and save PNG
curl -X POST \
  -F "file=@examples/docunet/crop/1_1 copy.png" \
  -F "ap_margins=0.06" -F "model=full" -F "response_type=png" \
  http://127.0.0.1:7865/api/dewarp -o dewarped.png

# Evaluate a (ground_truth, dewarped) pair and get MS-SSIM / LD / AD / AAD JSON
curl -X POST \
  -F "gt=@examples/docunet/scan/1.png" \
  -F "pred=@dewarped.png" \
  http://127.0.0.1:7865/api/evaluate
```

Docker deployment (exposes port `7860`):

```bash
docker build -t aadd-demo .
docker run --gpus all -p 7860:7860 aadd-demo
```

## Dataset Preparation

### Dataset Sources

| Dataset | Role | Official Link / Source |
| --- | --- | --- |
| **Doc3D** | Training (`88k` synthetic samples) | [cvlab-stonybrook/DewarpNet](https://github.com/cvlab-stonybrook/DewarpNet) (preprocessed to `grid2D`/`grid3D` `.mat` via [UVDoc](https://github.com/tanguymagne/UVDoc)) |
| **UVDoc Training (`UVDoc_final`)** | Training (`20k` synthetic samples) | [tanguymagne/UVDoc](https://github.com/tanguymagne/UVDoc) |
| **DocUNet Benchmark** | Evaluation (`130` real captures) | [DocUNet Project](https://www3.cs.stonybrook.edu/~cvl/docunet.html) |
| **DIR300 Benchmark** | Evaluation (`300` in-the-wild desktop captures) | [UCSD / DocGeoNet (`DIR300`)](https://github.com/fh2019ustc/DocGeoNet) |
| **DocReal Benchmark** | Evaluation (`200` real Chinese documents) | [DocReal (`DocReal_Benchmark`)](https://github.com/fh2019ustc/Marior) |

### Training Datasets

Default paths configured in [`configs/train_aadd.yaml`](configs/train_aadd.yaml) and [`configs/train_baseline_wo_al.yaml`](configs/train_baseline_wo_al.yaml) (matching [`src/aadd/data/doc3d.py`](src/aadd/data/doc3d.py) and [`src/aadd/data/uvdoc.py`](src/aadd/data/uvdoc.py)):

```text
data/
├── doc3D/                        # Doc3D (preprocessed with grid2D & grid3D)
│   ├── traindoc.txt              # Sample stems (one per line, relative without extension)
│   ├── valdoc3D.txt              # Optional validation split stems
│   ├── img/                      # Distorted RGB images (.png)
│   ├── bm/                       # Backward mapping ground-truth (.mat, key 'bm')
│   ├── grid2D/                   # 2D sampling grids (.mat, key 'grid2D')
│   └── grid3D/                   # 3D coordinates (.mat, key 'grid3D')
└── UVDoc/                        # UVDoc_final training dataset
    ├── img/                      # Distorted RGB images (.png)
    ├── metadata_sample/          # Per-sample JSON referencing 'geom_name'
    ├── grid2d/                   # 89x61 2D grids (.mat, key 'grid2d')
    └── grid3d/                   # 89x61 3D grids (.mat, key 'grid3d')
```

### Evaluation Benchmarks

```text
DocUNet/Benchmark_dataset/        # 130 distorted images (65 docs x 2)
├── crop/                         # Inputs: 1_1 copy.png ... 65_2 copy.png
└── scan/                         # Ground-truth scans: 1.png ... 65.png

DIR300/Benchmark_dataset/         # 300 real-world desktop photos
├── dist/                         # Inputs: 1.png ... 300.png
└── gt/                           # Ground-truth scans: 1.png ... 300.png

UVDoc/Benchmark_dataset/          # 50 UVDoc test samples (matched in examples/uvdoc/)
├── img/                          # Distorted camera images: 00000.png ... 00049.png
├── warped_textures/              # Warped textures aligned to input grid
└── texture_sample/               # Flat ground-truth scanned textures

DocReal/Benchmark_dataset/        # 200 real Chinese documents
├── distorted/                    # Inputs: 1_1.png ... 50_4.png
└── scanned/                      # Ground-truth scans: 1.png ... 50.png
```

## Training

Fine-tunes `UVDocnet` starting from `checkpoints/uvdoc_pretrained.pkl` with AdamW (`lr=1e-5`, linear decay over `30` epochs, $\alpha=\beta=1.0, \gamma=0.2, \lambda_{\mathrm{ssim}}=0.05$). Note that `batch_size` is **per-GPU** (`--batch-size 36` on 2 GPUs with `accelerate launch` yields effective global batch `72`, or `--batch-size 72` on a single ≥48 GB GPU):

```bash
# Multi-GPU full AADD training (2 GPUs x batch 36 = global batch 72)
accelerate launch --num_processes 2 scripts/train.py --config configs/train_aadd.yaml --batch-size 36

# Single-GPU training
python scripts/train.py --config configs/train_aadd.yaml --no-accelerate

# Train ablation baseline without Axis-Aligned Loss (gamma = 0.0) from scratch
accelerate launch --num_processes 2 scripts/train.py --config configs/train_baseline_wo_al.yaml --batch-size 36
# Or override loss gamma directly from CLI:
python scripts/train.py --config configs/train_aadd.yaml --gamma 0.0 --no-accelerate

# Quick smoke test on UVDoc only (2 optimizer steps)
python scripts/train.py \
  --data-to-use uvdoc --data-path-uvdoc ./data/UVDoc \
  --batch-size 2 --num-workers 2 --max-steps 2 --no-accelerate
```

## Benchmark & Ablation Reproduction

### Full Model Reproduction Commands

```bash
# 1. DocUNet (130 images, 1 AP pass: 0.06) + OCR (including reading-order aligned AED/ACER)
python scripts/predict_benchmark.py \
  --benchmark docunet --dataset-path /path/to/DocUNet/Benchmark_dataset \
  --output-dir outputs/docunet_full --config configs/infer_docunet.yaml
python scripts/evaluate_benchmark.py \
  --benchmark docunet --dataset-path /path/to/DocUNet/Benchmark_dataset \
  --preds-dir outputs/docunet_full --backend siftflow --num-workers 8 --run-ocr --run-aligned-ocr

# 2. DIR300 (300 images, 2 AP passes: 0.01, 0.03) + OCR
python scripts/predict_benchmark.py \
  --benchmark dir300 --dataset-path /path/to/DIR300/Benchmark_dataset \
  --output-dir outputs/dir300_full --config configs/infer_dir300.yaml
python scripts/evaluate_benchmark.py \
  --benchmark dir300 --dataset-path /path/to/DIR300/Benchmark_dataset \
  --preds-dir outputs/dir300_full --backend siftflow --num-workers 8 --run-ocr --run-aligned-ocr

# 3. UVDoc Benchmark (50 images, 1 AP pass: 0.03) — default evaluates warped texture (uwp_texture)
python scripts/predict_benchmark.py \
  --benchmark uvdoc --dataset-path /path/to/UVDoc/Benchmark_dataset \
  --output-dir outputs/uvdoc_full --config configs/infer_uvdoc.yaml
python scripts/evaluate_benchmark.py \
  --benchmark uvdoc --dataset-path /path/to/UVDoc/Benchmark_dataset \
  --preds-dir outputs/uvdoc_full --pred-type uwp_texture --backend siftflow --num-workers 8

# 4. DocReal (200 real Chinese documents, 2 AP passes: 0.01, 0.03)
python scripts/predict_benchmark.py \
  --benchmark docreal --dataset-path /path/to/DocReal/Benchmark_dataset \
  --output-dir outputs/docreal_full --ckpt checkpoints/aadd_full.pkl --ap-margins 0.01 0.03
python scripts/evaluate_benchmark.py \
  --benchmark docreal --dataset-path /path/to/DocReal/Benchmark_dataset \
  --preds-dir outputs/docreal_full --backend siftflow --num-workers 8
```

Evaluation flags:
- `--backend`: `siftflow` (default, compiled C++ SIFT-flow), `deepflow` (OpenCV DeepFlow, works without C++ compilation), or `matlab` (`eval/matlab/*.m` via `matlabengine`).
- `--run-ocr`: Computes standard Tesseract `ED` / `CER` (DocUNet 25-doc `50` imgs & 30-doc `60` imgs using `eval/ocr_lists/`, DIR300 `90` text-heavy imgs).
- `--run-aligned-ocr`: Additionally computes reading-order-aligned `AED` / `ACER` (immune to reading-order flips). Pass `--ocr-only` to recompute OCR on an existing `summary.json` without re-running SIFT-flow.

### Reproducing All 4 Ablation Rows (Table 1 & Table S1)

| Ablation Row | `predict_benchmark.py` Flags (DocUNet / DIR300 / UVDoc) |
| --- | --- |
| **Ours (Baseline, w/o AL, AP)** | `--ckpt checkpoints/aadd_wo_al.pkl --no-ap` |
| **Ours (+ AL only)** | `--ckpt checkpoints/aadd_full.pkl --no-ap` |
| **Ours (+ AP only)** | `--ckpt checkpoints/aadd_wo_al.pkl --ap-margins 0.06` / `0.01 0.03` / `0.03` |
| **Ours (Full, AL + AP)** | `--ckpt checkpoints/aadd_full.pkl --ap-margins 0.06` / `0.01 0.03` / `0.03` |

### Automated End-to-End Server Verification

On a Linux GPU host matching the benchmark directory layout, [`scripts/verify_server.sh`](scripts/verify_server.sh) runs C++ SIFT-flow compilation, unit tests, a 2-step training smoke test, single-image demo + AAD heatmap visualization, and full DocUNet & DIR300 inference/evaluation:

```bash
bash scripts/verify_server.sh
```

## Quantitative Results

### Paper Table 1 — DocUNet (130 images) & DIR300 (300 images)

| Method | DocUNet MS↑ | LD↓ | AD↓ | AAD↓ | ED↓ | CER↓ | DIR300 MS↑ | LD↓ | AD↓ | AAD↓ | ED↓ | CER↓ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DewarpNet (ICCV 2019) | 0.474 | 8.362 | 0.398 | 0.164 | 824.5 | 0.225 | 0.492 | 13.944 | 0.332 | 0.147 | 1076.8 | 0.336 |
| DDCP* (ICDAR 2021) | 0.472 | 8.982 | 0.428 | 0.159 | 1124.7 | 0.280 | 0.552 | 11.020 | 0.357 | 0.132 | 739.3 | 0.257 |
| DocTr (ACM MM 2021) | 0.509 | 7.773 | 0.369 | 0.151 | 708.6 | 0.185 | 0.616 | 7.189 | 0.255 | 0.107 | 698.4 | 0.211 |
| PaperEdge (SIGGRAPH 2022) | 0.473 | 7.967 | 0.368 | <u>0.121</u> | 731.4 | 0.183 | 0.584 | 7.968 | 0.255 | 0.091 | <u>447.4</u> | 0.177 |
| DocGeoNet (ECCV 2022) | 0.504 | 7.717 | 0.381 | 0.158 | 695.0 | 0.187 | 0.638 | 6.403 | 0.241 | 0.106 | 672.5 | 0.206 |
| FTDR (CVPR 2023) | 0.497 | 8.416 | 0.377 | 0.151 | <u>688.3</u> | <u>0.176</u> | 0.607 | 7.680 | 0.243 | 0.108 | 639.4 | 0.198 |
| LADoc† (ICCV 2023) | 0.525 | <u>6.706</u> | <u>0.300</u> | 0.121 | 689.8 | 0.180 | <u>0.652</u> | <u>5.702</u> | <u>0.195</u> | <u>0.087</u> | 495.4 | <u>0.173</u> |
| UVDoc (SIGGRAPH Asia 2023) | **0.545** | 6.827 | 0.316 | 0.125 | 754.2 | 0.193 | 0.621 | 7.730 | 0.219 | 0.101 | 614.0 | 0.237 |
| Ours (Baseline, w/o AL, AP) | 0.538 | 6.897 | 0.322 | 0.124 | 638.1 | 0.167 | 0.615 | 7.691 | 0.215 | 0.100 | 633.0 | 0.243 |
| Ours (+ AL only) | 0.549 | 6.566 | 0.291 | 0.105 | 718.0 | 0.183 | 0.629 | 7.880 | 0.176 | 0.076 | 498.9 | 0.206 |
| Ours (+ AP only) | 0.536 | 6.767 | 0.308 | 0.120 | 628.5 | 0.165 | 0.694 | 4.303 | 0.152 | 0.069 | 541.6 | 0.153 |
| **Ours (Full, AL+AP)** | <u>0.543</u> | **6.249** | **0.278** | **0.099** | **603.1** | **0.150** | **0.702** | **4.261** | **0.131** | **0.057** | **405.8** | **0.132** |
| **Improvements vs. SOTA** | -0.4% | +6.8% | +7.3% | **+18.2%** | +12.4% | +14.8% | +7.7% | +25.3% | +32.8% | **+34.5%** | +9.3% | +23.7% |

### Supplementary Table S1 — UVDoc Benchmark

| Method | MS↑ | LD↓ | AD↓ | AAD↓ | ED↓ | CER↓ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| DewarpNet (ICCV 2019) | 0.589 | **5.666** | 0.193 | 0.085 | 297.8 | 0.117 |
| DDCP (ICDAR 2021) | 0.585 | 11.582 | 0.290 | 0.109 | 251.8 | 0.094 |
| DocTr (ACM MM 2021) | 0.697 | 8.146 | 0.161 | 0.075 | <u>110.8</u> | **0.034** |
| DocGeoNet (ECCV 2022) | 0.706 | 8.350 | 0.168 | 0.072 | 123.1 | 0.047 |
| RDGR (CVPR 2022) | 0.610 | 6.423 | 0.281 | 0.096 | 122.45 | 0.051 |
| UVDoc (SIGGRAPH Asia 2023) | <u>0.785</u> | 6.810 | <u>0.119</u> | <u>0.052</u> | 122.7 | 0.046 |
| Ours (Baseline, w/o AL, AP) | 0.794 | 6.356 | 0.118 | 0.052 | 120.4 | 0.041 |
| Ours (+ AL only) | 0.785 | 5.903 | 0.116 | 0.044 | 105.2 | 0.035 |
| Ours (+ AP only) | 0.790 | 6.024 | 0.111 | 0.049 | 118.2 | 0.043 |
| **Ours (Full, AL+AP)** | **0.800** | <u>5.834</u> | **0.098** | **0.040** | **104.3** | <u>0.036</u> |
| **Improvements vs. SOTA** | +1.9% | -3.0% | +17.6% | **+23.1%** | +5.9% | -5.9% |

### Verified Headless Open-Source Reproduction (`OpenCV 4.12.0` + C++ SIFT-flow + Tesseract `5.4.1`)

| Benchmark & Setting | MS↑ | LD↓ | AD↓ | AAD↓ (`H / V`) | ED↓ | CER↓ | AED↓ / ACER↓ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DocUNet Full (`aadd_full.pkl`, `AP=[0.06]`) | 0.5444 | 6.143 | 0.2779 | 0.0990 (`0.042 / 0.070`) | 590.14 *(30-doc: 406.95)* | 0.1475 | 247.32 / 0.0697 |
| DocUNet Baseline (`aadd_wo_al.pkl`, `--no-ap`) | 0.5387 | 6.654 | 0.3221 | 0.1235 | 674.8 | 0.1729 | — |
| DIR300 Full (`aadd_full.pkl`, `AP=[0.01, 0.03]`) | 0.7023 | 4.286 | 0.1333 | 0.0573 (`0.032 / 0.033`) | 472.23 | 0.1499 | 221.88 / 0.0608 |

## Citation & Acknowledgments

```bibtex
@inproceedings{wang2026aadd,
  title     = {Axis-Aligned Document Dewarping},
  author    = {Wang, Chaoyun and Shen, I-Chao and Igarashi, Takeo and Jiang, Caigui},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {40},
  number    = {12},
  pages     = {9702--9710},
  year      = {2026},
  doi       = {10.1609/aaai.v40i12.37933},
  url       = {https://ojs.aaai.org/index.php/AAAI/article/view/37933}
}
```

This work was supported by the National Natural Science Foundation of China (Grant No. `62495092`), the Natural Science Basic Research Plan of Shaanxi Province, China (No. `2025SYS-SYSZD-023`), and the China Scholarship Council (No. `202406280284`).

## License

This project is released under the MIT License (see [LICENSE](LICENSE)). Portions of the network architecture, data loaders, and evaluation harness build upon [UVDoc](https://github.com/tanguymagne/UVDoc) and Ce Liu's [SIFT-flow](https://people.csail.mit.edu/celiu/SIFTflow/).
