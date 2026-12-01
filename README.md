# Axis-Aligned Document Dewarping (AAAI 2026 Oral)

[![AAAI 2026](https://img.shields.io/badge/AAAI%202026-Oral%20(Vol.%2040%20No.%2012)-red.svg)](https://ojs.aaai.org/index.php/AAAI/article/view/37933)
[![DOI](https://img.shields.io/badge/DOI-10.1609%2Faaai.v40i12.37933-1B4DFF.svg)](https://doi.org/10.1609/aaai.v40i12.37933)
[![arXiv](https://img.shields.io/badge/arXiv-2507.15000-b31b1b.svg)](https://arxiv.org/abs/2507.15000)
[![HF Live Space](https://img.shields.io/badge/🤗%20HuggingFace-Live%20Demo-FFD21E.svg)](https://huggingface.co/spaces/Chao-Yun/AADD)
[![HF Models](https://img.shields.io/badge/🤗%20HuggingFace-Models-blue.svg)](https://huggingface.co/Chao-Yun/AADD)
[![Project Page](https://img.shields.io/badge/Project-Page-1B4DFF.svg)](https://chaoyunwang.github.io/AADD/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official clean codebase and interactive demo for **"Axis-Aligned Document Dewarping" (AADD)**, accepted to **AAAI 2026 (<font color="red">Oral Presentation</font>)** (*Proceedings of the AAAI Conference on Artificial Intelligence*, Vol. 40, No. 12, pp. 9702–9710).

> **Authors**: Chaoyun Wang¹, I-Chao Shen², Takeo Igarashi², Caigui Jiang¹\*  
> **Institutes**: ¹Xi'an Jiaotong University · ²The University of Tokyo  
> **Official AAAI 2026 Paper**: https://ojs.aaai.org/index.php/AAAI/article/view/37933 ([arXiv:2507.15000](https://arxiv.org/abs/2507.15000))  
> **Live Unified Demo (HF Space)**: https://huggingface.co/spaces/Chao-Yun/AADD ([Direct App](https://chao-yun-aadd.static.hf.space/))  
> **Model Weights (`.pkl` & `.onnx`)**: https://huggingface.co/Chao-Yun/AADD  
> **Project Webpage**: https://chaoyunwang.github.io/AADD/

### News
* 🌟 Our follow-up paper *"Cascaded Robust Rectification for Arbitrary Document Images"* has been accepted to **IEEE TMM 2026** — check out [ArbDR](https://github.com/chaoyunwang/ArbDR).
* 📊 Paper benchmark predictions & evaluation files are available on [Baidu Cloud](https://pan.baidu.com/s/1tNYoC3yeM8dRJvEQzGTPWQ?pwd=j68u) (Access Code: `j68u`).
* 🎉 Accepted to **AAAI 2026** as an **Oral Presentation**! Clean training, inference, evaluation, project webpage, and hosted live inference code are now released.

## Overview

Document dewarping restores planar documents from camera-captured distorted photographs. Our core geometric insight is that a well-dewarped planar document aligns its feature lines (text lines, table borders, margins) with the horizontal and vertical coordinate axes—the **axis-aligned property**. We integrate this single principle across all three stages of our pipeline:

1. **Training — Axis-Aligned Geometric Constraint Loss ($\mathcal{L}_{\mathrm{AL}}$)**: Maps the predicted 2D unwarping grid into UV space via linear RBF interpolation and penalizes row-wise vertical dispersion and column-wise horizontal dispersion (`src/aadd/losses/axis_aligned.py`).
2. **Inference — Self-Contained Axis-Alignment Preprocessing (`AP`)**: Uses the network's own coarse 2D grid boundary to estimate the minimum-area rotated bounding box, rotates and crops with an expansion ratio (`margin_ratio`), and re-predicts for refined rectification (`src/aadd/inference/preprocessor.py`).
3. **Evaluation — Axis-Aligned Distortion (`AAD`)**: Measures gradient-weighted directional deviation of dense SIFT-flow along rows ($\mathrm{AAD}_H$) and columns ($\mathrm{AAD}_V$), providing clear geometric interpretability and improved robustness (`src/aadd/evaluation/metrics.py`, `eval/matlab/evalSd.m`).

## Repository Structure

```text
├── checkpoints/                  # Pretrained weights (aadd_full.pkl, aadd_wo_al.pkl, uvdoc_pretrained.pkl)
├── configs/                      # Training & benchmark inference YAML configs
├── docs/                         # Static project webpage (GitHub Pages: index.html, style.css, app.js, assets/)
├── eval/
│   ├── matlab/                   # Official MATLAB SIFT-flow + MS-SSIM/LD/AD/AAD scripts
│   └── ocr_lists/                # Official OCR sample lists (DocUNet 25/30)
├── examples/                     # Sample image pairs from DocUNet, DIR300, and UVDoc
├── scripts/                      # CLI entrypoints (demo, train, predict_benchmark, evaluate_benchmark, visualize_aad, aad_robustness)
├── src/aadd/                     # Installable Python package (`aadd`)
│   ├── models/                   # UVDocnet backbone & checkpoint loader
│   ├── losses/                   # RBF UV mapping, AxisAlignedLoss, AADDLoss
│   ├── data/                     # Doc3D, UVDoc, mixDataset, Albumentations augmentations
│   ├── inference/                # Bilinear unwarping & iterative AP dewarper
│   ├── training/                 # Training pipeline (single-GPU or Accelerate multi-GPU)
│   └── evaluation/               # Native C++ SIFT-flow wrapper, MS-SSIM/LD/AD/AAD, OCR, visualization
├── tests/                        # Unit tests
├── third_party/siftflow_cpp/     # Ce Liu's C++ SIFT-flow with C-ABI shims & build.sh
├── app.py                        # Hosted inference server (Project Page / + Gradio /demo + REST /api/*)
├── Dockerfile                    # Container build for Hugging Face Spaces / self-hosting
└── requirements_app.txt          # Web demo & API runtime dependencies
```

## Installation

```bash
conda create -n aadd python=3.10 -y
conda activate aadd

pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .

# Build native C++ SIFT-flow backend (Linux/macOS, requires g++)
bash third_party/siftflow_cpp/build.sh
```

> **Server / No-MATLAB Evaluation**: Building `third_party/siftflow_cpp` enables `--backend siftflow` to run Ce Liu's C++ SIFT-flow and MATLAB-equivalent `MS-SSIM`, `LD`, `AD`, and `AAD` natively on headless Linux servers with **no MATLAB installation required**. If MATLAB is installed on the server alongside `matlabengine`, `--backend matlab` is also supported using `eval/matlab/`.

For OCR evaluation (`CER` and `ED`), install Tesseract OCR (e.g., `conda install -c conda-forge tesseract -y` or `sudo apt install tesseract-ocr libtesseract-dev`).

To run an automated end-to-end verification (build C++ SIFT-flow, unit tests, 2-step training smoke test, single-image demo + AAD heatmap, and DocUNet/DIR300 evaluation) on a GPU server, run:

```bash
bash scripts/verify_server.sh
```

## Live Web Demo & Hosted Inference Server

- **Public Hugging Face Space (Zero-Install In-Browser ONNX + Project Page)**: https://huggingface.co/spaces/Chao-Yun/AADD (`https://chao-yun-aadd.static.hf.space`)
- **Pretrained Models on Hugging Face Hub (`.pkl` + `.onnx`)**: https://huggingface.co/Chao-Yun/AADD

To export the PyTorch checkpoints to ONNX (`aadd_full.onnx`, `aadd_wo_al.onnx`) and verify numerical parity:

```bash
python scripts/export_onnx.py --ckpt checkpoints/aadd_full.pkl --out outputs/onnx/aadd_full.onnx
```

Or launch your own GPU-backed unified FastAPI + Gradio server (serving the interactive project webpage at `/`, the Gradio studio at `/demo`, and REST endpoints `/api/health`, `/api/dewarp`, `/api/evaluate`):

```bash
pip install -r requirements_app.txt
python app.py --host 0.0.0.0 --port 7865
```

Example REST inference call:

```bash
curl -X POST -F "file=@examples/docunet/crop/1_1 copy.png" \
  -F "ap_margins=0.06" -F "model=full" -F "response_type=png" \
  http://127.0.0.1:7865/api/dewarp -o dewarped.png
```

For containerized deployment or Hugging Face Spaces (Docker SDK, exposes port `7860`):

```bash
docker build -t aadd-demo .
docker run --gpus all -p 7860:7860 aadd-demo
```

## Quickstart

### Single-Image / Folder Dewarping

```bash
python scripts/demo.py \
  --input "examples/docunet/crop/1_1 copy.png" \
  --output outputs/demo_docunet \
  --ckpt checkpoints/aadd_full.pkl \
  --ap-margins 0.06
```

- For tightly framed documents (e.g., DocUNet): `--ap-margins 0.06`
- For small-target / wide-background documents (e.g., DIR300): `--ap-margins 0.01 0.03`
- For synthetic UVDoc-like scenes: `--ap-margins 0.03`
- To disable axis-alignment preprocessing: `--no-ap`

### AAD Metric & Heatmap Visualization

```bash
python scripts/visualize_aad.py \
  --gt examples/docunet/scan/1.png \
  --pred outputs/demo_docunet/1_1.png \
  --output outputs/vis_1_1
```

## Pretrained Checkpoints

See [`checkpoints/README.md`](checkpoints/README.md) for SHA256 hashes and ablation mapping.

| File | Description |
| --- | --- |
| `checkpoints/aadd_full.pkl` | Full AADD model trained with $\mathcal{L}_{\mathrm{AL}}$ |
| `checkpoints/aadd_wo_al.pkl` | Ablation baseline trained without $\mathcal{L}_{\mathrm{AL}}$ |
| `checkpoints/uvdoc_pretrained.pkl` | UVDoc initialization checkpoint |

## Training

Prepare `Doc3D` and `UVDoc` datasets under `./data/doc3D` and `./data/UVDoc`, then run:

```bash
# Multi-GPU (Accelerate) matching paper config
accelerate launch scripts/train.py --config configs/train_aadd.yaml

# Single-GPU training
python scripts/train.py --config configs/train_aadd.yaml --no-accelerate
```

## Benchmark Reproduction

### 1. DocUNet (130 images, 1 AP pass with `margin_ratio=0.06`)

```bash
python scripts/predict_benchmark.py \
  --benchmark docunet \
  --dataset-path /path/to/DocUNet/Benchmark_dataset \
  --output-dir outputs/docunet_full \
  --ckpt checkpoints/aadd_full.pkl \
  --ap-margins 0.06

python scripts/evaluate_benchmark.py \
  --benchmark docunet \
  --dataset-path /path/to/DocUNet/Benchmark_dataset \
  --preds-dir outputs/docunet_full \
  --backend siftflow
```

### 2. DIR300 (300 images, 2 AP passes with `margin_ratio=[0.01, 0.03]`)

```bash
python scripts/predict_benchmark.py \
  --benchmark dir300 \
  --dataset-path /path/to/DIR300/Benchmark_dataset \
  --output-dir outputs/dir300_full \
  --ckpt checkpoints/aadd_full.pkl \
  --ap-margins 0.01 0.03

python scripts/evaluate_benchmark.py \
  --benchmark dir300 \
  --dataset-path /path/to/DIR300/Benchmark_dataset \
  --preds-dir outputs/dir300_full \
  --backend siftflow
```

### 3. UVDoc Benchmark (50 images, 1 AP pass with `margin_ratio=0.03`)

```bash
python scripts/predict_benchmark.py \
  --benchmark uvdoc \
  --dataset-path /path/to/UVDoc/Benchmark_dataset \
  --output-dir outputs/uvdoc_full \
  --ckpt checkpoints/aadd_full.pkl \
  --ap-margins 0.03

python scripts/evaluate_benchmark.py \
  --benchmark uvdoc \
  --dataset-path /path/to/UVDoc/Benchmark_dataset \
  --preds-dir outputs/uvdoc_full \
  --backend siftflow
```

Add `--run-ocr` to `evaluate_benchmark.py` when `tesseract` is available. By default, `--backend siftflow` executes Ce Liu's compiled C++ SIFT-flow alongside MATLAB-equivalent `MS-SSIM`, `LD`, `AD`, and `AAD` computations natively on Linux servers without requiring a MATLAB installation; pass `--backend matlab` to invoke the reference `.m` scripts in `eval/matlab/` when MATLAB for Linux and `matlabengine` are installed.

## Paper Quantitative Results (Table 1 & Table S1)

| Method | DocUNet MS↑ | LD↓ | AD↓ | AAD↓ | ED↓ | CER↓ | DIR300 MS↑ | LD↓ | AD↓ | AAD↓ | ED↓ | CER↓ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| UVDoc (SIGGRAPH Asia 2023) | **0.545** | 6.827 | 0.316 | 0.125 | 754.2 | 0.193 | 0.621 | 7.730 | 0.219 | 0.101 | 614.0 | 0.237 |
| Ours (Baseline, w/o AL, AP) | 0.538 | 6.897 | 0.322 | 0.124 | 638.1 | 0.167 | 0.615 | 7.691 | 0.215 | 0.100 | 633.0 | 0.243 |
| Ours (+ AL only) | 0.549 | 6.566 | 0.291 | 0.105 | 718.0 | 0.183 | 0.629 | 7.880 | 0.176 | 0.076 | 498.9 | 0.206 |
| Ours (+ AP only) | 0.536 | 6.767 | 0.308 | 0.120 | 628.5 | 0.165 | 0.694 | 4.303 | 0.152 | 0.069 | 541.6 | 0.153 |
| **Ours (Full, AL+AP)** | 0.543 | **6.249** | **0.278** | **0.099** | **603.1** | **0.150** | **0.702** | **4.261** | **0.131** | **0.057** | **405.8** | **0.132** |

## Citation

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

## License

This project is released under the MIT License (see [LICENSE](LICENSE)). Portions of the network architecture, data loaders, and evaluation harness build upon [UVDoc](https://github.com/tanguymagne/UVDoc) and Ce Liu's [SIFT-flow](https://people.csail.mit.edu/celiu/SIFTflow/).
