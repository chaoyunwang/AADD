#!/usr/bin/env bash
set -euo pipefail

# End-to-end verification script for the SSH server (/home/cy/AADD).
# Assumes conda env `aadd` is activated and datasets exist under /home/cy/Benchmark and /home/cy/hqx/datasets.

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"

if [ -z "${CUDA_VISIBLE_DEVICES:-}" ] && command -v nvidia-smi >/dev/null 2>&1; then
  BEST_GPU="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -n1 | cut -d, -f1 | tr -d ' ')"
  if [ -n "${BEST_GPU}" ]; then
    export CUDA_VISIBLE_DEVICES="${BEST_GPU}"
    echo "Selected GPU ${CUDA_VISIBLE_DEVICES} with highest free VRAM."
  fi
fi

OCR_FLAG=""
if command -v tesseract >/dev/null 2>&1; then
  OCR_FLAG="--run-ocr"
fi

echo "=== 1. Build native C++ SIFT-flow ==="
bash third_party/siftflow_cpp/build.sh

echo "=== 2. Run unit tests ==="
pytest tests/ -v

echo "=== 3. Training smoke test on UVDoc_final (2 steps) ==="
python scripts/train.py \
  --data-to-use uvdoc \
  --data-path-uvdoc /home/cy/hqx/datasets/UVDoc_final \
  --batch-size 2 \
  --num-workers 2 \
  --max-steps 2 \
  --no-accelerate \
  --logdir outputs/smoke_train \
  --resume checkpoints/uvdoc_pretrained.pkl

echo "=== 4. Single-image demo + AAD heatmap visualization ==="
python scripts/demo.py \
  --input "examples/docunet/crop/1_1 copy.png" \
  --output outputs/smoke_demo \
  --ap-margins 0.06
python scripts/visualize_aad.py \
  --gt examples/docunet/scan/1.png \
  --pred outputs/smoke_demo/1_1.png \
  --output outputs/smoke_vis

echo "=== 5. DocUNet benchmark verification (Full AL+AP) ==="
python scripts/predict_benchmark.py \
  --benchmark docunet \
  --dataset-path /home/cy/Benchmark/DocUNet/Benchmark_dataset \
  --output-dir outputs/verify/docunet_full \
  --ckpt checkpoints/aadd_full.pkl \
  --ap-margins 0.06
python scripts/evaluate_benchmark.py \
  --benchmark docunet \
  --dataset-path /home/cy/Benchmark/DocUNet/Benchmark_dataset \
  --preds-dir outputs/verify/docunet_full \
  --backend siftflow \
  --num-workers 8 ${OCR_FLAG}

echo "=== 6. DIR300 benchmark verification (Full AL+AP) ==="
python scripts/predict_benchmark.py \
  --benchmark dir300 \
  --dataset-path /home/cy/Benchmark/DIR300/Benchmark_dataset \
  --output-dir outputs/verify/dir300_full \
  --ckpt checkpoints/aadd_full.pkl \
  --ap-margins 0.01 0.03
python scripts/evaluate_benchmark.py \
  --benchmark dir300 \
  --dataset-path /home/cy/Benchmark/DIR300/Benchmark_dataset \
  --preds-dir outputs/verify/dir300_full \
  --backend siftflow \
  --num-workers 8 ${OCR_FLAG}

echo "=== Verification complete ==="
