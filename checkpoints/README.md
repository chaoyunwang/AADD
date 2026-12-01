# Pretrained Checkpoints

This directory stores the pretrained PyTorch weights for **Axis-Aligned Document Dewarping (AADD)** (AAAI 2026 Oral). All checkpoints are also mirrored on Hugging Face at [Chao-Yun/AADD](https://huggingface.co/Chao-Yun/AADD) alongside exported ONNX models.

## Architecture

- **Network**: `UVDocnet` (`src/aadd/models/uvdocnet.py`), `num_filter=32`, `kernel_size=5`
- **Input**: RGB image resized to `(488, 712)` (`W x H = 488 x 712`, tensor shape `(B, 3, 712, 488)`)
- **Output**:
  - `grid2D`: `(B, 2, 45, 31)` normalized backward mapping coordinates in `[-1, 1]`
  - `grid3D`: `(B, 3, 45, 31)` normalized 3D grid mesh coordinates
- **Parameters**: `8,003,463`

## Checkpoint Inventory (PyTorch & ONNX)

To keep the repository lightweight and self-contained, `aadd_full.pkl` and `aadd_wo_al.pkl` contain weights-only state dicts (`model_state`, `epoch`, `source`) with `optimizer_state` and DDP `module.` prefixes stripped (tensor values verified bit-exact against the original checkpoints).

| File | Role | Location | Size (bytes) | SHA256 |
| --- | --- | --- | ---: | --- |
| `aadd_full.pkl` | Full AADD model trained with $\mathcal{L}_{\mathrm{AL}}$ (epoch 20) | Git (`checkpoints/`) & [HF Hub](https://huggingface.co/Chao-Yun/AADD/resolve/main/aadd_full.pkl) | 32,140,063 | `4c1370302f312c2e7aea1c64186781e0629b0c1e44c4ba2ee3fce907f7cba60e` |
| `aadd_wo_al.pkl` | Ablation baseline without $\mathcal{L}_{\mathrm{AL}}$ (epoch 11) | Git (`checkpoints/`) & [HF Hub](https://huggingface.co/Chao-Yun/AADD/resolve/main/aadd_wo_al.pkl) | 32,140,127 | `977b4c4bf6119cd90217f1f1ab07123d8cb2a022fd526b580e2e45801ee6f4ff` |
| `uvdoc_pretrained.pkl` | Official UVDoc initialization checkpoint | Git (`checkpoints/`) & [HF Hub](https://huggingface.co/Chao-Yun/AADD/resolve/main/uvdoc_pretrained.pkl) | 32,158,393 | `7e90861b8a516eb4bc51f84bd889cb77275743d2d1d3ca8091951ec9f2b7da23` |
| `aadd_full.onnx` | 2D-grid ONNX export of `aadd_full.pkl` (`max_abs_diff=2.98e-7`) | [HF Hub](https://huggingface.co/Chao-Yun/AADD/resolve/main/aadd_full.onnx) | 31,601,651 | `4147438c382a5a97199dfb54e9fa4782d903c0f3840899a06c49ae001946ec1e` |
| `aadd_wo_al.onnx` | 2D-grid ONNX export of `aadd_wo_al.pkl` (`max_abs_diff=2.98e-7`) | [HF Hub](https://huggingface.co/Chao-Yun/AADD/resolve/main/aadd_wo_al.onnx) | 31,601,651 | `354e0f82239a151ff4e7c8a3a94e36bea81426a0afc1595335e88d5a6af3914d` |

Original source checkpoint hashes before optimizer stripping:
- `aadd_full.pkl` ← `ep_20_0.00000_0.00310_best_model.pkl` (`aec85d4789b61550bad4a923d575045598395d18b3f6738114a4a9517dda4627`)
- `aadd_wo_al.pkl` ← `withnot_SL_ep_11_0.00000_0.00317_best_model.pkl` (`b32b40fbbea085f9da3da923509cf642549ed5cb64b52cda4ae106364ffc4fad`)

## Verify or Download Checkpoints

```bash
# Verify the bundled .pkl files in checkpoints/
python scripts/download_models.py --verify-only

# Download exported ONNX weights (or all 5 checkpoints) from Hugging Face
python scripts/download_models.py --files onnx
python scripts/download_models.py --files all --mirror   # if using hf-mirror.com
```

## Ablation Mapping (Paper Table 1 & Table S1)

| Setting | Checkpoint | Axis-Alignment Preprocessing (`ap_margins`) |
| --- | --- | --- |
| Ours (Baseline, w/o AL, AP) | `checkpoints/aadd_wo_al.pkl` | `[]` (`--no-ap`) |
| Ours (+ AL only) | `checkpoints/aadd_full.pkl` | `[]` (`--no-ap`) |
| Ours (+ AP only) | `checkpoints/aadd_wo_al.pkl` | DocUNet `[0.06]`, DIR300 `[0.01, 0.03]`, UVDoc `[0.03]` |
| Ours (Full, AL+AP) | `checkpoints/aadd_full.pkl` | DocUNet `[0.06]`, DIR300 `[0.01, 0.03]`, UVDoc `[0.03]` |
