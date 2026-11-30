# Pretrained Checkpoints

This directory stores the pretrained PyTorch weights for **Axis-Aligned Document Dewarping (AADD)** (AAAI 2026).

## Architecture

- **Network**: `UVDocnet` (`src/aadd/models/uvdocnet.py`), `num_filter=32`, `kernel_size=5`
- **Input**: RGB image resized to `(488, 712)` (`W x H = 488 x 712`, tensor shape `(B, 3, 712, 488)`)
- **Output**:
  - `grid2D`: `(B, 2, 45, 31)` normalized backward mapping coordinates in `[-1, 1]`
  - `grid3D`: `(B, 3, 45, 31)` normalized 3D grid mesh coordinates
- **Parameters**: `8,003,463`

## Checkpoint Inventory

To keep the repository lightweight and self-contained, `aadd_full.pkl` and `aadd_wo_al.pkl` contain weights-only state dicts (`model_state`, `epoch`, `source`) with `optimizer_state` and DDP `module.` prefixes stripped (tensor values verified bit-exact against the original checkpoints).

| File | Role | Epoch | Original Source | Size (bytes) | SHA256 | Original Source SHA256 |
| --- | --- | ---: | --- | ---: | --- | --- |
| `aadd_full.pkl` | Full AADD model (with AL) | 20 | `ep_20_0.00000_0.00310_best_model.pkl` | 32,140,063 | `4c1370302f312c2e7aea1c64186781e0629b0c1e44c4ba2ee3fce907f7cba60e` | `aec85d4789b61550bad4a923d575045598395d18b3f6738114a4a9517dda4627` |
| `aadd_wo_al.pkl` | Ablation baseline (w/o AL) | 11 | `withnot_SL_ep_11_0.00000_0.00317_best_model.pkl` | 32,140,127 | `977b4c4bf6119cd90217f1f1ab07123d8cb2a022fd526b580e2e45801ee6f4ff` | `b32b40fbbea085f9da3da923509cf642549ed5cb64b52cda4ae106364ffc4fad` |
| `uvdoc_pretrained.pkl` | Official UVDoc initialization | — | `UVDoc-main/model/best_model.pkl` | 32,158,393 | `7e90861b8a516eb4bc51f84bd889cb77275743d2d1d3ca8091951ec9f2b7da23` | `7e90861b8a516eb4bc51f84bd889cb77275743d2d1d3ca8091951ec9f2b7da23` |

## Ablation Mapping (Paper Table 1 & Table S1)

| Setting | Checkpoint | Axis-Alignment Preprocessing (`ap_margins`) |
| --- | --- | --- |
| Ours (Baseline, w/o AL, AP) | `checkpoints/aadd_wo_al.pkl` | `[]` (`--no-ap`) |
| Ours (+ AL only) | `checkpoints/aadd_full.pkl` | `[]` (`--no-ap`) |
| Ours (+ AP only) | `checkpoints/aadd_wo_al.pkl` | DocUNet `[0.06]`, DIR300 `[0.01, 0.03]`, UVDoc `[0.03]` |
| Ours (Full, AL+AP) | `checkpoints/aadd_full.pkl` | DocUNet `[0.06]`, DIR300 `[0.01, 0.03]`, UVDoc `[0.03]` |
