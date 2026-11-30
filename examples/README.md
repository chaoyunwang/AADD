# Example Benchmark Samples

This folder provides small representative sample pairs from the three benchmarks evaluated in the paper so you can test inference, AAD metric computation, and AAD heatmap visualization without downloading full datasets.

## Contents

- `docunet/` (DocUNet benchmark samples)
  - `crop/`: `1_1 copy.png`, `24_1 copy.png`
  - `scan/`: `1.png`, `24.png`
- `dir300/` (DIR300 benchmark samples)
  - `dist/`: `1.png`, `5.png`
  - `gt/`: `1.png`, `5.png`
- `uvdoc/` (UVDoc benchmark samples)
  - `img/`: `00000.png`, `00001.png`
  - `warped_textures/`: `00000.png`, `00001.png`
  - `texture_sample/`: `00000.png`, `00001.png`

## Quick Usage

```bash
python scripts/demo.py --input "examples/docunet/crop/1_1 copy.png" --output outputs/demo_docunet --ap-margins 0.06
python scripts/visualize_aad.py --gt "examples/docunet/scan/1.png" --pred "outputs/demo_docunet/1_1.png" --output outputs/vis_1_1
```
