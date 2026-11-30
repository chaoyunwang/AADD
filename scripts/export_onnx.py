"""Export trained AADD UVDocnet weights to ONNX (2D grid head) and verify numerical parity."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

from aadd.config import IMG_SIZE, imread_bgr
from aadd.models import load_model


class Grid2DOnlyWrapper(nn.Module):
    """Thin wrapper around UVDocnet returning only the 2D backward unwarping grid."""

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.net = net

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        grid_2d, _ = self.net(image)
        return grid_2d


def export_checkpoint_to_onnx(
    ckpt_path: Path,
    onnx_path: Path,
    verify_image: Path,
    opset: int = 17,
) -> float:
    """Export ``ckpt_path`` to ``onnx_path`` and return max absolute diff vs PyTorch."""
    import onnxruntime as ort

    net = load_model(ckpt_path, device="cpu").eval()
    wrapper = Grid2DOnlyWrapper(net).eval()

    img_bgr = imread_bgr(verify_image)
    if img_bgr is None:
        raise FileNotFoundError(f"Verification image not found: {verify_image}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    resized = cv2.resize(img_rgb, IMG_SIZE)
    inp_np = resized.transpose(2, 0, 1)[None, ...].astype(np.float32)
    inp_t = torch.from_numpy(inp_np)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        pt_out = wrapper(inp_t).cpu().numpy()
        torch.onnx.export(
            wrapper,
            inp_t,
            str(onnx_path),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=["image"],
            output_names=["grid_2d"],
        )

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["grid_2d"], {"image": inp_np})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    if max_diff >= 1e-4:
        raise RuntimeError(f"ONNX numerical parity check failed: max_abs_diff={max_diff:.6e}")
    return max_diff


def main() -> None:
    parser = argparse.ArgumentParser(description="Export AADD checkpoint to 2D-grid ONNX.")
    parser.add_argument("--ckpt", required=True, help="Input .pkl checkpoint path.")
    parser.add_argument("--out", required=True, help="Output .onnx file path.")
    parser.add_argument(
        "--verify-image",
        default="examples/docunet/crop/1_1 copy.png",
        help="Image path used to verify PyTorch vs ONNX Runtime parity.",
    )
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version.")
    args = parser.parse_args()

    out_p = Path(args.out)
    max_diff = export_checkpoint_to_onnx(
        Path(args.ckpt),
        out_p,
        Path(args.verify_image),
        opset=args.opset,
    )
    size_mb = out_p.stat().st_size / (1024.0 * 1024.0)
    print(f"Exported {out_p} ({size_mb:.2f} MB) | max_abs_diff={max_diff:.6e}")


if __name__ == "__main__":
    main()
