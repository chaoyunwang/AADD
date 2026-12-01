"""Download and SHA256-verify released AADD PyTorch and ONNX checkpoints from Hugging Face."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path
from typing import Dict, List

DEFAULT_REPO = "Chao-Yun/AADD"
DEFAULT_ENDPOINT = "https://huggingface.co"
HF_MIRROR_ENDPOINT = "https://hf-mirror.com"

MODEL_REGISTRY: Dict[str, Dict[str, object]] = {
    "aadd_full.pkl": {
        "group": "pytorch",
        "size": 32140063,
        "sha256": "4c1370302f312c2e7aea1c64186781e0629b0c1e44c4ba2ee3fce907f7cba60e",
        "description": "Full AADD model trained with Axis-Aligned Loss (AL)",
    },
    "aadd_wo_al.pkl": {
        "group": "pytorch",
        "size": 32140127,
        "sha256": "977b4c4bf6119cd90217f1f1ab07123d8cb2a022fd526b580e2e45801ee6f4ff",
        "description": "Ablation baseline trained without Axis-Aligned Loss (w/o AL)",
    },
    "uvdoc_pretrained.pkl": {
        "group": "pytorch",
        "size": 32158393,
        "sha256": "7e90861b8a516eb4bc51f84bd889cb77275743d2d1d3ca8091951ec9f2b7da23",
        "description": "Official UVDoc initialization checkpoint",
    },
    "aadd_full.onnx": {
        "group": "onnx",
        "size": 31601651,
        "sha256": "4147438c382a5a97199dfb54e9fa4782d903c0f3840899a06c49ae001946ec1e",
        "description": "2D unwarping grid ONNX export of aadd_full.pkl (Opset 17)",
    },
    "aadd_wo_al.onnx": {
        "group": "onnx",
        "size": 31601651,
        "sha256": "354e0f82239a151ff4e7c8a3a94e36bea81426a0afc1595335e88d5a6af3914d",
        "description": "2D unwarping grid ONNX export of aadd_wo_al.pkl (Opset 17)",
    },
}


def compute_sha256(path: Path) -> str:
    """Compute hex SHA256 digest for a local file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_targets(selection: List[str]) -> List[str]:
    """Expand group aliases (``pytorch``, ``onnx``, ``all``) into concrete filenames."""
    targets: List[str] = []
    for item in selection:
        if item == "all":
            for k in MODEL_REGISTRY:
                if k not in targets:
                    targets.append(k)
        elif item in ("pytorch", "onnx"):
            for k, meta in MODEL_REGISTRY.items():
                if meta["group"] == item and k not in targets:
                    targets.append(k)
        elif item in MODEL_REGISTRY:
            if item not in targets:
                targets.append(item)
        else:
            raise KeyError(f"Unknown model or group {item!r}. Valid options: all, pytorch, onnx, {', '.join(MODEL_REGISTRY)}")
    return targets


def download_file(url: str, dest: Path) -> None:
    """Stream download ``url`` to ``dest`` atomically via a temporary file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "aadd-downloader/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    tmp_path.replace(dest)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and SHA256-verify AADD checkpoints from Hugging Face.")
    parser.add_argument(
        "--files",
        nargs="+",
        default=["pytorch"],
        help="Target group(s) or filenames: pytorch (default), onnx, all, or specific filenames.",
    )
    parser.add_argument("--output-dir", default="checkpoints", help="Destination directory (default: checkpoints).")
    parser.add_argument("--repo-id", default=DEFAULT_REPO, help="Hugging Face model repository ID.")
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help="Hugging Face Hub base URL.")
    parser.add_argument("--mirror", action="store_true", help=f"Use {HF_MIRROR_ENDPOINT} mirror.")
    parser.add_argument("--verify-only", action="store_true", help="Only verify already-present files without downloading.")
    parser.add_argument("--force", action="store_true", help="Re-download even if local SHA256 already matches.")
    args = parser.parse_args()

    endpoint = HF_MIRROR_ENDPOINT if args.mirror else args.endpoint.rstrip("/")
    out_dir = Path(args.output_dir)
    targets = resolve_targets(args.files)

    failures = 0
    for fname in targets:
        meta = MODEL_REGISTRY[fname]
        expected_sha = str(meta["sha256"])
        dest = out_dir / fname

        if dest.is_file() and not args.force:
            actual_sha = compute_sha256(dest)
            if actual_sha == expected_sha:
                print(f"[OK]   {dest} (SHA256 verified: {actual_sha[:12]}...)")
                continue
            if args.verify_only:
                print(f"[FAIL] {dest} SHA256 mismatch: expected {expected_sha}, got {actual_sha}")
                failures += 1
                continue
            print(f"[WARN] {dest} SHA256 mismatch; re-downloading...")

        if args.verify_only:
            print(f"[MISS] {dest} not found")
            failures += 1
            continue

        url = f"{endpoint}/{args.repo_id}/resolve/main/{fname}"
        print(f"[GET]  {url} -> {dest}")
        download_file(url, dest)
        actual_sha = compute_sha256(dest)
        if actual_sha != expected_sha:
            print(f"[FAIL] {dest} SHA256 mismatch after download: expected {expected_sha}, got {actual_sha}")
            failures += 1
        else:
            size_mb = dest.stat().st_size / (1024.0 * 1024.0)
            print(f"[OK]   {dest} ({size_mb:.2f} MB, SHA256 verified: {actual_sha[:12]}...)")

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
