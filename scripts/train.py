"""CLI training entry point for AADD."""

from __future__ import annotations

import argparse

from aadd.config import load_config
from aadd.training import train


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Axis-Aligned Document Dewarping (AADD).")
    parser.add_argument("--config", default="configs/train_aadd.yaml", help="Path to YAML training config.")
    parser.add_argument("--data-to-use", choices=["both", "doc3d", "uvdoc"], default=None)
    parser.add_argument("--data-path-doc3d", default=None)
    parser.add_argument("--data-path-uvdoc", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--logdir", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--gamma", type=float, default=None, help="Override Axis-Aligned Loss weight (use 0.0 for w/o AL).")
    parser.add_argument("--max-steps", type=int, default=None, help="Stop early after N optimizer steps.")
    parser.add_argument("--no-accelerate", action="store_true", help="Disable HuggingFace Accelerate.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.gamma is not None:
        cfg.setdefault("loss", {})["gamma"] = args.gamma
    if args.data_to_use is not None:
        cfg["data_to_use"] = args.data_to_use
    if args.data_path_doc3d is not None:
        cfg["data_path_doc3d"] = args.data_path_doc3d
    if args.data_path_uvdoc is not None:
        cfg["data_path_uvdoc"] = args.data_path_uvdoc
    if args.resume is not None:
        cfg["resume"] = args.resume
    if args.logdir is not None:
        cfg["logdir"] = args.logdir
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    if args.num_workers is not None:
        cfg["num_workers"] = args.num_workers
    if args.lr is not None:
        cfg["lr"] = args.lr
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.max_steps is not None:
        cfg["max_steps"] = args.max_steps
    if args.no_accelerate:
        cfg["use_accelerate"] = False

    out_dir = train(cfg)
    print(f"Training finished. Artifacts saved in {out_dir}")


if __name__ == "__main__":
    main()
