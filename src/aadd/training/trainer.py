"""Training loop for Axis-Aligned Document Dewarping (AADD)."""

from __future__ import annotations

import gc
import os
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from aadd.config import IMG_SIZE
from aadd.data import UVDocDataset, doc3DDataset, mixDataset
from aadd.inference.unwarp import bilinear_unwarping
from aadd.losses import AADDLoss
from aadd.models import UVDocnet

try:
    from accelerate import Accelerator
except ImportError:  # pragma: no cover - optional dependency
    Accelerator = None


def build_dataloaders(cfg: Dict[str, Any]):
    """Build training and optional validation dataloaders from config."""
    data_to_use = cfg.get("data_to_use", "both").lower()
    batch_size = int(cfg.get("batch_size", 72))
    num_workers = int(cfg.get("num_workers", 6))
    app_aug = cfg.get("appearance_augmentation", ["visual", "noise", "color", "blur", "shadow"])
    geo_aug = cfg.get("geometric_augmentations_uvdoc", ["rotate", "perspective"])

    t_doc3d = None
    t_uvdoc = None
    if data_to_use in ("both", "doc3d"):
        t_doc3d = doc3DDataset(
            data_path=cfg["data_path_doc3d"],
            split="train",
            appearance_augmentation=app_aug,
        )
    if data_to_use in ("both", "uvdoc"):
        t_uvdoc = UVDocDataset(
            data_path=cfg["data_path_uvdoc"],
            appearance_augmentation=app_aug,
            geometric_augmentations=geo_aug,
        )

    if data_to_use == "both":
        train_ds = mixDataset(t_doc3d, t_uvdoc)
    elif data_to_use == "doc3d":
        train_ds = t_doc3d
    elif data_to_use == "uvdoc":
        train_ds = t_uvdoc
    else:
        raise ValueError(f"Unsupported data_to_use={data_to_use!r}; expected 'both', 'doc3d', or 'uvdoc'.")

    trainloader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        pin_memory=torch.cuda.is_available(),
    )

    valloader = None
    val_doc3d_path = cfg.get("data_path_doc3d")
    if data_to_use in ("both", "doc3d") and val_doc3d_path and os.path.isfile(os.path.join(val_doc3d_path, "valdoc3D.txt")):
        v_doc3d = doc3DDataset(data_path=val_doc3d_path, split="val", appearance_augmentation=[])
        valloader = torch.utils.data.DataLoader(
            v_doc3d,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False,
            pin_memory=torch.cuda.is_available(),
        )
    return trainloader, valloader


def _unwrap_state_dict(model: torch.nn.Module) -> OrderedDict:
    raw = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
    clean = OrderedDict()
    for k, v in raw.items():
        clean[k[7:] if k.startswith("module.") else k] = v.cpu()
    return clean


def train(cfg: Dict[str, Any]) -> Path:
    """Run AADD training according to ``cfg`` and return the output directory."""
    use_accelerate = bool(cfg.get("use_accelerate", False)) and Accelerator is not None
    accelerator = Accelerator() if use_accelerate else None
    device = accelerator.device if accelerator is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    is_main = accelerator.is_main_process if accelerator is not None else True

    trainloader, valloader = build_dataloaders(cfg)

    net = UVDocnet(num_filter=32, kernel_size=5)
    resume_path: Optional[str] = cfg.get("resume")
    if resume_path and os.path.isfile(resume_path):
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        sd = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
        clean_sd = OrderedDict((k[7:] if k.startswith("module.") else k, v) for k, v in sd.items())
        net.load_state_dict(clean_sd)
        if is_main:
            print(f"Loaded initial weights from {resume_path}")

    lr = float(cfg.get("lr", 1e-5))
    opt_name = str(cfg.get("optimizer", "adamw")).lower()
    if opt_name == "adamw":
        optimizer = torch.optim.AdamW(net.parameters(), lr=lr, betas=(0.9, 0.999))
    elif opt_name == "adam":
        optimizer = torch.optim.Adam(net.parameters(), lr=lr, betas=(0.9, 0.999))
    else:
        raise ValueError(f"Unsupported optimizer {opt_name!r}")

    epochs = int(cfg.get("epochs", 30))
    n_epochs_const = int(cfg.get("n_epochs_const", 0))
    n_epochs_decay = int(cfg.get("n_epochs_decay", epochs))

    def lr_lambda(ep: int) -> float:
        return max(0.0, 1.0 - max(0, ep - n_epochs_const) / float(max(1, n_epochs_decay)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    if accelerator is not None:
        net, optimizer, trainloader = accelerator.prepare(net, optimizer, trainloader)
        if valloader is not None:
            valloader = accelerator.prepare(valloader)
    else:
        net.to(device)

    loss_cfg = cfg.get("loss", {})
    criterion = AADDLoss(
        alpha=float(loss_cfg.get("alpha", 1.0)),
        beta=float(loss_cfg.get("beta", 1.0)),
        gamma=float(loss_cfg.get("gamma", 0.2)),
        lambda_ssim=float(loss_cfg.get("lambda_ssim", 0.05)),
        edge_weight=float(loss_cfg.get("edge_weight", 0.0)),
        recon_weight=float(loss_cfg.get("recon_weight", 0.0)),
        al_mode=str(loss_cfg.get("al_mode", "std")),
        use_torchrbf=bool(loss_cfg.get("use_torchrbf", True)),
    ).to(device)
    criterion_mse = torch.nn.MSELoss()

    logdir = Path(cfg.get("logdir", "outputs/train"))
    if is_main:
        logdir.mkdir(parents=True, exist_ok=True)
    log_file = logdir / "train_log.txt"

    data_to_use = cfg.get("data_to_use", "both").lower()
    max_steps = cfg.get("max_steps")
    global_step = 0
    best_val_mse = float("inf")

    for epoch in range(epochs):
        net.train()
        train_mse_sum = 0.0
        loss_count = 0

        for batch in trainloader:
            if data_to_use == "both":
                sub_batches = [batch[0], batch[1]]
            else:
                sub_batches = [batch]

            for imgs_, unwarped_gt_, grid2d_gt_, grid3d_gt_ in sub_batches:
                imgs = imgs_.to(device, non_blocking=True)
                unwarped_gt = unwarped_gt_.to(device, non_blocking=True)
                grid2d_gt = grid2d_gt_.to(device, non_blocking=True)
                grid3d_gt = grid3d_gt_.to(device, non_blocking=True)

                grid2d_pred, grid3d_pred = net(imgs)
                unwarped_pred = bilinear_unwarping(imgs, grid2d_pred, IMG_SIZE)

                total_loss, loss_items = criterion(
                    grid2d_pred,
                    grid2d_gt,
                    grid3d_pred,
                    grid3d_gt,
                    unwarped_pred,
                    unwarped_gt,
                )

                optimizer.zero_grad(set_to_none=True)
                if accelerator is not None:
                    accelerator.backward(total_loss)
                else:
                    total_loss.backward()
                optimizer.step()

                with torch.no_grad():
                    train_mse_sum += float(criterion_mse(unwarped_pred, unwarped_gt).item())
                    loss_count += 1

                global_step += 1
                if is_main and (global_step % int(cfg.get("log_every", 10)) == 0 or max_steps is not None):
                    print(
                        f"epoch={epoch + 1} step={global_step} "
                        f"total={loss_items['total']:.5f} l2d={loss_items['l2d']:.5f} "
                        f"l3d={loss_items['l3d']:.5f} lal={loss_items['lal']:.5f} "
                        f"lssim={loss_items['lssim']:.5f}",
                        flush=True,
                    )

                if max_steps is not None and global_step >= int(max_steps):
                    break

            if max_steps is not None and global_step >= int(max_steps):
                break

        scheduler.step()
        avg_train_mse = train_mse_sum / max(1, loss_count)

        val_mse = 0.0
        if valloader is not None and max_steps is None:
            net.eval()
            val_sum = 0.0
            val_cnt = 0
            with torch.no_grad():
                for imgs_v_, unwarped_v_, _, _ in valloader:
                    imgs_v = imgs_v_.to(device, non_blocking=True)
                    unwarped_v = unwarped_v_.to(device, non_blocking=True)
                    g2d_v, _ = net(imgs_v)
                    u_v = bilinear_unwarping(imgs_v, g2d_v, IMG_SIZE)
                    val_sum += float(criterion_mse(u_v, unwarped_v).item())
                    val_cnt += 1
            val_mse = val_sum / max(1, val_cnt)

        if is_main:
            curr_lr = optimizer.param_groups[0]["lr"]
            with log_file.open("a", encoding="utf-8") as f:
                f.write(
                    f"Epoch {epoch + 1} LRate: {curr_lr:.7f} "
                    f"TrainMSE: {avg_train_mse:.5f} ValMSE: {val_mse:.5f}\n"
                )
            ckpt_state = {
                "epoch": epoch + 1,
                "model_state": _unwrap_state_dict(net),
                "optimizer_state": optimizer.state_dict(),
            }
            ckpt_path = logdir / f"ep_{epoch + 1}_{val_mse:.5f}_{avg_train_mse:.5f}_model.pkl"
            torch.save(ckpt_state, ckpt_path)
            if valloader is not None and val_mse < best_val_mse:
                best_val_mse = val_mse
                torch.save(ckpt_state, logdir / "best_model.pkl")

        gc.collect()
        if max_steps is not None and global_step >= int(max_steps):
            break

    return logdir
