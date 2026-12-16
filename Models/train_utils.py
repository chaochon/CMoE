import os
import random
import numpy as np
import torch
import torch.nn as nn

import Models.misc as utils


def ensure_trailing_slash(path: str) -> str:
    """Return path with a single trailing OS separator (required by existing dataset loaders)."""
    return os.path.join(path, "")


def unwrap_model(model: nn.Module) -> nn.Module:
    """Return the underlying module for both single-GPU and DDP-wrapped models."""
    return model.module if hasattr(model, "module") else model


def resolve_device(opt, cfg) -> torch.device:
    """Resolve training device with automatic CPU fallback when CUDA is unavailable."""
    if getattr(cfg.TRAIN, "distributed", False):
        return torch.device(f"cuda:{cfg.TRAIN.gpu}")
    if opt.device == "cpu":
        return torch.device("cpu")
    if opt.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is not available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_save(obj, path: str) -> None:
    """Atomically save a PyTorch checkpoint so disconnects never leave partial files."""
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def save_training_checkpoint(
    save_path: str,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    lr_scheduler,
    scaler,
    best_mae: float,
    best_epoch: int,
    step: int,
    filename: str = "latest.pth",
) -> None:
    if not utils.is_main_process():
        return
    state = {
        "epoch": epoch,
        "step": step,
        "best_mae": best_mae,
        "best_epoch": best_epoch,
        "model": unwrap_model(model).state_dict(),
        "optimizer": optimizer.state_dict(),
        "lr_scheduler": lr_scheduler.state_dict() if lr_scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None and scaler.is_enabled() else None,
    }
    atomic_save(state, os.path.join(save_path, filename))


def load_training_checkpoint(
    resume_path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    lr_scheduler,
    scaler,
):
    """Load full checkpoint for resuming training. Returns (start_epoch, best_mae, best_epoch, step)."""
    if not os.path.isfile(resume_path):
        raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
    ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt:
        state_dict = ckpt["model"]
        cleaned = {
            (k[len("module.") :] if k.startswith("module.") else k): v
            for k, v in state_dict.items()
        }
        unwrap_model(model).load_state_dict(cleaned, strict=True)
        if "optimizer" in ckpt and ckpt["optimizer"] is not None:
            optimizer.load_state_dict(ckpt["optimizer"])
        if lr_scheduler is not None and ckpt.get("lr_scheduler") is not None:
            lr_scheduler.load_state_dict(ckpt["lr_scheduler"])
        if scaler is not None and scaler.is_enabled() and ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_mae = float(ckpt.get("best_mae", 1.0))
        best_epoch = int(ckpt.get("best_epoch", 0))
        step = int(ckpt.get("step", 0))
        print(
            f"Resumed full checkpoint from {resume_path} "
            f"(next epoch={start_epoch}, best_mae={best_mae:.4f} @ epoch {best_epoch})"
        )
        return start_epoch, best_mae, best_epoch, step

    # Fallback: weights-only state_dict
    cleaned = {
        (k[len("module.") :] if k.startswith("module.") else k): v
        for k, v in ckpt.items()
    }
    unwrap_model(model).load_state_dict(cleaned, strict=True)
    print(f"Loaded weights-only checkpoint from {resume_path} (starting at epoch 1)")
    return 1, 1.0, 0, 0


def make_grad_scaler(use_amp: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=use_amp)
    return torch.cuda.amp.GradScaler(enabled=use_amp)


from contextlib import nullcontext


def autocast_ctx(device: torch.device, use_amp: bool):
    if device.type == "cuda" and use_amp:
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            return torch.amp.autocast("cuda", enabled=True)
        return torch.cuda.amp.autocast(enabled=True)
    return nullcontext()


class SoftDiceLoss(nn.Module):
    def __init__(self, weight=None, size_average=True):
        super(SoftDiceLoss, self).__init__()

    def forward(self, logits, targets):
        num = targets.size(0)
        smooth = 1
        probs = torch.sigmoid(logits)
        m1 = probs.view(num, -1)
        m2 = targets.view(num, -1)
        intersection = m1 * m2
        score = 2.0 * (intersection.sum(1) + smooth) / (m1.sum(1) + m2.sum(1) + smooth)
        score = 1 - score.sum() / num
        return score
