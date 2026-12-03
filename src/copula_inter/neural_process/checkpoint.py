"""Neural-process checkpoints: {"step", "np_config", "state_dict", "optimizer", "scheduler", "cfg"}."""

from __future__ import annotations

import os

import torch

from copula_inter.artifacts import atomic_torch_save
from copula_inter.neural_process.model import NPConfig, TransformerNP

__all__ = ["load_np", "save_np_checkpoint"]


def save_np_checkpoint(
    path: str,
    model: TransformerNP,
    step: int,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    cfg: dict | None = None,
) -> None:
    """Write a checkpoint atomically (optimizer and scheduler state only when given)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    atomic_torch_save(
        {
            "step": step,
            "np_config": model.config_dict(),
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "cfg": cfg,
        },
        path,
    )


def load_np(path: str, device: str | torch.device = "cpu") -> TransformerNP:
    """Load a TransformerNP in eval mode from a checkpoint written by save_np_checkpoint."""
    blob = torch.load(path, map_location=device, weights_only=False)
    model = TransformerNP(NPConfig(**blob["np_config"]))
    model.load_state_dict(blob["state_dict"])
    return model.to(device).eval()
