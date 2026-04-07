"""
utils/checkpoint.py — Save and load model checkpoints

  save_checkpoint(state, ckpt_dir, filename)
  load_checkpoint(model, ckpt_path, optimizer, scheduler)
"""
from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def save_checkpoint(
    state: dict,
    ckpt_dir: str | Path,
    filename: str = "best.pth",
) -> Path:
    """
    Save training state to disk.

    Args:
        state: dict with keys like 'epoch', 'model', 'optimizer',
               'scheduler', 'best_acc', 'cfg'
        ckpt_dir: directory to save into
        filename: file name (default 'best.pth')

    Returns:
        Path of saved file
    """
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / filename
    torch.save(state, path)
    logger.info(f"Checkpoint saved → {path}")
    return path


def load_checkpoint(
    model: nn.Module,
    ckpt_path: str | Path,
    optimizer=None,
    scheduler=None,
    device: torch.device | None = None,
) -> dict:
    """
    Load a checkpoint and restore model (+ optionally optimizer/scheduler) state.

    Args:
        model:      model instance to load weights into
        ckpt_path:  path to .pth file
        optimizer:  optional optimizer to restore
        scheduler:  optional lr scheduler to restore
        device:     target device (defaults to current model device)

    Returns:
        The checkpoint dict (contains 'epoch', 'best_acc', etc.)
    """
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    map_location = device or next(model.parameters()).device
    ckpt = torch.load(ckpt_path, map_location=map_location)

    model.load_state_dict(ckpt["model"])
    logger.info(f"Loaded model weights from {ckpt_path} (epoch {ckpt.get('epoch', '?')})")

    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
        logger.info("Restored optimizer state")

    if scheduler is not None and "scheduler" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])
        logger.info("Restored scheduler state")

    return ckpt
