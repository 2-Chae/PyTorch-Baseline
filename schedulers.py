"""
schedulers.py — LR Scheduler registry

Usage
-----
from schedulers import build_scheduler
scheduler = build_scheduler(optimizer, cfg)

Supported (cfg.scheduler)
--------------------------
  cosine       CosineAnnealingLR
  step         StepLR
  multistep    MultiStepLR
  onecycle     OneCycleLR  (requires steps_per_epoch)
  warmup_cosine  Linear warmup → CosineAnnealingLR
  none         constant LR (no-op)
"""
from __future__ import annotations

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    MultiStepLR,
    OneCycleLR,
    SequentialLR,
    StepLR,
)

from configs import Config


def build_scheduler(
    optimizer: optim.Optimizer,
    cfg: Config,
    steps_per_epoch: int | None = None,
) -> optim.lr_scheduler.LRScheduler:
    """
    Build a scheduler from Config.

    Config fields read:
        cfg.scheduler           (str)
        cfg.epochs              (int)
        cfg.warmup_epochs       (int)   warmup_cosine only
        cfg.step_size           (int)   step only
        cfg.step_gamma          (float) step / multistep
        cfg.milestones          (list)  multistep only

    Args:
        optimizer:       the optimizer to schedule
        cfg:             Config instance
        steps_per_epoch: required for 'onecycle'

    Returns:
        LRScheduler
    """
    key = cfg.scheduler.lower()

    if key == "cosine":
        return CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    if key == "step":
        return StepLR(optimizer, step_size=cfg.step_size, gamma=cfg.step_gamma)

    if key == "multistep":
        return MultiStepLR(
            optimizer, milestones=cfg.milestones, gamma=cfg.step_gamma
        )

    if key == "onecycle":
        if steps_per_epoch is None:
            raise ValueError("'onecycle' scheduler requires steps_per_epoch")
        return OneCycleLR(
            optimizer,
            max_lr=cfg.lr,
            epochs=cfg.epochs,
            steps_per_epoch=steps_per_epoch,
        )

    if key == "warmup_cosine":
        warmup = cfg.warmup_epochs
        main_epochs = cfg.epochs - warmup

        warmup_sched = LinearLR(
            optimizer,
            start_factor=1e-3,
            end_factor=1.0,
            total_iters=warmup,
        )
        cosine_sched = CosineAnnealingLR(optimizer, T_max=main_epochs)

        return SequentialLR(
            optimizer,
            schedulers=[warmup_sched, cosine_sched],
            milestones=[warmup],
        )

    if key == "none":
        # constant LR — returns a no-op scheduler
        return StepLR(optimizer, step_size=cfg.epochs + 1, gamma=1.0)

    raise ValueError(
        f"Unknown scheduler '{cfg.scheduler}'. "
        "Available: cosine | step | multistep | onecycle | warmup_cosine | none"
    )
