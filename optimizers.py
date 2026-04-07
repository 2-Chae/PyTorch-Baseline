"""
optimizers.py — Optimizer registry

Usage
-----
from optimizers import build_optimizer
optimizer = build_optimizer(model, cfg)

Supported (cfg.optimizer)
--------------------------
  sgd     SGD with momentum
  adam    Adam
  adamw   AdamW  (recommended for transformers / ViT)
"""
from __future__ import annotations

import torch
import torch.nn as nn

from configs import Config


def build_optimizer(model: nn.Module, cfg: Config) -> torch.optim.Optimizer:
    """
    Build an optimizer from Config.

    Config fields read:
        cfg.optimizer    (str)   one of 'sgd' | 'adam' | 'adamw'
        cfg.lr           (float)
        cfg.weight_decay (float)
        cfg.momentum     (float) SGD only
        cfg.adam_betas   (tuple) Adam/AdamW only

    Returns:
        torch.optim.Optimizer
    """
    params = model.parameters()
    key = cfg.optimizer.lower()

    if key == "sgd":
        return torch.optim.SGD(
            params,
            lr=cfg.lr,
            momentum=cfg.momentum,
            weight_decay=cfg.weight_decay,
            nesterov=True,
        )

    if key == "adam":
        return torch.optim.Adam(
            params,
            lr=cfg.lr,
            betas=cfg.adam_betas,
            weight_decay=cfg.weight_decay,
        )

    if key == "adamw":
        return torch.optim.AdamW(
            params,
            lr=cfg.lr,
            betas=cfg.adam_betas,
            weight_decay=cfg.weight_decay,
        )

    raise ValueError(
        f"Unknown optimizer '{cfg.optimizer}'. Available: sgd | adam | adamw"
    )
