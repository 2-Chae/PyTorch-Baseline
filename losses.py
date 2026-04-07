"""
losses.py — Loss function registry

Usage
-----
from losses import build_criterion
criterion = build_criterion(cfg)

Supported (cfg.loss)
--------------------
  ce              CrossEntropyLoss  (+ native label smoothing via cfg.label_smoothing)
  focal           Focal Loss
  bce             BCEWithLogitsLoss  (multi-label / binary)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from configs import Config


# ── Focal Loss ────────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """
    Focal Loss for dense object detection / class imbalance.
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Args:
        gamma: focusing parameter (0 = standard CE)
        alpha: per-class weight tensor, or None
        reduction: 'mean' | 'sum' | 'none'
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: torch.Tensor | None = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(inputs, targets, weight=self.alpha, reduction="none")
        pt = torch.exp(-ce)
        loss = (1 - pt) ** self.gamma * ce

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


# ── Registry ──────────────────────────────────────────────────────────────────

_LOSS_REGISTRY: dict[str, type[nn.Module]] = {
    "ce":    nn.CrossEntropyLoss,
    "focal": FocalLoss,
    "bce":   nn.BCEWithLogitsLoss,
}


def build_criterion(cfg: Config) -> nn.Module:
    """
    Build a loss function from Config.

    Config fields read:
        cfg.loss            (str)   one of 'ce' | 'focal' | 'bce'
        cfg.label_smoothing (float) applied when loss == 'ce'
        cfg.focal_gamma     (float) applied when loss == 'focal'

    Returns:
        nn.Module
    """
    key = cfg.loss.lower()
    if key not in _LOSS_REGISTRY:
        raise ValueError(
            f"Unknown loss '{cfg.loss}'. Available: {list(_LOSS_REGISTRY.keys())}"
        )

    if key == "ce":
        return nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)

    if key == "focal":
        return FocalLoss(gamma=cfg.focal_gamma)

    return _LOSS_REGISTRY[key]()
