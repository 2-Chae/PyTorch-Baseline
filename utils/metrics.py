"""
utils/metrics.py — Training metrics helpers

  AverageMeter   running mean tracker (loss, lr, etc.)
  accuracy       top-k accuracy from logits
"""
from __future__ import annotations

import torch


class AverageMeter:
    """Tracks the running mean and sum of a scalar."""

    def __init__(self, name: str = "", fmt: str = ":f") -> None:
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self) -> str:
        fmtstr = f"{{name}} {{val{self.fmt}}} ({{avg{self.fmt}}})"
        return fmtstr.format(**self.__dict__)


def accuracy(output: torch.Tensor, target: torch.Tensor, topk: tuple[int, ...] = (1,)) -> list[float]:
    """
    Compute top-k accuracy for the given logits and labels.

    Args:
        output: (N, C) raw logits
        target: (N,) ground-truth class indices
        topk:   tuple of k values, e.g. (1, 5)

    Returns:
        list of accuracy percentages, one per k value
    """
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, dim=1, largest=True, sorted=True)
        pred = pred.t()                          # (maxk, N)
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        results = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            results.append(correct_k.mul_(100.0 / batch_size).item())
        return results
