"""
evaluate.py — Evaluate a trained checkpoint

Usage
-----
python evaluate.py --ckpt checkpoints/baseline_best.pth
python evaluate.py --ckpt checkpoints/baseline_best.pth --model resnet50
"""
from __future__ import annotations

import argparse
import logging

import torch
import torch.nn as nn

from configs import Config
from data import build_loaders, num_classes
from models import build_model
from utils import AverageMeter, accuracy, get_device, load_checkpoint

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a checkpoint")
    p.add_argument("--ckpt",    type=str, required=True, help="Path to .pth checkpoint")
    p.add_argument("--model",   type=str, default=None,  help="Override model name")
    p.add_argument("--dataset", type=str, default=None,  help="Override dataset")
    p.add_argument("--topk",    type=int, nargs="+", default=[1, 5])
    return p.parse_args()


@torch.no_grad()
def evaluate_topk(
    model: nn.Module,
    loader,
    device: torch.device,
    topk: tuple[int, ...] = (1, 5),
) -> dict[int, float]:
    model.eval()
    meters = {k: AverageMeter() for k in topk}

    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        accs = accuracy(outputs, targets, topk=topk)
        for k, acc in zip(topk, accs):
            meters[k].update(acc, inputs.size(0))

    return {k: m.avg for k, m in meters.items()}


def main() -> None:
    args = parse_args()
    cfg = Config.from_env()
    if args.model:   cfg.model   = args.model
    if args.dataset: cfg.dataset = args.dataset

    device = get_device(cfg.device)
    n_cls = num_classes(cfg.dataset)

    # ── Model + checkpoint ────────────────────────────────────────────────────
    model = build_model(cfg.model, num_classes=n_cls).to(device)
    ckpt = load_checkpoint(model, args.ckpt, device=device)
    logger.info(f"Loaded checkpoint: epoch={ckpt.get('epoch')}, best_acc={ckpt.get('best_acc'):.2f}%")

    # ── Data (test split only) ────────────────────────────────────────────────
    _, test_loader = build_loaders(cfg)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    topk = tuple(args.topk)
    results = evaluate_topk(model, test_loader, device, topk=topk)

    for k, acc in results.items():
        logger.info(f"Top-{k} Accuracy: {acc:.2f}%")


if __name__ == "__main__":
    main()
