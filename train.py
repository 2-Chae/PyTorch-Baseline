"""
train.py — Training entry point

Usage
-----
python train.py                                    # uses .env defaults
python train.py --model resnet50 --dataset cifar100
python train.py --loss focal --optimizer adamw
python train.py --scheduler warmup_cosine --augment randaugment
python train.py --resume
"""
from __future__ import annotations

import argparse
import logging

import torch
import torch.nn as nn

from configs import Config
from data import build_loaders, num_classes
from losses import build_criterion
from models import build_model
from optimizers import build_optimizer
from schedulers import build_scheduler
from utils import (
    AverageMeter,
    accuracy,
    get_device,
    load_checkpoint,
    progress_bar,
    save_checkpoint,
    set_seed,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PyTorch Baseline Trainer")
    p.add_argument("--model",       type=str,   default=None)
    p.add_argument("--dataset",     type=str,   default=None)
    p.add_argument("--augment",     type=str,   default=None,
                   help="basic | autoaugment | randaugment | trivialaugment")
    p.add_argument("--loss",        type=str,   default=None,
                   help="ce | focal | bce")
    p.add_argument("--label-smoothing", type=float, default=None, dest="label_smoothing")
    p.add_argument("--optimizer",   type=str,   default=None,
                   help="sgd | adam | adamw")
    p.add_argument("--scheduler",   type=str,   default=None,
                   help="cosine | step | multistep | onecycle | warmup_cosine | none")
    p.add_argument("--epochs",      type=int,   default=None)
    p.add_argument("--batch-size",  type=int,   default=None, dest="batch_size")
    p.add_argument("--lr",          type=float, default=None)
    p.add_argument("--weight-decay",type=float, default=None, dest="weight_decay")
    p.add_argument("--resume",      action="store_true", default=False)
    p.add_argument("--seed",        type=int,   default=None)
    return p.parse_args()


# ── One epoch ─────────────────────────────────────────────────────────────────

def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    scheduler=None,           # pass if using onecycle (step-level)
) -> tuple[float, float]:
    model.train()
    loss_meter = AverageMeter("Loss", ":.4f")
    acc_meter  = AverageMeter("Acc@1", ":.2f")

    for batch_idx, (inputs, targets) in enumerate(loader):
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        if scheduler is not None:
            scheduler.step()  # OneCycleLR steps per batch

        top1 = accuracy(outputs, targets, topk=(1,))[0]
        loss_meter.update(loss.item(), inputs.size(0))
        acc_meter.update(top1, inputs.size(0))

        progress_bar(
            batch_idx, len(loader),
            f"Epoch {epoch} | Loss: {loss_meter.avg:.3f} | Acc: {acc_meter.avg:.2f}%",
        )

    return loss_meter.avg, acc_meter.avg


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    loss_meter = AverageMeter()
    acc_meter  = AverageMeter()

    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets)

        top1 = accuracy(outputs, targets, topk=(1,))[0]
        loss_meter.update(loss.item(), inputs.size(0))
        acc_meter.update(top1, inputs.size(0))

    return loss_meter.avg, acc_meter.avg


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    # .env → CLI override
    cfg = Config.from_env()
    if args.model:           cfg.model           = args.model
    if args.dataset:         cfg.dataset         = args.dataset
    if args.augment:         cfg.augment         = args.augment
    if args.loss:            cfg.loss            = args.loss
    if args.label_smoothing is not None: cfg.label_smoothing = args.label_smoothing
    if args.optimizer:       cfg.optimizer       = args.optimizer
    if args.scheduler:       cfg.scheduler       = args.scheduler
    if args.epochs:          cfg.epochs          = args.epochs
    if args.batch_size:      cfg.batch_size      = args.batch_size
    if args.lr:              cfg.lr              = args.lr
    if args.weight_decay:    cfg.weight_decay    = args.weight_decay
    if args.seed:            cfg.seed            = args.seed
    if args.resume:          cfg.resume          = True

    set_seed(cfg.seed)
    device = get_device(cfg.device)
    logger.info(f"Device: {device}")
    logger.info(f"Config: {cfg.as_dict()}")

    # ── Data ─────────────────────────────────────────────────────────────────
    train_loader, test_loader = build_loaders(cfg)
    n_cls = num_classes(cfg.dataset)

    # ── Model ────────────────────────────────────────────────────────────────
    model = build_model(cfg.model, num_classes=n_cls).to(device)
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    # ── Loss / Optimizer / Scheduler ─────────────────────────────────────────
    criterion = build_criterion(cfg)
    optimizer = build_optimizer(model, cfg)

    # OneCycleLR steps per batch; others step per epoch
    is_onecycle = cfg.scheduler.lower() == "onecycle"
    scheduler = build_scheduler(
        optimizer, cfg,
        steps_per_epoch=len(train_loader) if is_onecycle else None,
    )

    # ── Resume ───────────────────────────────────────────────────────────────
    start_epoch = 0
    best_acc = 0.0
    ckpt_path = cfg.ckpt_dir / f"{cfg.exp_name}_best.pth"

    if cfg.resume and ckpt_path.exists():
        ckpt = load_checkpoint(model, ckpt_path, optimizer, scheduler, device)
        start_epoch = ckpt.get("epoch", 0) + 1
        best_acc    = ckpt.get("best_acc", 0.0)
        logger.info(f"Resumed from epoch {start_epoch}, best_acc={best_acc:.2f}%")

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in range(start_epoch, cfg.epochs):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch,
            scheduler=scheduler if is_onecycle else None,
        )
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)

        if not is_onecycle:
            scheduler.step()

        cur_lr = optimizer.param_groups[0]["lr"]
        logger.info(
            f"Epoch {epoch:3d}/{cfg.epochs}  lr={cur_lr:.2e}  "
            f"train_loss={train_loss:.4f}  train_acc={train_acc:.2f}%  "
            f"test_loss={test_loss:.4f}  test_acc={test_acc:.2f}%"
        )

        if test_acc > best_acc:
            best_acc = test_acc
            save_checkpoint(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_acc": best_acc,
                    "cfg": cfg.as_dict(),
                },
                cfg.ckpt_dir,
                filename=f"{cfg.exp_name}_best.pth",
            )
            logger.info(f"  ↑ New best: {best_acc:.2f}%")

    logger.info(f"Training complete. Best test accuracy: {best_acc:.2f}%")


if __name__ == "__main__":
    main()
