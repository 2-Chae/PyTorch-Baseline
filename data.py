"""
data.py — Dataset / DataLoader factory

Usage
-----
from data import build_loaders, num_classes
train_loader, test_loader = build_loaders(cfg)

Supported datasets (cfg.dataset)
----------------------------------
  cifar10       CIFAR-10  (32×32, 10 classes)
  cifar100      CIFAR-100 (32×32, 100 classes)
  imagenet      ImageNet  (224×224, 1000 classes) — expects cfg.data_dir/train & /val

Augmentation options (cfg.augment)
------------------------------------
  basic         RandomCrop + RandomHorizontalFlip
  autoaugment   AutoAugment (CIFAR policy)
  randaugment   RandAugment(n=2, m=9)
  trivialaugment  TrivialAugmentWide
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
import torchvision
import torchvision.transforms as T

from configs import Config


# ── Per-dataset metadata ──────────────────────────────────────────────────────

_META: dict[str, dict] = {
    "cifar10": {
        "mean": (0.4914, 0.4822, 0.4465),
        "std":  (0.2023, 0.1994, 0.2010),
        "num_classes": 10,
        "image_size":  32,
        "crop_padding": 4,
    },
    "cifar100": {
        "mean": (0.5071, 0.4867, 0.4408),
        "std":  (0.2675, 0.2565, 0.2761),
        "num_classes": 100,
        "image_size":  32,
        "crop_padding": 4,
    },
    "imagenet": {
        "mean": (0.485, 0.456, 0.406),
        "std":  (0.229, 0.224, 0.225),
        "num_classes": 1000,
        "image_size":  224,
        "crop_padding": 0,  # uses RandomResizedCrop instead
    },
}


# ── Transforms ────────────────────────────────────────────────────────────────

def _augment_policy(augment: str, meta: dict, is_imagenet: bool) -> list:
    """Return a list of augmentation transforms (before ToTensor)."""
    size = meta["image_size"]
    pad  = meta["crop_padding"]

    if is_imagenet:
        base = [T.RandomResizedCrop(size), T.RandomHorizontalFlip()]
    else:
        base = [T.RandomCrop(size, padding=pad), T.RandomHorizontalFlip()]

    key = augment.lower()
    if key == "basic":
        return base

    if key == "autoaugment":
        policy = (
            T.AutoAugmentPolicy.IMAGENET
            if is_imagenet
            else T.AutoAugmentPolicy.CIFAR10
        )
        return base + [T.AutoAugment(policy)]

    if key == "randaugment":
        return base + [T.RandAugment(num_ops=2, magnitude=9)]

    if key == "trivialaugment":
        return base + [T.TrivialAugmentWide()]

    raise ValueError(
        f"Unknown augment '{augment}'. "
        "Available: basic | autoaugment | randaugment | trivialaugment"
    )


def build_transforms(dataset: str, augment: str = "basic") -> tuple[T.Compose, T.Compose]:
    """
    Build (train_transform, test_transform) for a dataset.

    Args:
        dataset: one of 'cifar10' | 'cifar100' | 'imagenet'
        augment: augmentation policy name

    Returns:
        (train_tf, test_tf)
    """
    key = dataset.lower()
    meta = _META.get(key)
    if meta is None:
        raise ValueError(f"Unknown dataset '{dataset}'. Available: {list(_META.keys())}")

    is_imagenet = key == "imagenet"
    size = meta["image_size"]
    normalize = T.Normalize(meta["mean"], meta["std"])

    aug_ops = _augment_policy(augment, meta, is_imagenet)
    train_tf = T.Compose([*aug_ops, T.ToTensor(), normalize])

    if is_imagenet:
        test_tf = T.Compose([
            T.Resize(int(size * 256 / 224)),
            T.CenterCrop(size),
            T.ToTensor(),
            normalize,
        ])
    else:
        test_tf = T.Compose([T.ToTensor(), normalize])

    return train_tf, test_tf


# ── Dataset builders ──────────────────────────────────────────────────────────

def _build_cifar(dataset: str, root: str, train_tf, test_tf):
    cls = torchvision.datasets.CIFAR10 if dataset == "cifar10" else torchvision.datasets.CIFAR100
    train_set = cls(root, train=True,  download=True, transform=train_tf)
    test_set  = cls(root, train=False, download=True, transform=test_tf)
    return train_set, test_set


def _build_imagenet(root: str, train_tf, test_tf):
    train_dir = Path(root) / "train"
    val_dir   = Path(root) / "val"

    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(
            f"ImageNet expects '{train_dir}' and '{val_dir}' directories. "
            "Download from https://www.image-net.org/ and organize with the "
            "standard train/val/class_name/ structure."
        )

    train_set = torchvision.datasets.ImageFolder(str(train_dir), transform=train_tf)
    test_set  = torchvision.datasets.ImageFolder(str(val_dir),   transform=test_tf)
    return train_set, test_set


# ── Public API ────────────────────────────────────────────────────────────────

def build_loaders(cfg: Config) -> tuple[DataLoader, DataLoader]:
    """
    Build (train_loader, test_loader) from Config.

    Returns:
        (train_loader, test_loader)
    """
    key = cfg.dataset.lower()
    root = str(cfg.data_dir)
    train_tf, test_tf = build_transforms(key, cfg.augment)

    if key in ("cifar10", "cifar100"):
        train_set, test_set = _build_cifar(key, root, train_tf, test_tf)
    elif key == "imagenet":
        train_set, test_set = _build_imagenet(root, train_tf, test_tf)
    else:
        raise ValueError(f"Unsupported dataset '{cfg.dataset}'.")

    loader_kwargs = dict(
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=cfg.num_workers > 0,
    )
    train_loader = DataLoader(train_set, shuffle=True,  **loader_kwargs)
    test_loader  = DataLoader(test_set,  shuffle=False, **loader_kwargs)

    return train_loader, test_loader


def num_classes(dataset: str) -> int:
    return _META.get(dataset.lower(), {}).get("num_classes", 10)
