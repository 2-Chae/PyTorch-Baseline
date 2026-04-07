"""
configs.py — Central configuration via dataclasses + .env

Usage
-----
from configs import Config
cfg = Config.from_env()          # load from .env / environment
cfg = Config(lr=0.01, epochs=50) # override inline
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _env(key: str, default=None, cast=str):
    val = os.environ.get(key, default)
    if val is None:
        return None
    return cast(val)


def _env_list(key: str, default: list, cast=int) -> list:
    raw = os.environ.get(key)
    if raw is None:
        return default
    return [cast(v.strip()) for v in raw.split(",")]


@dataclass
class Config:
    # ── Experiment ──────────────────────────────────────
    exp_name: str = "baseline"

    # ── Data ────────────────────────────────────────────
    data_dir: Path = Path("./data")
    num_workers: int = 4
    dataset: str = "cifar10"       # cifar10 | cifar100 | imagenet
    augment: str = "basic"         # basic | autoaugment | randaugment | trivialaugment

    # ── Model ───────────────────────────────────────────
    model: str = "resnet18"

    # ── Loss ────────────────────────────────────────────
    loss: str = "ce"               # ce | focal | bce
    label_smoothing: float = 0.0   # used when loss == 'ce'
    focal_gamma: float = 2.0       # used when loss == 'focal'

    # ── Optimizer ───────────────────────────────────────
    optimizer: str = "sgd"         # sgd | adam | adamw
    lr: float = 0.1
    weight_decay: float = 5e-4
    momentum: float = 0.9          # SGD only
    adam_betas: tuple = (0.9, 0.999)  # Adam / AdamW only

    # ── Scheduler ───────────────────────────────────────
    scheduler: str = "cosine"      # cosine | step | multistep | onecycle | warmup_cosine | none
    warmup_epochs: int = 5         # warmup_cosine only
    step_size: int = 30            # step only
    step_gamma: float = 0.1        # step / multistep
    milestones: list = field(default_factory=lambda: [100, 150])  # multistep only

    # ── Training ────────────────────────────────────────
    epochs: int = 200
    batch_size: int = 128

    # ── Checkpoint ──────────────────────────────────────
    ckpt_dir: Path = Path("./checkpoints")
    resume: bool = False

    # ── Device ──────────────────────────────────────────
    device: str = "auto"           # auto | cpu | cuda | mps

    # ── Misc ────────────────────────────────────────────
    seed: int = 42

    # ────────────────────────────────────────────────────

    @classmethod
    def from_env(cls) -> "Config":
        return cls(
            exp_name=_env("EXP_NAME", "baseline"),
            data_dir=Path(_env("DATA_DIR", "./data")),
            num_workers=_env("NUM_WORKERS", 4, int),
            dataset=_env("DATASET", "cifar10"),
            augment=_env("AUGMENT", "basic"),
            model=_env("MODEL", "resnet18"),
            loss=_env("LOSS", "ce"),
            label_smoothing=_env("LABEL_SMOOTHING", 0.0, float),
            focal_gamma=_env("FOCAL_GAMMA", 2.0, float),
            optimizer=_env("OPTIMIZER", "sgd"),
            lr=_env("LR", 0.1, float),
            weight_decay=_env("WEIGHT_DECAY", 5e-4, float),
            momentum=_env("MOMENTUM", 0.9, float),
            scheduler=_env("SCHEDULER", "cosine"),
            warmup_epochs=_env("WARMUP_EPOCHS", 5, int),
            step_size=_env("STEP_SIZE", 30, int),
            step_gamma=_env("STEP_GAMMA", 0.1, float),
            milestones=_env_list("MILESTONES", [100, 150], int),
            epochs=_env("EPOCHS", 200, int),
            batch_size=_env("BATCH_SIZE", 128, int),
            ckpt_dir=Path(_env("CKPT_DIR", "./checkpoints")),
            device=_env("DEVICE", "auto"),
            seed=_env("SEED", 42, int),
        )

    def as_dict(self) -> dict:
        d = asdict(self)
        d["data_dir"] = str(self.data_dir)
        d["ckpt_dir"] = str(self.ckpt_dir)
        return d

    def __post_init__(self):
        self.data_dir = Path(self.data_dir)
        self.ckpt_dir = Path(self.ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
