"""
utils/misc.py — General-purpose helpers

  set_seed(seed)          reproducibility
  get_device(pref)        auto-select device (cuda / mps / cpu)
  progress_bar(...)       ASCII progress bar (from kuangliu/pytorch-cifar)
  format_time(seconds)    human-readable elapsed time
"""
from __future__ import annotations

import os
import random
import sys
import time

import numpy as np
import torch

# ── Reproducibility ──────────────────────────────────────────────────────────

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # deterministic ops (can slow training)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ── Device ───────────────────────────────────────────────────────────────────

def get_device(pref: str = "auto") -> torch.device:
    """
    pref: 'auto' | 'cpu' | 'cuda' | 'mps'
    'auto' picks the best available device automatically.
    """
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(pref)


# ── Progress bar ─────────────────────────────────────────────────────────────
# Adapted from github.com/kuangliu/pytorch-cifar/blob/master/utils.py

_, term_width = os.popen("stty size", "r").read().split() if sys.stdin.isatty() else (0, "80")
term_width = int(term_width)

TOTAL_BAR_LENGTH = 30.0
last_time = time.time()
begin_time = last_time


def progress_bar(current: int, total: int, msg: str | None = None) -> None:
    global last_time, begin_time
    if current == 0:
        begin_time = time.time()

    cur_len = int(TOTAL_BAR_LENGTH * current / total)
    rest_len = int(TOTAL_BAR_LENGTH - cur_len) - 1

    sys.stdout.write(" [")
    for _ in range(cur_len):
        sys.stdout.write("=")
    sys.stdout.write(">")
    for _ in range(rest_len):
        sys.stdout.write(".")
    sys.stdout.write("]")

    cur_time = time.time()
    step_time = cur_time - last_time
    last_time = cur_time
    tot_time = cur_time - begin_time

    L = [
        f"  Step: {format_time(step_time)}",
        f" | Tot: {format_time(tot_time)}",
    ]
    if msg:
        L.append(f" | {msg}")

    msg_str = "".join(L)
    sys.stdout.write(msg_str)

    # pad / truncate to terminal width
    used = int(TOTAL_BAR_LENGTH) + 6 + len(msg_str)
    for _ in range(term_width - used - 10):
        sys.stdout.write(" ")

    if current < total - 1:
        sys.stdout.write("\r")
    else:
        sys.stdout.write("\n")
    sys.stdout.flush()


def format_time(seconds: float) -> str:
    days = int(seconds / 3600 / 24)
    seconds -= days * 3600 * 24
    hours = int(seconds / 3600)
    seconds -= hours * 3600
    minutes = int(seconds / 60)
    seconds -= minutes * 60
    secs = int(seconds)
    millis = int((seconds - secs) * 1000)

    parts = []
    if days > 0:
        parts.append(f"{days}D")
    if hours > 0:
        parts.append(f"{hours}h")
    if minutes > 0:
        parts.append(f"{minutes}m")
    if secs > 0:
        parts.append(f"{secs}s")
    if millis > 0:
        parts.append(f"{millis}ms")

    return " ".join(parts[:2]) if parts else "0ms"
