"""One data tree per run. The smoke test never reuses production artifacts."""

import csv
import os
from pathlib import Path

import torch

SMOKE = os.environ.get("PUSHT_SMOKE") == "1"
BASE = Path("work/smoke" if SMOKE else "work/full")
STANDARD = BASE / "play"
ROOT = BASE / "practice"
OUT = BASE / "logs"
WORK = BASE / "planning"
ENCODER = BASE / "pool-noise-two-51"
HELD = 32 if SMOKE else 4096
TRAINING = (51, 52, 53)


def tag(mode, fit):
    return "again-joint" if fit == 51 else f"fit{fit}-r6-joint"


def steps(n):
    return min(n, 10) if SMOKE else n


def load(path, device="cpu"):
    return torch.load(path, weights_only=True, map_location=device)


def group(items):
    return {k: torch.cat([b[k] for b in items]) for k in items[0]}


def encode(world, rgb):
    shape = rgb.shape[:-3]
    views = rgb.reshape(-1, 48, 48, 3)
    return torch.cat(
        [world.encode(views[i : i + 256]) for i in range(0, len(views), 256)]
    ).view(*shape, -1)


def write_table(path, rows):
    if not rows:
        raise ValueError("No results")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
