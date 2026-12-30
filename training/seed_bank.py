"""Encode the same play and practice RGB clips independently for each pretraining seed."""

import argparse
import json

import numpy as np
import torch

from training.optimization import encode_bank, read_encoder
from training.proposal_data import HELD, ROOT, STANDARD, save
from training.settings import ENCODER

EXTRA = ("first", "second", "natural1", "natural2", "natural3")


def path(seed):
    return ROOT / f"initial-bank-{seed}.pt"


def load(seed, device="cuda"):
    bank = torch.load(path(seed), weights_only=True, map_location="cpu", mmap=True)
    assert bank["seed"] == seed
    return tuple(tuple(v.to(device) for v in bank[k]) for k in ("train", "valid"))


def encoder_path(seed):
    return ENCODER.with_name(f"pool-noise-two-{seed}")


def encode(net, directory):
    rgb = np.load(directory / "rgb.npy", mmap_mode="r")
    with np.load(directory / "commands.npz") as f:
        actions = torch.from_numpy(f["actions"])
    codes = []
    for i in range(0, len(rgb), 4096):
        codes.append(encode_bank(net, [rgb[i : i + 4096]], 1, "cuda").cpu())
    print(directory, len(rgb), flush=True)
    return torch.cat(codes), actions


@torch.no_grad()
def prepare(seed):
    if path(seed).exists():
        return
    folder = encoder_path(seed)
    cfg = json.loads((folder / "stats.json").read_text())
    assert cfg["seed"] == seed and cfg["views"] == 2 and cfg["pixel_noise"] == 1
    net, _ = read_encoder(folder, "cuda", load_predictor=False)
    # Match proposal_data.cache: statistics use all 26 frames of random training
    # clips only. Training dynamics then uses frames 0, 5, ..., 25.
    z, u = encode(net, STANDARD / "all")
    mean = z[:-HELD].mean((0, 1))
    scale = (z[:-HELD] - mean).square().mean().sqrt()
    z = (z[:, ::5] - mean) / scale
    valid = (z[-HELD:].clone(), u[-HELD:].clone())
    pairs = [(z[:-HELD], u[:-HELD])]
    for name in EXTRA:
        x, a = encode(net, ROOT / name)
        pairs.append(((x - mean) / scale, a))
    train = tuple(torch.cat(values) for values in zip(*pairs, strict=True))
    assert train[0].shape[1:] == (6, 64) and train[1].shape[1:] == (25, 2)
    assert torch.isfinite(train[0]).all() and train[1].abs().max() <= 1
    save(
        {"train": train, "valid": valid, "mean": mean, "scale": scale, "seed": seed},
        path(seed),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seeds", type=int, nargs="+")
    torch.set_float32_matmul_precision("high")
    for seed in p.parse_args().seeds:
        prepare(seed)
