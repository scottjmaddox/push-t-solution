"""Train a decoder-free predictor on one or more RGB clip directories."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from predictive import PredictiveEncoder, batch_sampler, objective
from training.optimization import optimize_ema as optimize


def clip_banks(paths, *, stride=1, per_bank=None):
    """Subsample to the desired model rate, keeping all intervening commands."""
    movies, actions, sizes = [], [], []
    for path in paths:
        rgb = np.load(path / "rgb.npy", mmap_mode="r")
        with np.load(path / "commands.npz") as f:
            n = int(f["count"]) if "count" in f else len(rgb)
            stored = int(f["frame_stride"]) if "frame_stride" in f else 1
            if stored < 1 or stride < 1 or stride % stored:
                raise ValueError(
                    "Frame cadence cannot support the requested model stride"
                )
            if per_bank is not None:
                if not 0 < per_bank <= n:
                    raise ValueError("Not enough clips to form matched banks")
                n = per_bank
            u = f["actions"][:n].astype(np.float32, copy=False)
        if (
            rgb.ndim != 5
            or u.ndim != 3
            or rgb.dtype != np.uint8
            or rgb.shape[-1] != 3
            or rgb.shape[2] != rgb.shape[3]
            or (rgb.shape[1] - 1) * stored != u.shape[1]
            or u.shape[1] % stride
            or n <= 0
            or n > len(rgb)
            or len(u) != n
            or not np.isfinite(u).all()
        ):
            raise ValueError(f"Invalid RGB/action alignment in {path}")
        movies.append(rgb[:n, :: stride // stored])
        actions.append(u)
        sizes.append(n)
    if not movies or any(m.shape[1:] != movies[0].shape[1:] for m in movies):
        raise ValueError("Need consistent frame shapes")
    return movies, np.concatenate(actions), sizes


def load_clips(paths, device):
    movies, actions, sizes = clip_banks(paths)
    buffer = torch.empty(
        (sum(sizes), *movies[0].shape[1:]), device=device, dtype=torch.uint8
    )
    for dst, src in zip(buffer.split(sizes), movies, strict=True):
        for i in range(0, len(src), 1024):
            dst[i : i + 1024].copy_(torch.from_numpy(src[i : i + 1024].copy()))
    return buffer, torch.as_tensor(actions, device=device), sizes


def augment_rgb(rgb, sigma):
    """Independent Gaussian augmentation in 8-bit units, once per input view."""
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError("Pixel noise must be finite and nonnegative")
    if sigma == 0:
        return rgb
    # Preserve zero mean even at the white background. PatchEncoder accepts floats.
    return rgb + sigma * torch.randn_like(rgb, dtype=torch.float32)


def train(args, device):
    dest = Path(args.output)
    if (dest / "predictive.pt").exists():
        raise FileExistsError(dest)
    frames, actions, sizes = load_clips([Path(p) for p in args.clips], device)
    torch.manual_seed(args.seed)
    architecture = {
        "action_dim": 2,
        "size": 48,
        "span": 5,
        "head": "base",
        "normalize": True,
    }
    model = PredictiveEncoder(**architecture).to(device)
    sample = batch_sampler(frames, actions, sizes, args.steps)

    def loss(step):
        rgb, u = sample(step)
        return objective(model, augment_rgb(rgb, 1.0), u)

    ema, stats = optimize(model, loss, device, args.steps, 0.006, 0.0015)
    dest.mkdir(exist_ok=True, parents=True)
    record = {
        **vars(args),
        "architecture": architecture,
        "predictor_parameters": sum(p.numel() for p in model.predict.parameters()),
        "stats": stats,
    }
    (dest / "stats.json").write_text(json.dumps(record, indent=2))
    torch.save(ema.state_dict(), dest / "predictive.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("clips", nargs="+")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=10000)
    parser.set_defaults(views=2, pixel_noise=1.0)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(parser.parse_args(), torch.device("cuda"))
