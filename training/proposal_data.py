"""Training bank for learning to propose and evaluate actions using random play alone."""

import argparse
import json
import time

import numpy as np
import torch

from latent_control import Controller, Transition
from training.optimization import (
    encode_bank,
    metrics,
    objective,
    optimize,
    read_encoder,
)
from training.settings import ENCODER, HELD, OUT, ROOT, SMOKE, STANDARD


def save(obj, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    torch.save(obj, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)


def record(obj, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


@torch.no_grad()
def cache():
    dest = ROOT / "random.pt"
    if dest.exists():
        return
    encoder, _ = read_encoder(ENCODER, "cuda", load_predictor=False)
    folder = STANDARD / "all"
    rgb = np.load(folder / "rgb.npy", mmap_mode="r")
    with np.load(folder / "commands.npz") as f:
        actions = torch.from_numpy(f["actions"])
    assert rgb.shape == (len(actions), 26, 48, 48, 3) and actions.shape[1:] == (25, 2)
    parts = []
    for k in range(0, len(rgb), 4096):
        parts.append(encode_bank(encoder, [rgb[k : k + 4096]], 1, "cuda").cpu())
        print(time.strftime("%T"), k + len(parts[-1]), flush=True)
    z = torch.cat(parts)
    # Statistics come exclusively from random training observations.
    mean = z[:-HELD].mean((0, 1))
    scale = (z[:-HELD] - mean).square().mean().sqrt()
    z = (z - mean) / scale
    assert torch.isfinite(z).all() and (actions.abs() <= 1).all()
    save({"z": z, "u": actions, "mean": mean, "scale": scale}, dest)


def data(device="cuda", stride=5):
    bank = torch.load(
        ROOT / "random.pt", map_location="cpu", weights_only=True, mmap=True
    )
    z, u = bank["z"][:, ::stride].contiguous().to(device), bank["u"].to(device)
    return (z[:-HELD], u[:-HELD]), (z[-HELD:], u[-HELD:]), (bank["mean"], bank["scale"])


def train_judge(
    tag="random",
    extra=(),
    steps=10 if SMOKE else 30000,
    peak=0.003,
    batch=512,
    members=3,
    width=640,
    seed=51,
):
    """Fit the short-transition scorer from scratch with no control guidance."""
    dest = ROOT / f"judge-{tag}.pt"
    if dest.exists():
        return
    (z, u), valid, (mean, scale) = data()
    for name in extra:
        additional = torch.load(
            ROOT / f"{name}.pt", weights_only=True, map_location="cuda"
        )
        z = torch.cat([z, additional["z"]])
        u = torch.cat([u, additional["u"]])
    encoder, arch = read_encoder(ENCODER, "cpu", load_predictor=False)
    cfg = {"encoder": arch, "width": width, "members": members, "waypoint": False}
    ctl = Controller(**cfg)
    ctl.encoder.load_state_dict(encoder.encoder.state_dict())
    ctl.mean.copy_(mean)
    ctl.scale.copy_(scale)
    info = {
        "train": len(z),
        "validation": len(valid[0]),
        "extra": extra,
        "width": width,
        "steps": steps,
        "batch": batch,
        "lr": peak,
        "members": members,
        "seed": seed,
        "scores": [],
    }
    start = time.monotonic()
    nets = []
    for i in range(members):
        torch.manual_seed(seed + i)
        m = Transition(64, 5, width).cuda()
        optimize(
            m,
            steps,
            batch,
            (z, u),
            lambda m, x, a: objective(m, x, a, True),
            peak,
            "cuda",
        )
        nets.append(m.eval())
        ctl.dynamics[i].load_state_dict(m.state_dict())
        info["scores"].append(metrics(nets, valid))
        print(time.strftime("%T"), tag, i, info["scores"][-1], flush=True)
    info["seconds"] = time.monotonic() - start
    record(info, OUT / f"judge-{tag}.json")
    save({"config": cfg, "net": ctl.state_dict()}, dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", default="random")
    p.add_argument("--extra", nargs="+", default=[])
    p.add_argument("--seed", type=int, default=51)
    args = p.parse_args()
    torch.set_float32_matmul_precision("high")
    cache()
    train_judge(args.tag, extra=args.extra, seed=args.seed)
