"""Retain the entire two-frame head, adapting its input and output units analytically."""

import argparse
import time

import torch

from latent_control import Controller
from training import seed_bank
from training.action_fit import replay
from training.optimization import metrics, objective, optimize, read_encoder
from training.proposal_data import OUT, ROOT, record, save
from training.proposals import Inverse
from training.settings import ENCODER


@torch.no_grad()
def change_units(head, mean, scale):
    """Transform a raw-code residual model for standardized (code, delta, action)."""
    first, last = head[0], head[-1]
    size = mean.numel()
    first.bias.add_(first.weight[:, :size] @ mean)
    first.weight[:, : 2 * size].mul_(scale)
    last.weight.div_(scale)
    last.bias.div_(scale)


def run(args, mode, train, valid):
    name = args.tag + "-" + mode
    dest = ROOT / f"judge-{name}.pt"
    if dest.exists():
        return
    folder = seed_bank.encoder_path(args.bank_seed) if args.bank_seed else ENCODER
    base, arch = read_encoder(folder, "cpu")
    cfg = {"encoder": arch, "width": 384, "members": 3, "waypoint": False}
    torch.manual_seed(args.seed)
    world = Controller(**cfg)
    world.encoder.load_state_dict(base.encoder.state_dict())
    ref = torch.load(
        seed_bank.path(args.bank_seed) if args.bank_seed else ROOT / "random.pt",
        weights_only=True,
        map_location="cpu",
        mmap=True,
    )
    world.mean.copy_(ref["mean"])
    world.scale.copy_(ref["scale"])
    if mode == "retain":
        for net in world.dynamics:
            net.layers.load_state_dict(base.predict.state_dict())
            change_units(net.layers, world.mean, world.scale)
    world = world.cuda()
    info = {**vars(args), "mode": mode, "before": metrics(world.dynamics, valid)}
    for i, net in enumerate(world.dynamics):
        torch.manual_seed(args.seed + i)
        optimize(
            net,
            args.steps,
            512,
            train,
            lambda m, z, u: objective(m, z, u, True),
            args.lr,
            "cuda",
        )
    torch.manual_seed(args.actor_seed)
    policy = Inverse().cuda()
    optimize(policy, 4000, 512, train, lambda m, z, u: m.loss(z, u), 0.002, "cuda")
    info["after"] = metrics(world.dynamics, valid)
    print(time.strftime("%T"), name, info["after"], flush=True)
    save(
        {"kind": "inverse", "kwargs": {}, "net": policy.state_dict()},
        ROOT / f"inv-{name}.pt",
    )
    save({"config": cfg, "net": world.state_dict()}, dest)
    record(info, OUT / f"{name}.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("modes", nargs="+", choices=["retain", "reset"])
    p.add_argument("--lr", type=float, default=0.0015)
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--seed", type=int, default=51)
    p.add_argument("--actor-seed", type=int, default=3401)
    p.add_argument("--bank-seed", type=int)
    p.add_argument("--extra", nargs="*", default=["first", "second", "third", "fourth"])
    args = p.parse_args()
    torch.set_float32_matmul_precision("high")
    train, valid = replay(args.extra, args.bank_seed)
    for mode in args.modes:
        run(args, mode, train, valid)
