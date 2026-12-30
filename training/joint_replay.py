"""Temporarily pause perception, replaying RGB once to catch the deployed heads up."""

import argparse
import time

import torch

from latent_control import Controller
from training.joint_fit import assess, banks, embed
from training.optimization import objective, optimize
from training.proposal_data import OUT, ROOT, record, save
from training.proposal_fit import load


@torch.no_grad()
def features(model, images):
    z = torch.empty((len(images), 6, 64), device=images.device)
    for j in range(0, len(images), 128):
        z[j : j + 128] = embed(model, images[j : j + 128])
    return z


def replay(args):
    cache = ROOT / f"replay-{args.initial}.pt"
    source = ROOT / f"judge-{args.initial}.pt"
    world = Controller.load(source, "cuda")
    policy = load("inv-" + args.initial, "cuda")
    run = {**vars(args)}
    if not cache.exists():
        (x, u), valid = banks(args.extra)
        _, v = assess(world, policy, valid)
        z = features(world, x)
        del x
        torch.cuda.empty_cache()
        save(
            {"names": args.extra, "z": z, "u": u, "valid": v, "actions": valid[1]},
            cache,
        )
    data = torch.load(cache, map_location="cuda", weights_only=True)
    assert data["names"] == args.extra
    valid = data["valid"], data["actions"]
    train = data["z"], data["u"]
    from training.optimization import metrics

    run["before"] = metrics(world.dynamics, valid)
    run["clips"] = len(train[0])
    print(time.strftime("%T"), run, flush=True)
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
    torch.manual_seed(args.seed + 3)
    optimize(policy, 4000, 512, train, lambda m, z, u: m.loss(z, u), 0.001, "cuda")
    run["after"] = metrics(world.dynamics, valid)
    run["inverse"] = float(policy.loss(*valid).detach())
    print(time.strftime("%T"), run["after"], flush=True)
    cfg = torch.load(source, map_location="cpu", weights_only=True)["config"]
    save(
        {"kind": "inverse", "kwargs": {}, "net": policy.state_dict()},
        ROOT / f"inv-{args.tag}.pt",
    )
    save({"config": cfg, "net": world.state_dict()}, ROOT / f"judge-{args.tag}.pt")
    record(run, OUT / f"replay-{args.tag}.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("initial")
    p.add_argument("tag")
    p.add_argument("--steps", type=int, default=24000)
    p.add_argument("--lr", type=float, default=0.0015)
    p.add_argument("--seed", type=int, default=681)
    p.add_argument("--extra", nargs="*", default=["first", "second", "third", "fourth"])
    args = p.parse_args()
    torch.set_float32_matmul_precision("high")
    if not (ROOT / f"judge-{args.tag}.pt").exists():
        replay(args)
