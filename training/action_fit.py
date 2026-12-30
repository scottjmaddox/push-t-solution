"""Compare ten-dimensional action models with access only to commands and images."""

import argparse
import time

import torch

from latent_control import Controller
from training.action_codec import ActionCodec
from training.optimization import optimize
from training.proposal_data import OUT, ROOT, data, record, save

ARMS = {
    "linear": ("linear", 1.0, 0.0),
    "linear-effect": ("linear", 0.0, 1.0),
    "auto": ("tokens", 1.0, 0.0),
    "effect": ("tokens", 0.0, 1.0),
    "hybrid": ("tokens", 0.2, 1.0),
    "scene": ("scene", 0.0, 1.0),
}


def replay(names, bank_seed=None):
    if bank_seed is not None:
        from training import seed_bank

        if tuple(names) != seed_bank.EXTRA:
            raise ValueError("Seeded replay requires the same five practice banks")
        return seed_bank.load(bank_seed)
    (z, u), valid, _ = data()
    pairs = [(z, u)]
    for name in names:
        obj = torch.load(ROOT / f"{name}.pt", weights_only=True, map_location="cuda")
        pairs.append((obj["z"], obj["u"]))
    return tuple(torch.cat(arrays) for arrays in zip(*pairs, strict=True)), valid


def objective(net, z, u, transition, commands, effect):
    decoded, c = net(z[:, 0], u)
    mse = (decoded - u).square().mean()
    loss = commands * mse + 0.0001 * c.square().mean()
    if effect:
        pred = transition(z[:, 0], decoded)
        loss = loss + effect * (pred - z[:, 1:]).square().mean()
    return loss


@torch.no_grad()
def diagnostics(m, world, z, u):
    x = z[:, 0]
    decoded, c = m(x, u)
    return {
        "command_mse": (decoded - u).square().mean().item(),
        "std": c.std(0).tolist(),
        "scale": m.scale.tolist(),
        "mse": [
            (net(x, decoded) - z[:, 1:]).square().mean().item()
            for net in world.dynamics
        ],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arms", nargs="+", choices=ARMS.keys())
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float)
    p.add_argument("--seed", type=int, default=682)
    p.add_argument("--bank-seed", type=int)
    p.add_argument("--extra", nargs="*", default=["first", "second", "third", "fourth"])
    p.add_argument("--suffix", default="")
    p.add_argument("--judge", default="fourth")
    args = p.parse_args()
    torch.set_float32_matmul_precision("high")
    world = Controller.load(ROOT / f"judge-{args.judge}.pt", "cuda").requires_grad_(
        False
    )
    train, valid = replay(args.extra, args.bank_seed)
    for name in args.arms:
        tag = "codec-" + name + args.suffix
        dest = ROOT / f"{tag}.pt"
        if dest.exists():
            continue
        kind, commands, effect = ARMS[name]
        cfg = {"kind": kind}
        peak = args.lr or (0.005 if kind == "linear" else 0.0008)
        torch.manual_seed(args.seed)
        model = ActionCodec(**cfg).cuda()
        print(time.strftime("%T"), tag, flush=True)
        t = time.monotonic()
        optimize(
            model,
            args.steps,
            args.batch,
            train,
            lambda net, z, u, cw=commands, ew=effect: objective(
                net, z, u, world.dynamics[0], cw, ew
            ),
            peak,
            "cuda",
        )
        model.eval()
        model.calibrate(train[0][:8192, 0], train[1][:8192])
        info = {
            **vars(args),
            "config": cfg,
            "rate": peak,
            "command_weight": commands,
            "effect_weight": effect,
            "params": sum(p.numel() for p in model.parameters()),
            "scores": diagnostics(model, world, *valid),
            "seconds": time.monotonic() - t,
        }
        print(tag, info["scores"]["command_mse"], info["scores"]["mse"], flush=True)
        save({"config": cfg, "net": model.state_dict()}, dest)
        record(info, OUT / f"{tag}.json")
