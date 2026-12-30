"""Short proposal fits with a single data split and an action-conditioned forward loss."""

import argparse
import time

import torch

from latent_control import Controller
from training.action_codec import ActionCodec, ActionPrior
from training.action_search import Planner
from training.optimization import optimize
from training.proposal_data import OUT, ROOT, data, record, save
from training.proposals import make, nll

CONFIGS = {
    "flow": ("flow", {}, 0.002, 512),
    "alt5": ("alternate", {"stride": 5}, 0.0008, 256),
}


def load(tag, device):
    obj = torch.load(ROOT / f"{tag}.pt", weights_only=True, map_location="cpu")
    m = (
        ActionPrior(**obj["kwargs"])
        if obj["kind"] == "learned"
        else make(obj["kind"], **obj["kwargs"])
    )
    m.load_state_dict(obj["net"])
    return m.eval().to(device)


def planner(weights, model, basis=None, device="cpu"):
    world = Controller.load(weights, device)
    net = load(model, device)
    codec = None
    if basis is not None:
        obj = torch.load(ROOT / f"{basis}.pt", map_location="cpu", weights_only=True)
        codec = ActionCodec(**obj["config"])
        codec.load_state_dict(obj["net"])
        codec = codec.to(device).eval()
    return Planner(world, net, codec)


@torch.no_grad()
def diagnostics(model, kind, valid):
    z, u = valid
    torch.manual_seed(2311)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        losses = [
            model.loss(x, a) for x, a in zip(z.split(128), u.split(128), strict=True)
        ]
        result = {"loss": float(torch.stack(losses).mean())}
        if kind == "alternate":
            act = u.reshape(len(u), model.steps, -1)
            raw, pred = model(z[:, :-1], act, z[:, -1])
            other, _ = model(z[:, :-1], act, z[:, -1].roll(1, 0))
            result.update(
                nll=float(nll(raw, act).mean()),
                shuffled_goal_nll=float(nll(other, act).mean()),
                mse=float((pred - z[:, 1:]).square().mean()),
                copy=float(z.diff(dim=1).square().mean()),
            )
    return result


def fit(name, steps, suffix, peak=None, batch=None, seed=3401, extra=()):
    kind, kwargs, lr, b = CONFIGS[name]
    dest = ROOT / f"{name}{suffix}.pt"
    if dest.exists():
        return
    train, valid, _ = data(stride=kwargs.get("stride", 5))
    if extra and kwargs.get("stride", 5) != 5:
        raise ValueError("Practice is recorded every five commands")
    for bank in extra:
        obj = torch.load(ROOT / f"{bank}.pt", weights_only=True, map_location="cuda")
        train = tuple(
            torch.cat([a, obj[k]]) for a, k in zip(train, ("z", "u"), strict=True)
        )
    torch.manual_seed(seed)
    m = make(kind, **kwargs).cuda()
    run = {
        "kind": kind,
        "kwargs": kwargs,
        "steps": steps,
        "lr": peak or lr,
        "batch": batch or b,
        "seed": seed,
        "params": sum(p.numel() for p in m.parameters()),
        "clips": len(train[0]),
        "extra": extra,
    }
    print(time.strftime("%T"), "training", name, run, flush=True)
    start = time.monotonic()
    optimize(
        m,
        steps,
        run["batch"],
        train,
        lambda net, z, u: net.loss(z, u),
        run["lr"],
        "cuda",
    )
    run["seconds"] = time.monotonic() - start
    run.update(diagnostics(m.eval(), kind, valid))
    print(run, flush=True)
    record(run, OUT / f"train-{name}{suffix}.json")
    save({**run, "net": m.state_dict()}, dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="+", choices=list(CONFIGS))
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--suffix", default="")
    p.add_argument("--peak", type=float)
    p.add_argument("--batch", type=int)
    p.add_argument("--seed", type=int, default=3401)
    p.add_argument("--extra", nargs="+", default=[])
    args = p.parse_args()
    torch.set_float32_matmul_precision("high")
    for name in args.names:
        fit(name, args.steps, args.suffix, args.peak, args.batch, args.seed, args.extra)
