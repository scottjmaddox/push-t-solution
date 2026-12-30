"""Infer two action coordinates from the terminal change in the learned codes."""

import torch
from torch import nn

from image_agreement import CommandProjection
from training.dynamics import world
from training.optimization import train_steps
from training.practice import BATCHES
from training.proposal_data import save
from training.refit import build
from training.settings import (
    OUT,
    SMOKE,
    TRAINING,
    WORK,
    encode,
    load,
    steps,
    write_table,
)
from transformer import SwiGLU, rms

CACHE = WORK / "decisions"


class Agreement(CommandProjection):
    def __init__(self, kind, width=256, *, inputs=192):
        super().__init__()
        self.kind = kind
        self.initial = nn.Linear(inputs, width)
        self.layers = nn.ModuleList([SwiGLU(width) for _ in range(2)])
        self.out = nn.Linear(width, 2, bias=False)
        self.register_buffer("cov", torch.eye(160))
        if kind == "sum":
            self.register_buffer("basis", torch.eye(2).repeat(80, 1))
        else:
            self.basis = nn.Parameter(torch.randn(160, 2) * 0.1)

    def coordinate(self, x):
        z = self.initial(x)
        for layer in self.layers:
            z = z + layer(rms(z))
        return self.out(rms(z)).float()

    def forward(self, x, y, u):
        difference = self.coordinate(y) - self.coordinate(x)
        with torch.autocast("cuda", enabled=False):
            return difference - u.flatten(-2) @ self.normalized_basis()


@torch.no_grad()
def cache(fit, source="natural6", *, encoder=None):
    dest = WORK / "achieved" / f"{source}-{fit}.pt"
    if not dest.exists():
        enc = world(fit) if encoder is None else encoder
        rows = []
        for j in range(2 if SMOKE else 256):
            raw = load(CACHE / source / f"{j}.pt")
            h = raw["h"]
            x = encode(enc, raw["rgb"][:, 0].numpy()).cpu()
            arrived = encode(enc, raw["end"].numpy()).cpu()
            rows.append((x[:, None].expand(-1, h.size(1), -1), raw["u"], h, arrived))
            if j % 32 == 0:
                print("Encoding", fit, j, flush=True)
        save(tuple(torch.cat(t) for t in zip(*rows, strict=True)), dest)
    return tuple(v.cuda() for v in load(dest))


def observations(achieved, n=4 if SMOKE else 512):
    # Split whole resets. Flatten only after splitting alternatives.
    return [
        tuple(v[s].flatten(0, 1) for v in achieved) for s in (slice(n, None), slice(n))
    ]


def records():
    fresh = []
    earlier = []
    for fit in TRAINING:
        train, valid = observations(cache(fit))
        fresh.append((train, valid))
        z, u, h = build(fit, None, BATCHES)[0]
        earlier.append((z[:, 1], u.reshape(-1, 80, 2), z[torch.arange(len(h)), h + 1]))

    def pack(items):
        return (
            torch.cat([t[0] for t in items], -1),
            torch.cat([t[-1] for t in items], -1),
            items[0][1],
        )

    parts = []
    for s in range(2):
        parts.append(pack([(r[s][0], r[s][1], r[s][-1][:, 1]) for r in fresh]))
    return tuple(
        torch.cat(v) for v in zip(parts[0], pack(earlier), strict=True)
    ), parts[1]


def identifier(kind, seed):
    return f"agreement-{kind}" + (f"-{seed}" if seed != 225 else "")


def model(kind, device="cuda", seed=225):
    net = Agreement(kind)
    net.load_state_dict(load(WORK / f"{identifier(kind, seed)}.pt")["state"])
    return net.eval().requires_grad_(False).to(device)


def train(kind, examples, valid, seed=225, *, label=None):
    curves = []
    choices = []
    for peak in (0.001, 0.003):
        torch.manual_seed(seed)
        net = Agreement(kind, inputs=examples[0].size(-1)).cuda()
        a = examples[-1].flatten(1)
        net.cov.copy_((a.double().T @ a.double()) / len(a))

        def update(net=net, a=a):
            ids = torch.randint(len(a), (512,), device=a.device)
            err = net(*(v[ids] for v in examples))
            return (err.square().mean(-1) + 0.01**2).sqrt().mean()

        @torch.no_grad()
        def check(net=net):
            err = net(*valid).square().mean(-1).sqrt()
            return {
                "valid": float(err.mean()),
                "median": float(err.median()),
                "p90": float(err.quantile(0.9)),
            }

        best, rows = train_steps(net, update, check, steps(12000), peak)
        curves.extend({"peak": peak, **row} for row in rows)
        choices.append(best)
        print(kind, peak, best["selected"], best["best"], flush=True)
    label = label or identifier(kind, seed)
    save(min(choices, key=lambda b: b["best"]), WORK / f"{label}.pt")
    write_table(OUT / f"{label}.csv", curves)
