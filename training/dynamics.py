"""Train search dynamics, an action flow, and independent final evaluators."""

import sys
from types import SimpleNamespace

import torch

from latent_control import Controller
from routes import RouteFlow
from training import judges, refit, route_fit
from training.practice import BATCHES
from training.proposal_data import save
from training.settings import OUT, ROOT, WORK, load, steps

# Fixed learning rates from the pilot study. Each entry is (stride, gated, matrix LR, AdamW LR).
CONFIGS = {
    "reference": (1, False, None, 0.0015),
    "s5": (5, False, 0.012, 0.0008),
    "g5": (5, True, 0.008, 0.0015),
    "s1": (1, False, 0.012, 0.0008),
    "g1": (1, True, 0.004, 0.0008),
}


def world(fit, refitted=True):
    net = Controller.load(
        ROOT / "outcomes" / f"world-roll-{fit}-200.pt", "cuda"
    ).requires_grad_(False)
    if refitted:
        net.dynamics.load_state_dict(
            load(WORK / f"refit-{fit}" / "model-10-50.pt")["state"]
        )
    return net


def sample(z, u, h, batch):
    i = torch.randint(len(z), (batch,), device=z.device)
    # h includes one release block. Index 1 is the start, index 2 is after five actions.
    return z[i, 1], z[i, h[i] + 1], z[i, 0], z[i, 2:17], u[i, :15], h[i] - 1


def trained(fit):
    network = RouteFlow().cuda()
    obj = load(WORK / f"flow-{fit}.pt")
    assert obj["fit"] == fit
    network.load_state_dict(obj["model"])
    return network.eval().requires_grad_(False)


def judge(role, fit, bank, old):
    stride, gated, matrix, adam = CONFIGS[role]
    width = 128 if gated else 384

    def phase(length, window, lr, rate, initial=None):
        args = SimpleNamespace(
            width=width, depth=4, batch=256, steps=steps(length), window=window
        )
        prefix = role + ("-base-" if initial is None else "-fine-")
        label = prefix + judges.name(fit, stride, lr, args.steps, width, 4, 256, window)
        if gated:
            label = "gated-" + label
        if rate is not None:
            label = f"sp{round(rate * 1e6)}-" + label
        judges.train(
            fit,
            stride,
            lr,
            args,
            bank,
            old,
            prefix=prefix,
            initialize=initial,
            sparrow_peak=rate,
            gated=gated,
        )
        return label, load(WORK / f"{label}.pt")

    first, base = phase(72000, 5, adam, matrix)
    fine_lr = 0.0001 if role == "reference" else 0.00005
    _, fine = phase(
        24000, 3, fine_lr, matrix * fine_lr / adam if matrix else None, first
    )
    best = fine if role == "reference" or fine["end"] < base["end"] else base
    save(best, WORK / f"judge-{role}-{fit}.pt")


def main(fit):
    torch.set_float32_matmul_precision("high")
    model = world(fit, False)
    bank = refit.build(fit, model, BATCHES)
    old = route_fit.data(fit)
    refit.train(fit, model.dynamics, bank, old, steps(5000), 5e-5, 10)
    dest = WORK / f"flow-{fit}.pt"
    if not dest.exists():
        args = SimpleNamespace(steps=steps(16000), batch=256, lr=0.003, adam=0.001)
        route_fit.fit_model(fit, args, dest, OUT, bank, sample)
    for role in CONFIGS:
        judge(role, fit, bank, old)


if __name__ == "__main__":
    main(int(sys.argv[1]))
