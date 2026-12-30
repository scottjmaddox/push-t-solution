"""Learn an image-based check on the effect of the full command sequence."""

import multiprocessing as mp
import time

import numpy as np
import torch

import simulator as sim
from image_agreement import VisualAction
from open_loop import Ensemble, Refinement, perturbations, sample_commands
from simulator import frame, random_walk
from training.agreement import CACHE, model, records, train
from training.dynamics import trained, world
from training.optimization import optimize_ema as optimize
from training.practice import BATCHES, start
from training.pretrain import augment_rgb
from training.proposal_data import save
from training.route_data import sessions
from training.settings import ROOT as PRACTICE
from training.settings import SMOKE, WORK, load, steps

BASE = WORK
DATA = WORK / "visual-actions.pt"
CHECK = {53: 225, 51: 226, 52: 227}
ROOT = WORK / "excitation"
FIRST = 877000000
SIZE = 16 if SMOKE else 1024


class Flow:
    """Collect additional image pairs by executing the best 16 of 54 proposals."""

    def __init__(self):
        self.models = [world(fit) for fit in (51, 52, 53)]
        self.world = Ensemble([m.dynamics for m in self.models])
        self.runner = None
        self.flow = trained(53)

    def propose(self, x, g, rng):
        actions, h = sample_commands(self.flow, x, g, rng, 6)
        return actions, h * 5

    def refine(self, x, g, u, h):
        if self.runner is None:
            self.runner = Refinement(self.world, x, g, u, h, 0.006, True)
        return self.runner.run(x, g, u, h, steps(180), 0.025)

    @torch.no_grad()
    def candidates(self, start, goal, seed):
        rng = torch.Generator(device="cuda").manual_seed(seed)
        rgb = np.concatenate([start, goal])
        x, g = torch.stack([model.encode(rgb) for model in self.models]).chunk(2, 1)
        u, h = self.propose(x, g, rng)
        u = self.refine(x, g, u, h)
        return x, g, u, h

    def rank(self, x, g, u, h, seed):
        base = self.world.errors(x, g, u, h).mean((0, 1, -1)).sqrt()
        rng = torch.Generator(device="cuda").manual_seed(seed + 123456)
        costs = perturbations(self.world, x, g, u, h, 0.01, 16, rng)
        return {"base": base, "robust": costs.square().mean(-1).sqrt()}


def take(u, h, cost, n):
    batch = torch.arange(len(h), device=h.device)[:, None]
    idx = cost.argsort(1)[:, :n]
    return u[batch, idx], h[batch, idx]


def execute(job):
    seed, u, h = job
    env = sim.env
    env.reset(seed=int(seed))
    initial = frame()
    for a in u[:h]:
        env.step(a)
    endpoint = frame()
    for a in u[h : h + 5]:
        env.step(a)
    return initial, np.stack([endpoint, frame()])


@torch.no_grad()
def collect_outcomes(pool, bank, batches):
    seeds, images, _ = sessions(PRACTICE / bank)
    size = 4 if SMOKE else 32
    assert len(seeds) >= batches * size
    net = Flow()
    start = time.perf_counter()
    for j in range(batches):
        path = CACHE / bank / f"{j}.pt"
        if path.exists():
            continue
        s = slice(j * size, (j + 1) * size)
        reset = seeds[s]
        # A previous controller reached the desired outcome using 100 commands.
        # The current planner receives its first and last images only.
        x = images[s, 0, 0]
        g = images[s, -1, -1]
        seed = int(reset[0]) + 7200000
        a, b, u, h = net.candidates(x, g, seed)
        predicted = net.rank(a, b, u, h, seed)["robust"]
        u, h = take(u, h, predicted, 16)
        jobs = [
            (seed0, cmd, n)
            for seed0, sequence, span in zip(
                reset, u.cpu().numpy(), h.cpu().numpy(), strict=True
            )
            for cmd, n in zip(sequence, span, strict=True)
        ]
        result = pool.map(execute, jobs, chunksize=3)
        np.testing.assert_array_equal(
            np.stack([v for v, _ in result]), np.repeat(x, 16, axis=0)
        )
        frames = np.stack([v for _, v in result]).reshape(size, 16, 2, 48, 48, 3)
        save(
            {
                "ids": torch.tensor(reset),
                "rgb": torch.from_numpy(np.stack([x, g], axis=1)),
                "u": u.cpu(),
                "h": h.cpu(),
                "end": torch.from_numpy(frames),
                "cost": predicted.sort(1).values[:, :16].cpu(),
            },
            path,
        )
        if j % 4 == 0:
            print(
                bank,
                j,
                round(time.perf_counter() - start, 2),
                round(float(predicted.amin(1).median()), 4),
                flush=True,
            )


def images(job):
    seed, actions = job
    first = start(seed)
    env = sim.env
    for u in actions:
        env.step(u)
    return np.stack([first, frame()])


def walks(i):
    seed = FIRST + i * SIZE
    u = random_walk(SIZE, seed, length=80)
    length = 5 * np.random.default_rng(seed + 1).integers(1, 16, SIZE)
    u[np.arange(80) >= length[:, None]] = 0
    return seed, u, length


def collect(pool, batches):
    begin = time.monotonic()
    for i in range(batches):
        path = ROOT / f"{i}.pt"
        if path.exists():
            continue
        seed, u, h = walks(i)
        jobs = [
            (seed + j, a[: n + 5]) for j, (a, n) in enumerate(zip(u, h, strict=True))
        ]
        pairs = pool.map(images, jobs, chunksize=8)
        save(
            {
                "seed": seed,
                "u": torch.from_numpy(u),
                "rgb": torch.from_numpy(np.stack(pairs)),
            },
            path,
        )
        if not i % 8:
            print(i, round(time.monotonic() - begin, 1), flush=True)


def make_data():
    if DATA.exists():
        return

    def optimized(j):
        d = load(WORK / "joint-play" / f"{j}.pt")
        h = d["h"]
        # Every episode includes a final five-command release block.
        starts = d["rgb"][: len(h)].repeat_interleave(h.size(1), 0)
        last = (h.flatten() // 5 + 1).cumsum(0) - 1
        assert last[-1] + 1 == len(d["frames"])
        return torch.stack([starts, d["frames"][last]], 1), d["u"].flatten(0, 1)

    def play(j):
        d = load(ROOT / f"{j}.pt")
        return d["rgb"], d["u"]

    groups = {}
    for name, fn in (("practice", optimized), ("play", play)):
        for split, ids in (("val", range(8)), ("train", range(8, BATCHES))):
            items = [fn(j) for j in ids]
            groups[name + "-" + split] = tuple(
                torch.cat(v) for v in zip(*items, strict=True)
            )
            print(name, split, len(items[0][0]) * len(ids), flush=True)
    save(groups, DATA)


def destination(fit):
    return BASE / f"visual-{fit}.pt"


@torch.no_grad()
def validation(net, data):
    metrics = {}
    for k in ("practice", "play"):
        a, b = data[k + "-val"]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            residual = torch.cat(
                [net(x, u) for x, u in zip(a.split(128), b.split(128), strict=True)]
            )
        d = residual.square().mean(1)
        metrics[k + "_mean"] = float(d.sqrt().mean())
        metrics[k + "_median"] = float(d.sqrt().median())
        metrics[k + "_log"] = float((d + 0.01**2).log().mean())
    metrics["valid"] = (metrics["practice_log"] + metrics["play_log"]) / 2
    return metrics


def fit_model(data, fit):
    rate = 0.009
    updates = steps(12000)
    path = destination(fit)
    if path.exists():
        return load(path)["metrics"]
    prior = model("free", seed=CHECK[fit])
    torch.manual_seed(35600 + fit)
    net = VisualAction().cuda()
    first, second = (data[k + "-train"] for k in ("practice", "play"))
    net.cov.copy_(prior.cov)
    net.basis.copy_(prior.basis)

    def loss(_):
        i = torch.randint(len(first[0]), (128,), device="cuda")
        j = torch.randint(len(second[0]), (128,), device="cuda")
        x, u = (torch.cat([a[i], b[j]]) for a, b in zip(first, second, strict=True))
        r = net(augment_rgb(x, 1.0), u)
        d = r.square().mean(-1) + 0.01**2
        root = d.sqrt().mean()
        log = d.log().mean()
        return 0.01 * log, torch.stack([root, log])

    print("visual", fit, updates, rate, flush=True)
    ema, curve = optimize(net, loss, torch.device("cuda"), updates, rate, rate / 4)
    row = {
        "fit": fit,
        "steps": updates,
        "peak": rate,
        "parameters": sum(p.numel() for p in net.parameters()),
        **validation(ema, data),
    }
    save({"metrics": row, "state": ema.state_dict(), "curve": curve}, path)
    print("chosen", row, flush=True)
    return row


if __name__ == "__main__":
    with mp.get_context("fork").Pool(
        2 if SMOKE else 10, initializer=sim.initialize
    ) as pool:
        torch.set_float32_matmul_precision("high")
        collect(pool, BATCHES)
        collect_outcomes(pool, "natural6", 2 if SMOKE else 256)
    examples, valid = records()
    for seed in CHECK.values():
        train("free", examples, valid, seed)
    del examples, valid
    make_data()
    with torch.cuda.stream(torch.cuda.Stream()):
        data = load(DATA, "cuda")
        for fit in CHECK:
            fit_model(data, fit)
