"""Roll out five consecutive plans per reset, then refit the dynamics."""

import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack

import numpy as np
import torch

from simulator import make_simulator, resize
from training.optimization import schedule
from training.proposal_data import HELD, OUT, ROOT, STANDARD, record, save
from training.proposal_fit import planner
from training.route_data import cache
from training.route_fit import data
from training.settings import SMOKE, load, steps, tag
from training.smooth_search import candidates, select
from training.workers import parallel

CACHE = ROOT / "outcomes"
REPORT = OUT / "rollouts"
BATCH, WORKERS = (4, 2) if SMOKE else (256, 16)
PLANS = 5
COUNT = 4 * BATCH if SMOKE else 8192


def collector(fit, refitted=False):
    label = tag("full", fit)
    path = (
        CACHE / f"world-roll-{fit}-200.pt" if refitted else ROOT / f"judge-{label}.pt"
    )
    model = planner(path, f"inv-{label}", f"codec-{label}", device="cuda")
    options = {
        "samples": 1,
        "sigma": 0.35,
        "restarts": 10,
        "population": 48,
        "rounds": 12,
        "elites": 8,
        "shortlist": 3,
        "temp": 0.65,
        "renewal": {"horizons": [5, 10, 15, 20, 25, 30, 40, 50, 60, 75]},
    }
    return model, options


def init():
    global sims
    import cv2

    cv2.setNumThreads(1)
    sims = [make_simulator() for _ in range(BATCH // WORKERS)]


def start(ids):
    imgs = []
    for env, i in zip(sims, ids, strict=True):
        env.reset(seed=int(i))
        imgs.append(resize(type(env).render(env)))
    return np.stack(imgs)


def apply(batch):
    # Training observes only RGB and the executed actions. Keep simulator state
    # continuous across successive plans, even if the goal is incidentally hit.
    imgs = np.empty((len(batch), 15, 48, 48, 3), np.uint8)
    for out, env, (h, cmd) in zip(imgs, sims, batch, strict=True):
        for j, u in enumerate(cmd[:h], 1):
            env.step(u)
            if j % 5 == 0:
                out[j // 5 - 1] = resize(type(env).render(env))
        out[h // 5 :] = out[h // 5 - 1]
    return imgs


@torch.inference_mode()
def collect(fit, count, pools):
    source = np.load(STANDARD / "all" / "rgb.npy", mmap_mode="r")
    folder_out = CACHE / f"play-{fit}"
    agent, opts = collector(fit)
    clock = time.monotonic()
    for k in range(count // BATCH):
        dest = folder_out / f"{k}.pt"
        if dest.exists():
            continue
        seed = 410000000 + 1000000 * fit + k * BATCH
        rng = np.random.default_rng(seed)
        ids = seed + np.arange(BATCH)
        goals = rng.integers(len(source) - HELD, size=BATCH)
        images = parallel(pools, start, ids)
        x, g = agent.world.encode(np.concatenate([images, source[goals, 0]])).chunk(2)
        prev = x
        records = []
        rows = torch.arange(BATCH, device=x.device)
        for j in range(PLANS):
            plan_seed = seed + 10 * j
            u, e, h = candidates(agent, x, g, prev, **dict(opts, seed=plan_seed))
            # Balance typical winning plans with other plausible durations.
            slack = float(rng.choice([0.0, 0.015]))
            best, length, _ = select(u, e, h, slack)
            random_h = torch.as_tensor(
                rng.integers(0, len(h), size=BATCH), device=x.device
            )
            alternate = u[rows, random_h, e[rows, random_h].argmin(1)]
            choose = torch.as_tensor(rng.random(BATCH) < 0.5, device=x.device)
            cmd = torch.where(choose[:, None, None], best, alternate)
            length = torch.where(choose, length, h[random_h])
            items = np.empty(BATCH, dtype=object)
            items[:] = list(zip(length.cpu().tolist(), cmd.cpu().numpy(), strict=True))
            obs = parallel(pools, apply, items)
            obs = agent.world.encode(obs.reshape(-1, 48, 48, 3)).view(BATCH, 15, 64)
            records.append(
                {
                    "prev": prev,
                    "x": x,
                    "g": g,
                    "length": length,
                    "cmd": cmd,
                    "observed": obs,
                    "chosen": choose,
                }
            )
            path = torch.cat([x[:, None], obs], dim=1)
            prev = path[rows, length // 5 - 1]
            x = path[rows, length // 5]
        data = {
            key: torch.stack([r[key].cpu() for r in records], 1) for key in records[0]
        }
        assert torch.isfinite(data["observed"]).all()
        save(
            dict(ids=torch.from_numpy(ids), goals=torch.from_numpy(goals), **data), dest
        )
        print(
            time.strftime("%T"),
            fit,
            (k + 1) * BATCH,
            round(time.monotonic() - clock, 1),
            flush=True,
        )


def archive(fit):
    parts = []
    for k in range(COUNT // BATCH):
        bank = torch.load(
            CACHE / f"play-{fit}" / f"{k}.pt", map_location="cpu", weights_only=True
        )
        z = torch.cat(
            [bank["prev"][:, :, None], bank["x"][:, :, None], bank["observed"]], 2
        )
        parts.append(
            (
                z.flatten(0, 1),
                bank["cmd"].flatten(0, 1).view(-1, 15, 10),
                bank["length"].flatten() // 5,
            )
        )
    return [
        tuple(torch.cat(v).cuda() for v in zip(*seq, strict=True))
        for seq in (parts[2:], parts[:2])
    ]


def segment(new, old, n, steps):
    """Half recent planner outcomes, half earlier experience. Use real motion history."""
    z, u, length = new
    ids = torch.randint(len(z), (n,), device=z.device)
    t = (torch.rand(n, device=z.device) * (length[ids] - steps + 1).clamp_min(1)).long()
    ix = torch.arange(steps, device=z.device)
    offset = t[:, None] + ix
    active = offset < length[ids, None]
    fresh = z[ids[:, None], t[:, None] + torch.arange(steps + 2, device=z.device)]
    cmd = u[ids[:, None], offset]
    a, b = old
    i = torch.randint(len(a), (n,), device=z.device)
    s = torch.randint(21 - steps, (n,), device=z.device)
    past = a[
        i[:, None],
        (s[:, None] + torch.arange(-1, steps + 1, device=z.device)).clamp_min(0),
    ]
    actions = b[i[:, None], s[:, None] + ix]
    return (
        torch.cat([fresh, past]),
        torch.cat([cmd, actions]),
        torch.cat([active, torch.ones_like(active)]),
    )


def loss(net, z, u, mask, teacher):
    if teacher:
        pred = net.step(z[:, :-2], z[:, 1:-1], u)
    else:
        pred = net(z[:, 1], u.view(len(u), -1, 2), prev=z[:, 0])
    err = ((pred - z[:, 2:]).square().mean(-1) + 0.03**2).sqrt()
    return ((err * mask).sum(1) / mask.sum(1)).mean()


@torch.no_grad()
def validate(nets, valid, old):
    z, u, h = valid
    pred = torch.stack(
        [net(z[:, 1], u.view(len(u), -1, 2), prev=z[:, 0]) for net in nets]
    )
    err = (pred.mean(0) - z[:, 2:]).square().mean(-1).sqrt()
    ix = torch.arange(len(h), device=z.device)
    end = err[ix, h - 1]
    result = {
        "first": float(err[:, 0].mean()),
        "end": float(end.mean()),
        "long": float(end[h > 5].mean()),
        "median": float(end.median()),
        "p90": float(end.quantile(0.90)),
    }
    a, b = old
    p = torch.stack([net(a[:, 0], b[:, :5].reshape(len(a), 25, 2)) for net in nets])
    result["old25"] = float(
        (p.mean(0)[:, -1] - a[:, 5]).square().mean(-1).sqrt().mean()
    )
    return result


WINDOW = {"teacher": 5, "roll": 5, "long5": 5, "long10": 10, "long15": 15}


def destination(fit, kind, lr):
    return f"{kind}-{fit}-{round(lr * 1e6)}"


def train(fit, kind, peak, bank, legacy, steps):
    window = WINDOW[kind]
    name = destination(fit, kind, peak)
    dest = CACHE / f"{name}.pt"
    if dest.exists():
        return
    torch.manual_seed(17600 + fit)
    agent, _ = collector(fit)
    nets = agent.world.dynamics
    start = time.monotonic()
    stats = {"fit": fit, "kind": kind, "peak": peak, "steps": steps, "curve": []}
    stats["window"] = window
    lr = torch.zeros((), device="cuda")
    opt = torch.optim.AdamW(
        nets.parameters(), lr=lr, weight_decay=0.01, capturable=True, fused=True
    )

    def update():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            value = sum(
                loss(net, *segment(bank[0], legacy[0], 64, window), kind == "teacher")
                for net in nets
            )
        value.backward()
        torch.nn.utils.clip_grad_norm_(nets.parameters(), 1.0)
        opt.step()
        return value.detach()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        best = float("inf")
        for i in range(steps + 1):
            if i:
                lr.fill_(peak * schedule(i, steps))
                if i <= 5:
                    value = update()
                else:
                    if i == 6:
                        with torch.cuda.graph(graph):
                            value = update()
                    graph.replay()
            if i % 500 == 0 or i == steps:
                metrics = validate(nets, bank[1], legacy[1])
                row = {
                    "step": i,
                    "elapsed": round(time.monotonic() - start, 2),
                    "loss": float(value) if i else None,
                    **metrics,
                }
                stats["curve"].append(row)
                print(name, row, flush=True)
                if metrics["end"] < best:
                    best = metrics["end"]
                    state = {k: v.cpu().clone() for k, v in nets.state_dict().items()}
                    stats["selected"] = i
    torch.cuda.current_stream().wait_stream(stream)
    save({"state": state, "fit": fit, "kind": kind, "lr": peak}, dest)
    record(stats, REPORT / f"{name}.json")


def main(fit):
    torch.set_float32_matmul_precision("high")
    with ExitStack() as stack:
        pools = [
            stack.enter_context(
                ProcessPoolExecutor(
                    1, mp_context=mp.get_context("fork"), initializer=init
                )
            )
            for _ in range(WORKERS)
        ]
        parallel(pools, start, np.arange(BATCH))
        collect(fit, COUNT, pools)
    cache(fit)
    train(fit, "roll", 0.0002, archive(fit), data(fit), steps(3000))
    world = load(ROOT / f"judge-{tag('full', fit)}.pt")
    weights = load(CACHE / f"roll-{fit}-200.pt")["state"]
    for key, v in weights.items():
        assert "dynamics." + key in world["net"]
        world["net"]["dynamics." + key] = v
    save(world, CACHE / f"world-roll-{fit}-200.pt")


if __name__ == "__main__":
    main(int(sys.argv[1]))
