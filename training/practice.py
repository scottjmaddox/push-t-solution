"""Collect the shared dataset of joint open-loop plans and their actual outcomes."""

import multiprocessing as mp
import time

import numpy as np
import torch

import simulator as sim
from open_loop import Ensemble, Refinement
from simulator import frame
from training.collect import collector
from training.guarded_smoothing import smooth
from training.proposal_data import save
from training.settings import SMOKE, TRAINING, WORK, encode, load, steps
from training.smooth_search import candidates
from training.timed_fit import fit_model
from training.timed_fit import load as timed
from training.timed_search import TimedPlanner

BATCH = 4 if SMOKE else 128
BATCHES = 16 if SMOKE else 128


def agent(fit):
    base, opts = collector(fit, True)
    model = TimedPlanner(base, timed(fit), mixed=True)
    model.idle_weight = 0.5
    return model, opts


def bundle():
    models = [agent(fit) for fit in TRAINING]
    return models, Ensemble([m.world.dynamics for m, _ in models])


def start(seed):
    # Let the simulator settle before the one and only observation.
    env = sim.env
    env.reset(seed=int(seed))
    for _ in range(5):
        env.step(np.zeros(2, np.float32))
    return frame()


def act(job):
    seed, u, length = job
    initial = start(seed)
    frames = []
    for i, command in enumerate(u[: length + 5], 1):
        sim.env.step(command)
        if i % 5 == 0:
            frames.append(frame())
    return initial, np.stack(frames)


@torch.no_grad()
def plans(model, opts, x, g, seed, count):
    bank, mse, hs = candidates(model, x, g, x, **dict(opts, seed=seed))
    values, indices = mse.min(2)
    # Keep the best few distinct horizons per reset. Every candidate is smoothed.
    rank = (values * torch.exp(0.01 * hs)).argsort(1)[:, :count]
    row = torch.arange(len(x), device=x.device)[:, None]
    cmd = bank[row, rank, indices[row, rank]]
    h = hs[rank]
    v = values[row, rank]
    starts = x.repeat_interleave(count, 0)
    goals = g.repeat_interleave(count, 0)
    out, cost, _, _ = smooth(
        model.world.dynamics,
        starts,
        goals,
        starts,
        cmd.flatten(0, 1),
        h.flatten(),
        x.new_zeros((len(starts), 2)),
        v.flatten(),
        values.repeat_interleave(count, 0).sqrt(),
        hs,
    )
    out = torch.nn.functional.pad(out, (0, 0, 0, 5))
    return out.view(len(x), count, 80, 2), h, cost.view(len(x), count).sqrt()


@torch.no_grad()
def collect(pool, fit, batches, kind):
    net, opts = agent(fit)
    t0 = time.monotonic()
    count = 4
    for k in range(batches):
        file = WORK / f"{kind}-{fit}" / f"{k}.pt"
        if file.exists():
            continue
        seed = 826000000 + (fit - 51) * 1000000 + 2 * k * BATCH
        ids = seed + np.arange(2 * BATCH)
        if kind == "near":
            prior = torch.load(WORK / f"play-{fit}" / f"{k}.pt", weights_only=True)
            assert prior["seed"] == seed
            # A separate search tries to reproduce a post-release observation.
            # Only the original pixels are reused. Never give it the actions.
            after = (prior["h"].flatten() // 5 + 1).cumsum(0)[::count] - 1
            rgb = torch.cat([prior["rgb"][:BATCH], prior["frames"][after]]).numpy()
        else:
            rgb = np.stack(pool.map(start, ids, chunksize=2))
        x, g = net.world.encode(rgb).chunk(2)
        u, h, score = plans(
            net, opts, x, g, seed + (500000 if kind == "near" else 0), count
        )
        actions = u.cpu().numpy()
        lengths = h.cpu().numpy()
        jobs = [
            (ids[i], actions[i, j], lengths[i, j])
            for i in range(BATCH)
            for j in range(count)
        ]
        results = pool.map(act, jobs, chunksize=2)
        np.testing.assert_array_equal(
            np.stack([a for a, _ in results]), np.repeat(rgb[:BATCH], count, axis=0)
        )
        frames = np.concatenate([b for _, b in results])
        valid = torch.arange(16, device=x.device) < (h[:, :, None] // 5 + 1)
        z = x.new_zeros((BATCH, count, 16, 64))
        z[valid] = encode(net.world, frames)
        assert not u[torch.arange(80, device=x.device) >= h[:, :, None]].any()
        save(
            {
                "seed": seed,
                "rgb": torch.from_numpy(rgb),
                "x": x.cpu(),
                "g": g.cpu(),
                "h": h.cpu(),
                "u": u.cpu(),
                "score": score.cpu(),
                "z": z.cpu(),
                "frames": torch.from_numpy(frames),
            },
            file,
        )
        print(
            fit,
            k,
            round(time.monotonic() - t0, 1),
            round(float(h.float().mean()), 1),
            round(float(score.mean()), 3),
            flush=True,
        )


@torch.no_grad()
def practice(pool, batches):
    models, world = bundle()
    runner = None
    t0 = time.monotonic()
    for k in range(batches):
        dest = WORK / "joint-play" / f"{k}.pt"
        if dest.exists():
            continue
        source = load(WORK / "near-53" / f"{k}.pt")
        random = load(WORK / "play-53" / f"{k}.pt")
        seed = source["seed"]
        assert seed == random["seed"]
        rgb = source["rgb"].clone()
        # Half the goals are the outcomes of prior, independent actions.
        rgb[BATCH::2] = random["rgb"][BATCH::2]
        x, g, u, h = [], [], [], []
        for model, opts in models:
            a, b = model.world.encode(rgb.numpy()).chunk(2)
            commands, durations, _ = plans(model, opts, a, b, seed + 700000, 2)
            x.append(a)
            g.append(b)
            u.append(commands)
            h.append(durations)
        x, g, u, h = torch.stack(x), torch.stack(g), torch.cat(u, 1), torch.cat(h, 1)
        if runner is None:
            runner = Refinement(world, x, g, u, h, 0.002, True)
        result = runner.run(x, g, u, h)
        scores = world.errors(x, g, result, h).mean((0, 1, -1)).sqrt()
        actions = result.cpu().numpy()
        lengths = h.cpu().numpy()
        jobs = [
            (seed + i, actions[i, j], duration)
            for i, options in enumerate(lengths)
            for j, duration in enumerate(options)
        ]
        observations = pool.map(act, jobs, chunksize=3)
        np.testing.assert_array_equal(
            np.stack([obs for obs, _ in observations]),
            np.repeat(rgb[:BATCH].numpy(), h.size(1), axis=0),
        )
        save(
            {
                "seed": seed,
                "rgb": rgb,
                "u": result.cpu(),
                "h": h.cpu(),
                "score": scores.cpu(),
                "frames": torch.from_numpy(
                    np.concatenate([v for _, v in observations])
                ),
            },
            dest,
        )
        print(
            k,
            round(time.monotonic() - t0, 1),
            round(float(scores.median()), 4),
            flush=True,
        )


if __name__ == "__main__":
    with mp.get_context("fork").Pool(
        2 if SMOKE else 16, initializer=sim.initialize
    ) as pool:
        torch.set_float32_matmul_precision("high")
        for t in TRAINING:
            fit_model(t, steps(10000))
        for kind in ("play", "near"):
            collect(pool, 53, BATCHES, kind)
        practice(pool, BATCHES)
