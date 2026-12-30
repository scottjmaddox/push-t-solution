"""Collect image transitions from a learned proposal planner without task feedback."""

import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack

import numpy as np
import torch

from training.optimization import encode_bank, read_encoder
from training.proposal_data import HELD, OUT, ROOT, STANDARD, record, save, train_judge
from training.proposal_fit import planner
from training.settings import ENCODER
from training.workers import (
    BATCH,
    BLOCKS,
    WORKERS,
    advance,
    initialize,
    parallel,
    start,
    validate,
)


def collect(name, sessions, base, judge, prior, options, basis=None):
    dest = ROOT / name
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "commands.npz").exists():
        return
    if sessions % BATCH:
        raise ValueError("Supply a multiple of the collection batch")
    source = np.load(STANDARD / "all" / "rgb.npy", mmap_mode="r")
    ids = base + np.arange(sessions)
    goal = np.random.default_rng(base).permutation(len(source) - HELD)[:sessions]
    frames = np.lib.format.open_memmap(
        dest / "rgb.npy", "w+", np.uint8, (sessions * BLOCKS, 6, 48, 48, 3)
    )
    frames = frames.reshape(sessions, BLOCKS, 6, 48, 48, 3)
    commands = np.empty((sessions, BLOCKS, 25, 2), np.float32)
    with ExitStack() as stack:
        pools = [
            stack.enter_context(
                ProcessPoolExecutor(
                    1, mp_context=mp.get_context("fork"), initializer=initialize
                )
            )
            for _ in range(WORKERS)
        ]
        for i in range(0, sessions, BATCH):
            sl = slice(i, i + BATCH)
            x = parallel(pools, start, ids[sl])
            if i == 0:
                torch.set_float32_matmul_precision("high")
                policy = planner(
                    ROOT / f"judge-{judge}.pt", prior, basis, device="cuda"
                )
                assert policy.world.motor is None
            g = source[goal[sl], 0]
            for t in range(BLOCKS):
                u = policy.act(x, g, seed=base + i + t, **options)
                assert (np.abs(u) <= 1).all()
                commands[sl, t] = u
                frames[sl, t, 0] = x
                frames[sl, t, 1:] = obs = parallel(pools, advance, u)
                x = obs[:, -1]
            print(time.strftime("%T"), i + BATCH, flush=True)
    frames.flush()
    np.savez(
        dest / "commands.npz",
        actions=commands.reshape(-1, 25, 2),
        frame_stride=5,
        ids=ids,
        goal=goal,
    )
    record(
        {
            "sessions": sessions,
            "base": base,
            "judge": judge,
            "model": prior,
            "search": options,
            "basis": basis,
        },
        OUT / f"collection-{name}.json",
    )


def cache(name, sessions):
    if (ROOT / f"{name}.pt").exists():
        return
    dest = ROOT / name
    validate(dest, sessions)
    encoder, _ = read_encoder(ENCODER, "cuda", load_predictor=False)
    coords = torch.load(
        ROOT / "random.pt", mmap=True, map_location="cpu", weights_only=True
    )
    rgb = np.load(dest / "rgb.npy", mmap_mode="r")
    with np.load(dest / "commands.npz") as f:
        u = torch.from_numpy(f["actions"])
        assert np.all(f["goal"] < len(coords["z"]) - HELD)
    z = encode_bank(encoder, [rgb], 1, "cuda").cpu()
    save({"z": (z - coords["mean"]) / coords["scale"], "u": u}, ROOT / f"{name}.pt")


if __name__ == "__main__":
    import json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--base", type=int, default=381000000)
    p.add_argument("--sessions", type=int, default=8192)
    p.add_argument("--judge", default="random")
    p.add_argument("--prior", default="flow")
    p.add_argument("--basis")
    p.add_argument(
        "--rgb-only",
        action="store_true",
        help="Verify RGB for joint replay without caching old embeddings",
    )
    p.add_argument(
        "--options",
        type=json.loads,
        default={"samples": 32, "restarts": 4, "rounds": 6, "population": 24},
    )
    p.add_argument("--train", action="store_true")
    p.add_argument("--also", nargs="*", default=[])
    args = p.parse_args()
    collect(
        args.name,
        args.sessions,
        args.base,
        args.judge,
        args.prior,
        args.options,
        args.basis,
    )
    if args.rgb_only:
        if args.train:
            p.error("RGB-only collections are for joint training")
        validate(ROOT / args.name, args.sessions)
    else:
        cache(args.name, args.sessions)
    if args.train:
        train_judge(args.name, extra=(*args.also, args.name))
