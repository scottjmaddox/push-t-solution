"""Collect independent RGB and command clips from ordinary, unrelated resets."""

import argparse
import multiprocessing as mp
import time

import numpy as np

import simulator as cf_data
from simulator import random_walk, resize
from training.settings import STANDARD as ROOT


def movie(job):
    i, u = job
    env = cf_data.env
    env.reset(seed=141000000 + i)
    frames = [resize(type(env).render(env))]
    for a in u:
        env.step(a)
        frames.append(resize(type(env).render(env)))
    return i, np.stack(frames)


def activity(frames):
    return (
        np.abs(np.diff(frames[:, ::5].astype(np.int16), axis=1)).sum((2, 3, 4)).max(1)
    )


def record(n, workers):
    dest = ROOT / "all"
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "commands.npz").exists():
        raise FileExistsError(dest)
    u = random_walk(n, 11101)
    rgb = np.lib.format.open_memmap(
        dest / "rgb.npy", "w+", np.uint8, (n, 26, 48, 48, 3)
    )
    started = time.monotonic()
    with mp.get_context("fork").Pool(workers, initializer=cf_data.initialize) as pool:
        for k, (i, frames) in enumerate(pool.imap_unordered(movie, enumerate(u)), 1):
            rgb[i] = frames
            if k == 512 or k % 4096 == 0:
                print(k, round(time.monotonic() - started, 1), flush=True)
    rgb.flush()
    np.savez(dest / "commands.npz", actions=u)


def subsets(k):
    src = ROOT / "all"
    rgb = np.load(src / "rgb.npy", mmap_mode="r")
    with np.load(src / "commands.npz") as f:
        u = f["actions"]
    if k * 2 > len(u):
        raise ValueError("Not enough clips")
    scores = np.concatenate([activity(rgb[i : i + 128]) for i in range(k, len(u), 128)])
    ranked = k + np.argsort(-scores, kind="stable")[:k]
    np.random.default_rng(11103).shuffle(ranked)
    print("top threshold", scores[ranked - k].min(), "median", np.median(scores))
    for label, ids in [("uniform", np.arange(k)), ("active", ranked)]:
        dest = ROOT / label
        dest.mkdir(parents=True, exist_ok=True)
        frames = np.lib.format.open_memmap(
            dest / "rgb.npy", "w+", np.uint8, (k, *rgb.shape[1:])
        )
        for i in range(0, k, 256):
            frames[i : i + 256] = rgb[ids[i : i + 256]]
        frames.flush()
        np.savez(dest / "commands.npz", actions=u[ids], ids=ids)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count", type=int, default=131072)
    p.add_argument("--keep", type=int, default=16384)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--existing", action="store_true")
    args = p.parse_args()
    if not args.existing:
        record(args.count, args.workers)
    subsets(args.keep)
