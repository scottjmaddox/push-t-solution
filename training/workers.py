"""Each worker keeps its own physical scenes alive between command sequences."""

import numpy as np

from simulator import make_simulator, resize
from training.settings import SMOKE

BATCH, BLOCKS, WORKERS = (8, 4, 2) if SMOKE else (512, 4, 8)


def initialize():
    global sims
    import cv2

    cv2.setNumThreads(1)
    sims = [make_simulator() for _ in range(BATCH // WORKERS)]


def start(ids):
    frames = []
    for env, i in zip(sims, ids, strict=True):
        env.reset(seed=int(i))
        frames.append(resize(type(env).render(env)))
    return np.stack(frames)


def advance(plans):
    images = []
    for env, us in zip(sims, plans, strict=True):
        frames = []
        for t, u in enumerate(us, 1):
            env.step(u)
            if t % 5 == 0:
                frames.append(resize(type(env).render(env)))
        images.append(frames)
    return np.array(images)


def parallel(pools, fn, x):
    work = [
        pool.submit(fn, part)
        for pool, part in zip(pools, np.split(x, len(pools)), strict=True)
    ]
    return np.concatenate([job.result() for job in work])


def validate(dest, sessions):
    rgb = np.load(dest / "rgb.npy", mmap_mode="r").reshape(
        sessions, BLOCKS, 6, 48, 48, 3
    )
    with np.load(dest / "commands.npz") as f:
        u = f["actions"].reshape(sessions, BLOCKS, 25, 2)
        ids = f["ids"]
        assert len(np.unique(ids)) == sessions
    np.testing.assert_array_equal(rgb[:, :-1, -1], rgb[:, 1:, 0])
    sim = make_simulator()
    try:
        for i in np.random.default_rng(11403).choice(
            sessions, min(sessions, 128), replace=False
        ):
            sim.reset(seed=int(ids[i]))
            for k in range(BLOCKS):
                np.testing.assert_array_equal(
                    resize(type(sim).render(sim)), rgb[i, k, 0]
                )
                for j, a in enumerate(u[i, k], 1):
                    sim.step(a)
                    if j % 5 == 0:
                        np.testing.assert_array_equal(
                            resize(type(sim).render(sim)), rgb[i, k, j // 5]
                        )
    finally:
        sim.close()
    print(
        f"All boundaries matched. Verified {min(sessions, 128)} uninterrupted sessions.",
        flush=True,
    )
