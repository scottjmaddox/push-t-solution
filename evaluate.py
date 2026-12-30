"""Plan once per start and goal pair, then execute and score in a separate simulator."""

import argparse
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import simulator as sim
from planner import THRESHOLD, Planner


def schedule(suite):
    for i, fit in enumerate((53, 51, 52)):
        if suite in ("test", "both"):
            yield f"test{i}", fit, 72100 + i * 2000
        if suite in ("grid", "both"):
            for seed in (15261, 15262, 15263):
                yield "grid", fit, seed


def decisions(controller, images, seed):
    # The draw depends on batch size. Preserve the original groups of eight.
    groups = []
    for offset in range(0, len(images), 8):
        frames = images[offset : offset + 8]
        parts = controller.plan(frames[:, 0], frames[:, 1], seed + offset)
        groups.append(tuple(x.cpu().numpy() for x in parts))
        if offset % 128 == 0:
            print("Planned", offset + len(frames), "/", len(images), flush=True)
    return tuple(np.concatenate(v) for v in zip(*groups, strict=True))


def evaluate(pool, suite, tasks, run, results, count, reference=None):
    current = None
    passed = {"test": [], "grid": []}
    for name, fit, seed in schedule(suite):
        target = results / f"{name}-{fit}-{seed}.npz"
        with np.load(tasks / f"{name}.npz") as data:
            images = data["images"][:count]
            pairs = data["states"][:count]
        if len(images) != count:
            raise ValueError(f"Need {count} tasks per group. Run tasks.py first.")
        weights = run / f"controller-{fit}.pt"
        print(name, fit, seed, flush=True)
        if reference is not None:
            # Re-score only the recorded commands. No saved states, predictions or labels.
            commands = reference[target.stem]
            active = reference[target.stem + "-active"].astype(np.int64)
            if commands.shape != (count, 80, 2) or active.shape != (count,):
                raise ValueError(f"Invalid reference data for {name}")
            extras = {}
        elif (
            target.exists() and target.stat().st_mtime_ns >= weights.stat().st_mtime_ns
        ):
            with np.load(target) as saved:
                np.testing.assert_array_equal(saved["states"], pairs)
                commands, active, scores, chosen = (
                    saved[k] for k in ("commands", "active", "scores", "chosen")
                )
        else:
            if current != fit:
                controller = Planner.load(weights)
                current = fit
            commands, active, scores, chosen = decisions(controller, images, seed)
        if reference is None:
            extras = {"scores": scores, "chosen": chosen}
        trials = pool.map(
            sim.replay,
            [(i, pairs[i], commands[i], int(active[i])) for i in range(count)],
            chunksize=8,
        )
        flags = np.array([ok for _, ok in trials])
        passed["grid" if name == "grid" else "test"].append(flags)
        print("Held", int(flags.sum()), "of", count, flush=True)
        if reference is None:
            print("Extra searches", int((scores[:, 0] > THRESHOLD).sum()), flush=True)
        temp = target.with_suffix(".tmp.npz")
        np.savez_compressed(
            temp,
            split=name,
            fit=fit,
            seed=seed,
            commands=commands,
            active=active,
            states=pairs,
            **extras,
            expected=flags,
        )
        temp.replace(target)
    for name, flags in passed.items():
        if flags:
            v = np.stack(flags)
            print(f"{name}   {v.sum()} / {v.size}   {100 * v.mean():.3f}%")
            if name == "grid":
                print(f"Held on all nine trials   {v.all(axis=0).sum()} / {count}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=("test", "grid", "both"), default="both")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument(
        "--reference",
        action="store_true",
        help="Execute recorded commands instead of planning. No GPU required.",
    )
    p.add_argument("--tasks", type=Path, default=Path("work/tasks"))
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    run = Path("work/smoke" if args.smoke else "work/full")
    results = Path("work/reference/results") if args.reference else run / "results"
    results.mkdir(exist_ok=True, parents=True)
    with get_context("fork").Pool(args.workers, initializer=sim.initialize) as pool:
        if args.reference:
            with np.load("reference.npz") as reference:
                evaluate(pool, args.suite, args.tasks, run, results, 1024, reference)
        else:
            evaluate(
                pool, args.suite, args.tasks, run, results, 8 if args.smoke else 1024
            )
