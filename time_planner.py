"""Time one goal at a time after warming up both search paths on the GPU."""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from planner import DEFAULT, Planner


def measure(policy, images):
    # The first search handles one goal. Additional searches run four at a time.
    start, goal = images[0]
    policy.more(
        np.repeat(start[None], 4, axis=0), np.repeat(goal[None], 4, axis=0), 72100
    )
    for i, (start, goal) in enumerate(images[:3]):
        policy.act(start, goal, 72100 + i)

    for i, (start, goal) in enumerate(images[3:67], start=3):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        u, h, scores, _ = policy.plan(start[None], goal[None], 72100 + i)
        # Include returning the complete plan to the CPU, as in Planner.act().
        commands = u[0, : int(h[0]) + 5].cpu().numpy().copy()
        torch.cuda.synchronize()
        ms = 1000 * (time.perf_counter() - t0)
        yield i + 1, int(torch.isfinite(scores).sum()), len(commands) - 5, ms


def summarize(rows):
    _, searches, active, ms = np.array(rows).T
    print(f"{len(rows)} calls, {int((searches > 1).sum())} with extra searches")
    for n in np.unique(searches):
        print(f"{n:.0f} search(es), median {np.median(ms[searches == n]):.1f} ms")
    print(
        f"Planning time in ms, mean {ms.mean():.1f}, median {np.median(ms):.1f}, p95 {np.percentile(ms, 95):.1f}"
    )
    print(f"Mean active movement at 10 Hz {active.mean() / 10:.2f} s")
    print(
        f"Planned faster than execution in {int((ms < active * 100).sum())} / {len(rows)} calls"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path, help="Save per-goal measurements as CSV")
    args = parser.parse_args()
    with np.load("work/tasks/test0.npz") as data:
        images = data["images"][:67]
    if len(images) < 67:
        parser.error("Generate the full test set with tasks.py first")
    policy = Planner.load(args.checkpoint)
    print(torch.cuda.get_device_name())
    rows = list(measure(policy, images))
    summarize(rows)
    if args.output:
        with args.output.open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["goal", "searches", "active_commands", "planning_ms"])
            writer.writerows(rows)
