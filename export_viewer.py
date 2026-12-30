"""Replay fixed decisions in physics and write a small, read-only static website dataset."""

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import simulator as sim


def export(runs, out, workers):
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    with get_context("fork").Pool(workers, initializer=sim.initialize) as pool:
        for file in sorted(runs.glob("*.npz")):
            with np.load(file) as b:
                jobs = [
                    (i, pair, u, int(h))
                    for i, (pair, u, h) in enumerate(
                        zip(b["states"], b["commands"], b["active"], strict=True)
                    )
                ]
                results = pool.map(sim.replay, jobs, chunksize=8)
                group = str(b["split"])
                fit, seed = int(b["fit"]), int(b["seed"])
                lens = []
                data = []
                for i, (poses, ok) in enumerate(results):
                    if "expected" in b and ok != bool(b["expected"][i]):
                        raise ValueError(f"Replay mismatch for {file}, task {i + 1}")
                    # Each record starts with the target, followed by poses at ticks 0..length.
                    # Keep the physical score before quantizing display coordinates.
                    xy = np.vstack([b["states"][i, 1, :5], poses])
                    xy[:, 4] = np.arctan2(np.sin(xy[:, 4]), np.cos(xy[:, 4]))
                    v = np.rint(xy * [8, 8, 8, 8, 8192])
                    if abs(v).max() > 32767:
                        raise ValueError("Pose outside display range")
                    data.append(v.astype("<i2"))
                    lens.append((len(poses) - 1) * (1 if ok else -1))
                key = file.stem
                np.concatenate(data).tofile(out / f"{key}.bin")
                summary.append(
                    {
                        "key": key,
                        "split": group,
                        "fit": fit,
                        "seed": seed,
                        "lengths": lens,
                    }
                )
                print(key, sum(x > 0 for x in lens), len(lens), flush=True)
    if not summary:
        raise ValueError("No evaluation runs. Run evaluate.py first.")
    (out / "index.json").write_text(json.dumps(summary, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("work/full/results"))
    parser.add_argument("--output", type=Path, default=Path("docs/data"))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    export(args.runs, args.output, args.workers)
