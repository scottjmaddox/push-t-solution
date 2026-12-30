"""Recompute paired comparisons from archived simulator outcomes. No GPU needed."""

import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))


def compare(before, after, samples):
    # Resample whole goals. All attempts on the same goal stay together.
    delta = after - before
    per_goal = delta.mean(axis=1)
    lo, hi = np.percentile(per_goal[samples].mean(axis=1) * 100, [2.5, 97.5])
    print(
        f"  {before.sum()} to {after.sum()} holds, "
        f"gained {(delta > 0).sum()}, lost {(delta < 0).sum()}, "
        f"{delta.mean() * 100:+.2f} pp [{lo:+.2f}, {hi:+.2f}]"
    )
    return delta.mean() * 100, lo, hi


def development():
    rows = read("development.csv")
    ids = [(int(r["goal"]), int(r["fit"]), int(r["base_seed"])) for r in rows]
    assert ids == list(product(range(1, 257), (51, 52, 53), (15261, 15262, 15263)))
    draws = np.random.default_rng(222).integers(0, 256, (10000, 256), dtype=np.int32)

    def outcomes(key):
        return np.array([int(r[key]) for r in rows]).reshape(256, 9)

    reference = outcomes("ensemble")
    assert (outcomes("wide_single") != outcomes("deep_single")).sum() == 248
    assert outcomes("deep_pair_evaluator_only").sum() == 2237
    for budget in read("budgets.csv"):
        name = budget["model"]
        flags = outcomes(name)
        assert flags.size == int(budget["attempts"])
        assert flags.sum() == int(budget["holds"])
        assert flags.all(axis=1).sum() == int(budget["goals_with_all_nine_holds"])
        print(name, "→ ensemble")
        result = compare(flags, reference, draws)
        expected = [float(budget[k]) for k in ("gap_pp", "ci_low", "ci_high")]
        np.testing.assert_allclose(result, expected, atol=0.0001)
    print("Same finalists, search predictor alone → add separate evaluator")
    compare(outcomes("deep_pair_search_only"), outcomes("deep_pair"), draws)
    print("One encoder → three encoders with the same predictor count")
    compare(outcomes("small_three"), outcomes("separate_encoders"), draws)


def fresh():
    rows = read("fresh.csv")
    assert [int(r["goal"]) for r in rows] == list(range(1, 3073))
    data = json.loads((ROOT.parent / "docs/data/index.json").read_text())
    tests = [g for g in data if g["split"].startswith("test")]
    assert sorted(g["split"] for g in tests) == ["test0", "test1", "test2"]
    for g in tests:
        start = int(g["split"][4:]) * 1024
        for r, n in zip(rows[start : start + 1024], g["lengths"], strict=True):
            assert int(r["fit"]) == g["fit"]
            assert int(r["fifteen_adaptive"]) == (n > 0)
    values = {
        k: np.array([int(r[k]) for r in rows])
        for k in ("three", "fifteen", "fifteen_adaptive")
    }
    print("Fresh goals, holds by ranking rule")
    assert [v.sum() for v in values.values()] == [3066, 3060, 3068]
    for key, flags in values.items():
        print(f"  {key}: {flags.sum()} / {len(rows)}")
    delta = values["fifteen_adaptive"] - values["fifteen"]
    print(f"  Extra searches gained {(delta > 0).sum()}, lost {(delta < 0).sum()}")


def timing():
    rows = read("timing.csv")
    assert [int(r["goal"]) for r in rows] == list(range(4, 68))
    searches = np.array([int(r["searches"]) for r in rows])
    planning = np.array([float(r["planning_ms"]) / 1000 for r in rows])
    movement = np.array([int(r["active_commands"]) / 10 for r in rows])
    assert (planning < movement).all()
    print(
        f"Mean planning {planning.mean():.2f} s, active movement {movement.mean():.2f} s"
    )
    for n in (1, 5):
        mask = searches == n
        print(
            f"  {n} searches, {mask.sum()} goals, median planning {np.median(planning[mask]):.2f} s, mean movement {movement[mask].mean():.2f} s"
        )


if __name__ == "__main__":
    development()
    fresh()
    timing()
