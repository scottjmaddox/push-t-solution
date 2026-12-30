"""Regression checks that run on CPU, without any training artifacts."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from evaluate import schedule
from open_loop import change_cost, project
from predictive import batch_sampler, objective
from simulator import held, random_walk
from tasks import FIRST, SEEDS

ROOT = Path(__file__).resolve().parents[1]


def test_scoring_uses_both_positions_and_the_full_idle_period():
    goal = np.zeros(7)
    poses = np.zeros((7, 5))
    poses[0, 0] = 100  # Before the scheduled finish.
    poses[1:, 4] = 2 * np.pi - np.deg2rad(19)
    assert held(poses, goal)
    for i in range(1, 7):
        moved = poses.copy()
        moved[i, [0, 2]] = (12, 16)  # Exactly 20 in the joint norm.
        assert not held(moved, goal)
        moved[i, [0, 2]] = (0, 0)
        moved[i, 4] = np.deg2rad(21)
        assert not held(moved, goal)
    with pytest.raises(ValueError):
        held(poses[:5], goal)


def test_play_and_tasks_have_reproducible_seeds():
    x = random_walk(32, 65)
    np.testing.assert_array_equal(x, random_walk(32, 65))
    assert np.max(abs(x)) <= 1
    all_seeds = set()
    for name, start in FIRST.items():
        seeds = np.loadtxt(SEEDS / (name + ".txt"), dtype=int)
        assert seeds.shape == (1024,)
        assert start <= seeds[0] < seeds[-1] < start + 1_000_000
        assert (np.diff(seeds) > 0).all()
        all_seeds.update(seeds)
    assert len(all_seeds) == 4096


def test_pair_sampling_preserves_actions_and_both_banks():
    frames = torch.arange(26).expand(4, -1)
    u = torch.ones((4, 25, 2))
    u[2:] *= 2
    pair, actions = batch_sampler(frames, u, [2, 2], 1)(torch.tensor(1))
    span = pair[1] - pair[0]
    assert (span >= 1).all() and (span <= 5).all()
    assert (actions[::2, 0] == 2).all() and (actions[1::2, 0] == 1).all()
    assert torch.equal(actions[..., 0] > 0, torch.arange(5) < span[:, None])


def test_matching_trains_both_views():
    class Identity:
        def encode(self, x):
            return x

        def forecast(self, z, u):
            return z

    x = torch.randn(2, 8, 64, requires_grad=True)
    loss, (mse, ce, _) = objective(Identity(), x, torch.zeros(8, 5, 2))
    torch.testing.assert_close(loss, mse + 0.1 * ce)
    loss.backward()
    assert (x.grad.abs().sum(dim=(1, 2)) > 0).all()


def test_clipping_and_rest_commands():
    u = torch.full((1, 2, 80, 2), -1.5)
    clipped = project(u, torch.tensor([[10, 75]]))
    assert (clipped[0, 0, :10] == -1).all()
    assert (clipped[0, 0, 10:] == 0).all()
    assert (clipped[0, 1, :75] == -1).all()
    assert (clipped[..., -5:, :] == 0).all()
    # Two coordinates each change by one on launch and release.
    assert (change_cost(clipped) == 4).all()


def test_reference_commands_and_static_index():
    data = ROOT / "docs/data"
    groups = json.loads((data / "index.json").read_text())
    keys = {f"{s}-{f}-{r}" for s, f, r in schedule("both")}
    assert {g["key"] for g in groups} == keys
    summary = {"test": [], "grid": []}
    with np.load(ROOT / "reference.npz") as archive:
        for g in groups:
            key = g["key"]
            lengths = np.asarray(g["lengths"])
            assert lengths.shape == (1024,)
            n = archive[key + "-active"].astype(int)
            np.testing.assert_array_equal(abs(lengths), n + 5)
            u = archive[key]
            assert u.shape == (1024, 80, 2) and np.max(abs(u)) <= 1
            assert not u[np.arange(80) >= n[:, None]].any()
            assert (data / f"{key}.bin").stat().st_size == 10 * (abs(lengths) + 2).sum()
            split = "grid" if g["split"] == "grid" else "test"
            summary[split].append(lengths > 0)
    assert np.sum(summary["test"]) == 3068
    assert np.sum(summary["grid"]) == 9215
    assert np.all(summary["grid"], axis=0).sum() == 1023
