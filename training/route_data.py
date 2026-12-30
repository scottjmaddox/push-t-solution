"""Build complete, contiguous 100-command practice sessions for route learning."""

import time

import numpy as np
import torch

from latent_control import Controller
from training.proposal_data import ROOT, save
from training.settings import SMOKE, tag

BANKS = ("first", "second", *(f"natural{i}" for i in range(1, 7)))
CACHE = ROOT / "routes"


def sessions(path):
    with np.load(path / "commands.npz") as data:
        ids = data["ids"]
        actions = data["actions"].reshape(len(ids), 100, 2)
        assert data["frame_stride"] == 5
    frames = np.load(path / "rgb.npy", mmap_mode="r").reshape(len(ids), 4, 6, 48, 48, 3)
    np.testing.assert_array_equal(frames[:, :-1, -1], frames[:, 1:, 0])
    return ids, frames, actions


@torch.inference_mode()
def cache(fit, world=None):
    dest = CACHE / f"sessions-{fit}.pt"
    if dest.exists():
        return
    if world is None:
        name = tag("full", fit)
        world = Controller.load(ROOT / f"judge-{name}.pt", "cuda")
    ids, features, actions = [], [], []
    for bank in BANKS:
        seeds, frames, u = sessions(ROOT / bank)
        ids.append(torch.from_numpy(seeds))
        actions.append(torch.from_numpy(u))
        z = torch.empty(len(u), 21, 64, device="cuda")
        for j in range(0, len(u), 128):
            piece = frames[j : j + 128]
            pixels = np.concatenate(
                [piece[:, 0, :1], piece[:, :, 1:].reshape(len(piece), 20, 48, 48, 3)], 1
            )
            z[j : j + len(piece)] = world.encode(pixels.reshape(-1, 48, 48, 3)).view(
                len(piece), 21, 64
            )
        features.append(z.cpu())
        print(time.strftime("%T"), fit, bank, len(u), flush=True)
    seeds = torch.cat(ids)
    assert seeds.unique().numel() == len(seeds)
    # Whole trajectories go to validation, including all overlapping windows.
    valid = torch.randperm(len(seeds), generator=torch.Generator().manual_seed(173)) < (
        8 if SMOKE else 4096
    )
    save(
        {
            "fit": fit,
            "seeds": seeds,
            "z": torch.cat(features),
            "actions": torch.cat(actions),
            "valid": valid,
        },
        dest,
    )
