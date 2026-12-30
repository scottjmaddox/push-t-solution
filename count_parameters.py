"""Count one planner on CPU. Accept either a full or smoke-test controller file."""

import argparse
from pathlib import Path

import torch

from planner import DEFAULT, Controller, RouteFlow, Substep, VisualAction


def count(module, state):
    module.load_state_dict(state, strict=True)
    return sum(p.numel() for p in module.parameters())


def breakdown(bundle):
    """Count every model once, even when search reuses it across many proposals."""
    if bundle["format"] != "push-t-1":
        raise ValueError("Expected a push-t-1 controller")
    vision = search = 0
    for world in bundle["worlds"]:
        model = Controller(**world["config"])
        total = count(model, world["net"])
        dynamics = sum(p.numel() for p in model.dynamics.parameters())
        vision += total - dynamics
        search += dynamics
    judges = sum(
        count(Substep(*group["config"]), state)
        for group in bundle["evaluators"]
        for state in group["states"]
    )
    return {
        "Image encoders": vision,
        "Search predictors": search,
        "Evaluators": judges,
        "Proposal model": count(RouteFlow(), bundle["flow"]),
        "Visual check network": count(VisualAction(), bundle["agreement"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?", default=DEFAULT)
    args = parser.parse_args()
    bundle = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    counts = breakdown(bundle)
    for name, n in counts.items():
        print(f"{name:35} {n:>12,}")
    total = sum(counts.values())
    print(f"{'Network parameters':35} {total:>12,}")

    # The action projection was learned earlier and is stored as a buffer in
    # VisualAction. The other buffers are statistics or fixed model constants.
    basis = bundle["agreement"]["basis"].numel()
    print(f"{'Learned command projection':35} {basis:>12,}")
    print(f"{'Total including projection':35} {total + basis:>12,}")
