"""Frozen PushT policy. Inference needs only two RGB images and the bundled weights."""

from pathlib import Path

import numpy as np
import torch

from image_agreement import ImageCheck, VisualAction
from latent_control import Controller, Substep
from open_loop import (
    Combined,
    Ensemble,
    Refinement,
    perturbations,
    sample_commands,
    score,
)
from routes import RouteFlow

THRESHOLD = 0.098548375
FITS = (51, 52, 53)
DEFAULT = Path("work/full/controller-53.pt")


def restore(module, state):
    module.load_state_dict(state)
    return module.eval().requires_grad_(False).cuda()


class Objective:
    def __init__(self, world, check):
        self.world, self.check = world, check

    def errors(self, x, g, u, h):
        return (
            self.world.errors(x, g, u, h)
            + self.check(x, g, u).square().mean(-1)[None, None, ..., None]
        )


class Search:
    """One search with its own CUDA graph and stable image-check buffer."""

    def __init__(self, models, flow, proposer, world, judges, visual):
        self.models, self.flow, self.proposer = models, flow, proposer
        self.world, self.judges = world, judges
        self.check = ImageCheck(visual)
        self.runner = None

    @torch.no_grad()
    def __call__(self, start, goal, seed):
        self.check.bind(start, goal)
        rgb = np.concatenate((start, goal))
        x, g = torch.stack([m.encode(rgb) for m in self.models]).chunk(2, 1)

        def rng(offset):
            return torch.Generator(device="cuda").manual_seed(seed + offset)

        # 30 proposals per duration. Every trajectory is padded with idle commands.
        initial, h = sample_commands(
            self.flow, x, g, rng(0), 30, fit_index=self.proposer
        )
        h = h * 5
        if self.runner is None or self.runner.u.shape != initial.shape:
            self.runner = Refinement(
                Objective(self.world, self.check), x, g, initial, h, 0.006, True
            )
        u = self.runner.run(x, g, initial, h, 180, 0.025)
        noise = perturbations(self.world, x, g, u, h, 0.01, 16, rng(123456))
        robust = noise.square().mean(-1).sqrt()
        row = torch.arange(len(h), device=h.device)
        top = robust.argsort(1)[:, :32]
        actions = u[row[:, None], top]
        lengths = h[row[:, None], top]
        # A separate bank of predictors judges the 32 finalists.
        _, errors = score(self.judges, x, g, actions, lengths, rng(3400000))
        cost = (errors.square() + self.check(x, g, actions).square().mean(-1)).sqrt()
        best = cost.argmin(1)
        return actions[row, best], lengths[row, best], cost[row, best]


class Planner:
    """Keep the planner loaded between calls. No observations enter during execution."""

    def __init__(self, state):
        if state["format"] != "push-t-1":
            raise ValueError("Expected a push-t-1 controller")
        torch.set_float32_matmul_precision("high")
        models = [restore(Controller(**m["config"]), m["net"]) for m in state["worlds"]]
        world = Ensemble([m.dynamics for m in models])
        judges = None
        for group in state["evaluators"]:
            judge = Ensemble(
                [[restore(Substep(*group["config"]), p)] for p in group["states"]]
            )
            judges = judge if judges is None else Combined(judges, judge)
        flow = restore(RouteFlow(), state["flow"])
        visual = restore(VisualAction(), state["agreement"])
        args = (models, flow, state["proposer"], world, judges, visual)
        self.first = Search(*args)
        self.more = Search(*args)

    @classmethod
    def load(cls, path=DEFAULT):
        return cls(torch.load(path, map_location="cpu", weights_only=True))

    @torch.no_grad()
    def plan(self, start, goal, seed=15261):
        """Batch interface. Return padded commands, active lengths, scores and search indices."""
        if (
            start.shape != (len(start), 48, 48, 3)
            or not len(start)
            or start.dtype != np.uint8
            or goal.shape != start.shape
            or goal.dtype != np.uint8
        ):
            raise ValueError("Expected aligned batches of 48×48 RGB uint8 images")
        u, h, cost = self.first(start, goal, seed)
        scores = cost.new_full((len(h), 5), torch.inf)
        scores[:, 0] = cost
        for i in torch.where(cost > THRESHOLD)[0].tolist():
            a, b, c = self.more(
                np.repeat(start[i : i + 1], 4, axis=0),
                np.repeat(goal[i : i + 1], 4, axis=0),
                seed + i + 8000000,
            )
            scores[i, 1:] = c
            j = int(scores[i].argmin())
            if j:
                u[i], h[i] = a[j - 1], b[j - 1]
        return u, h, scores, scores.argmin(1)

    def act(self, start, goal, seed=15261):
        """One start, one goal. Return active commands followed by five idle commands."""
        u, h, _, _ = self.plan(start[None], goal[None], seed)
        return u[0, : int(h[0]) + 5].cpu().numpy().copy()
