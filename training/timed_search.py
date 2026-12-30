"""Initialize every restart with a duration-conditioned mean, or split the two starts."""

import torch

from training.action_search import Planner


class TimedPlanner(Planner):
    def __init__(self, base, model, mixed=False):
        super().__init__(base.world, base.model, base.basis)
        self.timed = model
        self.mixed = mixed

    def anchors(self, x, g, prev, durations, rng):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            candidates = self.timed.draw(prev, x, g, durations)
        if self.mixed:
            if len(durations) % 2 or not torch.equal(durations[::2], durations[1::2]):
                raise ValueError("Expected adjacent pairs of equal-duration restarts")
            chunks = (int(durations.max()) + 4) // 5
            old, _ = self.proposal_chain(x, g, prev, chunks, rng=rng, temp=1.0)
            candidates[:, ::2, : 25 * chunks] = old
        return candidates

    def plan(self, *args, **opts):
        return super().plan(*args, route=self.anchors, **opts)
