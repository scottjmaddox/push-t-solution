"""Continuous-time inverse dynamics learned from achieved goals."""

import torch
from torch import nn

from transformer import SwiGLU, rms


class TimedActions(nn.Module):
    """One shared command predictor queried at different points along a route."""

    def __init__(self, width=192, depth=3):
        super().__init__()
        self.scene = nn.Linear(192, width)
        self.clock = nn.Linear(4, width)
        self.layers = nn.ModuleList(SwiGLU(width) for _ in range(depth))
        self.out = nn.Linear(width, 2)
        self.register_buffer("time", torch.arange(75))

    def forward(self, prev, x, g, duration, t):
        state = self.scene(torch.cat([x, g - x, x - prev], -1))
        length = (duration * 5).float()
        length, t = torch.broadcast_tensors(length, t.float())
        clock = torch.stack(
            [
                length / 75,
                (t + 0.5) / length,
                t.log1p() / 4,
                (length - t).clamp_min(1).log() / 4,
            ],
            -1,
        )
        y = state + self.clock(clock)
        for layer in self.layers:
            y = y + layer(rms(y))
        return self.out(rms(y)).float()

    def draw(self, prev, x, g, duration):
        # B x horizons x time, all queries share the scene features.
        t = self.time[None, None, :]
        h = duration[None, :, None]
        cmd = self(prev[:, None, None], x[:, None, None], g[:, None, None], h, t)
        return cmd.clamp(-1, 1).masked_fill((t >= h * 5)[..., None], 0)
