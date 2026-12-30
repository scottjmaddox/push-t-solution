"""Conditional flow over a sequence of action blocks and observed visual states."""

import math

import torch
from torch import nn

from transformer import Block, rms


class RouteFlow(nn.Module):
    """A token couples five commands with the visual code reached after them."""

    blocks = 15

    def __init__(self, width=192, depth=4):
        super().__init__()
        self.context = nn.Linear(3 * 64 + 16, width, bias=False)
        self.input = nn.Linear(74 + 4, width, bias=False)
        self.layers = nn.ModuleList(Block(width, 4, depth, 2) for _ in range(depth))
        self.out = nn.Linear(width, 74, bias=False)
        slots = torch.arange(self.blocks)
        angle = slots[:, None] * 100 ** (-torch.arange(width // 8) / (width // 8))
        self.register_buffer("cos", angle.cos())
        self.register_buffer("sin", angle.sin())
        self.register_buffer("freq", torch.arange(1, 9) * math.pi)
        self.register_buffer("index", slots + 1)
        self.register_buffer("scale", torch.ones(74))

    def geometry(self, lengths):
        # Durations are measured in five-command intervals.
        end = lengths[:, None]
        phase = (self.index / end).clamp_max(1)
        mask = self.index <= end
        features = torch.stack(
            [phase, (end / self.blocks).expand_as(phase), mask, self.index == end], -1
        )
        return phase[..., None], mask[..., None], features

    def target(self, x, g, observed, actions, durations):
        phase, mask, _ = self.geometry(durations)
        residual = observed - torch.lerp(x[:, None], g[:, None], phase)
        return torch.cat([actions, residual], -1) * mask

    def forward(self, x, g, prev, durations, y, time):
        _, mask, features = self.geometry(durations)
        angle = time * self.freq
        context = self.context(
            torch.cat([x, g - x, x - prev, angle.sin(), angle.cos()], -1)
        )
        h = self.input(torch.cat([y * mask, features], -1)) + context[:, None]
        for block in self.layers:
            h = block(h, self.cos, self.sin)
        return self.out(rms(h)).float() * mask

    def loss(self, x, g, prev, observed, actions, durations):
        target = self.target(x, g, observed, actions, durations) / self.scale
        eps = torch.randn_like(target)
        t = torch.rand(len(x), 1, device=x.device)
        mixed = torch.lerp(eps, target, t[:, :, None])
        prediction = self(x, g, prev, durations, mixed, t)
        mask = self.index <= durations[:, None]
        error = (prediction - (target - eps)).square()
        # Give both modalities equal weight, and each window equal total weight.
        return torch.stack(
            [
                ((p.mean(2) * mask).sum(1) / durations).mean()
                for p in error.split([10, 64], dim=-1)
            ]
        )

    @torch.no_grad()
    def draw(self, x, g, prev, durations, noise, steps=10):
        if steps < 1:
            raise ValueError("Flow integration needs at least one step")
        phase, mask, _ = self.geometry(durations)
        y = noise * mask
        for step in range(steps):
            t = x.new_full((len(x), 1), step / steps)
            y = y + self(x, g, prev, durations, y, t) / steps
        action, residual = (y * self.scale).split([10, 64], dim=-1)
        path = torch.lerp(x[:, None], g[:, None], phase) + residual
        return action.unflatten(-1, (5, 2)).flatten(1, 2).clamp(-1, 1), path
