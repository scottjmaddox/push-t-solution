"""Learn a compact description of commands and search in the learned coordinates."""

import torch
from torch import nn

from training.proposals import JointDensity, mlp
from transformer import Block, rms


class ActionCodec(nn.Module):
    def __init__(self, kind="linear", dim=10, width=64, depth=2):
        super().__init__()
        self.kind = kind
        self.dim = dim
        self.conditional = kind == "scene"
        self.register_buffer("scale", torch.ones(dim))
        if kind == "linear":
            self.encoder = nn.Linear(50, dim, bias=False)
            self.decoder = nn.Linear(dim, 50, bias=False)
        elif kind in ("tokens", "scene"):
            self.input = nn.Linear(2, width)
            angle = torch.arange(25)[:, None] * 100 ** (
                -torch.arange(width // 8) / (width // 8)
            )
            self.register_buffer("cos", angle.cos())
            self.register_buffer("sin", angle.sin())
            self.blocks = nn.ModuleList(Block(width, 4, depth, 1) for _ in range(depth))
            self.encoder = nn.Linear(25 * width, dim)
            self.decoder = mlp(dim + 64 * self.conditional, 128, 50, 2)
            if self.conditional:
                self.context = nn.Linear(64, width)
        else:
            raise ValueError(kind)

    def encode(self, x, u):
        if self.kind == "linear":
            return self.encoder(u.flatten(-2)).float()
        h = self.input(u.reshape(-1, 25, 2))
        if self.conditional:
            h = h + self.context(x.reshape(-1, 64))[:, None]
        for layer in self.blocks:
            h = layer(h, self.cos, self.sin)
        return self.encoder(rms(h).flatten(1)).float().reshape(*u.shape[:-2], self.dim)

    def decode(self, x, code):
        if self.conditional:
            code = torch.cat([x.expand(*code.shape[:-1], 64), code], -1)
        return self.decoder(code).float().unflatten(-1, (25, 2))

    def forward(self, x, u):
        code = self.encode(x, u)
        return self.decode(x, code).clamp(-1, 1), code

    @torch.no_grad()
    def calibrate(self, x, u):
        # Match the RMS size of decoded search perturbations across architectures.
        latent = self.encode(x, u)
        std = latent.std(0).clamp_min(1e-5)
        rng = torch.Generator(device=u.device).manual_seed(375)
        noise = torch.randn(latent.shape, device=u.device, generator=rng)
        delta = self.decode(x, latent + std * 0.25 * noise) - self.decode(x, latent)
        self.scale.copy_(std * (0.25 / delta.square().mean().sqrt().clamp_min(0.001)))

    @torch.no_grad()
    def offsets(self, x, anchor):
        """Local changes to a proposal. Zero always recovers the original commands."""
        # A later block can begin in a different predicted state per restart.
        ctx = x[:, None, None] if x.ndim == 2 else x[:, :, None]
        code = self.encode(ctx.expand(*anchor.shape[:3], 64), anchor)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            reference = self.decode(ctx, code)

        def actions(noise):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
                moved = self.decode(ctx, code + noise * self.scale)
            return (anchor + (moved - reference)).clamp(-1, 1)

        return actions


class ActionPrior(nn.Module):
    """Conditional density over learned action coefficients. No CCA transform."""

    def __init__(self, kind="scene"):
        super().__init__()
        self.codec = ActionCodec(kind)
        self.density = JointDensity()
        self.register_buffer("mean", torch.zeros(10))
        self.register_buffer("radius", torch.ones(10))

    @torch.no_grad()
    def normalize_codes(self, code):
        self.mean.copy_(code.mean(0))
        self.radius.copy_(2.5 * code.std(0).clamp_min(1e-4))

    def loss(self, z, code):
        return self.density.loss(z, (code.detach() - self.mean) / self.radius)

    def sample(self, x, g, *, rng, temp=1.0, **kwargs):
        y = self.density.sample(x, g, rng=rng, temp=temp).flatten(1)
        return self.codec.decode(x, self.mean + self.radius * y).clamp(-1, 1)
