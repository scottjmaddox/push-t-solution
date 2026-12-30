"""Learned consistency between the change in two RGB images and a command sequence."""

import numpy as np
import torch
from torch import nn

from vision import MeanEncoder, PatchEncoder


class CommandProjection(nn.Module):
    """Use the same control coordinates for latent and direct image checks."""

    def normalized_basis(self):
        # Gram-Schmidt under empirical action covariance. Both coordinates have
        # unit second moment on the training set. No target can shrink to zero.
        a, b = self.basis.unbind(1)

        def norm(v):
            return v / (v @ (self.cov @ v)).clamp_min(1e-10).sqrt()

        a = norm(a)
        b = norm(b - a * (b @ (self.cov @ a)))
        return torch.stack((a, b), 1)


class VisualAction(CommandProjection):
    """A two-dimensional visual state and a covariance-normalized action projection."""

    def __init__(self):
        super().__init__()
        self.patch = PatchEncoder(size=48)
        self.encoder = MeanEncoder(self.patch.side, 48, 2, 64, 4, 4, 1, False)
        self.register_buffer("cov", torch.eye(160))
        self.register_buffer("basis", torch.zeros(160, 2))

    def coordinate(self, rgb):
        return self.encoder(self.patch.encode(rgb)).squeeze(1)

    def forward(self, rgb, commands):
        return self.residual(
            self.coordinate(rgb.flatten(0, 1)).view(-1, 2, 2), commands
        )

    def residual(self, z, commands):
        with torch.autocast(z.device.type, enabled=False):
            return z[:, 1] - z[:, 0] - commands.flatten(1) @ self.normalized_basis()


def project(net, rgb):
    rgb = torch.as_tensor(rgb, device=net.basis.device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=rgb.is_cuda):
        return net.coordinate(rgb).float()


class ImageCheck(torch.nn.Module):
    """Cache the image difference once per problem for the captured action optimizer."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer("basis", net.normalized_basis().detach(), persistent=False)
        self.register_buffer("delta", None, persistent=False)

    @torch.no_grad()
    def bind(self, start, goal):
        a, b = project(self.net, np.concatenate([start, goal])).chunk(2)
        update = (b - a)[:, None]
        if self.delta is None or self.delta.shape != update.shape:
            self.delta = update
        else:
            # A replayed CUDA graph reads the address from its original capture.
            self.delta.copy_(update)

    def forward(self, x, g, u):
        if self.delta is None or len(self.delta) != len(u):
            raise ValueError("Bind a pair of images for each row before planning")
        with torch.autocast(u.device.type, enabled=False):
            return self.delta - u.flatten(-2) @ self.basis
