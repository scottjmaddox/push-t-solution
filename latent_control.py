"""Latent dynamics and batched trajectory search. Inputs are images and relative commands."""

import torch
from torch import nn

from predictive import (
    GATED_HEADS,
    PredictiveEncoder,
    output_norm,
    training_head,
)


class Transition(nn.Module):
    """Predict the change from the current code given previous motion and new commands."""

    def __init__(self, dim, stride=5, width=384, action_dim=2, depth=4):
        super().__init__()
        if depth < 1:
            raise ValueError("Transition needs at least one hidden layer")
        self.stride = stride
        layers = []
        for i in range(depth):
            layers.extend(
                [
                    nn.Linear(width if i else 2 * dim + action_dim * stride, width),
                    nn.SiLU(),
                ]
            )
        self.layers = nn.Sequential(*layers, nn.Linear(width, dim))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def step(self, prev, z, command):
        x = torch.cat([z, z - prev, command * 2], -1)
        return z + self.layers(x).float()

    def forward(self, z, actions, prev=None):
        if prev is None:
            prev = z
        outputs = []
        for u in actions.unflatten(-2, (-1, self.stride)).flatten(-2).unbind(-2):
            prev, z = z, self.step(prev, z, u)
            outputs.append(z)
        return torch.stack(outputs, -2)


class Substep(nn.Module):
    """Predict one change at a time. The same code is read every fifth action."""

    def __init__(self, stride, width=384, depth=4, gated=False):
        super().__init__()
        if stride not in (1, 5):
            raise ValueError("Only one or five actions per update are supported")
        self.stride = stride
        if gated:
            expected, _, blocks = GATED_HEADS["matched"]
            if (width, depth) != (expected, blocks):
                raise ValueError("Use the matched gated predictor dimensions")
            self.layers = training_head(128 + stride * 2, "matched")
        else:
            self.layers = Transition(64, stride=stride, width=width, depth=depth).layers

    def forward(self, z, actions, prev=None, *, dense=False):
        motion = torch.zeros_like(z) if prev is None else z - prev
        if dense:
            if self.stride != 1:
                raise ValueError("Dense targets require single-command updates")
            motion = motion * 5
        steps = actions.unflatten(-2, (-1, self.stride)).flatten(-2)
        path = []
        for i, u in enumerate(steps.unbind(-2), 1):
            motion = self.layers(torch.cat([z, motion, 2 * u], -1)).float()
            z = z + (self.stride / 5) * motion
            if dense or i % (5 // self.stride) == 0:
                path.append(z)
        return torch.stack(path, -2)


class Controller(nn.Module):
    """A frozen image encoder with learned transitions and no pose inputs."""

    def __init__(
        self,
        *,
        encoder,
        width,
        members,
        stride=5,
        waypoint=False,
        contact=False,
        keep_predictor=False,
        depth=4,
    ):
        super().__init__()
        assert not (waypoint or contact or keep_predictor)
        image = PredictiveEncoder(**encoder)
        self.patch, self.encoder = image.patch, image.encoder
        self.normalize = image.normalize
        self.action_dim = encoder["action_dim"]
        self.stride = stride
        self.keep_predictor = keep_predictor
        self.dynamics = nn.ModuleList(
            Transition(64, stride, width, self.action_dim, depth)
            for _ in range(members)
        )
        self.register_buffer("mean", torch.zeros(64))
        self.register_buffer("scale", torch.ones(()))
        self.motor = None
        self.contact = None

    @classmethod
    def load(cls, path, device="cpu"):
        data = torch.load(path, weights_only=True, map_location="cpu")
        net = cls(**data["config"])
        net.load_state_dict(data["net"])
        return net.eval().to(device)

    def encode(self, images):
        x = torch.as_tensor(images, device=self.mean.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            code = self.encoder(self.patch.encode(x)).squeeze(1)
            code = output_norm(code, self.normalize)
        return (code.float() - self.mean) / self.scale
