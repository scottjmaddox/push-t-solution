"""Action-conditioned prediction from fixed-length RGB and command clips.

No simulator dependencies. Frames include both endpoints of every command.
"""

import torch
from torch import nn
from torch.nn import functional as F

from transformer import SwiGLU, rms
from vision import MeanEncoder, PatchEncoder


class GatedResidual(nn.Module):
    def __init__(self, width, hidden=None):
        super().__init__()
        self.mlp = SwiGLU(width, hidden)

    def forward(self, x):
        return x + self.mlp(rms(x))


# Width, SwiGLU intermediate size, number of residual blocks.
GATED_HEADS = {"matched": (128, 320, 4)}


def output_norm(x, normalize):
    assert normalize
    return rms(x)


def training_head(features, head):
    if head in GATED_HEADS:
        width, hidden, depth = GATED_HEADS[head]
        layers = [nn.Linear(features, width)]
        layers.extend(GatedResidual(width, hidden) for _ in range(depth))
    elif head == "base":
        width = 384
        layers = []
        for i in range(4):
            layers.extend([nn.Linear(width if i else features, width), nn.SiLU()])
    else:
        raise ValueError(head)
    out = nn.Linear(width, 64)
    nn.init.zeros_(out.weight)
    nn.init.zeros_(out.bias)
    return nn.Sequential(*layers, out)


class PredictiveEncoder(nn.Module):
    """The image encoder and a training-only residual predictor."""

    def __init__(
        self,
        action_dim,
        span,
        head="base",
        normalize=True,
        size=48,
        *,
        encoder_width=64,
        encoder_depth=4,
    ):
        super().__init__()
        self.patch = PatchEncoder(size=size)
        if encoder_width < 64 or encoder_width % 64:
            raise ValueError(
                "Use 16 features per head with four query heads per KV head"
            )
        self.encoder = MeanEncoder(
            self.patch.side,
            48,
            64,
            encoder_width,
            encoder_depth,
            encoder_width // 16,
            encoder_width // 64,
            False,
        )
        self.normalize = normalize
        self.span = span
        features = 128 + span * action_dim
        self.predict = training_head(features, head)

    def encode(self, rgb):
        code = self.encoder(self.patch.encode(rgb))
        return output_norm(code, self.normalize)

    def forecast(self, z, commands):
        return predict_code(self.predict, self.normalize, z, commands)


def predict_code(head, normalize, z, commands):
    # Keep the zero history slots to match the original single-image baseline.
    x = torch.cat([z, torch.zeros_like(z), 2 * commands.flatten(-2)], -1)
    p = z + head(x).float()
    return output_norm(p, normalize)


def objective(model, rgb, commands):
    """Predict the second frame, and identify it among all 192 possible outcomes."""
    batch = rgb.size(1)
    z = model.encode(rgb.flatten(0, 1)).view(2, batch, -1)
    start, target = z.split(1)
    prediction = model.forecast(start, commands[None])
    mse = (prediction - target).square().mean()
    logits = (prediction @ target.transpose(-1, -2)).float() / (64 * 0.08)
    labels = torch.arange(batch, device=rgb.device)
    ce = F.cross_entropy(logits.squeeze(0), labels)
    return mse + 0.1 * ce, torch.stack([mse, ce, target.var(1).mean()])


def batch_sampler(frames, controls, sizes, steps):
    """Half uniform, half high-change clips. Sample spans of one to five actions."""
    batch = 192
    device = frames.device
    shape = (steps, batch)
    rows = torch.randint(sizes[0], shape, device=device)
    rows[:, ::2] = sizes[0] + torch.randint(
        sizes[1], (steps, batch // 2), device=device
    )
    start = torch.randint(controls.shape[1] - 4, shape, device=device)
    offsets = torch.arange(5, device=device)
    duration = torch.randint(1, 6, shape, device=device)

    def sample(step_number):
        index = (step_number.long() - 1).view(1)
        row = rows.index_select(0, index)[0]
        t = start.index_select(0, index)[0]
        h = duration.index_select(0, index)[0]
        u = controls[row[:, None], t[:, None] + offsets]
        padded = u * (offsets < h[:, None]).unsqueeze(-1)
        return frames[row, torch.stack([t, t + h])], padded

    return sample
