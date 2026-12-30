"""Image-conditioned distributions over complete action sequences, with no motor readout."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from transformer import Block, rms


def mlp(inputs, width, output, depth=3):
    layers = []
    for i in range(depth):
        layers += [nn.Linear(inputs if i == 0 else width, width), nn.SiLU()]
    return nn.Sequential(*layers, nn.Linear(width, output))


def condition(x, goal):
    return torch.cat([x, goal - x], -1)


class Inverse(nn.Module):
    """Predict the conditional mean of a whole 25-command movie."""

    def __init__(self, width=512, commands=25):
        super().__init__()
        self.net = mlp(128, width, 2 * commands, 4)

    def forward(self, x, g):
        return self.net(condition(x, g)).float().unflatten(-1, (-1, 2))

    def loss(self, z, u):
        return (self(z[:, 0], z[:, -1]) - u).square().mean()

    def sample(self, x, g, *, rng, temp=1.0, **kwargs):
        return self(x, g).clamp(-1, 1)


class Flow(nn.Module):
    """Rectified flow in raw action space, conditioned on start and goal codes."""

    def __init__(self, width=512, commands=25):
        super().__init__()
        self.dim = 2 * commands
        self.net = mlp(128 + self.dim + 16, width, self.dim, 5)
        self.register_buffer("freq", torch.arange(1, 9) * math.pi)

    def forward(self, context, y, t):
        angle = t * self.freq
        return self.net(torch.cat([context, y, angle.sin(), angle.cos()], -1)).float()

    def loss(self, z, u):
        y = u.flatten(1) * 2
        noise = torch.randn_like(y)
        t = torch.rand(len(y), 1, device=y.device)
        velocity = self(condition(z[:, 0], z[:, -1]), torch.lerp(noise, y, t), t)
        return (velocity - (y - noise)).square().mean()

    def sample(self, x, g, *, rng, temp=1.0, steps=8, **kwargs):
        context = condition(x, g)
        y = torch.randn(len(x), self.dim, generator=rng, device=x.device) * temp
        for k in range(steps):
            t = y.new_full((len(y), 1), k / steps)
            y = y + self(context, y, t) / steps
        return (0.5 * y).clamp(-1, 1).unflatten(-1, (-1, 2))


def mixture(raw, dim):
    scores = raw.unflatten(-1, (-1, 1 + 2 * dim)).float()
    logits, mu, logsd = scores.split([1, dim, dim], -1)
    return logits.squeeze(-1), mu, logsd.clamp(-3.5, 0.5)


def nll(raw, target):
    logits, mu, logsd = mixture(raw, target.size(-1))
    residual = (target.unsqueeze(-2) - mu) * (-logsd).exp()
    density = (-0.5 * residual.square() - logsd - 0.5 * math.log(2 * math.pi)).sum(-1)
    return -torch.logsumexp(F.log_softmax(logits, -1) + density, -1) / target.size(-1)


def draw(raw, dim, rng, temp):
    logits, mu, logsd = mixture(raw, dim)
    unif = torch.rand(logits.shape, device=logits.device, generator=rng)
    gumbel = -(-unif.clamp_min(1e-7).log()).log()
    idx = (logits + temp * gumbel).argmax(-1)
    j = torch.arange(len(raw), device=raw.device)
    noise = torch.randn(len(raw), dim, device=raw.device, generator=rng)
    return (mu[j, idx] + temp * noise * logsd[j, idx].exp()).clamp(-1, 1)


class Alternating(nn.Module):
    """Causal z,u,z,u. The desired endpoint enters only after causal attention."""

    def __init__(
        self,
        stride=5,
        width=128,
        depth=4,
        components=8,
        forward_weight=1.0,
        token_dim=None,
    ):
        super().__init__()
        if stride not in (1, 5):
            raise ValueError("Use one or five commands per action token")
        self.stride = stride
        self.steps = 25 // stride
        self.dim = token_dim or 2 * stride
        self.forward_weight = forward_weight
        self.image = nn.Linear(64, width, bias=False)
        self.action = nn.Linear(self.dim, width, bias=False)
        self.blocks = nn.ModuleList(Block(width, 4, depth, 1) for _ in range(depth))
        freq = 100 ** (-torch.arange(width // 8) / (width // 8))
        angles = torch.arange(2 * self.steps)[:, None] * freq
        self.register_buffer("cos", angles.cos())
        self.register_buffer("sin", angles.sin())
        self.register_buffer("countdown", torch.eye(self.steps))
        self.policy = mlp(
            width + 128 + self.steps, 256, components * (1 + 2 * self.dim), 2
        )
        self.change = nn.Linear(width, 64, bias=False)
        nn.init.zeros_(self.change.weight)

    def attention(self, x):
        n = x.shape[1]
        for b in self.blocks:
            x = b(x, self.cos[:n], self.sin[:n], causal=True)
        return rms(x).float()

    def policy_input(self, h, z, g, t):
        return torch.cat([h, condition(z, g), t], -1)

    def forward(self, z, u, goal):
        n = z.shape[1]
        tokens = torch.stack([self.image(z), self.action(u * 2)], 2).flatten(1, 2)
        h = self.attention(tokens)
        count = self.countdown[:n].expand(len(z), -1, -1)
        inputs = self.policy_input(h[:, ::2], z, goal[:, None].expand_as(z), count)
        pred = z + self.change(h[:, 1::2]).float()
        return self.policy(inputs), pred

    def loss(self, z, u):
        a = u.reshape(len(u), self.steps, self.dim)
        raw, pred = self(z[:, :-1], a, z[:, -1])
        dyn = ((pred - z[:, 1:]).square().mean(-1) + 0.03**2).sqrt().mean()
        return nll(raw, a).mean() + self.forward_weight * dyn

    def sample(self, x, g, *, rng, temp=1.0, external=None, **kwargs):
        # Recompute short prefixes, with no subsequent observations.
        tokens = []
        actions = []
        prev = x
        for k in range(self.steps):
            tokens.append(self.image(x))
            h = self.attention(torch.stack(tokens, 1))[:, -1]
            inputs = self.policy_input(h, x, g, self.countdown[k].expand(len(x), -1))
            u = draw(self.policy(inputs), self.dim, rng, temp)
            tokens.append(self.action(u * 2))
            actions.append(u)
            if k + 1 == self.steps:
                break
            if external is None:
                h = self.attention(torch.stack(tokens, 1))[:, -1]
                x = x + self.change(h).float()
            else:
                prev, x = x, external.step(prev, x, u)
        return torch.stack(actions, 1).reshape(len(x), -1, 2)


class JointDensity(nn.Module):
    """Gaussian mixture over a whole plan, with triangular conditional residuals."""

    def __init__(self, components=1, width=512, diagonal=False):
        super().__init__()
        self.components = components
        self.diagonal = diagonal
        self.net = mlp(128, width, components * (21 if diagonal else 121), 4)
        self.register_buffer("eye", torch.eye(10))

    def params(self, x, g):
        raw = self.net(condition(x, g)).float().unflatten(-1, (self.components, -1))
        logits, mu, sd = raw[..., 0], raw[..., 1:11], raw[..., 11:21].clamp(-3.5, 0.5)
        tri = self.eye.expand(len(x), self.components, 10, 10)
        if not self.diagonal:
            tri = tri + raw[..., 21:].unflatten(-1, (10, 10)).tril(-1)
        return logits, mu, sd, tri

    def loss(self, z, u):
        logits, mu, sd, tri = self.params(z[:, 0], z[:, -1])
        with torch.autocast("cuda", enabled=False):
            delta = u.flatten(1)[:, None] - mu
            # The triangular map has unit determinant for every component.
            white = (tri @ delta.unsqueeze(-1)).squeeze(-1) * (-sd).exp()
            density = (-0.5 * white.square() - sd - 0.5 * math.log(2 * math.pi)).sum(-1)
            return -torch.logsumexp(logits.log_softmax(-1) + density, -1).mean() / 10

    def sample(self, x, g, *, rng, temp=1.0, **kwargs):
        logits, mu, sd, tri = self.params(x, g)
        unif = torch.rand(logits.shape, generator=rng, device=x.device)
        key = (logits - temp * (-unif.clamp_min(1e-7).log()).log()).argmax(-1)
        j = torch.arange(len(x), device=x.device)
        noise = torch.randn(len(x), 10, generator=rng, device=x.device)
        r = temp * sd[j, key].exp() * noise
        delta = torch.linalg.solve_triangular(
            tri[j, key], r.unsqueeze(-1), upper=False, unitriangular=True
        )
        return (mu[j, key] + delta.squeeze(-1)).clamp(-1, 1).unflatten(-1, (5, 2))


def make(kind, **kwargs):
    return {
        "inverse": Inverse,
        "flow": Flow,
        "alternate": Alternating,
    }[kind](**kwargs)
