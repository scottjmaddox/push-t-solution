"""Differentiable open-loop planning in multiple independently learned spaces."""

import torch
from torch import nn
from torch.nn import functional as F

from predictive import GatedResidual
from transformer import rms


class PackedSwiGLU:
    """Stack matching residual blocks without sharing weights across predictors."""

    def __init__(self, blocks):
        self.up = torch.stack([m.mlp.up.weight.detach().T for m in blocks])
        self.down = torch.stack([m.mlp.down.weight.detach().T for m in blocks])

    def __call__(self, x):
        gate, value = torch.bmm(rms(x), self.up).chunk(2, dim=-1)
        return x + torch.bmm(F.silu(gate) * value, self.down)


class Ensemble:
    """Run identical transition architectures in parallel over independent fits."""

    def __init__(self, models):
        self.previous = None
        self.heads = len(models[0])
        if not all(len(m) == self.heads for m in models):
            raise ValueError("Each fit needs the same number of predictors")
        nets = [net for model in models for net in model]
        self.stride = nets[0].stride
        if self.stride not in (1, 5) or any(m.stride != self.stride for m in nets):
            raise ValueError("Each network must use the same stride of one or five")
        self.layers = []
        for layer in zip(*(net.layers for net in nets), strict=True):
            if all(isinstance(op, nn.SiLU) for op in layer):
                self.layers.append(None)
            elif all(isinstance(op, nn.Linear) for op in layer):
                w = torch.stack([op.weight.detach().T for op in layer])
                b = torch.stack([op.bias.detach() for op in layer])
                self.layers.append((b[:, None], w))
            elif all(isinstance(op, GatedResidual) for op in layer):
                self.layers.append(PackedSwiGLU(layer))
            else:
                raise TypeError("Expected matching SiLU or residual SwiGLU predictors")

    def rollout(self, x, u):
        # x = [models, batch, dim], u = [batch, plans, commands, 2].
        group, batch, width = x.shape
        nplans = u.shape[1]
        z = (
            x[:, None, :, None, :]
            .expand(-1, self.heads, -1, nplans, -1)
            .reshape(group * self.heads, batch * nplans, width)
        )
        if self.previous is None:
            old = z
            motion = torch.zeros_like(z) if self.stride == 1 else None
        else:
            if self.previous.shape != x.shape:
                raise ValueError(
                    "History must have one previous code per start and model"
                )
            old = (
                self.previous[:, None, :, None, :]
                .expand(-1, self.heads, -1, nplans, -1)
                .reshape_as(z)
            )
            motion = z - old if self.stride == 1 else None
        actions = 2 * u.flatten(0, 1).unflatten(1, (-1, self.stride)).flatten(-2)
        path = []
        for i, step in enumerate(actions.unbind(1), 1):
            velocity = motion if self.stride == 1 else z - old
            a = torch.cat([z, velocity, step.expand(len(z), -1, -1)], dim=-1)
            for layer in self.layers:
                if layer is None:
                    a = F.silu(a)
                elif isinstance(layer, PackedSwiGLU):
                    a = layer(a)
                else:
                    a = torch.baddbmm(layer[0], a, layer[1])
            if self.stride == 1:
                motion = a
                z = z + 0.2 * a
                if i % 5:
                    continue
            else:
                old, z = z, z + a
            path.append(z)
        return torch.stack(path, -2).view(group, self.heads, batch, nplans, -1, width)

    def errors(self, x, g, u, h):
        pred = self.rollout(x, u)
        stop = h[..., None, None] // 5 + torch.arange(-1, 1, device=u.device)[:, None]
        end = pred.gather(-2, stop.expand(*pred.shape[:-2], 2, pred.size(-1)))
        return (end - g[:, None, :, None, None, :]).square().mean(-1)


def change_cost(u):
    # The padded suffix always includes release, so charge the initial motion too.
    return (
        u.diff(dim=-2, prepend=torch.zeros_like(u[..., :1, :])).square().sum((-1, -2))
    )


def project(u, h):
    return u.clamp(-1, 1) * (
        torch.arange(u.shape[2], device=u.device)[None, None, :, None]
        < h[..., None, None]
    )


class Refinement:
    """Choose all plan updates from the start, goal and frozen models alone.

    A fixed shape permits a CUDA graph of a single gradient step for batch-one use.
    The best valid commands are retained independently for every candidate.
    """

    def __init__(self, world, x, g, u, h, weight, capture):
        self.world = world
        self.weight = weight
        self.x = x.clone()
        self.g = g.clone()
        self.h = h.clone()
        self.u = u.clone()
        self.v = torch.zeros_like(u)
        self.s = torch.zeros_like(u)
        self.best = torch.full_like(h, torch.inf, dtype=x.dtype)
        self.winner = u.clone()
        self.rate = x.new_zeros(())
        self.graph = None
        if capture:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.update()
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.update()
            torch.cuda.current_stream().wait_stream(stream)

    @torch.no_grad()
    def update(self):
        with torch.enable_grad():
            u = self.u.detach().requires_grad_()
            loss = self.world.errors(self.x, self.g, u, self.h).mean((0, 1, -1))
            score = loss + self.weight * change_cost(u)
            grad = torch.autograd.grad(score.sum(), u)[0]
        self.winner.copy_(
            torch.where((score < self.best)[..., None, None], self.u, self.winner)
        )
        self.best.copy_(torch.minimum(self.best, score))
        self.v.lerp_(grad, 0.1)
        self.s.lerp_(grad.square(), 0.05)
        self.u.copy_(
            project(self.u - self.rate * self.v / (self.s.sqrt() + 1e-8), self.h)
        )

    @torch.no_grad()
    def run(self, x, g, u, h, steps=100, lr=0.01):
        self.x.copy_(x)
        self.g.copy_(g)
        self.h.copy_(h)
        self.u.copy_(project(u, h))
        self.winner.copy_(self.u)
        self.v.zero_()
        self.s.zero_()
        self.best.fill_(torch.inf)
        for i in range(steps + 1):
            self.rate.fill_(
                lr
                * (1 - i / max(steps, 1))
                * (1 - 0.95 ** (i + 1)) ** 0.5
                / (1 - 0.9 ** (i + 1))
            )
            if self.graph is None:
                self.update()
            else:
                self.graph.replay()
        return self.winner.clone()


class Combined:
    """Average over separate predictors, each compared to its own target space."""

    def __init__(self, coarse, fine):
        self.coarse = coarse
        self.fine = fine

    def rollout(self, x, u):
        return torch.cat([m.rollout(x, u) for m in (self.coarse, self.fine)], 1)

    def errors(self, x, g, u, h):
        a = self.coarse.errors(x, g, u, h)
        b = self.fine.errors(x, g, u, h)
        return torch.cat((a, b), 1)


@torch.no_grad()
def perturbations(world, x, g, u, h, sigma, draws, rng):
    # Antithetic pairs share the same random direction.
    noise = torch.randn(
        (*u.shape[:2], draws // 2, *u.shape[2:]), device=u.device, generator=rng
    )
    eps = torch.cat([noise, -noise], 2)
    cmd = (u[:, :, None] + sigma * eps).flatten(1, 2)
    lengths = h.repeat_interleave(draws, dim=1)
    mse = world.errors(x, g, project(cmd, lengths), lengths).mean((0, 1, -1))
    return mse.view(*h.shape, draws).sqrt()


def score(world, x, g, u, h, rng, sigma=0.01):
    flat = world.errors(x, g, u, h).mean((0, 1, -1)).sqrt()
    jitter = perturbations(world, x, g, u, h, sigma, 16, rng)
    return flat, jitter.square().mean(-1).sqrt()


@torch.no_grad()
def sample_commands(
    net, x, g, rng, repeats, *, fit_index=-1, durations=(2, 3, 4, 5, 6, 8, 10, 12, 15)
):
    # Nine common durations with a substantial number of practice examples.
    lengths = torch.tensor(durations, device=x.device)
    h = lengths.repeat_interleave(repeats).expand(len(x[0]), -1)
    noise = torch.randn(h.numel(), 15, 74, device=x.device, generator=rng)
    a, b = (z[fit_index].repeat_interleave(h.size(1), 0) for z in (x, g))
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        commands, _ = net.draw(a, b, a, h.flatten(), noise)
    actions = F.pad(commands.view(*h.shape, 75, 2), (0, 0, 0, 5))
    return actions, h
