"""Dense Sparrow. Adapted from train-moe-llm (2483a19), with FP32 parameters."""

import math
from collections import defaultdict

import torch

from transformer import Attention, SwiGLU

# First five Polar Express quintics used by tmpethick/sparrow.
COEFFICIENTS = (
    (8.237312490495558, -23.15774741455821, 16.68056841144592),
    (4.082441999064829, -2.8930477353325825, 0.525284925697564),
    (3.926347992254658, -2.854746803476532, 0.5318022422894996),
    (3.2982187133085143, -2.424541981026707, 0.48632008358844103),
    (2.297036943455258, -1.636625581259032, 0.4002628455953631),
)


def polar(x):
    tall = x.size(-2) > x.size(-1)
    x = x.mT if tall else x
    norm = x.norm(dim=(-2, -1), keepdim=True)
    x = torch.where(norm > 1e-12, x / (1.01 * norm + 1e-12), 0)
    if x.is_cuda:
        x = x.bfloat16()
    for a, b, c in COEFFICIENTS:
        gram = x @ x.mT
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    return (x.mT if tall else x).float()


def direction(x, kind):
    """Batched [matrices, out, in]. The Sparrow row radius simplifies to 1."""
    scale = max(1.0, math.sqrt(x.size(-2) / x.size(-1)))
    if kind == "row" or (kind == "gate_value" and scale > 1):
        norm = x.norm(dim=-1, keepdim=True)
        x = torch.where(norm > 1e-12, x / norm.clamp_min(1e-12), 0)
        if kind == "row":
            return x
        y = scale * polar(x)
        return y / y.norm(dim=-1, keepdim=True).clamp_min(1)
    if kind not in ("spectral", "gate_value"):
        raise ValueError(f"Unknown Sparrow geometry {kind}")
    return scale * polar(x)


class Sparrow(torch.optim.Optimizer):
    """Batch equal shapes across layers, treating fused projections independently."""

    def __init__(self, groups, lr, momentum=0.95, weight_decay=0.02):
        super().__init__(
            groups, {"lr": lr, "momentum": momentum, "weight_decay": weight_decay}
        )

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            params, buffers = [], []
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "momentum" not in state:
                    state["momentum"] = torch.zeros_like(p)
                buf = state["momentum"]
                buf.lerp_(p.grad, 1 - group["momentum"])
                params.append(p)
                buffers.append(buf)
            if not params:
                continue
            x = torch.stack(buffers)
            sizes = group["sizes"]
            if sizes[0] == sizes[-1]:
                matrices = x.view(-1, sizes[0], x.size(-1))
                updates = direction(matrices, group["kind"]).view_as(x)
            else:
                # Grouped attention has one wide Q and two narrower K/V matrices.
                q, kv = x.split((sizes[0], sum(sizes[1:])), dim=1)
                dq = direction(q, group["kind"])
                dkv = direction(kv.reshape(-1, sizes[1], x.size(-1)), group["kind"])
                updates = torch.cat((dq, dkv.view_as(kv)), dim=1)
            lr = group["lr"]
            for p, update in zip(params, updates.unbind(), strict=True):
                p.mul_(1 - lr * group["weight_decay"])
                if isinstance(lr, torch.Tensor):
                    # A device scalar lets CUDA graph replays change the rate.
                    p.sub_(update * lr)
                else:
                    p.add_(update, alpha=-lr)


def partition(model, *, dense_stack=None):
    """Sparrow for hidden matrices. Opt in explicitly for a plain MLP predictor."""
    groups = defaultdict(list)

    def add(layer, kind="spectral", sizes=None):
        groups[kind, sizes or (layer.out_features,), layer.in_features].append(
            layer.weight
        )

    for module in model.modules():
        if isinstance(module, Attention):
            add(module.qkv, sizes=module.qkv_sizes)
            add(module.out)
            add(module.gate, "row")
        elif isinstance(module, SwiGLU):
            add(module.up, "gate_value", (module.up.out_features // 2,) * 2)
            add(module.down)
    stacks = dense_stack if isinstance(dense_stack, tuple) else (dense_stack,)
    for stack in stacks:
        if stack is None:
            continue
        layers = list(stack)
        if (
            len(layers) < 5
            or len(layers) % 2 == 0
            or not all(
                isinstance(op, torch.nn.SiLU if i % 2 else torch.nn.Linear)
                for i, op in enumerate(layers)
            )
        ):
            raise ValueError(
                "Expected a SiLU MLP with an input, hidden and output matrix"
            )
        for layer in layers[2:-1:2]:
            add(layer)
    hidden = {p for params in groups.values() for p in params}
    if not hidden.issubset(set(model.parameters())) or len(hidden) != sum(
        map(len, groups.values())
    ):
        raise ValueError("Each hidden matrix must belong to the model exactly once")
    other = [p for p in model.parameters() if p not in hidden]
    return [
        {"params": params, "kind": kind, "sizes": sizes}
        for (kind, sizes, _), params in groups.items()
    ], other


def optimizers(model, lr=0.004, adam_lr=0.001, *, dense_stack=None):
    """Keep I/O matrices, biases and Q gains on AdamW."""
    groups, other = partition(model, dense_stack=dense_stack)
    sparrow = Sparrow(groups, lr=lr)
    adam = torch.optim.AdamW(other, lr=adam_lr, betas=(0.9, 0.99), weight_decay=0)
    return sparrow, adam
