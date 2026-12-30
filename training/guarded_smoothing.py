"""Reduce command changes subject to separate endpoint and release constraints."""

import torch
from torch.nn import functional as F

from training.action_search import idle_error


def changes(plans, last):
    """Squared first differences from the last real command through release."""
    before = last[:, None, None].expand(-1, plans.shape[1], -1, -1)
    padded = torch.cat([before, plans, torch.zeros_like(before)], -2)
    return padded.diff(dim=-2).square().sum((-1, -2))


def errors(nets, x, goal, prev, plans, lengths):
    """Return ensemble mean endpoint and five-idle-command MSE for each edit."""
    stop = lengths[:, None] // 5 - 1
    start = x[:, None].expand(-1, plans.size(1), -1)
    target = goal[:, None]
    idle = torch.zeros_like(plans[:, :, :5]).flatten(-2)
    results = []
    for net in nets:
        path = net(start, plans, prev=prev[:, None].expand_as(start))
        ix = stop[:, :, None, None].expand(-1, plans.size(1), 1, path.size(-1))
        end = path.gather(-2, ix).squeeze(-2)
        release = idle_error(net, start, path, target, stop, idle)
        results.append(torch.stack([(end - target).square().mean(-1), release], -1))
    return torch.stack(results).mean(0)


def edits(nets, x, goal, prev, plan, lengths, last):
    """Search along a smoothing direction and projections that protect both scores."""
    mask = (
        torch.arange(plan.size(1), device=plan.device)[None, :, None]
        < lengths[:, None, None]
    )
    plan = plan * mask
    padded = torch.cat([last[:, None], plan, torch.zeros_like(plan[:, :1])], 1)
    # Negative gradient of squared differences, up to a constant factor.
    direction = (0.5 * (padded[:, 2:] + padded[:, :-2]) - plan) * mask
    # Differentiate the two forecasts in parallel. Model weights stay frozen.
    with torch.enable_grad():
        copies = plan[:, None].expand(-1, 2, -1, -1).detach().requires_grad_(True)
        score = errors(nets, x, goal, prev, copies, lengths)
        (grad,) = torch.autograd.grad(score.diagonal(dim1=1, dim2=2).sum(), copies)

    def unit(v):
        return F.normalize(v, dim=(1, 2), eps=1e-8)

    def remove(v, normal):
        return v - (v * normal).sum((1, 2), keepdim=True) * normal

    a, b = grad.unbind(1)
    a, b = unit(a), unit(b)
    # Remove first-order effects on endpoint and release, then also try
    # moving a little downhill on both to offset nonlinear forecast changes.
    tangent = remove(remove(direction, a), unit(remove(b, a)))
    downhill = unit(a + b) * direction.norm(dim=(1, 2), keepdim=True)
    directions = torch.stack(
        [direction, tangent, *(tangent - w * downhill for w in (0.05, 0.2, 0.5))], 1
    )
    scales = plan.new_tensor([0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625])
    trials = plan[:, None] + (directions[:, :, None] * scales[:, None, None]).flatten(
        1, 2
    )
    return torch.cat([plan[:, None], trials.clamp(-1, 1) * mask[:, None]], 1)


def choose(plans, costs, last, baseline):
    """Candidate zero is the unchanged plan. Require a strict smoothing gain."""
    variation = changes(plans, last)
    eligible = (costs <= costs[:, :1]).all(-1) & (costs.mean(-1) <= baseline[:, None])
    eligible &= variation < variation[:, :1]
    # If all entries are infinite argmin returns the unchanged plan at index 0.
    idx = variation.masked_fill(~eligible, torch.inf).argmin(1)
    i = torch.arange(len(plans), device=plans.device)
    final = costs[i, idx]
    stats = torch.cat(
        [costs[:, 0], final, variation[:, :1], variation[i, idx, None]], 1
    )
    return plans[i, idx], torch.where(idx == 0, baseline, final.mean(-1)), stats


@torch.no_grad()
def smooth(
    nets, x, goal, prev, plan, lengths, last, baseline, minima, horizons, *, passes=1
):
    """Keep the winning duration fixed and relinearize around each accepted edit."""
    if passes < 1:
        raise ValueError("Expected at least one smoothing pass")
    last = torch.as_tensor(last, device=x.device, dtype=plan.dtype)
    value = baseline
    for i in range(passes):
        bank = edits(nets, x, goal, prev, plan, lengths, last)
        costs = errors(nets, x, goal, prev, bank, lengths)
        plan, value, stats = choose(bank, costs, last, value)
        if i == 0:
            original = stats
    if passes > 1:
        stats[:, :2] = original[:, :2]
        stats[:, 4] = original[:, 4]
    hs = torch.as_tensor(horizons, device=x.device)
    minima = torch.where(hs[None] == lengths[:, None], value[:, None].sqrt(), minima)
    return plan, value, minima, stats
