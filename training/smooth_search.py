import torch

from training.action_search import costs


def simplify(u, mask, length):
    """Generate lower-effort controls from one masked winner per horizon."""
    mean = mask * (u.sum(-2, keepdim=True) / length)
    prev = torch.nn.functional.pad(u[..., :-1, :], (0, 0, 1, 0))
    following = torch.nn.functional.pad(u[..., 1:, :], (0, 0, 0, 1))
    filtered = (prev + 2 * u + following) * (0.25 * mask)
    return torch.cat(
        [filtered, torch.lerp(u, mean, 0.5), mean, u * 0.75, u * 0.5, u * 0.25, u * 0],
        dim=2,
    )


def energy(u):
    """Penalize command magnitude and changes, including transitions to and from rest."""
    padded = torch.nn.functional.pad(u, (0, 0, 1, 1))
    return u.square().sum((-1, -2)) + padded.diff(dim=-2).square().sum((-1, -2))


def duration_scores(mse, commands, rate):
    """Rank by log(RMSE) + rate * commands, also allowing zero error."""
    return mse * torch.exp((2 * rate) * commands)


def select(plans, mse, lengths, slack, *, origins=None, rate=0.0):
    """Choose the least energy within an absolute RMSE margin, breaking ties by score."""
    if rate:
        if slack:
            raise ValueError("Duration scoring requires zero slack")
        # Mask losing durations so the smoothing constraints still see raw MSE.
        adjusted = duration_scores(mse.amin(2), lengths, rate)
        mse = mse.masked_fill(
            (adjusted > adjusted.amin(1, keepdim=True))[..., None], torch.inf
        )
    allowed = mse.sqrt() <= mse.amin((1, 2), keepdim=True).sqrt() + slack
    effort = energy(plans).masked_fill(~allowed, torch.inf)
    low = effort.amin((1, 2), keepdim=True)

    best = mse.masked_fill(effort > low, torch.inf).flatten(1).argmin(1)
    i = torch.arange(len(mse), device=mse.device)
    h = best // mse.shape[2]
    if origins is not None:
        # The seven simplifications all descend from this horizon's best finalist.
        raw = mse.size(2) - 7
        slot = best % mse.size(2)
        winner = mse[i, h, :raw].argmin(1)
        restart = torch.where(slot < raw, slot, winner) // (raw // 2)
        anchors = plans[i, h][:, [0, raw // 2]]
        origins.append((restart.cpu().numpy(), anchors.cpu().numpy()))
    return plans.flatten(1, 2)[i, best], lengths[h], mse.flatten(1)[i, best]


def candidates(net, x, g, prev, renewal, seed, **options):
    """Return all reranked finalists with their exact costs and seven variants per horizon."""
    banks = []
    scores = []
    hs = renewal["horizons"]
    lengths = torch.tensor(hs, device=x.device)
    for offset in range(0, len(hs), 5):
        group = hs[offset : offset + 5]
        u, error = net.plan(
            x,
            g,
            prev=prev,
            seed=seed + 10000 * (offset // 5),
            horizons=group,
            **options,
        )
        banks.append(
            torch.nn.functional.pad(u, (0, 0, 0, max(hs) - u.size(-2))).reshape(
                len(x), len(group), -1, max(hs), 2
            )
        )
        scores.append(error.reshape(len(x), len(group), -1))
    mask = (
        torch.arange(max(hs), device=x.device)[None, None, None, :, None]
        < lengths[None, :, None, None, None]
    )
    u = torch.cat(banks, 1) * mask
    error = torch.cat(scores, 1)
    winner = error.argmin(2, keepdim=True)[..., None, None].expand(
        -1, -1, -1, max(hs), 2
    )
    variants = simplify(u.gather(2, winner), mask, lengths[None, :, None, None, None])
    value = costs(
        net.world.dynamics,
        x,
        g,
        variants,
        prev,
        endpoints=lengths // 5 - 1,
        idle_weight=getattr(net, "idle_weight", 0.0),
    )
    return torch.cat([u, variants], 2), torch.cat([error, value], 2), lengths
