"""Collectors use the cross-entropy method to improve sampled actions in a frozen model."""

import numpy as np
import torch


def idle_error(net, start, path, goal, stop, command):
    """Forecast one idle block at the selected endpoint, ignoring any later actions."""
    ix = stop.expand(path.shape[:-2])[..., None, None].expand(
        *path.shape[:-2], 1, path.shape[-1]
    )
    final = path.gather(-2, ix).squeeze(-2)
    previous = path.gather(-2, (ix - 1).clamp_min(0)).squeeze(-2)
    previous = torch.where((stop == 0)[..., None], start, previous)
    return (net.step(previous, final, command) - goal).square().mean(-1)


def costs(
    nets,
    x,
    g,
    u,
    prev=None,
    *,
    endpoints=None,
    idle_weight=0.0,
):
    """Average squared distance of each forecast to the target, per candidate."""
    shape = (*u.shape[:-2], 64)

    def expand(z):
        return z.reshape(len(z), *([1] * (len(shape) - 2)), 64).expand(shape)

    start, end = expand(x), expand(g)
    before = expand(prev) if prev is not None else start
    score = 0
    idle = torch.zeros_like(u[..., :5, :]).flatten(-2) if idle_weight else None
    for m in nets:
        path = m(start, u, prev=before)
        if endpoints is None:
            err = path[..., -1, :] - end
        else:
            # One independent CEM population per restart. Every member of
            # the population is evaluated at that restart's chosen horizon.
            indices = endpoints[None, :, None, None, None].expand(*shape[:-1], 1, 64)
            err = path.gather(-2, indices).squeeze(-2) - end
        endpoint_error = err.square().mean(-1)
        if idle_weight:
            rest = idle_error(m, start, path, end, endpoints[None, :, None], idle)
            endpoint_error = torch.lerp(endpoint_error, rest, idle_weight)
        score = score + endpoint_error
    return score / len(nets)


def best(bank, score, k):
    idx = score.topk(k, dim=-1, largest=False).indices
    return bank.gather(-3, idx[..., None, None].expand(*idx.shape, *bank.shape[-2:]))


class Planner:
    stride = 5
    action_dim = 2

    def __init__(self, world, model, basis=None):
        self.world = world
        self.idle_weight = 0.0
        self.model = model
        self.basis = basis

    @torch.no_grad()
    def act(self, current, goal, *, seed, **opts):
        x, g = self.world.encode(np.concatenate((current, goal))).chunk(2)
        return self.plan(x, g, seed=seed, **opts).cpu().numpy()

    @torch.no_grad()
    def propose(self, x, g, n, *, rng, temp):
        def expanded(y):
            return y[:, None].expand(-1, n, -1).reshape(-1, y.shape[-1])

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            parts = [
                self.model.sample(a, b, rng=rng, temp=temp, steps=8, external=None)
                for a, b in zip(
                    expanded(x).split(8192), expanded(g).split(8192), strict=True
                )
            ]
        return torch.cat(parts).float().reshape(len(x), n, 25, 2)

    def proposal_chain(self, x, g, prev, chunks, **options):
        """Anchor successive 25-command searches at model-predicted states."""
        anchors, contexts = [], []
        for i in range(chunks):
            contexts.append(x)
            actions = self.propose(x, g, 1, **options)
            anchors.append(actions)
            if i + 1 < chunks:
                models = self.world.dynamics
                path = models[0](x, actions[:, 0], prev=prev)
                prev, x = path[:, -2], path[:, -1]
        return torch.cat(anchors, dim=-2), contexts

    @torch.no_grad()
    def plan(
        self,
        x,
        g,
        *,
        seed,
        prev=None,
        samples=64,
        temp=1.0,
        restarts=6,
        population=32,
        rounds=8,
        elites=6,
        shortlist=2,
        sigma=0.12,
        floor=0.01,
        horizons=None,
        route=None,
    ):
        endpoints = None
        chunks = 1
        if horizons is not None:
            chunks = (max(horizons) + 24) // 25
            endpoints = (
                torch.tensor(horizons, device=x.device) // 5 - 1
            ).repeat_interleave(restarts // len(horizons))
        nets = self.world.dynamics

        def rank(models, actions):
            return costs(
                models,
                x,
                g,
                actions,
                prev,
                endpoints=endpoints,
                idle_weight=self.idle_weight,
            )

        rng = torch.Generator(device=x.device).manual_seed(seed + 100000)
        proposal_options = {"rng": rng, "temp": temp}
        if route is not None:
            # A different anchor per restart. There is no cross-route elimination
            # until every population has run all of its refinement rounds.
            plans = route(x, g, prev, endpoints + 1, rng)[:, :, : chunks * 25]
            if plans.shape != (len(x), restarts, chunks * 25, 2):
                raise ValueError("Expected one complete route for each restart")
            if chunks > 1:
                start = x[:, None].expand(-1, restarts, -1)
                before = prev[:, None].expand_as(start)
                path = nets[0](start, plans[:, :, :-25], prev=before)
                contexts = [x, *path[:, :, 4::5].unbind(2)]
        elif chunks > 1:
            plans, contexts = self.proposal_chain(
                x, g, prev, chunks, **proposal_options
            )
        else:
            plans = self.propose(x, g, samples, **proposal_options)
        span = chunks * 25
        if samples == 1:
            center = plans.expand(-1, restarts, -1, -1)
        else:
            predicted = rank(nets, plans)
            center = best(plans, predicted, restarts)

        rng = torch.Generator(device=x.device).manual_seed(seed)
        dev = torch.full_like(center, sigma)
        bank = [center]
        transform_actions = None
        if self.basis is not None:
            components = self.basis.dim * chunks
            if chunks == 1:
                transform_actions = self.basis.offsets(x, center[:, :, None])
            else:
                transforms = [
                    self.basis.offsets(context, anchor[:, :, None])
                    for context, anchor in zip(
                        contexts, center.split(25, -2), strict=True
                    )
                ]

                def transform_actions(noise):
                    parts = noise.split(self.basis.dim, -1)
                    return torch.cat(
                        [
                            decode(z)
                            for decode, z in zip(transforms, parts, strict=True)
                        ],
                        -2,
                    )

            center = x.new_zeros(len(x), restarts, components)
            dev = torch.full_like(center, sigma)
        for _ in range(rounds):
            eps = torch.randn(
                (len(x), restarts, population, *center.shape[2:]),
                device=x.device,
                generator=rng,
            )
            codes = center[:, :, None] + dev[:, :, None] * eps
            codes[:, :, 0] = center
            if transform_actions is not None:
                u = transform_actions(codes)
            else:
                u = codes.clamp(-1, 1)
            score = rank(nets[:1], u)
            idx = score.topk(elites, dim=-1, largest=False).indices
            chosen = u.gather(2, idx[..., None, None].expand(-1, -1, -1, span, 2))
            bank.append(chosen[:, :, :shortlist].flatten(1, 2))
            winners = (
                chosen
                if self.basis is None
                else codes.gather(2, idx[..., None].expand(-1, -1, -1, components))
            )
            center = winners.mean(2)
            dev = torch.lerp(dev, winners.std(2, correction=0), 0.5).clamp_min(floor)
        if horizons is not None:
            # Preserve the restart axis for multi-horizon ranking.
            pool = torch.cat([v.unflatten(1, (restarts, -1)) for v in bank], 2)
            return pool, rank(nets, pool)
        pool = torch.cat(bank, 1)
        scores = rank(nets, pool)
        return best(pool, scores, 1)[:, 0]
