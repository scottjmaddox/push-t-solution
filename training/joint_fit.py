"""Train the deployed PushT predictor and proposal together with a live encoder."""

import argparse
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from latent_control import Controller
from optim import optimizers
from training.optimization import metrics, schedule
from training.proposal_data import HELD, OUT, ROOT, STANDARD, record, save
from training.proposal_fit import load


def banks(names, device="cuda"):
    """Replay RGB observations, never latents from an obsolete encoder."""
    sources = [STANDARD / "all", *(ROOT / n for n in names)]
    pieces = []
    for i, path in enumerate(sources):
        x = np.load(path / "rgb.npy", mmap_mode="r")
        with np.load(path / "commands.npz") as f:
            actions = torch.from_numpy(f["actions"])
        if i == 0:
            x = x[:, ::5]
            valid = (
                torch.tensor(np.array(x[-HELD:]), device=device),
                actions[-HELD:].to(device),
            )
            x, actions = x[:-HELD], actions[:-HELD]
        assert x.shape == (len(actions), 6, 48, 48, 3)
        pieces.append((x, actions))
    rgb = torch.empty(
        sum(len(x) for x, _ in pieces), 6, 48, 48, 3, device=device, dtype=torch.uint8
    )
    pos = 0
    for x, _ in pieces:
        for j in range(0, len(x), 2048):
            chunk = torch.from_numpy(np.array(x[j : j + 2048]))
            rgb[pos : pos + len(chunk)].copy_(chunk)
            pos += len(chunk)
    return (rgb, torch.cat([u for _, u in pieces]).to(device)), valid


def embed(ctl, rgb):
    return ctl.encode(rgb.flatten(0, 1)).view(len(rgb), rgb.shape[1], 64)


def losses(world, policy, z, u, targets=None, actor_grad=0.0, ce=0.1, mse=False):
    """No goal in the transition. Match predictions to observations across clips."""
    target = (z if targets is None else targets)[:, 1:]
    current = z[:, :-1]
    before = torch.cat([z[:, :1], z[:, :-2]], 1)
    cmd = u.reshape(len(u), 5, 10)
    preds = torch.stack([net.step(before, current, cmd) for net in world.dynamics])
    err = (preds - target).square().mean(-1)
    regression = err.mean() if mse else (err + 0.03**2).sqrt().mean()
    labels = torch.arange(len(z), device=z.device).expand(len(preds), 5, -1)
    p = F.normalize(preds.float(), dim=-1).transpose(1, 2)
    y = F.normalize(target.float(), dim=-1).permute(1, 2, 0)
    logits = (p @ y).float() / 0.08
    match = F.cross_entropy(logits.reshape(-1, len(z)), labels.flatten())
    # The policy learns at full rate. Scale only its gradient into perception.
    h = z.detach() + actor_grad * (z - z.detach())
    inverse = policy.loss(h, u)
    return len(preds) * (regression + ce * match) + inverse, torch.stack(
        [regression, match, inverse, z.var(0).mean(), z.diff(dim=1).square().mean()]
    )


@torch.no_grad()
def assess(ctl, policy, valid, base=None):
    x, u = valid
    z = torch.cat([embed(ctl, part) for part in x.split(64)])
    s = metrics(ctl.dynamics, (z, u))
    var = z.var(0).mean()
    eig = torch.linalg.eigvalsh(torch.cov(z[:, 0].T)).clamp_min(0)
    p = eig / eig.sum().clamp_min(1e-8)
    s.update(
        variance=var.item(),
        rank=float((-(p * p.clamp_min(1e-10).log()).sum()).exp()),
        change=z.diff(dim=1).square().mean().item(),
        copy25=(z[:, -1] - z[:, 0]).square().mean().item(),
        inverse=policy.loss(z, u).item(),
    )
    if base is not None:
        s["drift"] = (z - base).square().mean().item()
    return s, z


def update_actions(prior, transition, z, u, gain):
    """Predict the effects of decoded commands. The dynamics learn only on real data."""
    fixed = z.detach()
    decoded, code = prior.codec(fixed[:, 0], u)
    params = {k: v.detach() for k, v in transition.named_parameters()}
    pred = torch.func.functional_call(transition, params, (fixed[:, 0], decoded))
    error = (pred - fixed[:, 1:]).square().mean()
    nll = prior.loss(fixed + gain * (z - fixed), code)
    return error + 0.0001 * code.square().mean() + nll, torch.stack(
        [error, nll, code.square().mean()]
    )


def train(args, mode, train_data, valid, short=None):
    tag = args.tag + "-" + mode
    dest = ROOT / f"judge-{tag}.pt"
    if dest.exists():
        return
    torch.manual_seed(args.seed)
    source = ROOT / f"judge-{args.initial}.pt"
    cfg = torch.load(source, weights_only=True, map_location="cpu")["config"]
    world = Controller.load(source, "cuda")
    policy = load(args.actor, "cuda")
    world.train()
    policy.train()
    prior = load(args.prior, "cuda").train() if args.prior else None
    enc_rate = args.elr
    lr = torch.zeros(4, device="cuda")
    opts = list(optimizers(world.encoder, lr[0], lr[1]))
    opts[1].param_groups[0]["capturable"] = True
    heads = [*world.dynamics.parameters(), *policy.parameters()]
    if prior is not None:
        heads.extend(prior.density.parameters())
        opts.append(
            torch.optim.AdamW(
                prior.codec.parameters(),
                lr=lr[3],
                weight_decay=0.01,
                capturable=True,
                fused=True,
            )
        )
    opts.append(
        torch.optim.AdamW(
            heads, lr=lr[2], weight_decay=0.01, capturable=True, fused=True
        )
    )
    x, a = train_data
    rng = torch.Generator(device="cpu").manual_seed(args.seed + 1)
    draws = torch.randint(len(x), (args.steps, args.batch), generator=rng).cuda()
    if args.recent:
        last = len(np.load(ROOT / args.extra[-1] / "rgb.npy", mmap_mode="r"))
        draws[:, : args.recent] = torch.randint(
            len(x) - last, len(x), (args.steps, args.recent), generator=rng
        ).cuda()
    ids = draws[0].clone()
    torch.cuda.manual_seed(args.seed)

    def update():
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        rgb = x[ids]
        u = a[ids]
        frames = rgb.float() + args.noise * torch.randn_like(rgb, dtype=torch.float32)
        z = embed(world, frames)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, stats = losses(world, policy, z, u, actor_grad=args.actor_grad)
            if prior is not None:
                part, more = update_actions(
                    prior, world.dynamics[0], z, u, args.code_grad
                )
                loss = loss + part
                stats = torch.cat((stats, more))
        loss.backward()
        for net in (*world.dynamics, policy):
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if prior is not None:
            for net in (prior.density, prior.codec):
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        for opt in opts:
            opt.step()
        return stats.detach()

    info = {**vars(args), "mode": mode, "clips": len(x), "train": []}
    info["before"], base = assess(world, policy, valid)
    print(time.strftime("%T"), tag, "before", info["before"], flush=True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    start = time.monotonic()
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        total = 0
        last = 0
        for i in range(1, args.steps + 1):
            ids.copy_(draws[i - 1])

            mult = schedule(i, args.steps)
            lr[0].fill_(enc_rate * mult)
            lr[1].fill_(enc_rate * 0.25 * mult)
            lr[2].fill_(args.lr * mult)
            lr[3].fill_(args.codec_lr * mult)
            if i <= 5:
                stat = update()
            else:
                if i == 6:
                    with torch.cuda.graph(graph, stream=stream):
                        stat = update()
                graph.replay()
            total = stat + total
            if i in (10, 100, args.steps) or i % 500 == 0:
                vals = (total / (i - last)).tolist()
                if not all(math.isfinite(v) for v in vals):
                    raise FloatingPointError(vals)
                log = {
                    "step": i,
                    "seconds": round(time.monotonic() - start, 3),
                    "metrics": vals,
                }
                info["train"].append(log)
                print(
                    time.strftime("%T"),
                    tag,
                    i,
                    log["seconds"],
                    [round(v, 5) for v in vals],
                    flush=True,
                )
                total = 0
                last = i
    torch.cuda.current_stream().wait_stream(stream)
    info["after"], _ = assess(world, policy, valid, base)
    info["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    print(tag, "after", info["after"], flush=True)
    if prior is not None:
        action_cfg = {"kind": prior.codec.kind}
        save(
            {"kind": "learned", "kwargs": action_cfg, "net": prior.state_dict()},
            ROOT / f"density-{tag}.pt",
        )
        save(
            {"config": action_cfg, "net": prior.codec.state_dict()},
            ROOT / f"codec-{tag}.pt",
        )
    save(
        {"kind": "inverse", "kwargs": {}, "net": policy.state_dict()},
        ROOT / f"inv-{tag}.pt",
    )
    save({"config": cfg, "net": world.state_dict()}, dest)
    record(info, OUT / f"joint-{tag}.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("--initial", required=True)
    p.add_argument("--actor", required=True)
    p.add_argument("--prior", required=True)
    p.add_argument("--extra", nargs="+", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=1800)
    p.set_defaults(
        code_grad=0.01,
        codec_lr=0.000025,
        recent=32,
        lr=0.0002,
        elr=0.00003,
        noise=1.0,
        actor_grad=0.25,
        batch=64,
    )
    args = p.parse_args()
    torch.set_float32_matmul_precision("high")
    data, valid = banks(args.extra)
    train(args, "joint", data, valid)
