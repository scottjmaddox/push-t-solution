"""Train each flow using only that frozen encoder's autonomous play observations."""

import time

import torch

from optim import optimizers
from routes import RouteFlow
from training.optimization import schedule
from training.proposal_data import OUT, record, save
from training.route_data import CACHE

REPORT = OUT / "routes"


def windows(z, u, ids, start, duration):
    cols = start[:, None] + torch.arange(RouteFlow.blocks, device=z.device)
    x = z[ids, start]
    prev = z[ids, (start - 1).clamp_min(0)]
    goal = z[ids, start + duration]
    return (
        x,
        goal,
        prev,
        z[ids[:, None], (cols + 1).clamp_max(20)],
        u[ids[:, None], cols.clamp_max(19)],
        duration,
    )


def sample(z, u, batch):
    device = z.device
    ids = torch.randint(len(z), (batch,), device=device)
    duration = torch.randint(1, RouteFlow.blocks + 1, (batch,), device=device)
    start = (torch.rand(batch, device=device) * (21 - duration)).long()
    return windows(z, u, ids, start, duration)


def load(fit, device="cuda"):
    state = torch.load(CACHE / f"flow-{fit}.pt", map_location=device, weights_only=True)
    assert state["fit"] == fit
    model = RouteFlow().to(device)
    model.load_state_dict(state["model"])
    return model.eval()


def data(fit, device="cuda"):
    bank = torch.load(
        CACHE / f"sessions-{fit}.pt", weights_only=True, map_location="cpu", mmap=True
    )
    assert bank["fit"] == fit
    valid = bank["valid"]
    return [
        (bank["z"][m].to(device), bank["actions"][m].view(-1, 20, 10).to(device))
        for m in (~valid, valid)
    ]


@torch.no_grad()
def validate(net, valid, sampler=sample):
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(17301)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return (
                torch.stack([net.loss(*sampler(*valid, 512)) for _ in range(16)])
                .mean(0)
                .tolist()
            )


def train(fit, args):
    dest = CACHE / f"flow-{fit}.pt"
    if dest.exists():
        return
    fit_model(fit, args, dest, REPORT, data(fit), sample)


def fit_model(fit, args, dest, report, split, sampler):
    train_data, valid = split
    seed = 17300 + fit
    torch.manual_seed(seed)
    model = RouteFlow().cuda()
    calibration = sampler(*train_data, 8192)
    x, g, _, observed, actions, duration = calibration
    values = model.target(x, g, observed, actions, duration)
    for scale, block in zip(
        model.scale.split([10, 64]), values.split([10, 64], -1), strict=True
    ):
        scale.fill_((block.square().sum() / duration.sum() / block.size(-1)).sqrt())
    stats = {
        "fit": fit,
        "seed": seed,
        "steps": args.steps,
        "batch": args.batch,
        "peaks": [args.lr, args.adam],
        "parameters": sum(p.numel() for p in model.parameters()),
        "training": len(train_data[0]),
        "validation": len(valid[0]),
        "scale": model.scale[[0, -1]].tolist(),
        "curve": [],
    }
    print(stats, flush=True)
    lr = torch.zeros(2, device="cuda")
    opts = optimizers(model, lr[0], lr[1])
    opts[1].param_groups[0]["capturable"] = True

    def update():
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model.loss(*sampler(*train_data, args.batch))
        loss.mean().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for opt in opts:
            opt.step()
        return loss.detach()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    begin = time.monotonic()
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        total = 0
        last = 0
        for i in range(1, args.steps + 1):
            mult = schedule(i, args.steps)
            lr[0].fill_(args.lr * mult)
            lr[1].fill_(args.adam * mult)
            if i <= 5:
                loss = update()
            else:
                if i == 6:
                    with torch.cuda.graph(graph, stream=stream):
                        loss = update()
                graph.replay()
            total = total + loss
            if i in (100, 500, args.steps) or i % 2000 == 0:
                if not torch.isfinite(total).all():
                    raise FloatingPointError("Nonfinite training loss")
                log = {
                    "step": i,
                    "train": (total / (i - last)).tolist(),
                    "valid": validate(model, valid, sampler),
                    "seconds": round(time.monotonic() - begin, 2),
                }
                print(fit, log, flush=True)
                stats["curve"].append(log)
                total = 0
                last = i
    torch.cuda.current_stream().wait_stream(stream)
    record(stats, report / f"flow-{fit}.json")
    save({"fit": fit, "model": model.state_dict()}, dest)
