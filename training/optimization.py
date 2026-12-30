"""Shared schedules, image encoding, and optimizers for prediction."""

import copy
import json
import math
import time

import torch

from optim import optimizers
from predictive import PredictiveEncoder
from training.settings import SMOKE


def schedule(step, steps, floor=0.1):
    if not 0 <= floor <= 1:
        raise ValueError("Expected a final LR fraction in [0, 1]")
    warmup = min(200, max(1, steps // 10))
    if step <= warmup:
        return step / warmup
    cosine = math.cos(math.pi * (step - warmup) / (steps - warmup))
    return (1 + floor) / 2 + (1 - floor) / 2 * cosine


def optimize_ema(
    model,
    objective,
    device,
    steps,
    lr,
    adam_lr,
    interval=500,
    *,
    validate=None,
    prepare=None,
    checkpoint=None,
    lr_floor=0.1,
    mixed_precision=True,
    dense_stack=None,
):
    """Run matched CUDA-graph training for a field or a frozen-feature readout."""
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    opts = optimizers(model, lr=lr, adam_lr=adam_lr, dense_stack=dense_stack)
    graph = None
    gpu = device.type == "cuda"
    total = 0
    last = 0
    history = []
    start = time.monotonic()
    step_number = torch.zeros((), device=device)

    def backward():
        model.zero_grad(set_to_none=True)
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=gpu and mixed_precision
        ):
            loss, stats = objective(step_number)
        loss.backward()
        return stats.detach()

    for i in range(1, steps + 1):
        if prepare is not None:
            # Refresh fixed-address input buffers outside capture and replay.
            prepare()
        step_number.fill_(i)
        if i == 6 and gpu:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                values = backward()
        if graph is None:
            values = backward()
        else:
            graph.replay()
        total = total + values
        multiplier = schedule(i, steps, floor=lr_floor)
        for opt, peak in zip(opts, (lr, adam_lr), strict=True):
            for group in opt.param_groups:
                group["lr"] = peak * multiplier
            opt.step()
        torch._foreach_lerp_(
            list(ema.parameters()),
            [p.detach() for p in model.parameters()],
            max(0.01, 2 / (i + 1)),
        )
        if i == steps or i in (10, 100) or i % interval == 0:
            stats = (total / (i - last)).tolist()
            if not all(math.isfinite(x) for x in stats):
                raise FloatingPointError(stats)
            history.append(
                {
                    "step": i,
                    "seconds": round(time.monotonic() - start, 1),
                    "stats": stats,
                }
            )
            print(i, history[-1]["seconds"], [round(x, 5) for x in stats], flush=True)
            if validate is not None:
                history[-1]["validation"] = validate(ema)
            if checkpoint is not None:
                checkpoint(ema, history)
            total = 0
            last = i
    return ema, history


def optimize(net, steps, batch, data, objective, peak, device):
    """Draw fresh indices on every replay."""
    if SMOKE:
        steps = 10
    lr = torch.tensor(peak * 0.1, device=device)
    opt = torch.optim.AdamW(
        net.parameters(), lr=lr, weight_decay=0.01, fused=True, capturable=True
    )

    def train():
        opt.zero_grad(set_to_none=True)
        ids = torch.randint(len(data[0]), (batch,), device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = objective(net, *(x[ids] for x in data))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        return loss

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            train()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            loss = train()
    torch.cuda.current_stream().wait_stream(stream)
    for i in range(4, steps):
        lr.fill_(peak * min(1, 0.1 + i / 150, 0.03 + (steps - i) / (0.35 * steps)))
        graph.replay()
        if (i + 1) % 1000 == 0 or i + 1 == steps:
            print(i + 1, float(loss.detach()), flush=True)


def read_encoder(folder, device, *, load_predictor=True):
    info = json.loads((folder / "stats.json").read_text())
    architecture = info.get(
        "architecture",
        {"action_dim": 2, "span": 5, "normalize": not info.get("raw_code", False)},
    )
    if not load_predictor:
        # Both this constructor and Controller consume RNG before guidance
        # initialization. Match the original baseline when discarding the head.
        architecture = {**architecture, "head": "base"}
    net = PredictiveEncoder(**architecture)
    state = torch.load(folder / "predictive.pt", map_location="cpu", weights_only=True)
    net.encoder.load_state_dict(
        {
            k.removeprefix("encoder."): v
            for k, v in state.items()
            if k.startswith("encoder.")
        }
    )
    if load_predictor:
        net.predict.load_state_dict(
            {
                k.removeprefix("predict.").removeprefix("layers."): v
                for k, v in state.items()
                if k.startswith("predict.")
            }
        )
    return net.to(device).eval(), architecture


@torch.no_grad()
def encode_bank(net, banks, stride, device):
    """Stream only the required frames into the frozen encoder."""
    codes = []
    for bank in banks:
        for i in range(0, len(bank), 512):
            frames = torch.as_tensor(bank[i : i + 512, ::stride].copy(), device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=frames.is_cuda):
                z = torch.cat(
                    [net.encode(x).float() for x in frames.flatten(0, 1).split(512)]
                )
            codes.append(z.view(len(frames), -1, 64))
    return torch.cat(codes)


def forecast(net, z, u, teacher):
    if not teacher:
        return net(z[:, 0], u)
    current = z[:, :-1]
    before = torch.cat((z[:, :1], z[:, :-2]), 1)
    return net.step(before, current, u.reshape(*current.shape[:2], -1))


def objective(net, z, u, teacher=False):
    diff = forecast(net, z, u, teacher) - z[:, 1:]
    return (diff.square().mean(-1) + 0.03**2).sqrt().mean()


@torch.no_grad()
def metrics(nets, valid):
    z, u = valid
    pred = torch.stack([net(z[:, 0], u) for net in nets]).mean(0)
    error = (pred - z[:, 1:]).square().mean(-1)
    end = error[:, -1]
    return {
        "mae25": float((end + 0.03**2).sqrt().mean()),
        "mse25": float(end.mean()),
        "p90_25": float(torch.quantile(end, 0.90)),
        "mse5": float(error[:, 0].mean()),
        "mse_all": float(error.mean()),
    }


def train_steps(net, update, validate, steps, peak, period=500):
    lr = torch.zeros(2, device="cuda")
    opts = optimizers(net, lr[0], lr[1])
    opts[1].param_groups[0]["capturable"] = True

    def step():
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            cost = update()
        cost.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        for opt in opts:
            opt.step()
        return cost.detach()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    rows = []
    best = float("inf")
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        for k in range(1, steps + 1):
            lr.fill_(peak * schedule(k, steps))
            if k <= 5:
                value = step()
            else:
                if k == 6:
                    with torch.cuda.graph(graph):
                        value = step()
                graph.replay()
            if k % period == 0 or k == steps:
                with torch.no_grad():
                    stats = validate()
                row = {"step": k, "train": float(value), **stats}
                if row["valid"] < best:
                    best = row["valid"]
                    state = {
                        name: val.cpu().clone()
                        for name, val in net.state_dict().items()
                    }
                    selected = k
                rows.append(row)
    torch.cuda.current_stream().wait_stream(stream)
    net.load_state_dict(state)
    return {"state": state, "selected": selected, "best": best}, rows
