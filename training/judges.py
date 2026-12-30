"""Learn substeps from existing image pairs, with no intervening observations."""

import copy
import time

import torch

from latent_control import Substep
from optim import Sparrow, partition
from training.collect import segment, validate
from training.optimization import schedule
from training.proposal_data import save
from training.settings import OUT, WORK, load, write_table


def sample_loss(net, new, old, batch, window):
    z, u, mask = segment(new, old, batch // 2, window)
    pred = net(z[:, 1], u.reshape(batch, -1, 2), prev=z[:, 0])
    error = ((pred - z[:, 2:]).square().mean(-1) + 0.03**2).sqrt()
    return ((error * mask).sum(1) / mask.sum(1)).mean()


def name(fit, stride, peak, steps, width, depth, batch, window):
    return f"stride-{fit}-{stride}-{round(peak * 1e6)}-{steps}-{width}-{depth}-{batch}-{window}"


def train(
    fit,
    stride,
    peak,
    args,
    bank,
    old,
    *,
    criterion=sample_loss,
    prefix="",
    initialize=None,
    sparrow_peak=None,
    gated=False,
    report=OUT,
):
    label = name(
        fit, stride, peak, args.steps, args.width, args.depth, args.batch, args.window
    )
    label = prefix + label
    if gated:
        label = "gated-" + label
    if sparrow_peak is not None:
        label = f"sp{round(sparrow_peak * 1e6)}-{label}"
    path = WORK / (label + ".pt")
    if path.exists():
        return
    torch.manual_seed(21400 + fit)
    config = (stride, args.width, args.depth)
    if gated:
        config += (True,)
    net = Substep(*config).cuda()
    if initialize:
        net.load_state_dict(read_net(initialize).state_dict())
    lr = torch.zeros((), device="cuda")
    hidden = None
    other = net.parameters()
    if sparrow_peak is not None:
        groups, other = partition(net, dense_stack=None if gated else net.layers)
        matrix_lr = torch.zeros_like(lr)
        hidden = Sparrow(groups, lr=matrix_lr, weight_decay=0.01)
    opt = torch.optim.AdamW(
        other, lr=lr, weight_decay=0.01, capturable=True, fused=True
    )

    def update():
        net.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = criterion(net, bank[0], old[0], args.batch, args.window)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if hidden is not None:
            hidden.step()
        opt.step()
        return loss.detach()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    rows = []
    best, state = float("inf"), None
    start = time.monotonic()
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        total = 0
        last = 0
        for i in range(1, args.steps + 1):
            lr.fill_(peak * schedule(i, args.steps))
            if hidden is not None:
                matrix_lr.fill_(sparrow_peak * schedule(i, args.steps))
            if i <= 5:
                loss = update()
            else:
                if i == 6:
                    with torch.cuda.graph(graph, stream=stream):
                        loss = update()
                graph.replay()
            total = total + loss
            if i in [100, 500, args.steps] or i % 2000 == 0:
                row = {
                    "step": i,
                    "train": float(total) / (i - last),
                    **validate([net], bank[1], old[1]),
                }
                print(
                    label,
                    i,
                    *[round(row[k], 5) for k in ("train", "first", "end", "old25")],
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
                rows.append(row)
                total = 0
                last = i
                if not torch.isfinite(loss):
                    raise FloatingPointError(label)
                if row["end"] < best:
                    best = row["end"]
                    state = copy.deepcopy(net.state_dict())
                    selected = i
    torch.cuda.current_stream().wait_stream(stream)
    save(
        {
            "state": state,
            "selected": selected,
            "end": best,
            "config": config,
        },
        path,
    )
    write_table(report / (label + ".csv"), rows)


def read_net(label, device="cuda"):
    obj = load(WORK / (label + ".pt"), device)
    net = Substep(*obj["config"]).to(device)
    net.load_state_dict(obj["state"])
    return net.eval().requires_grad_(False)
