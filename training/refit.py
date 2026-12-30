"""Fit each frozen encoder's predictors to the commands optimized by all three."""

import copy
import time

import torch

from training.collect import loss, segment, validate
from training.optimization import schedule
from training.proposal_data import save
from training.settings import OUT, WORK, encode, load, write_table


@torch.no_grad()
def build(fit, world, batches):
    chunks = []
    for j in range(0, batches, 8):
        dest = WORK / f"refit-{fit}" / f"{j}.pt"
        if not dest.exists():
            parts = []
            for k in range(j, j + 8):
                b = load(WORK / "joint-play" / f"{k}.pt")
                h = b["h"].flatten().cuda() // 5 + 1
                u = b["u"].reshape(len(h), 16, 10).cuda()
                rgb = b["rgb"][: len(b["h"])].numpy()
                x = world.encode(rgb).repeat_interleave(b["u"].size(1), 0)
                code = x.new_zeros(len(x), 16, 64)
                mask = torch.arange(16, device=x.device) < h[:, None]
                code[mask] = encode(world, b["frames"].numpy())
                z = torch.cat([x[:, None], x[:, None], code], 1)
                parts.append((z, u, h))
            save(tuple(torch.cat(v).cpu() for v in zip(*parts, strict=True)), dest)
            print("cached", fit, j, flush=True)
        chunks.append(load(dest, "cuda"))
    bank = tuple(torch.cat(v) for v in zip(*chunks[1:], strict=True))
    return bank, chunks[0]


def train(fit, base, bank, old, steps, peak, window):
    path = WORK / f"refit-{fit}" / f"model-{window}-{round(peak * 1e6)}.pt"
    if path.exists():
        return
    torch.manual_seed(21200 + fit)
    nets = copy.deepcopy(base).requires_grad_(True)
    lr = torch.zeros((), device="cuda")
    opt = torch.optim.AdamW(
        nets.parameters(), lr=lr, weight_decay=0.01, capturable=True, fused=True
    )

    def update():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            total = sum(
                loss(net, *segment(bank[0], old[0], 64, window), False) for net in nets
            )
        total.backward()
        torch.nn.utils.clip_grad_norm_(nets.parameters(), 1.0)
        opt.step()
        return total.detach()

    rows = []
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        best = float("inf")
        t = time.perf_counter()
        for i in range(steps + 1):
            if i:
                lr.fill_(peak * schedule(i, steps))
                if i <= 5:
                    update()
                else:
                    if i == 6:
                        with torch.cuda.graph(graph):
                            update()
                    graph.replay()
            if i % 500 == 0 or i == steps:
                row = {"step": i, **validate(nets, bank[1], old[1])}
                rows.append(row)
                if row["end"] < best:
                    best = row["end"]
                    state = {k: v.cpu().clone() for k, v in nets.state_dict().items()}
                    selected = i
                print(
                    fit,
                    window,
                    peak,
                    i,
                    round(row["end"], 5),
                    round(row["old25"], 5),
                    round(time.perf_counter() - t, 1),
                    flush=True,
                )
    torch.cuda.current_stream().wait_stream(stream)
    save({"state": state, "selected": selected, "end": best}, path)
    write_table(OUT / f"refit-{fit}-{window}-{round(peak * 1e6)}.csv", rows)
