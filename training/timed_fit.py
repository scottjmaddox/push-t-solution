"""Predict a command from the achieved start, goal, duration and query time."""

import time

import torch

from optim import optimizers
from training.collect import archive
from training.optimization import schedule
from training.proposal_data import OUT, ROOT, record, save
from training.route_fit import data
from training.timed_actions import TimedActions


def continuous(data):
    """Pack five variable-duration plans in chronological order without padded observations."""
    z, u, h = data
    n = len(h) // 5
    h = h.view(n, 5)
    ends = h.cumsum(1)
    count = ends[:, -1]
    time = torch.arange(75, device=z.device)
    j = (time[None, None, :] >= ends[:, :, None]).sum(1).clamp_max(4)
    i = torch.arange(n, device=z.device)
    offsets = (ends - h)[i[:, None], j]
    columns = time[None] - offsets
    ix = i[:, None] * 5 + j
    idx = columns.clamp_max(14)
    actions = u[ix, idx]
    observed = z[ix, idx + 2]
    path = torch.cat([z[::5, 1:2], observed], 1)
    assert torch.equal(path[i[:, None], (ends - h)], z[:, 1].reshape(n, 5, 64))
    assert torch.equal(
        path[i[:, None], (ends - h - 1).clamp_min(0)], z[:, 0].reshape(n, 5, 64)
    )
    return path, actions, count


REPORT = OUT / "timed"
CACHE = ROOT / "timed"


def sample(bank, n):
    z, u, total = bank
    i = torch.randint(len(z), (n,), device=z.device)
    h = 1 + (torch.rand(n, device=z.device) * total[i].clamp_max(15)).long()
    t = (torch.rand(n, device=z.device) * (total[i] - h + 1)).long()
    j = (torch.rand(n, device=z.device) * h * 5).long()
    command = u[i, t + j // 5].view(n, 5, 2)[torch.arange(n, device=z.device), j % 5]
    return z[i, (t - 1).clamp_min(0)], z[i, t], z[i, t + h], h, j, command


def draw(sets, n):
    return tuple(torch.cat(v) for v in zip(*(sample(s, n) for s in sets), strict=True))


def load(fit, device="cuda"):
    obj = torch.load(CACHE / f"timed-{fit}.pt", map_location=device, weights_only=True)
    assert obj["fit"] == fit
    model = TimedActions().to(device)
    model.load_state_dict(obj["state"])
    return model.eval()


def fit_model(fit, steps):
    dest = CACHE / f"timed-{fit}.pt"
    if dest.exists():
        return
    torch.manual_seed(18700 + fit)
    model = TimedActions().cuda()
    sets = []
    for (z, u), bank in zip(data(fit), archive(fit), strict=True):
        sets.append(
            ((z, u, torch.full((len(z),), 20, device=z.device)), continuous(bank))
        )
    valid = draw(sets[1], 16384)
    lr = torch.zeros(2, device="cuda")
    opts = optimizers(model, lr[0], lr[1])
    opts[1].param_groups[0]["capturable"] = True

    def update():
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        inp = draw(sets[0], 512)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = (model(*inp[:-1]) - inp[-1]).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for opt in opts:
            opt.step()
        return loss.detach()

    curve = []
    start = time.monotonic()
    best = float("inf")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        for step in range(1, steps + 1):
            lr.fill_(0.002 * schedule(step, steps))
            if step <= 5:
                value = update()
            else:
                if step == 6:
                    with torch.cuda.graph(graph):
                        value = update()
                graph.replay()
            if step % 500 == 0 or step == steps:
                with torch.no_grad():
                    error = (
                        (model(*valid[:-1]).clamp(-1, 1) - valid[-1]).square().mean(-1)
                    )
                    val = float(error.mean())
                    curve.append(
                        {
                            "step": step,
                            "train": float(value),
                            "valid": val,
                            "short": float(error[valid[-3] <= 5].mean()),
                            "long": float(error[valid[-3] > 5].mean()),
                        }
                    )
                    if val < best:
                        selected = step
                        best = val
                        state = {
                            k: v.cpu().clone() for k, v in model.state_dict().items()
                        }
                    print(
                        fit, round(time.monotonic() - start, 1), curve[-1], flush=True
                    )
    torch.cuda.current_stream().wait_stream(stream)
    save({"fit": fit, "state": state}, dest)
    record(
        {
            "fit": fit,
            "steps": steps,
            "selected": selected,
            "params": sum(p.numel() for p in model.parameters()),
            "zero": float(valid[-1].square().mean()),
            "curve": curve,
        },
        REPORT / f"timed-{fit}.json",
    )
