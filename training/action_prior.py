"""Initialize a Gaussian proposal from image-conditioned action embeddings."""

import argparse

import torch

from training.action_codec import ActionPrior
from training.action_fit import replay
from training.optimization import optimize
from training.proposal_data import OUT, ROOT, record, save


@torch.no_grad()
def targets(codec, z, u):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return torch.cat(
            [
                codec.encode(x[:, 0], a)
                for x, a in zip(z.split(1024), u.split(1024), strict=True)
            ]
        )


def fit(args):
    dest = ROOT / f"{args.tag}.pt"
    if dest.exists():
        return
    torch.manual_seed(args.seed)
    obj = torch.load(ROOT / f"{args.codec}.pt", weights_only=True, map_location="cpu")
    (z, u), valid = replay(args.extra, args.bank_seed)
    init = ActionPrior(**obj["config"]).cuda()
    init.codec.load_state_dict(obj["net"])
    codes = targets(init.codec, z, u)
    init.normalize_codes(codes)
    optimize(
        init.density,
        args.steps,
        512,
        (z, codes),
        lambda net, z, c: init.loss(z, c),
        0.001,
        "cuda",
    )
    with torch.no_grad():
        val = init.loss(valid[0], targets(init.codec, *valid))
    print("random validation", float(val), flush=True)
    save({"net": init.state_dict(), "kind": "learned", "kwargs": obj["config"]}, dest)
    record({**vars(args), "nll": float(val)}, OUT / f"{args.tag}.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("codec")
    p.add_argument("--extra", nargs="*", default=["first", "second", "third", "fourth"])
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--seed", type=int, default=286)
    p.add_argument("--bank-seed", type=int)
    torch.set_float32_matmul_precision("high")
    fit(p.parse_args())
