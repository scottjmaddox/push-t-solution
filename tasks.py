"""Generate the two stationary evaluation suites from public random seeds."""

import argparse
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import simulator as sim

# Each confirmation group uses a different set of tasks. The grid shares its goals.
FIRST = {
    "test0": 1121000000,
    "test1": 1124000000,
    "test2": 1127000000,
    "grid": 796000000,
}
SEEDS = Path(__file__).with_name("seeds")


def generate(pool, split, dest, count=1024, scan=False):
    seeds = np.loadtxt(SEEDS / f"{split}.txt", dtype=int)[:count]
    if scan:
        # Exhaust just this prefix. Breaking out of Pool.imap leaves the workers
        # processing all remaining jobs before the next split can start.
        prefix = range(FIRST[split], int(seeds[-1]) + 1)
        accepted = [
            trial[0]
            for trial in pool.imap(sim.attempt, prefix, chunksize=32)
            if trial is not None
        ]
        np.testing.assert_array_equal(accepted, seeds)
    pairs = pool.map(sim.scene, seeds, chunksize=4)
    states, images = map(np.stack, zip(*pairs, strict=True))
    dest.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        dest / f"{split}.npz", states=states, images=images, seeds=seeds
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scan",
        action="store_true",
        help="Repeat rejection sampling and verify the accepted seeds",
    )
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("work/tasks"))
    parser.add_argument("--count", type=int, default=1024)
    args = parser.parse_args()
    if not 1 <= args.count <= 1024:
        parser.error("count must be in [1,1024]")
    with get_context("fork").Pool(args.workers, initializer=sim.initialize) as pool:
        for name in FIRST:
            generate(pool, name, args.output, args.count, args.scan)
            print(name, args.count, flush=True)
