"""Train the open-loop controller from simulator resets. Each stage is resumable."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def run(smoke=False):
    # Keep CPU worker counts bounded and test outputs separate from full runs.
    env = dict(
        os.environ,
        PUSHT_SMOKE=str(int(smoke)),
        OMP_NUM_THREADS="3",
        OPENBLAS_NUM_THREADS="1",
        SDL_VIDEODRIVER="dummy",
        SDL_AUDIODRIVER="dummy",
        PYGAME_HIDE_SUPPORT_PROMPT="1",
    )
    root = Path("work/smoke" if smoke else "work/full")
    done = root / "completed"
    done.mkdir(parents=True, exist_ok=True)

    def stage(name, module, *args):
        marker = done / name
        if marker.exists():
            return
        print(f"\n[{name}]", flush=True)
        subprocess.run(
            [sys.executable, "-u", "-m", "training." + module, *map(str, args)],
            env=env,
            check=True,
        )
        marker.touch()

    def steps(n):
        return 10 if smoke else n

    # The first collector learns from short unconditioned walks.
    stage(
        "random",
        "free_play",
        "--count",
        512 if smoke else 131072,
        "--keep",
        128 if smoke else 16384,
        "--workers",
        2 if smoke else 16,
    )
    for fit in [51, 52, 53]:
        stage(
            f"vision-{fit}",
            "pretrain",
            root / f"pool-noise-two-{fit}",
            root / "play/uniform",
            root / "play/active",
            "--seed",
            fit,
            "--steps",
            steps(10000),
        )
    stage("first-world", "proposal_data")
    stage("first-proposals", "proposal_fit", "flow", "--steps", steps(4000))
    banks = []

    def play(name, base, n, judge, prior, options, basis=None, *extra):
        stage(
            name,
            "proposal_play",
            name,
            "--base",
            base,
            "--sessions",
            8 if smoke else n,
            "--judge",
            judge,
            "--prior",
            prior,
            "--options",
            json.dumps(options),
            *(["--basis", basis] if basis else []),
            *extra,
        )
        banks.append(name)

    play(
        "first",
        381000000,
        8192,
        "random",
        "flow",
        {"samples": 32, "restarts": 4, "rounds": 6, "population": 24},
        None,
        "--train",
    )
    stage(
        "alternate",
        "proposal_fit",
        "alt5",
        "--suffix=-first",
        "--extra",
        "first",
        "--steps",
        steps(4000),
    )
    play(
        "second",
        382000000,
        16384,
        "first",
        "alt5-first",
        {"temp": 0.4, "samples": 32, "restarts": 5, "population": 32, "rounds": 8},
        None,
        "--also",
        "first",
    )

    # A controller collects each practice round. Refit from its actual observations.
    def retain(label, fit=51):
        offset = (fit - 51) * 10000
        bank = ["--bank-seed", fit] if offset else []
        if bank:
            stage(label + "-cache", "seed_bank", fit)
        stage(
            label + "-world",
            "keep_head",
            label,
            "retain",
            "--extra",
            *banks,
            *bank,
            "--seed",
            51 + offset,
            "--actor-seed",
            3401 + offset,
            "--steps",
            steps(30000),
        )
        stage(
            label + "-codec",
            "action_fit",
            "scene",
            "--judge",
            label + "-retain",
            "--suffix=-" + label,
            "--extra",
            *banks,
            *bank,
            "--seed",
            682 + offset,
            "--steps",
            steps(4000),
        )
        stage(
            label + "-prior",
            "action_prior",
            "density-" + label,
            "codec-scene-" + label,
            "--extra",
            *banks,
            *bank,
            "--seed",
            286 + offset,
            "--steps",
            steps(4000),
        )

    def update(name, world, prior, seed):
        stage(
            name,
            "joint_fit",
            name,
            "--initial",
            world,
            "--actor",
            "inv-" + world,
            "--prior",
            prior,
            "--extra",
            *banks,
            "--steps",
            steps(1800),
            "--seed",
            seed,
        )
        return name + "-joint"

    retain("early")
    small = {"samples": 1, "sigma": 0.35, "restarts": 4, "rounds": 6, "population": 32}
    play(
        "natural1",
        386000000,
        8192,
        "early-retain",
        "inv-early-retain",
        small,
        "codec-scene-early",
    )
    update("stream1", "early-retain", "density-early", 681)
    play(
        "natural2",
        387000000,
        16384,
        "stream1-joint",
        "density-stream1-joint",
        dict(small, temp=0.65, samples=32),
        "codec-stream1-joint",
    )
    update("stream2", "stream1-joint", "density-stream1-joint", 683)
    play(
        "natural3",
        388000000,
        32768,
        "stream2-joint",
        "inv-stream2-joint",
        dict(small, temp=0.65),
        "codec-stream2-joint",
    )
    update("stream3", "stream2-joint", "density-stream2-joint", 685)
    stage(
        "replay",
        "joint_replay",
        "stream3-joint",
        "stream3-replay",
        "--extra",
        *banks,
        "--steps",
        steps(30000),
        "--lr",
        0.0015,
    )
    medium = dict(
        small, temp=0.65, restarts=8, rounds=12, population=48, elites=8, shortlist=3
    )
    for fit in (51, 52, 53):
        label = "balanced" if fit == 51 else f"fit{fit}"
        banks = banks[:5]
        retain(label, fit)
        source, prior = label + "-retain", "density-" + label
        for i, name in enumerate(("resume", "repeat", "again"), 4):
            if fit == 51:
                collector = "stream3-replay" if i == 4 else source
                codec = "stream3-joint" if i == 4 else source
                play(
                    f"natural{i}",
                    (385 + i) * 1000000,
                    8192,
                    collector,
                    "inv-" + collector,
                    medium,
                    "codec-" + codec,
                    "--rgb-only",
                )
            else:
                banks.append(f"natural{i}")
            source = update(
                name if fit == 51 else f"{label}-r{i}",
                source,
                prior,
                679 + 2 * i + 10000 * (fit - 51),
            )
            prior = "density-" + source
    for fit in (51, 52, 53):
        stage(f"practice-{fit}", "collect", fit)
    stage("optimized-play", "practice")
    for fit in (51, 52, 53):
        stage(f"dynamics-{fit}", "dynamics", fit)
    stage("consistency", "consistency")
    stage("bundle", "bundle")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Tiny simulator collections and 10 updates per training loop",
    )
    run(p.parse_args().smoke)
