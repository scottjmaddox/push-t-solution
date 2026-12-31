# Solving PushT with open-loop planning

If we give a robot a picture of where it is and a picture of where we want it to end up, can it figure out the entire sequence of moves up front? How much of that can it learn just by playing around?

PushT is a little 2D robotics problem. You control the red circle, called the *pusher*. You can push the blue T, but you can't grab it. In this version you have to get the T to the right position **and rotation**, get the circle to its own target, and leave both there.

<a href="https://scottjmaddox.github.io/push-t-solution/#test0-53-72100/1"><img src="examples/step-0.png" alt="Start of the first attempt" width="32%"></a> <a href="https://scottjmaddox.github.io/push-t-solution/#test0-53-72100/1"><img src="examples/step-19.png" alt="After the first push" width="32%"></a> <a href="https://scottjmaddox.github.io/push-t-solution/#test0-53-72100/1"><img src="examples/step-55.png" alt="Both objects at their goals" width="32%"></a>

[**Watch the replays**](https://scottjmaddox.github.io/push-t-solution/) · [How it works and what we learned](APPROACH.md) · [Run it yourself](#reproducing-the-result)

Watch the red circle in [the first replay](https://scottjmaddox.github.io/push-t-solution/#test0-53-72100/1). After the first push, it heads toward its own target, then doubles back to give the T one more nudge. The robot planned both pushes **before it moved**.

The planner gets two 48 × 48 RGB images, one of the starting scene and one of the goal. We run both images through three encoders. Each encoder produces a vector of 64 numbers per image, called an *embedding*. Our **self-supervised world model** predicts how those embeddings will change in response to the robot's commands.

We train the encoders and predictors together using a [joint embedding predictive architecture (JEPA)](APPROACH.md#learning-what-to-predict). The robot learns from random play and its own attempts to reach goals. We don't use expert demonstrations, pose labels or task rewards in the training loss.

A *proposal model* suggests 270 possible plans. An *ensemble* of predictors forecasts where each plan would take us. We compare the predicted embeddings with the goal embeddings and backpropagate through the predictors to [improve the commands themselves](APPROACH.md#how-we-improve-the-commands). The model weights stay fixed.

A separate ensemble evaluates the finalists. If even the best plan looks questionable, we search again. All of this happens before the robot moves. Once it starts executing the chosen plan, it gets no more observations. That's what we mean by *open loop*.

The [whole planner](APPROACH.md#how-big-is-the-planner) has **15.16 million parameters**. We use ensembles because a plan that exploits one predictor's mistakes can look much worse to the others. In an [earlier comparison at about 9.86 million parameters per planner](evidence/README.md), the ensemble missed 7 times in 2,304 attempts. A single wider predictor and a single deeper predictor each missed 153 times.

## How well does it work?

| Stationary starts | Successful holds | Rate |
| --- | ---: | ---: |
| Fresh goals, one attempt each | 3,068 / 3,072 | **99.87%** |
| Development goals, nine attempts each | 9,215 / 9,216 | 99.989% |

We'd go by the first number. We used the 1,024 development goals repeatedly while working on the planner. To check [how reliable the planner was on the same goal](APPROACH.md#how-often-did-it-work), we tried three versions of the planner with three search seeds each. We varied the model that suggests plans and the one that checks whether the commands match the desired change. The image encoders and predictors stayed fixed.

We count a *hold* if both the pusher and the T are within tolerance at the planned stop and stay there for the next half second. We send five idle commands during that time and check again after each one. This is a specific test with reachable goals, everything starting at rest, and a simulator that waits while we plan. The [task definition](APPROACH.md#what-counts-as-success) matters quite a bit when comparing PushT results.

All 12,288 attempts are in the viewer. Choose **Both sets → Failure** to see every miss. You can also pick a length, sort by duration, scrub, or step one command at a time. The green dots mark the goal. The dark dots trace the pusher's path for the chosen plan, recorded in simulation. The solid trail shows the part you've watched so far.

### How long does it take to plan?

On a single RTX 5090, we averaged **0.83 seconds to plan and 4.14 seconds to execute** across 64 consecutive goals. Planning took less time than the movement itself in all 64 cases, even excluding the final half-second hold.

We execute the plan at 10 Hz. Updating it from a new observation at that rate would give us just 100 ms per update. Even an ordinary search took about 710 ms, so the current planner can't replan at every step. [Timing details and measurements](APPROACH.md#how-long-does-planning-take)

### Watch locally

The site in [`docs/`](docs/) is self-contained. From the root of the checkout, run

```sh
uv run --no-project python -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Open [localhost:8000](http://127.0.0.1:8000/). No GPU or Python packages are needed for playback. Space plays or pauses, the arrow keys step, R restarts, and J and K move between replays. Copy the URL to share the selected attempt.

## Reproducing the result

We used Linux and a single RTX 5090 with 32 GB of GPU memory. The [uv](https://docs.astral.sh/uv/) lockfile pins the Python 3.12 environment. Run everything from the repository root.

```sh
git clone https://github.com/scottjmaddox/push-t-solution.git
cd push-t-solution
uv sync --locked
```

**To check the scores on CPU**, regenerate the tasks and execute the original commands in the simulator.

```sh
uv run --locked python tasks.py
uv run --locked python evaluate.py --reference
```

[`reference.npz`](reference.npz) contains just the chosen commands and their active lengths. The evaluator measures success again. The commands and viewer files are never used for training or search. The task generator replays random walks from the [accepted seeds](seeds/) and checks that they reach the goal. Add `--scan` to `tasks.py` to repeat rejection sampling too.

**To reproduce the full run from scratch**, we'd budget about **3 hours 45 minutes on one RTX 5090**. We estimate 2 hours 15 minutes for training, including collecting experience in the simulator, and another 1 hour 30 minutes to generate the tasks and evaluate all 12,288 attempts. These estimates come from individual stage timings and earlier batched evaluations.

To time the whole run in Bash, start with an empty `work/full` directory and run all three commands together.

```bash
time (
  uv run --locked python train.py &&
  uv run --locked python tasks.py &&
  uv run --locked python evaluate.py
)
```

You'll need a CUDA GPU with bfloat16 and CUDA graph support and about 150 GB of free disk for the environment and intermediate data. Several collectors use up to 16 worker processes. Training generates its own data, so there's no dataset or model to download.

- `train.py` runs the [training sequence](APPROACH.md#training-from-scratch) and writes `work/full/controller-{51,52,53}.pt`. Rerun it to skip completed stages. To start over, move `work/full` aside first.
- `evaluate.py` plans and scores both sets. Use `--suite test` for just the fresh goals or `--suite grid` for the repeated development runs. The evaluator saves each completed group under `work/full/results/`. Move that directory aside to force new decisions with the same weights.
- The reported results are from the original training run. Fresh training, GPU arithmetic and search randomness can change the exact movements and counts. The three versions of the planner share the same image encoders and dynamics predictors.

**For a quick CUDA smoke test**, use the same stages with tiny collections and short training loops. This checks the plumbing. Expect poor scores.

```sh
uv run --locked python train.py --smoke
uv run --locked python tasks.py --count 8 --output work/smoke/tasks
uv run --locked python evaluate.py --smoke --tasks work/smoke/tasks --suite test
```

### Using the planner

```python
import numpy as np
from planner import Planner

policy = Planner.load()  # Loads work/full/controller-53.pt once.
with np.load("work/tasks/test0.npz") as tasks:
    start, goal = tasks["images"][0]  # Each is uint8 RGB with shape (48, 48, 3).
commands = policy.act(start, goal, seed=72100)
```

Send the relative movement commands in order at 10 Hz, including the five idle commands at the end. The policy needs only the weights and the two images. Evaluation batches eight tasks at a time, so a single call can draw a different plan for the same seed.

After training and generating the tasks, you can check the parameter count on CPU and [time individual planning calls](APPROACH.md#how-long-does-planning-take) on an otherwise idle GPU.

```sh
uv run --locked python count_parameters.py
uv run --locked python time_planner.py --output work/timing.csv
```

### Viewing a new run

Export into a local copy of the site to keep the reference replays intact.

```sh
mkdir -p work/preview
cp docs/index.html docs/viewer.js docs/style.css docs/mark.svg work/preview/
uv run --locked python export_viewer.py --output work/preview/data
uv run --no-project python -m http.server 8000 --bind 127.0.0.1 --directory work/preview
```

By default the exporter reads `work/full/results`. To rebuild the published replays after CPU verification, add `--runs work/reference/results`. The text on the page describes the original results. The replay list comes from the export.

### Tests and hosting

`uv run --locked python -m pytest -q` runs the CPU tests. For the optional browser test, install Chromium with `uv run --no-project --with playwright playwright install chromium` and run `uv run --no-project --with playwright python tests/browser.py`.

The [GitHub Pages source](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site) is `main` → `/docs`. No server-side code or build step is needed.

## How we used AI

We used OpenAI’s Codex throughout this project, with GPT-6.3-Astra as the model and reasoning effort set to `xhigh`. Scott J. Maddox set the research direction, proposed experiments, and reviewed results and replays to spot failure modes.

Codex also proposed experiments, wrote much of the code, ran training and evaluation, and analyzed the results. We sometimes gave it several hours to explore an idea and decide what to try next based on what it found. Codex built the replay viewer and drafted the documentation.

The PushT simulator scores each attempt. You can [check the reported results](#reproducing-the-result) by replaying the saved commands on CPU.

## Citation

If you use this work in your research, you can cite the repository.

```bibtex
@misc{maddox2026pusht,
  author       = {Maddox, Scott J.},
  title        = {Solving {PushT} with open-loop planning},
  year         = {2026},
  howpublished = {GitHub repository},
  url          = {https://github.com/scottjmaddox/push-t-solution}
}
```
