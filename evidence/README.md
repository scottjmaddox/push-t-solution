# Could we just train one bigger world model?

[Back to the approach](../APPROACH.md#why-use-an-ensemble) · [Check the numbers](#check-the-numbers)

If we give a single predictor the parameter budget of a whole ensemble, can we get the same reliability with a simpler planner? We tried making the networks wider, making them deeper, and spending the time we saved on more search.

Our best evidence for keeping an ensemble comes from **2,304 paired attempts with an earlier planner**. It used 9.86 million parameters and ran a single search. The [current planner](../APPROACH.md#how-big-is-the-planner) has 15.16 million parameters, a different visual check, separate evaluators and the option to search again. We haven't run the size comparison at that new budget.

## What we held fixed

We used the first 256 development goals. For every goal we ran three training fits with three search seeds each. We kept all nine attempts and paired the results by goal, fit and seed. A success requires reaching both targets at the planned finish and [holding through five idle commands](../APPROACH.md#what-counts-as-success).

Every planner had a learned proposal model and a check on the overall effect of the commands. Each search started with 270 plans, refined them for 180 steps and shortlisted 32. We tested sensitivity to small command changes with 16 perturbations per plan.

- The **ensemble** had three image encoders. For each encoder, three predictors advanced five commands at a time and a fourth advanced one at a time. The nine five-command predictors guided search. All twelve ranked the finalists.
- A **single predictor** used one encoder and one larger dynamics network. The same network proposed improvements to the commands and ranked the finalists.
- A **pair** used one encoder and two dynamics networks. One guided search in five-command steps. The other took one-command steps and joined the first in ranking the finalists.

## What happened at the same size?

| Planner | Total parameters | Relative rollout arithmetic | Holds out of 2,304 | Misses | Success |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ensemble | 9,856,832 | 100.0% | **2,297** | **7** | **99.70%** |
| Wide single predictor | 9,872,032 | 129.1% | 2,151 | 153 | 93.36% |
| Deep single predictor | 9,891,648 | 120.8% | 2,151 | 153 | 93.36% |
| Wide pair | 9,882,112 | 66.4% | 2,256 | 48 | 97.92% |
| Deep pair | 9,860,224 | 100.6% | 2,243 | 61 | 97.35% |

The two single predictors tied on the total but disagreed on 248 individual attempts. The best large alternative was the wide pair. The ensemble beat it by 1.78 percentage points, with a 95% interval of 1.04 to 2.60 points.

The **deep pair** came closest on both parameter count and computation. Relative to that pair, the ensemble gained 60 holds and lost six, a net gain of 2.34 points (95% interval 1.52 to 3.30).

Why count computation separately? A weight in the image encoder gets used on two pictures. A weight in the search predictor gets used repeatedly for hundreds of possible movements. We counted the dense matrix multiply-accumulates in the forecasts and their gradients with respect to the commands. Each multiply-accumulate multiplies two numbers and adds the result to a running total. This count leaves out encoding, proposal generation, the command check and memory traffic. The parameter counts and timing measurements cover the complete planners.

<details>
<summary>Architectures and training budgets</summary>

Each entry gives hidden width × depth. The encoder depth counts transformer blocks and the predictor depth counts hidden layers. All encoders output 64 numbers.

| Planner | Image encoder | Search predictor | Additional evaluator |
| --- | --- | --- | --- |
| Ensemble | 3 × (64 × 4) | 9 × (384 × 4) | 3 × (384 × 4) |
| Wide single predictor | 128 × 4 | 1,392 × 4 | — |
| Deep single predictor | 128 × 6 | 1,048 × 6 | — |
| Wide pair | 128 × 4 | 976 × 4 | 976 × 4 |
| Deep pair | 128 × 6 | 952 × 6 | 416 × 6 |

We trained each new encoder for 10,000 updates. We chose learning rates using held-out practice examples for fit 53 and transferred them to fits 51 and 52. For each new predictor width, depth and step size in time, we screened three learning rates. We trained the predictors for 72,000 updates on 25-command clips, with 128 examples from earlier practice and 128 from optimized practice in each batch. We also tried 24,000 more updates on 15-command clips at two lower learning rates. We selected checkpoints by prediction error after release on held-out practice.

The ensemble had more total training and a longer tuning history. Its three fits share the encoders and predictors, while the alternatives also vary those weights across fits. We matched resources at inference. The experiment leaves open what a single model could do with the ensemble's entire training budget.

</details>

## What if the faster models spend longer searching?

We calibrated the number of refinement steps per architecture to take about 700 ms per decision on an RTX 5090. We timed complete calls after warm-up, one goal at a time, synchronizing the GPU. Each calibrated median uses 15 calls. We chose the step counts without looking at success labels.

| Planner | Refinement steps | Median time | Holds out of 2,304 | Success |
| --- | ---: | ---: | ---: | ---: |
| Ensemble | 180 | 703 ms | **2,297** | **99.70%** |
| Wide single predictor | 220 | 694 ms | 2,144 | 93.06% |
| Deep single predictor | 185 | 701 ms | 2,147 | 93.19% |
| Wide pair | 305 | 702 ms | 2,223 | 96.48% |
| Deep pair | 191 | 701 ms | 2,217 | 96.22% |
| One encoder, three small search predictors and one evaluator | 389 | 702 ms | 2,271 | 98.57% |

The strongest alternative was itself a small ensemble. At 180 steps it already held 2,268 times (98.44%) in 347 ms. Spending twice as long gained just three holds. We only varied refinement steps here. There are other ways to use the time, including drawing more proposals.

## Which part of the ensemble helped?

We saved the deep pair's 32 finalists for each attempt and changed only how we chose among them.

| Who picked the winner? | Successful holds |
| --- | ---: |
| The predictor that guided search | 2,147 |
| The separate evaluator | 2,237 |
| Both together | 2,243 |

Adding the evaluator to the search predictor rescued 134 attempts and spoiled 38, a gain of **4.17 percentage points** (95% interval 2.78 to 5.64). Most of that improvement was available from the evaluator alone. A plausible explanation is that optimization finds plans where the search predictor is unusually optimistic. The evaluator also advances one command at a time and makes better average forecasts, so this test can't isolate the effect of training it independently.

The case for three different *encoders* is weaker. Keeping three search predictors and one evaluator, we tried giving the search predictors three visual spaces in place of one. Holds rose from 2,268 to 2,280. The interval for the difference includes zero.

## Do more evaluators always help?

On the **3,072 fresh goals** we compared two ways of ranking the same initial shortlists with the newer planner. Three single-command evaluators picked successful plans 3,066 times. Fifteen evaluators picked successful plans 3,060 times. When we let the fifteen-evaluator planner search again on 198 high-cost decisions, it recovered eight misses and lost no holds, reaching 3,068. We didn't try the same extra searches with three evaluators.

We'd keep a separate way to check the optimized commands. We're much less certain how many models it should take.

## Check the numbers

From the repository root, run the following on CPU.

```sh
uv run --locked python evidence/verify.py
```

- [development.csv](development.csv) contains one row per goal, fit and base search seed. Each outcome is 1 for a hold and 0 for a miss. Columns ending in `_timed` use the calibrated budgets.
- [budgets.csv](budgets.csv) records parameter counts, refinement steps, arithmetic, timings and success totals. The `small_pair` rows include an additional 4.19M-parameter control. The original timing runs at 180 steps used ten calls each.
- [fresh.csv](fresh.csv) contains the three more recent outcomes for each fresh goal, ordered by test set and then by replay number. The script cross-checks the adaptive results against the replay index.
- [timing.csv](timing.csv) gives the [current planner's latency](../APPROACH.md#how-long-does-planning-take) for each of 64 consecutive goals.

For each development comparison we resample the 256 goals with replacement 10,000 times, keeping each goal's nine paired attempts together. The 2.5th and 97.5th percentiles of the differences give the 95% interval. These intervals describe variation across goals for the models we trained. We used these goals during development, and the reference did unusually well on this subset. Across all 1,024 development goals the earlier ensemble held 99.34% of the time.

The script recomputes the comparisons from the recorded outcomes. Training in this repository reproduces the current planner. We haven't included the old experimental training pipelines.
