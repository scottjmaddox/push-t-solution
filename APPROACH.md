# How we got PushT working open loop

[Watch the replays](https://scottjmaddox.github.io/push-t-solution/) · [Reproduce the result](README.md#reproducing-the-result) · [How we used AI](#how-we-used-ai)

One of the more informative runs is [a failure](https://scottjmaddox.github.io/push-t-solution/#grid-52-15263/518). The planner narrowed it down to 32 possible solutions. Afterwards, we went back and tried all 32 in the simulator.

**31 worked. It picked the other one.**

That's a frustrating way to miss, but it's also a pretty useful clue. If we'd just watched the robot fail, we might have concluded that it needed a longer planning horizon, a better search algorithm, or a lot more search. In this case it already had 31 good answers to choose from.

How far could we get with a self-supervised world model? Could the robot learn enough from seeing the consequences of its own actions to plan a fairly complicated sequence of pushes? We wanted to find out what it would take to make that reliable, even if it couldn't look again to correct a mistake.

## What the robot gets to see

There are two images. Each is 48 × 48 pixels in color. One shows the starting scene, the other shows the desired scene. The T and pusher start at rest. Everything else the robot needs to know has to come from training.

In the [first replay](https://scottjmaddox.github.io/push-t-solution/#test0-53-72100/1), the pusher makes contact twice. Between pushes it moves quite a ways away from the T. If we insisted that every move make the scene look more like the goal, it'd have a hard time doing that.

The solution is to let the robot imagine a whole sequence of actions, including the part where it stops. It can change its mind as many times as the planning budget allows. Once it sends the first command, it's committed.

```mermaid
flowchart TD
    I["Start image and goal image"] --> E["Encode both images in three learned spaces"]
    E --> P["Sample 30 plans at each of nine lengths"]
    P --> O["Adjust the commands through nine predictors"]
    O --> R["Keep the 32 most robust candidates"]
    R --> J["Score with 15 separate predictors"]
    I --> V["Check the visual change against the commands"]
    V --> O
    V --> J
    J --> A{"Best cost above the threshold?"}
    A -->|Yes| B["Run four extra searches from the same images"]
    A -->|No| C["Keep the first winner"]
    B --> D["Choose the best of the five winners"]
    C --> X["Execute once, then send five idle commands"]
    D --> X
```

The diagram is the **test-time** algorithm. The actual simulator comes in at the last box. The rest is learned models and optimization.

## Learning what to predict

You could train a network to predict the next image. But if the goal is to decide which way to push, how much do we really care about the exact color of a pixel on the edge of the T?

We used a joint embedding predictive architecture, or JEPA. An encoder turns each picture into 64 numbers. A predictor takes the first code and the intervening commands and tries to predict the second code. The same encoder processes both pictures.

The obvious problem is that if the encoder always produces 64 zeros, prediction is really easy. So we ask a second question. **Given the prediction and a batch of 192 possible outcomes, which picture actually came next?**

Suppose one example is a push just above the center of the T and another is a push just below it. The two outcomes can have similar translations and very different rotations. To the extent that telling those pictures apart helps identify the right answer, the encoder has a reason to preserve orientation. It never sees an angle label. There's also no guarantee that every useful distinction will be represented equally well.

### The initial training loss

For example $i$, let $z_i$ be the encoding of the first frame, $y_i$ the encoding of the last frame, and $\hat y_i$ the prediction from $z_i$ and the commands. Each vector has RMS one. With $B=192$ and $d=64$, the loss in [`predictive.py`](predictive.py) is

$$
s_{ij}=\frac{\hat y_i^\top y_j}{d \cdot 0.08}, \qquad
L=\frac{1}{B}\sum_i
\left[
\frac{\|\hat y_i-y_i\|_2^2}{d}
-0.1\log\frac{\exp s_{ii}}{\sum_{j=1}^{B}\exp s_{ij}}
\right].
$$

The first term makes the prediction close. The second is ordinary cross-entropy with the diagonal of the matching matrix as the correct answers. A constant representation gives a uniform guess and a classification loss of $\log 192$ before weighting. That makes collapse a poor solution to the matching problem. It doesn't prove that optimization can never collapse.

Gradients go through both image encodings. We keep a running average of the weights for the checkpoint. There's no teacher providing the target and no pixel decoder to train.

- **Images.** Split each frame into 144 patches of 4 × 4 pixels. Project to width 64, run four transformer blocks, average the token outputs, project 64 to 64, and RMS normalize. The blocks use 2D rotary positions, four query heads sharing one key/value head, clipped queries and keys, learned query scaling, gated attention and SwiGLU.
- **Pairs.** Sample two frames one to five commands apart. Zero-pad the remaining command slots. Add independent Gaussian noise with standard deviation one on the 0–255 image scale. Half of each batch comes from uniform play and half from clips with a large visual change.
- **Predictor.** Four 384-wide SiLU hidden layers predict a residual. During initial training the motion input is zero. Later the predictor gets the difference between consecutive codes as well.

The matching task keeps the code informative enough to get started. A separate problem is making the predictions accurate on the particular actions the planner wants to take.

## Why practice matters

Random play is cheap. It's also a pretty odd distribution to test a planner on. The planner is specifically looking for sequences that its model thinks will work unusually well. That includes sequences for which the model is unusually wrong.

We let earlier versions of the robot try to get from one picture to another and recorded what happened. Suppose it aimed for image A and ended up at image B. That gives us a training example of how to reach B, along with a concrete example of what those commands do. We can use both even if it missed A by a mile.

This explains much of the code in [`training/`](training/). Several earlier controllers are needed to generate the experience used by the final one. Only [`planner.py`](planner.py) and the models it loads are needed to choose actions once training is over.

### Training from scratch

The encoder learns which features of a picture to keep. The predictor learns how those features change when the robot moves. Here's when [`train.py`](train.py) updates each of them.

| Stage | What happens |
| --- | --- |
| Random play | Generate 131,072 clips of 25 correlated random commands. Save every frame. Use 16,384 uniform and 16,384 high-change clips for the initial image training. |
| Learn from pairs of images | Train three encoder–predictor pairs from different random seeds (51, 52 and 53). Each pair gets 10,000 updates. |
| Collect the first five rounds of practice | Earlier controllers propose commands, search for improvements and execute the plans. Each practice session consists of four successive 25-command plans. |
| Train the predictors | Hold each encoder fixed. Make three copies of its predictor and train each copy on a different sequence of minibatches from play and practice. |
| Learn together for three more rounds | After each new round of practice, update each encoder together with its three predictors and the models that propose actions. All three groups learn from the same recorded attempts. |
| Freeze the encoders | Keep the image codes fixed for the rest of training. Give the predictors practice forecasting longer movements and train the final planner. |

### Why make three copies of a predictor?

A single predictor can make a bad plan look good. We'd like several forecasts of the same push so we can check whether they agree.

Take the first encoder. We make three identical copies of the predictor we trained with it. We hold the encoder fixed and give each copy 30,000 more training updates. Each copy draws its own random batches of examples, so their predictions can diverge. We repeat this for the other two encoders. That gives us **nine predictors, three per encoder**.

One implementation detail matters when reusing the weights. For planning, we subtract the average code from random play and divide by a common scale. [`change_units`](training/keep_head.py) adjusts the predictor's first and last layers so it can read the rescaled code and express its predicted change in the same units.

### What learns together during practice?

Take a 25-command clip. We have six pictures, taken at steps 0, 5, 10, 15, 20 and 25. For a moment, focus on the push between steps 5 and 10.

- **Predict the outcome.** Each predictor sees the code at step 5, how it changed since step 0, and the five commands that follow. It predicts the code at step 10.
- **Check the prediction.** We encode the picture the robot actually saw at step 10. As in pretraining, we measure how close the prediction is and whether it identifies the right picture in the batch. Here we use a smoothed root mean square error for the distance term. We do this at every five-command interval in the clip.
- **Learn which actions could get us there.** The action models see the start and end of the clip and learn from the commands the robot actually used. These models also help train the encoder, with a smaller weight on their gradients.

During these [joint updates](training/joint_fit.py), the same picture can get a different code as the encoder learns. That's why we save the pictures. Each time we revisit the clip, we use the current encoder for both the input at step 5 and the target at step 10.

We run 1,800 joint updates after each of the last three practice rounds. Then we freeze the encoders. From here on, a given picture always has the same code.

### Learning to predict longer movements

Now suppose the robot has to plan 50 commands ahead from a single picture. To predict step 10, it has to use its own forecast for step 5. We train it to keep doing this, feeding each prediction into the next and checking the forecasts against the recorded images every five commands.

For each encoder we collect five successive plans per reset on 8,192 resets. We refit the predictors, train models to propose movements of different lengths, and try optimized plans from all three models on the same starting scenes. We record what happens every five commands.

We use that experience to refine the nine search predictors and train the final proposal models, visual checks and evaluators. Each proposal model gets 16,000 updates. We train five evaluators per encoder for 72,000 updates on five-block windows and another 24,000 on three-block windows. Each block spans five commands. [`training/dynamics.py`](training/dynamics.py) specifies the learning rates and checkpoint selection. Some models use Sparrow on hidden matrices and AdamW on the other parameters, while others use AdamW throughout.

## Choosing a movement

### Where do the 270 plans come from?

There can be several perfectly sensible ways to get around the T. The average of a route around the left and a route around the right might go straight through it.

We train a [conditional flow model](routes.py) to generate different possibilities. Each token describes a block of five 2D commands and the 64-dimensional visual code reached afterwards. For the visual part, we subtract a straight interpolation between the start and goal codes. That makes it easy to express how a route deviates from a direct path.

Training mixes the recorded sequence with Gaussian noise and asks the model to predict the direction from noise to the sequence. At inference it starts with fresh noise and takes ten integration steps. We use the sampled commands and let the separate dynamics models predict their consequences.

We draw 30 sequences at each of 10, 15, 20, 25, 30, 40, 50, 60 and 75 active commands. Then we append zeros. The robot can finish a short move quickly or spend time on a detour.

### Refining and checking the plans

Each of the three encoders has three predictors. Each predictor rolls forward five commands at a time, using its own last prediction as input. At a stationary start, we set the previous code equal to the current one.

We compare each forecast with the goal in **that encoder's own coordinates**. We average the resulting squared errors across models and across two times, the planned finish and five commands later. This lets models disagree about how to represent a scene without having to line up individual features across encoders.

There's a useful second check. The start and goal images imply some overall change. The command sequence should be consistent with it. We learn two linear combinations of the entire padded action sequence that are predictable from the difference between learned visual features. The two directions are normalized and decorrelated under the action second moment. Then we freeze those directions and train a [small image transformer](image_agreement.py) to measure the same change directly from RGB.

If $v$ is that network, $u$ the flattened sequence of 80 pairs of commands, and $W$ the learned $160 \times 2$ projection, the extra cost is

$$
C(u) = \tfrac12 \left\|v(\text{goal})-v(\text{start})-W^\top u\right\|_2^2.
$$

The check never receives the pusher position. It's also a deliberate architectural choice. Two linear measurements of the commands may work particularly well for this action space.

[`open_loop.py`](open_loop.py) and [`planner.py`](planner.py) implement the rest.

1. **Refine all 270 candidates.** Take 180 gradient steps on the commands with the models frozen. Minimize the forecast error plus $C(u)$ and $0.006\sum_t\|u_t-u_{t-1}\|^2$. Clip each component to $[-1,1]$ and keep everything after the selected duration at zero. The last term discourages abrupt changes, including the transition to rest.
2. **Shortlist 32.** Score each sequence under 16 small Gaussian perturbations of the commands, eight draws and their negatives with standard deviation 0.01. Keep the 32 with the lowest average forecast error.
3. **Ask separate models.** Fifteen predictors that didn't supply the refinement gradients score those finalists with fresh perturbations. Some update every command, others every five. All train from observations at five-command intervals. Add the visual consistency cost and take the square root. The smoothness penalty only affects refinement.
4. **Spend more compute selectively.** If the winning cost exceeds `0.098548375`, run four more complete searches from the same images. Execute the lowest-cost winner. That number was the 95th percentile of 3,072 earlier development decisions. It's a threshold on a model score, with no interpretation as a calibrated probability.

On the fresh goals, one search got 3,060 holds. Extra searches ran on 198 goals, changed the chosen plan on 180, and recovered eight misses without losing a hold. That brought the total to **3,068 / 3,072**. The extra planning all happens before the first command.

## What counts as success?

The simulator is PushT from `stable-worldmodel==0.1.1`. The board is 512 units across. At 10 Hz the pusher gets a two-component command in $[-1,1]^2$. The simulator interprets it as a target offset scaled by 100 and moves the pusher under its dynamics.

[`simulator.py`](simulator.py) samples a noncontact stationary start and executes 125 random commands to get a reachable goal. The pusher has to stay in view during that walk. The T's center of gravity must move at least 60 units and end within 171 units of the board center on each axis. The T must rotate at least 30° between the two images. The walk establishes reachability and supplies the goal image. The planner never sees the walk.

At the declared finish and at **each** of five subsequent zero commands, both tests must pass.

- The Euclidean norm of the four position errors $(\Delta p_x,\Delta p_y,\Delta T_x,\Delta T_y)$ is strictly below 20 simulator units. The T coordinates here are its simulator pose origin. Two simultaneous errors of 15 units each fail even though either one alone would pass.
- The absolute wrapped error in T orientation is strictly below 20°.

This prevents counting a plan that happens to pass through the goal on its way somewhere else. The score comes from full-precision physics. The browser draws interpolated poses stored at reduced precision and uses the recorded result.

### How often did it work?

| Goal set | Distinct goals | Attempts per goal | Successful holds | Success rate |
| --- | ---: | ---: | ---: | ---: |
| Fresh | 3,072 | 1 | 3,068 / 3,072 | **99.87%** |
| Development | 1,024 | 9 | 9,215 / 9,216 | 99.989% |

We generated the fresh goals after we settled on the rule for spending more time on a search. We gave the robot one attempt at each goal. That's the result we'd use to estimate how often it'll succeed on a new problem.

On the development goals, we wanted to know how much success depended on getting lucky during training or search. We trained three pairs of models to propose and check actions. For each goal, we ran each pair with three different search seeds. We kept the three image encoders and 24 dynamics predictors fixed throughout. We counted every attempt. On 1,023 of the 1,024 goals, all nine attempts succeeded.

### Reading the replay labels

In the viewer, **Fit** identifies which trained proposal model and visual check we used. The labels 51, 52 and 53 come from the initial training seed of the encoder used to propose actions. The [proposal model](training/route_fit.py) and [visual check](training/consistency.py) each use their own training seeds derived from that label.

**Seed** controls randomness during planning. Changing it lets us sample different plans with the same trained weights. The viewer shows the base seed. [`evaluate.py`](evaluate.py) lists the combinations for each set and adds the batch offset before planning.

## What's still missing?

There's a useful way to separate a search failure from a prediction failure. Freeze the shortlist, execute every candidate afterwards, and replace the predicted codes with encodings of the actual outcomes. Would the same distance function have picked a better plan?

We tried that in a separate development experiment with 6,144 goals and 32 finalists each. We removed perturbations and the visual check from both final rankings for this comparison.

| How the finalist was chosen | Holds at 20 | Holds at 5 |
| --- | ---: | ---: |
| Closest predicted codes | 6,122 | 4,318 |
| Closest observed codes | 6,144 | 5,619 |
| At least one physically successful candidate | 6,144 | 5,914 |

Only the first row is available before acting. This convinced us the encoder could recognize a good solution much more reliably than the predictor could forecast one. At the tighter tolerance there's room to improve both. This repository focuses on reproducing the final controller. The exploratory experiments above aren't part of the training script.

Two development replays illustrate why we still care about ranking. In [#0299](https://scottjmaddox.github.io/push-t-solution/#grid-53-15261/299) the extra search found a much better push. In [#0518](https://scottjmaddox.github.io/push-t-solution/#grid-52-15263/518) the predicted cost was only 0.0768, so the planner was confident enough to skip the extra searches. That's the one where it picked the only bad plan.

Finally, we wouldn't read 99.87% as having solved robotics, or even every version of PushT. Tighten both tolerances from 20 to 5 and the same fresh plans hold on 2,098 of 3,072 goals. Start the robot in motion and one picture leaves out information about velocity. A real robot also has to contend with the world changing while it thinks. On a warmed-up RTX 5090 the original controller took about 0.72 seconds for an ordinary decision and 2.30 seconds with four extra searches. Here the simulator waits.

The part we'd like to carry over to other problems is the training loop. Let the robot try things, learn from what actually happened, then give it more practice making exactly the kinds of predictions its own planner is going to rely on.

## How we used AI

We used OpenAI’s Codex throughout this project. Scott Maddox set the research direction, proposed experiments, and reviewed results and replays to spot failure modes.

Codex also proposed experiments, wrote much of the code, ran training and evaluation, and analyzed the results. We sometimes gave it several hours to explore an idea and decide what to try next based on what it found. Codex built the replay viewer and drafted the documentation.
