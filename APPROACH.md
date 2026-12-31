# How we got PushT working open loop

[Watch the replays](https://scottjmaddox.github.io/push-t-solution/) · [Reproduce the result](README.md#reproducing-the-result) · [How we used AI](#how-we-used-ai)

One of the more informative runs is [a failure](https://scottjmaddox.github.io/push-t-solution/#grid-52-15263/518). The planner narrowed it down to 32 possible solutions. Afterwards, we went back and tried all 32 in the simulator.

**31 worked. It picked the other one.**

That's a frustrating way to miss, but it's also a pretty useful clue. If we'd just watched the robot fail, we might have concluded that it needed a longer planning horizon, a better search algorithm, or a lot more search. In this case it already had 31 good answers to choose from.

We wanted to know how far we could get with a **self-supervised world model**. A world model predicts what will happen if the robot takes a particular action. The supervision comes from watching what actually happens when it tries. Could it learn enough that way to plan a whole sequence of pushes without looking again?

[The models](#which-model-does-what) · [Training](#learning-what-to-predict) · [Parameter count](#how-big-is-the-planner) · [Search](#choosing-a-movement) · [Results](#what-counts-as-success) · [Ensembles](#why-use-an-ensemble) · [Planning time](#how-long-does-planning-take)

## What the robot gets to see

In PushT the robot controls a circle called the *pusher*. It can push the T but can't grab it. We give it two 48 × 48 color images. One shows the starting scene, with both objects at rest. The other shows where we want both objects to end up, including which way the T should face.

In the [first replay](https://scottjmaddox.github.io/push-t-solution/#test0-53-72100/1), the pusher makes contact twice. Between pushes it moves quite a ways away from the T. If we insisted that every move make the scene look more like the goal, it'd have a hard time doing that.

We let the robot consider an entire **plan**, a sequence of two-dimensional movement commands and a time to stop. It can revise that plan as many times as the planning budget allows. Once it sends the first command, it's committed. That's what we mean by **open-loop planning**.

## Which model does what?

Suppose the pusher needs to get to the other side of the T. We could go around the left or around the right. Coming up with those alternatives and predicting which one will work are two different problems.

| Question | Model | What it does |
| --- | --- | --- |
| What does the scene look like? | **Encoder** | Turns a picture into a list of 64 numbers, called an *embedding* or *code*. |
| What could we try? | **Proposal model** | Given the start and goal codes and a duration, suggests a sequence of commands. We can ask it repeatedly to get different routes. |
| What would happen if we tried it? | **Search predictor** | Forecasts how the scene code would change as we execute the commands. We use those forecasts to improve the plan. |
| Do the commands account for the change we want? | **Visual check** | Uses its own image encoder to measure the change from start to goal in two numbers. Compares those with two numbers computed from the commands. |
| Which of the remaining plans would we trust? | **Evaluator** | A separately trained predictor forecasts what each finalist would do, including when we slightly perturb the commands. |

The **planner** is the algorithm that uses all of these models to choose what to execute. For example, a proposal might take the left route but clip the corner of the T. If the predictors anticipate that contact, the planner can adjust the commands to give the corner more room. The evaluators get a fresh look at the result. They had no part in making those adjustments.

We train three versions of the proposal model, each paired with a visual check. **One pair is active per attempt.** Every attempt uses the same three encoders, nine search predictors and fifteen evaluators. The diagram follows one attempt.

```mermaid
flowchart TD
    I["Start image and goal image"] --> E["Encode both images in three learned spaces"]
    E --> P["One proposal model samples 30 plans at each of nine lengths"]
    P --> O["Use nine search predictors to refine the commands"]
    O --> R["Keep the 32 most robust candidates"]
    R --> J["Score the finalists with 15 evaluators"]
    I --> V["Visual check uses its own RGB encoder"]
    V --> O
    V --> J
    J --> A{"Is the best predicted error still high?"}
    A -->|Yes| B["Run four extra searches from the same images"]
    A -->|No| C["Keep the first winner"]
    B --> D["Choose the best of the five winners"]
    C --> X["Execute once, then send five idle commands"]
    D --> X
```

Only the last box uses the simulator. When the planner compares possible moves, it has to rely on its learned models. [DINO-WM](https://arxiv.org/abs/2411.04983) is a useful example of this idea of optimizing a sequence of actions to reach a goal in a learned visual space.

## Learning what to predict

You could train a network to predict the next image. But if the goal is to decide which way to push, how much do we really care about the exact color of a pixel on the edge of the T?

We use a **joint embedding predictive architecture** (JEPA). The same encoder processes two pictures taken a few commands apart. Given the first code and the intervening commands, the predictor tries to predict the second code.

[Assran et al. introduced I-JEPA](https://arxiv.org/abs/2301.08243) to predict features of missing regions within an image. [LeWorldModel](https://arxiv.org/abs/2603.19312) applies this general idea across time, conditioning the prediction on actions. That's the setting we care about here.

There's a catch. If the encoder gives every image the same code, the predictor can be perfectly accurate without learning anything about pushing. That's **representation collapse**. LeWorldModel uses a regularizer called SIGReg that encourages codes to follow a Gaussian distribution.

We give the predictor a second task. **Given its prediction and the 192 outcome images in the batch, which picture did the robot actually see after those commands?**

We score that answer with **InfoNCE**, the loss van den Oord, Li and Vinyals introduced in [*Representation Learning with Contrastive Predictive Coding* (2018, §2.3, Eq. 4)](https://arxiv.org/pdf/1807.03748#page=3). [Guo et al. (2018)](https://arxiv.org/pdf/1811.06407#page=4) conditioned the prediction on the intervening actions and trained a classifier to tell a real outcome from a randomly chosen alternative.

A particularly close robotics example is [Yan et al.'s contrastive forward model (2020)](https://arxiv.org/pdf/2003.05436#page=3) for manipulating rope and cloth. They used the [other 127 examples in each batch](https://arxiv.org/pdf/2003.05436#page=5) as alternatives. We use the other 191. We also minimize the mean squared error between the prediction and the code for the observed image.

Suppose one example is a push just above the center of the T and another is a push just below it. The two outcomes can have similar translations and very different rotations. To the extent that telling those pictures apart helps identify the right answer, the encoder has a reason to preserve orientation. It never sees an angle label. There's also no guarantee that every useful distinction will be represented equally well.

### The initial training loss

For example $i$, let $z_i$ be the encoding of the first frame, $y_i$ the encoding of the last frame, and $\hat y_i$ the prediction from $z_i$ and the commands. We rescale each vector so the root mean square (RMS) of its entries is one. This keeps the score from growing just because the model makes the numbers bigger. With $B=192$ examples and $d=64$ numbers per code, the loss in [`predictive.py`](predictive.py) is

$$
s_{ij}=\frac{\hat y_i^\top y_j}{d \cdot 0.08}, \qquad
L=\frac{1}{B}\sum_i
\left[
\frac{\|\hat y_i-y_i\|_2^2}{d}
-0.1\log\frac{\exp s_{ii}}{\sum_{j=1}^{B}\exp s_{ij}}
\right].
$$

The first term measures the mean squared error of the forecast. The second is the **InfoNCE contrastive loss**. For each prediction we score all 192 outcomes by similarity. In row 7, for instance, column 7 is the correct answer. Cross-entropy penalizes the model when it assigns that answer a low probability. A constant code gives every answer the same probability, $1/192$, so the classification loss is $\log 192$ before weighting. This makes collapse costly without guaranteeing that training will always avoid it.

Both pictures influence how the encoder learns. In technical terms, gradients flow through the encodings of both the starting image and the outcome. We keep a running average of the model weights to save at the end of training. The current encoder supplies the targets throughout.

### What goes into the encoder and predictor?

- **Images.** Our [vision transformer](https://arxiv.org/abs/2010.11929) splits each image into 144 patches of 4 × 4 pixels. It turns each patch into a vector, called a *token*. Four transformer blocks let each token pull in information from other parts of the picture. We average the resulting tokens, apply a learned linear transformation and normalize the 64 numbers.
- **Pairs.** We sample two frames one to five commands apart. There are five command slots, so we fill unused slots with zeros. We add a little independent Gaussian noise to each image, with standard deviation one on the 0–255 scale. Half of each batch comes from random play and half from clips selected for large visual changes.
- **Predictor.** The predictor learns a *residual*, the change to add to the starting code. Later we also give it the difference between consecutive codes as a clue to motion. During this initial training we set that input to zero.

<details>
<summary>Architecture details</summary>

The [encoder](vision.py) has width 64. Its [attention layers](transformer.py) use [rotary position embeddings](https://arxiv.org/abs/2104.09864) for rows and columns, so the model can account for the relative positions of patches. Four query heads share one key/value head, the multi-query case of [grouped-query attention](https://arxiv.org/abs/2305.13245). That lets four different queries reuse the same information about the other patches. We learn a query scale and cap the lengths of the query and key vectors. Gates control how much of each attention output passes through. The feed-forward layers use [SwiGLU](https://arxiv.org/abs/2002.05202), which also uses a learned gate. The [initial predictor](predictive.py) has four hidden layers of 384 units each with SiLU activations.

</details>

The next question is whether a predictor trained on random movements will be accurate on the particular actions the planner wants to take.

## Why practice matters

Random play is cheap. It's also a pretty odd distribution to test a planner on. The planner is specifically looking for sequences that its model thinks will work unusually well. That includes sequences for which the model is unusually wrong.

Suppose we ask the robot to reach image A. It tries a sequence of commands and ends up at B. What do we do with the miss?

- To train a **predictor**, we give it the start image and the commands. Its target is the code for B.
- To train a **proposal model**, we give it the start image and **B as the goal**. The recorded commands are an example of how to get there.

That second use of the same recording is called *goal relabeling*. [Ghosh et al.](https://arxiv.org/abs/1912.06088) used it to learn from an agent's own attempts. In [*Learning Latent Plans from Play*](https://arxiv.org/abs/1903.01973), Lynch et al. describe how a network can propose plans from start and goal observations using play collected by people. Here we generate the play ourselves in the simulator.

This explains much of the code in [`training/`](training/). Several earlier controllers are needed to generate the experience used by the final one. Only [`planner.py`](planner.py) and the models it loads are needed to choose actions once training is over.

### Training from scratch

The encoder learns which features of a picture to keep. The predictor learns how those features change when the robot moves. Here's when [`train.py`](train.py) updates each of them.

| Stage | What happens |
| --- | --- |
| Random play | Generate 131,072 clips of 25 correlated random commands. Save every frame. Use 16,384 uniform and 16,384 high-change clips for the initial image training. |
| Learn from pairs of images | Train three encoder–predictor pairs from different random seeds (51, 52 and 53). Each pair gets 10,000 updates. |
| Collect the first five rounds of practice | We start with models trained on random play. They suggest moves, we search for improvements, and the robot tries them in the simulator. Each practice session consists of four successive 25-command plans. |
| Train the predictors | Hold each encoder fixed. Make three copies of its predictor and train each copy on its own random batches of examples from play and practice. |
| Learn together for three more rounds | After each new round of practice, update each encoder together with its three predictors and the models that propose actions. We reuse the recorded attempts across all three encoders. |
| Freeze the encoders | Keep the image codes fixed for the rest of training. Give the predictors practice forecasting longer movements and train the final planner. |

### Why make three copies of a predictor?

A single predictor can make a bad plan look good. We use an *ensemble*, a group of models that make separate forecasts. We average their squared errors relative to the goal, so one optimistic forecast carries less weight. We also [tried spending the same parameter budget on one bigger model](#why-use-an-ensemble).

Take the first encoder. We make three identical copies of the predictor we trained with it. We hold the encoder fixed and give each copy 30,000 more training updates. Each copy draws its own random batches of examples, so their predictions can diverge. We repeat this for the other two encoders. That gives us **nine search predictors, three per encoder**.

One implementation detail matters when reusing the weights. For planning, we subtract the average code from random play and divide by a common scale. [`change_units`](training/keep_head.py) adjusts the predictor's first and last layers so it can read the rescaled code and express its predicted change in the same units.

### What learns together during practice?

Take a 25-command clip. We have six pictures, taken at steps 0, 5, 10, 15, 20 and 25. For a moment, focus on the push between steps 5 and 10.

- **Predict the outcome.** Each predictor sees the code at step 5, how it changed since step 0, and the five commands that follow. It predicts the code at step 10.
- **Check the prediction.** We encode the picture the robot actually saw at step 10. As in pretraining, we measure how close the prediction is and whether it identifies the right picture in the batch. Here we use a smoothed root mean square error for the distance term. We do this at every five-command interval in the clip.

Now look at the whole clip. **Given the first and last pictures, what could the robot have done to get from one to the other?** The 25 commands we recorded give us one possible answer.

We use that example to train two proposal models during practice. Both get the encoder's codes for the first and last pictures. One tries to predict all 25 recorded commands directly. The other learns a distribution over possible movements, so we can sample several different plans for the same pair of pictures.

We also let both proposal models influence which details the image encoder keeps. We [scale down their gradients](training/joint_fit.py) only when updating the encoder. We use 25% of the first model's gradient and 1% of the second's. Each proposal model gets its full gradient when updating its own weights.

During these [joint updates](training/joint_fit.py), the same picture can get a different code as the encoder learns. That's why we save the pictures. Each time we revisit the clip, we use the current encoder for both the input at step 5 and the target at step 10.

We run 1,800 joint updates after each of the last three practice rounds. Then we freeze the encoders. From here on, a given picture always has the same code.

### Learning to predict longer movements

Now suppose the robot has to plan 50 commands ahead from a single picture. To predict step 10, it has to use its own forecast for step 5. We train it to keep doing this, feeding each prediction into the next and checking the forecasts against the recorded images every five commands.

For each encoder we collect five successive plans per reset on 8,192 resets. We update the predictors on those results and train proposal models that can suggest moves of different lengths. We then try plans from all three groups on the same starting scenes and record what actually happens every five commands.

We use this experience to improve the nine search predictors and train the final proposal models, evaluators and visual checks. Here's why we keep two groups of predictors. If we spend hundreds of iterations adjusting a plan to look good to one group, we may find a way to exploit its mistakes. A second group can catch some of those mistakes before the robot moves.

<details>
<summary>Training budgets and optimizers</summary>

Each final proposal model gets 16,000 updates. We train five evaluators per encoder for 72,000 updates on 25-command sequences, then fine-tune them for 24,000 updates on 15-command sequences. Fine-tuning continues training at a lower learning rate to make smaller changes to the weights. [`training/dynamics.py`](training/dynamics.py) specifies the rates and how we choose which saved weights to keep.

An optimizer turns the gradient of the training loss into a change to the network weights. Some models use [Sparrow](https://arxiv.org/abs/2611.31513) for the matrices in their hidden layers and [AdamW](https://arxiv.org/abs/1711.05101) for the remaining parameters. Others use AdamW throughout.

</details>

## How big is the planner?

One deployed planner has **15,155,840 network parameters** across 29 networks.

| Component | Networks per attempt | Parameters in total |
| --- | ---: | ---: |
| Image encoders | 3 | 636,672 |
| Search predictors | 9 | 4,693,824 |
| Evaluators | 15 | 7,777,728 |
| Proposal model | 1 | 1,839,360 |
| Visual check | 1 | 208,256 |
| **Total** | **29** | **15,155,840** |

The three versions we test share the encoders, search predictors and evaluators. Together those account for 13,108,224 parameters. Each has its own proposal model and visual check. Trying more plans reuses the same weights.

We count the parameters PyTorch registers in the deployed networks. The visual check also uses a learned 160 × 2 matrix to summarize the commands. We freeze it and store it separately as a buffer. Counting those 320 coefficients brings the total to **15,156,160 learned values**. After training, `uv run --locked python count_parameters.py` [loads the weights and checks the count](count_parameters.py) on CPU.

## Choosing a movement

### Where do the 270 plans come from?

If going left and going right both work, the average of those two routes might go straight through the T. We want a proposal model that can suggest either route when we give it the **same two images**.

The [final proposal model](routes.py) is a **conditional flow model**. *Conditional* means we tell it where we're starting, where we want to end up and how much time it has. *Flow* describes how it turns random numbers into a plan through a series of small changes. A different random starting point can produce a different plan.

We train it using [flow matching](https://arxiv.org/abs/2210.02747). Take a recorded movement and a sample of Gaussian noise. Pick a point at random along the straight line between them. Given that mixture and how far along the line we are, the network learns to predict the direction and magnitude of the change from noise to the recorded movement.

The model learns the commands and the visual path together. For instance, a 40-command movement has eight tokens. Each token contains ten numbers for five two-dimensional commands and 64 numbers describing the scene reached after those commands. For the visual part we store the difference from a straight interpolation between the start and goal codes. That way a detour shows up as a deviation from the direct path.

When we ask for a proposal, we start with fresh noise and take ten steps along the learned flow. Those steps happen inside the computer. We keep the proposed commands and have the search predictors forecast what they'll do. The proposal model's own estimate of the visual path doesn't decide which plan wins.

We draw 30 plans at each of nine durations, spanning 10, 15, 20, 25, 30, 40, 50, 60 and 75 active commands. That gives us **270 starting points for search**. We pad the shorter plans with zeros so we can process them together.

A related idea appears in [Janner et al.'s *Diffuser*](https://arxiv.org/abs/2205.09991), which generates whole trajectories using diffusion. Here the flow model supplies starting points for a separate optimization over the commands.

### How we compare forecasts with the goal

Each of the three encoders has three predictors. Each predictor rolls forward five commands at a time, using its own last prediction as input. At a stationary start, we set the previous code equal to the current one.

We compare each forecast with the goal in **that encoder's own coordinates**. We average the resulting squared errors across models and across two times, the planned finish and five commands later. This lets models disagree about how to represent a scene without having to line up individual features across encoders.

### What does the visual check measure?

The [visual check](image_agreement.py) compares two estimates of the same change. It has its **own image encoder**, separate from the three 64-dimensional encoders used for forecasting.

- **From the images.** We run the same small vision transformer $v$ on the start RGB image and the goal RGB image separately. The transformer outputs two numbers per image. We subtract the start values from the goal values and reuse that difference for every candidate.
- **From the commands.** We pad the proposed plan with zeros to 80 two-dimensional commands. We flatten them into a vector $u$ of 160 numbers. A learned $160 \times 2$ matrix $W$ turns that vector into two weighted sums.

The check returns the difference between these estimates. The planner adds the mean squared difference to the cost when refining plans and ranking finalists.

$$
C(u) = \tfrac12 \left\|v(\text{goal})-v(\text{start})-W^\top u\right\|_2^2.
$$

We checked the [first replay](https://scottjmaddox.github.io/push-t-solution/#test0-53-72100/1) on CPU with the original weights. The difference between the image encodings was about $(-0.86, 0.53)$. The chosen commands gave $(-0.85, 0.53)$. Idle commands would give $(0,0)$. Using the unrounded values, the penalty was about 0.00006 for the chosen plan and 0.51 for staying still.

A small penalty means the two estimates agree. We never convert it into a probability of success. Two plans can have the same weighted sums and make very different contact with the T. That's one reason we also check the step-by-step forecasts. We [tested how well the planner works without the visual check](#how-specific-is-the-visual-check-to-pusht).

<details>
<summary>How we learn the two measurements</summary>

We first [learn the command weights](training/agreement.py) from recorded movements. In this training stage a temporary network reads the three 64-dimensional codes for each image. We train it and $W$ together so that the change it measures between the start and the **observed outcome** matches the two command sums. We scale each sum to have a mean square of one over the training set and require the average product of the sums to be zero. That rules out returning two zeros or measuring the same change twice.

We then freeze $W$ and [train the separate RGB encoder](training/consistency.py) on recordings from play and practice. It learns to predict the same two sums from the change between the start and outcome images. At planning time we substitute the desired goal image for the outcome. We never supply pusher coordinates or success labels.

</details>

### How we choose the final plan

[`open_loop.py`](open_loop.py) and [`planner.py`](planner.py) implement the rest.

1. **Refine all 270 candidates.** We adjust each command in the direction that reduces the predicted cost. We take 180 of these *gradient steps*, keeping the model weights fixed. We minimize the forecast error plus $C(u)$ and $0.006\sum_t\|u_t-u_{t-1}\|^2$. We clip each component to $[-1,1]$ and keep everything after the selected duration at zero. The last term discourages abrupt changes, including the transition to rest.
2. **Shortlist 32.** Would a tiny change to the commands spoil the push? To test robustness, we score 16 variations of each plan. We add eight samples of Gaussian noise with standard deviation 0.01 and also try their negatives. We keep the 32 plans with the lowest mean squared forecast error across these variations.
3. **Rank the finalists.** The fifteen evaluators forecast how the 32 remaining plans perform under a fresh set of small command changes. Some update every command, others every five. All train from observations at five-command intervals. We average their squared errors, add the visual check's cost and take the square root. The smoothness penalty only affects refinement.
4. **Spend more compute selectively.** If the winning cost exceeds `0.098548375`, we run four more complete searches from the same images and execute the lowest-cost winner. That number was the 95th percentile of 3,072 earlier development decisions. It's a threshold on a model score, with no interpretation as a calibrated probability.

We count a *hold* when both objects reach the goal at the planned finish and stay within tolerance through five idle commands. On the fresh goals, one search got 3,060 holds. Extra searches ran on 198 goals, changed the chosen plan on 180, and recovered eight misses without losing a hold. That brought the total to **3,068 / 3,072**. The extra planning all happens before the first command.

### How specific is the visual check to PushT?

**Without the visual check, the planner still succeeded on 3,053 of 3,072 goals (99.38%).** We reran the adaptive planner on the same test goals with the same trained weights and search seeds. We switched the check on and off independently while refining the commands and while ranking the finalists.

| When we use the check | Successful holds | Mean pusher error | Mean T position error |
| --- | ---: | ---: | ---: |
| Both stages | 3,068 (99.87%) | 2.03 | 3.58 |
| Refinement only | 3,068 (99.87%) | 2.05 | 3.59 |
| Ranking only | 3,067 (99.84%) | 3.48 | 3.64 |
| Neither | 3,053 (99.38%) | 3.92 | 3.63 |

The position errors are in simulator units at the planned stop. The check helped most while the planner could still adjust the commands. It nearly halved the pusher error and barely changed the T position error. We kept the check because that precision mattered when the robot couldn't execute the plan exactly. We added independent Gaussian noise to each axis of every active command, with a standard deviation of 0.02 on the $[-1,1]$ scale. The full planner missed 73 times. Without the check it missed 147 times.

Why does it work so well here? In PushT, each command gives the pusher a relative target offset. Adding up the commands gives a useful clue about how far the pusher will move in each direction. We chose to use two weighted sums and let the model learn the weights. When we inspected an early fit, those two numbers carried almost exactly the same information as the horizontal and vertical command totals.

The assumption we'd question on another robot is whether a weighted sum of commands predicts a useful change in the image. For example, the same sequence of joint torques can move a robot arm very differently depending on the load it's carrying. The command projection would give the same two numbers in both cases. We haven't tested how well this check transfers to other tasks.

## What counts as success?

We use the PushT simulator in [`stable-worldmodel`](https://arxiv.org/abs/2605.21800) version 0.1.1. The [*Diffusion Policy* paper by Chi et al.](https://arxiv.org/abs/2303.04137) reports target area coverage for PushT. We also score where the pusher ends up and whether both objects stay in place, so the numbers measure different things.

The board is 512 units across. At 10 Hz the pusher gets a two-component command in $[-1,1]^2$. The simulator interprets it as a target offset scaled by 100 and moves the pusher under its dynamics.

[`simulator.py`](simulator.py) samples a noncontact stationary start and executes 125 random commands to get a reachable goal. The pusher has to stay in view during that walk. The T's center of gravity must move at least 60 units and end within 171 units of the board center on each axis. The T must rotate at least 30° between the two images. The walk establishes reachability and supplies the goal image. The planner never sees the walk.

At the declared finish and at **each** of five subsequent zero commands, both tests must pass.

- We square the position errors of the pusher and the T, add them and take the square root. This combined distance, the Euclidean norm of $(\Delta p_x,\Delta p_y,\Delta T_x,\Delta T_y)$, must be strictly below 20 simulator units. The T coordinates here are its simulator pose origin. Two simultaneous errors of 15 units each fail even though either one alone would pass.
- The smallest angle between the actual and desired T orientations must be strictly below 20°. For example, 359° and 1° are only 2° apart.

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

## Why use an ensemble?

Suppose the predictor is a little too optimistic about how far the T will rotate when we just graze a corner. If we let the planner optimize against that predictor for 180 steps, it may find a plan that depends on exactly that mistake. A second predictor can catch it if it makes different errors. [Chua et al.'s PETS](https://papers.nips.cc/paper/2018/hash/3de568f8597b94bda53149c7d7f5958c-Abstract.html) is an earlier example of using an ensemble to plan under uncertainty. Here each model gives a forecast and we average the errors against the goal.

Could we spend those parameters on one larger model instead? We tried this with an **earlier 9.86M-parameter planner** that ran one search. Each system got the same 256 development goals, three training fits and three search seeds. That's 2,304 attempts per system.

| Who predicts the effect of the commands? | Parameters | Misses | Successful holds |
| --- | ---: | ---: | ---: |
| Earlier ensemble | 9.857M | **7** | **99.70%** |
| One wide predictor | 9.872M | 153 | 93.36% |
| One deep predictor | 9.892M | 153 | 93.36% |
| Wide predictor plus a separate evaluator | 9.882M | 48 | 97.92% |
| Deep predictor plus a separate evaluator | 9.860M | 61 | 97.35% |

The last row came within 0.04% of the ensemble's parameter count and 0.7% of its computation for forecasting and refining plans. The ensemble also won when we gave each planner about 700 ms on the same GPU. We tuned learning rates for the larger models. The ensemble still had more training and a longer tuning history.

The most telling comparison kept the deep pair's 32 finalists **exactly the same**. Letting the search predictor choose on its own gave 2,147 holds. Giving the separate evaluator a vote raised that to 2,243. The evaluator alone got 2,237. It also predicts one command at a time, so both independence and finer time resolution could matter.

That's why we'd keep a separate evaluator. The evidence for the exact number of models is weaker. On the fresh goals, three evaluators actually beat fifteen on the same initial shortlists, 3,066 holds to 3,060. [The full comparison](evidence/README.md) includes the training budgets, timings, uncertainty intervals and individual outcomes.

## How long does planning take?

On an RTX 5090, we averaged **0.83 seconds to plan and 4.14 seconds to move**. In all 64 cases, it took less time to plan the movement than to execute it. We exclude the final half-second hold from the movement time.

| Search budget | Goals | Median planning time | Mean active movement |
| --- | ---: | ---: | ---: |
| Initial search only | 59 | 0.71 s | 3.97 s |
| Initial search plus four more in parallel | 5 | 2.27 s | 6.20 s |

The simulator waits for us to choose a plan. Then it executes one command every 100 ms. To **replan at 10 Hz** we'd have to take a new observation and return an updated plan within those same 100 ms. Even the ordinary search takes about seven command periods. A robot that needs to correct every step would need a faster way to update the plan.

We timed the public planner with the original trained weights, one goal at a time. We warmed up both search paths, then used 64 consecutive goals from the first fresh set (fit 53, goals 4–67). We synchronized the GPU before and after each call. The clock starts with both images in memory and stops when the commands are back on the CPU. It excludes loading, warm-up, camera capture and communication with a robot. Execution time is the number of active commands divided by 10, in simulated seconds. Planning a single goal can produce a different draw from the eight-goal batches in the viewer.

[Per-goal measurements](evidence/timing.csv) · [Timing script](time_planner.py). After training and generating the goals, run `uv run --locked python time_planner.py` with the GPU otherwise idle.

## What's still missing?

There's a useful way to separate a search failure from a prediction failure. Freeze the shortlist, execute every candidate afterwards, and replace the predicted codes with encodings of the actual outcomes. Would the same distance function have picked a better plan?

We tried that in a separate development experiment with 6,144 goals and 32 finalists each. We removed command noise and the visual check from both final rankings for this comparison. We also repeated the scoring at a tighter tolerance of 5 units and 5°.

| How the finalist was chosen | Holds at 20 | Holds at 5 |
| --- | ---: | ---: |
| Closest predicted codes | 6,122 | 4,318 |
| Closest observed codes | 6,144 | 5,619 |
| At least one physically successful candidate | 6,144 | 5,914 |

Only the first row is available before acting. This convinced us the encoder could recognize a good solution much more reliably than the predictor could forecast one. At the tighter tolerance there's room to improve both. This repository focuses on reproducing the final controller. The exploratory experiments above aren't part of the training script.

Two development replays illustrate why we still care about ranking. In [#0299](https://scottjmaddox.github.io/push-t-solution/#grid-53-15261/299) the extra search found a much better push. In [#0518](https://scottjmaddox.github.io/push-t-solution/#grid-52-15263/518) the predicted cost was only 0.0768, so the planner was confident enough to skip the extra searches. That's the one where it picked the only bad plan.

Finally, we wouldn't read 99.87% as having solved robotics, or even every version of PushT. Tighten both tolerances from 20 to 5 and the same fresh plans hold on 2,098 of 3,072 goals. Start the robot in motion and one picture leaves out information about velocity. On a real robot the scene could change while we plan.

The part we'd like to carry over to other problems is the training loop. Let the robot try things, learn from what actually happened, then give it more practice making exactly the kinds of predictions its own planner is going to rely on.

## How we used AI

We used OpenAI’s Codex throughout this project. Scott Maddox set the research direction, proposed experiments, and reviewed results and replays to spot failure modes.

Codex also proposed experiments, wrote much of the code, ran training and evaluation, and analyzed the results. We sometimes gave it several hours to explore an idea and decide what to try next based on what it found. Codex built the replay viewer and drafted the documentation.
