# How we got PushT working open loop

[Watch the replays](https://scottjmaddox.github.io/push-t-solution/) · [Reproduce the result](README.md#reproducing-the-result) · [How we used AI](#how-we-used-ai)

One of the most interesting runs was [a failure](https://scottjmaddox.github.io/push-t-solution/#grid-52-15263/518). The planner had narrowed the search down to 32 plans. Afterwards, we went back and tried all 32 in the simulator.

**31 worked. The planner picked the one that didn't.**

If we'd just watched the replay, we might have thought we needed to search longer. But how much better could we reasonably expect search to do here? We needed a better way to tell which plans would work.

That's the part of PushT we were most interested in. Could a robot learn to predict the consequences of its actions just by playing around? Could it get good enough to plan a whole sequence of pushes without looking again to see how the first push went?

We trained a **self-supervised world model** on random play and the robot's own attempts to reach goals. It learned to predict what would happen from the images and the commands alone. We didn't use expert demonstrations, object positions, angles or task rewards in the training loss. The resulting planner succeeded on **3,068 of 3,072 fresh goals (99.87%)**.

[The task](#what-counts-as-success) · [Models](#which-model-does-what) · [Planning](#choosing-a-movement) · [Self-supervision](#learning-what-to-predict) · [Training from scratch](#training-from-scratch) · [Model size](#how-big-is-the-planner) · [Ensembles](#why-use-an-ensemble) · [Timing](#how-long-does-planning-take) · [Remaining problems](#whats-still-missing)

## What the robot gets to see

The robot controls the red circle, which we'll call the *pusher*. It can push the blue T around, but it can't grab it. We give the robot two 48 × 48 RGB images. One shows where everything is, initially at rest. The other shows where we want the pusher and the T to end up, including which way we want the T to face.

Watch [the first replay](https://scottjmaddox.github.io/push-t-solution/#test0-53-72100/1). After the first push, the pusher heads toward its own target, then doubles back to give the T another nudge. It looks a lot like the robot noticed the T was a bit off and went back to fix it.

It planned both pushes **before it moved**. That's what we mean by *open loop*. The planner can spend quite a bit of time considering alternatives, but once it sends the first command, it gets no more observations.

## What counts as success?

The board is 512 units across. Every 100 ms we send the pusher a command $(u_x,u_y)$, with each component between −1 and 1. For example, $(0.5,0)$ tells the pusher to aim 50 units to the right of its current position. In general the target offset is $100(u_x,u_y)$. How far it actually moves depends on the physics, including what it bumps into.

The planner chooses when to stop. We check position and rotation at that point. Over the next half second, we send five idle commands and check again after each one. We call it a *hold* if both checks pass all six times.

- **Position.** The combined distance $\sqrt{\|\Delta p\|^2 + \|\Delta T\|^2}$ must be less than 20 simulator units. Here $\Delta p$ and $\Delta T$ are the two objects' position errors. If they're each 15 units off, the combined error is about 21.2, so that's a miss.
- **Rotation.** The T must be less than 20° off.

We require a hold because the T can pass right through its target while it's still sliding or spinning.

We use the PushT simulator in [`stable-worldmodel`](https://arxiv.org/abs/2605.21800) version 0.1.1. If you're comparing results across papers, check the success criterion. For example, [Chi et al.'s *Diffusion Policy*](https://arxiv.org/abs/2303.04137) reports how much of the target area the T covers. Here the pusher has a target too, and both objects have to stay within tolerance.

<details>
<summary>How we generate reachable goals and score the replays</summary>

[`simulator.py`](simulator.py) starts the objects at rest and out of contact. We run 125 random commands and use the resulting scene as the goal. We keep the example only if the pusher stays in view, the T rotates at least 30°, and its center of gravity moves at least 60 units and ends within 171 units of the board center along each axis.

This gives us a way to reach the goal. The planner never sees those commands. In fact, the longest plan it can propose has only 75 active commands.

We use the simulator's pose origin for the T's position error. That's a different point on the T from the center of gravity we used to select the goals. We score the full-precision poses in the simulator. The viewer interpolates between poses stored at lower precision and displays the recorded result.

</details>

### How often did it work?

| Goal set | Distinct goals | Attempts per goal | Successful holds | Success rate |
| --- | ---: | ---: | ---: | ---: |
| Fresh | 3,072 | 1 | 3,068 / 3,072 | **99.87%** |
| Development | 1,024 | 9 | 9,215 / 9,216 | 99.989% |

We'd use the first row to estimate how often it'll work on a new problem. We generated those goals after we'd settled on the planner, including the rule for when to spend more time searching. Each goal got one attempt.

We'd already used the development goals quite a bit. We went back to them to see how often we could solve the *same* problem across [different fits and search seeds](#reading-the-replay-labels). On 1,023 of the 1,024 goals, all nine attempts succeeded. The remaining goal is the [miss we started with](https://scottjmaddox.github.io/push-t-solution/#grid-52-15263/518).

## Which model does what?

Say the pusher needs to get to the other side of the T. Should we go around the left or the right? There are two things we'd like to learn from watching the robot move.

- Given where we started and where we ended up, **what could we have done to get there?** We call a model that suggests a sequence of commands a *proposal model*. Ask it a few times and we might get routes around both sides.
- Given where we started and the commands we sent, **where would we end up?** We call this model a *predictor*. If it thinks the left route will clip a corner of the T, we can adjust the commands to give the corner more room.

Both models use an **encoder** that turns each image into a vector of 64 numbers. We call that vector an *embedding*. The predictor forecasts how those numbers will change as we move. We can score a plan by comparing the predicted embedding directly with the goal embedding, without ever reconstructing the future image.

We use an *ensemble* of nine **search predictors** to improve the commands. Once we're done making changes, we ask fifteen separately trained predictors, the **evaluators**, to pick among the finalists. We also use a **visual check** to see whether the commands, taken together, could account for the change we want.

The *planner* is the algorithm that puts all of this together.

```mermaid
flowchart TD
    I["Start and goal images"] --> E["Encode each image three ways"]
    E -->|Embeddings from one encoder| P["One proposal model samples 30 plans at each of nine lengths"]
    P --> O["Refine all 270 plans using nine search predictors"]
    E -->|Embeddings from all three| O
    O --> R["Keep the 32 plans that score best under small command changes"]
    R --> J["Rank the finalists using 15 separate evaluators"]
    I --> V["Visual check with its own image encoder"]
    V --> O
    V --> J
    J --> A{"Is the best predicted error still high?"}
    A -->|Yes| B["Run four more searches from the same images"]
    A -->|No| C["Keep the first winner"]
    B --> D["Choose the best of the five winners"]
    C --> X["Execute the plan, then send five idle commands"]
    D --> X
```

The simulator waits until that last box. Everything above it runs on the learned models. [DINO-WM](https://arxiv.org/abs/2411.04983) is another example of planning by optimizing actions to reach a goal in a learned visual space.

### Reading the replay labels

We trained three versions of the proposal model, each paired with its own visual check. Each attempt uses **one pair**. All three versions share the same three image encoders, nine search predictors and fifteen evaluators.

**Fit** in the viewer tells you which pair we used. The labels 51, 52 and 53 are the training seeds of the three encoders. Each proposal model uses the embeddings from its corresponding encoder. We derive separate training seeds for the [proposal model](training/route_fit.py) and [visual check](training/consistency.py) from that label.

**Seed** controls the randomness in search. Changing it lets us try different plans with exactly the same weights. On the development set we ran all three fits with three search seeds each. [`evaluate.py`](evaluate.py) lists the combinations for both sets and adds the batch offset to the base seed shown in the viewer.

## Choosing a movement

### Where do the 270 plans come from?

If going left and going right both work, averaging the two routes might send the pusher straight into the T. We'd like to be able to sample either route for the same start and goal.

We use a [conditional flow model](routes.py) for that. We give it the start and goal embeddings from one encoder, a duration, and some Gaussian noise. It turns the noise into a plan in ten steps. Changing the noise gives us different plans.

We ask for 30 plans at each of nine lengths, 10, 15, 20, 25, 30, 40, 50, 60 and 75 commands. That gives us **270 starting points**. The proposal model's job ends here. From here on we can change every command it suggested.

<details>
<summary>What does the flow model learn?</summary>

We train it with [flow matching](https://arxiv.org/abs/2210.02747). Take a recorded trajectory and a sample of Gaussian noise. Pick a random point on the straight line from the noise to the trajectory. Given that mixture, how far along the line we are, and the start, goal and duration, the network learns to predict the vector from the noise to the trajectory. At planning time we start with fresh noise and follow the learned vector field for ten integration steps.

A 40-command trajectory has eight blocks. Each holds ten numbers for five two-dimensional commands and 64 numbers describing the scene after those commands. We express the visual part as a deviation from a straight line between the start and goal embeddings. At step 20, for instance, we subtract the midpoint of that line from the observed embedding.

We keep the generated commands and let the predictors work out what they'll do. The flow model's own estimate of the visual path doesn't enter the score. [Janner et al.'s *Diffuser*](https://arxiv.org/abs/2205.09991) takes a related approach to generating whole trajectories using diffusion.

</details>

### How we compare forecasts with the goal

Let's follow one of the 40-command proposals. We have four seconds to move. Maybe the first push looks about right, but we need a bit more rotation on the second push. How would we figure out which commands to change?

First we need a way to score the plan. The simulator can tell us how many degrees we're off **after** we try it. All we have now are the two images and a proposed sequence of commands.

Each search predictor takes the starting embedding and the first five commands and predicts the embedding at step 5. It uses that prediction as input for the next five commands. We keep going through command 40 and give it five more commands, all zero, to see where it thinks things will settle.

Each encoder has three predictors. There's no reason for the seventh number in one encoder's output to mean the same thing as the seventh number in another's. So we compare each forecast with the goal in **that encoder's own coordinates**. We average the squared errors across the 64 coordinates, all nine predictors and two times, steps 40 and 45. We'll call that forecast error $F(u)$, where $u$ is the sequence of commands.

We don't penalize the pusher for moving away from its target halfway through the plan. It's free to take a detour to get a better angle on the T.

### What does the visual check measure?

Suppose two plans push the T equally well, but one leaves the pusher a little short of its target. Can we tell that directly from the commands, without relying on eight successive predictions?

In PushT, each command tells the pusher how far to aim relative to where it is now. Adding up the horizontal and vertical commands should tell us something about its overall displacement. We let the model learn which weighted sums of the commands it can predict from the images.

The [visual check](image_agreement.py) makes two measurements.

- A separate small vision transformer $v$ encodes each RGB image as **two numbers**. We subtract the start values from the goal values. We only have to do this once per problem.
- We pad every plan to the same length, 75 possible commands plus five idle commands, and flatten the result into 160 numbers. Unused commands are zero. A learned $160 \times 2$ matrix $W$ gives us two weighted sums, $W^\top u$.

We penalize the mean squared difference between the two measurements.

$$
C(u) = \tfrac12 \left\|v(\text{goal})-v(\text{start})-W^\top u\right\|_2^2.
$$

For the [first replay](https://scottjmaddox.github.io/push-t-solution/#test0-53-72100/1), we got $(-0.86, 0.53)$ from the images and $(-0.85, 0.53)$ from the chosen commands. Using the unrounded values, the penalty was about 0.00006. If we'd stayed still, the commands would have given us $(0,0)$ and the penalty would have been 0.51.

A small $C(u)$ tells us the two measurements agree. It can't tell us how likely the plan is to work. Two routes can have almost identical command totals and hit opposite sides of the T. We [tested what happens if we leave the check out](#how-specific-is-the-visual-check-to-pusht).

### How we improve the commands

For our four-second plan we have **80 numbers we can change**, the horizontal and vertical components of each of the 40 active commands. The duration, the zero padding and all the model weights stay fixed.

We want the predicted outcome to be close to the goal, the visual check to agree with the commands, and the motion to be reasonably smooth. We put those three terms together in a loss for the plan.

```math
L_{\text{plan}}(u) =
\underbrace{F(u)}_{\text{forecast error}}
+ \underbrace{C(u)}_{\text{visual check}}
+ \underbrace{0.006 \sum_{t=1}^{H+1} \left\|u_t-u_{t-1}\right\|_2^2}_{\text{smoothness penalty}}.
```

Here $H=40$ and $u_0=u_{H+1}=0$. The last term penalizes sudden changes in the commands, including starting and stopping. A steady movement costs less than a series of jerks back and forth.

**What if we nudged command 12 a little to the right?** Command 12 affects the predicted scene at step 15, which affects the forecast at step 20, and so on through step 45. We backpropagate through all nine search predictors, following that chain in reverse. We also account for how the nudge changes the visual check and the jumps between commands 11, 12 and 13.

One backward pass gives us all 80 derivatives. Together they form the gradient $\nabla_u L_{\text{plan}}$. They tell us how sensitive the predicted cost is to each command and which way to change it to bring the cost down.

We use that gradient to update the commands, clip each component to $[-1,1]$, then run the predictors again to see how the new plan scores. That's one **gradient step**. It's much like training a network, except here we're optimizing the robot's future actions.

We take 180 of these steps on all 270 plans in parallel and keep the best version we've seen of each. We can do this because the predictors are differentiable. We never need to differentiate through the simulator.

<details>
<summary>What gets differentiated in the code?</summary>

[`planner.py`](planner.py) combines the forecasts and the visual check. In [`Refinement.update`](open_loop.py), `score` holds one loss per plan. The key line is `grad = torch.autograd.grad(score.sum(), u)[0]`. Each plan has its own commands, so differentiating the sum gives us a separate gradient for every plan.

We use an Adam-style update, keeping running averages of the gradients and squared gradients for each command component. The base learning rate starts at 0.025 and decays linearly to zero. After each step we clip the commands and set everything past the chosen duration back to zero.

</details>

### How we choose the final plan

There's a downside to being able to optimize the commands this precisely. Suppose a predictor overestimates how much the T will rotate if we just graze one corner. After 180 updates we might have a beautiful plan that depends on exactly that mistake.

We check the plans twice before committing to one.

1. **Would a tiny change spoil the push?** We try 16 variations of each plan in the nine search predictors. We add Gaussian noise with standard deviation 0.01 to each active command component, using eight random draws and their negatives. We keep the 32 plans with the lowest average squared forecast error across those variations.
2. **Do other predictors agree?** The fifteen evaluators score those 32 plans with 16 fresh variations each. Some evaluators advance one command at a time, others five. We average their squared forecast errors, add $C(u)$ for the original, unperturbed plan and take the square root. The lowest score wins. The smoothness penalty has already done its job during refinement.

Sometimes even the best score looks pretty bad. If it exceeds `0.098548375`, we run four more complete searches in parallel from the same images and take the best of the five winners. We set that cutoff at the 95th percentile of 3,072 earlier development decisions. It's a way to decide when to spend more time planning. We haven't calibrated the score as a probability of failure.

On the fresh goals, the first search alone would have given us 3,060 holds. We searched again on 198 goals and changed our minds on 180. **We recovered eight misses without losing any holds**, bringing us to 3,068. All of that happened before we sent the first command.

### How specific is the visual check to PushT?

We were a bit suspicious of this one. In an early experiment the model learned almost exactly the same information we'd get by adding up the horizontal and vertical commands ourselves. Imagine sending joint torques to a robot arm instead. The same commands might produce very different movements depending on what the arm is carrying.

So how much of the result depends on that assumption? We reran the planner on the same 3,072 goals with the same weights and search seeds, switching the check on and off independently during refinement and final ranking.

| When we use the check | Successful holds | Mean pusher error | Mean T position error |
| --- | ---: | ---: | ---: |
| Both stages | 3,068 (99.87%) | 2.03 | 3.58 |
| Refinement only | 3,068 (99.87%) | 2.05 | 3.59 |
| Ranking only | 3,067 (99.84%) | 3.48 | 3.64 |
| Neither | 3,053 (99.38%) | 3.92 | 3.63 |

**We still got 99.38% without it.** The position errors are in simulator units at the planned stop. The check nearly halved the error in where we left the pusher and made very little difference to where we left the T. Most of that gain came while we could still change the commands.

We kept it because the extra precision gave us some margin for error. When we added independent Gaussian noise to each component of every active command during execution, we missed 73 times with the check and 147 times without it. The noise had a standard deviation of 0.02 on the $[-1,1]$ command scale. We haven't tested whether this trick transfers to other robots.

<details>
<summary>How we train the visual check without position labels</summary>

We first [learn the command weights](training/agreement.py) from recorded movements. A temporary network takes the three 64-dimensional embeddings for each image and outputs two numbers. We train that network and $W$ together so the change from the start to the **observed outcome** matches the two weighted sums of the commands.

There's an easy way to get this loss to zero. Both sides could always output zeros. To rule that out we constrain each command sum to have a mean square of one across the training set. We also require the average product of the sums to be zero so they can't both measure the same thing.

We then freeze $W$ and [train a separate vision transformer](training/consistency.py) directly on RGB images from play and practice. It learns to recover those same two sums from the difference between its embeddings of the start and outcome images. At planning time we substitute the desired goal for the observed outcome.

</details>

## Learning what to predict

So far we've assumed we have a way to turn images into 64 numbers that tell us enough to plan a push. Where do those numbers come from?

We could teach the encoder to estimate the positions and rotation directly. We have those labels in the simulator. But we'd like to learn from the same data we'd have on a robot with a camera, just the images and the commands we sent.

We use a **joint embedding predictive architecture** (JEPA). Take two frames a few commands apart. Run the same encoder on both. Train a predictor to estimate the second frame's embedding from the first frame's embedding and the intervening commands. Train the encoder at the same time, so it gets to learn which features of the image are worth predicting.

[Assran et al.'s I-JEPA](https://arxiv.org/abs/2301.08243) predicts features of missing regions within an image. [LeWorldModel](https://arxiv.org/abs/2603.19312) applies the idea across time and conditions the prediction on actions. That's the setting we're interested in.

There's a fairly obvious problem with this. If the encoder gives every image the same embedding, the predictor can be perfectly accurate without learning anything about pushing. This is *representation collapse*. LeWorldModel uses a regularizer called SIGReg to encourage the embeddings to follow a Gaussian distribution.

We give the predictor a second task. We compare each prediction with the embeddings of all 192 outcomes in the batch. **Can we pick out the one that actually followed those commands?**

Now imagine two pushes, one just above the center of the T and one just below. The T might move about the same distance but rotate in opposite directions. If that difference helps identify the right outcome, the encoder has an incentive to keep track of orientation. Nobody has to tell it what an angle is. Of course, if it can usually pick the right answer using position alone, we wouldn't count on it to distinguish small rotations.

This matching loss is **InfoNCE**, introduced by van den Oord, Li and Vinyals in [*Representation Learning with Contrastive Predictive Coding* (2018, Section 2.3, Eq. 4)](https://arxiv.org/pdf/1807.03748#page=3). [Guo et al. (2018)](https://arxiv.org/pdf/1811.06407#page=4) used the intervening actions to distinguish a real outcome from a random alternative.

A particularly close example is [Yan et al.'s contrastive forward model (2020)](https://arxiv.org/pdf/2003.05436#page=3) for manipulating rope and cloth. They used the [other 127 outcomes in the batch](https://arxiv.org/pdf/2003.05436#page=5) as alternatives. We use the other 191 and also minimize the mean squared error between the predicted and observed embeddings.

### The initial training loss

Here we're learning the model weights. The commands are part of the recording, so they stay fixed. That's the reverse of what we do when we're [improving a plan](#how-we-improve-the-commands).

For example $i$, let $z_i$ and $y_i$ be the embeddings for the first and last images. The predictor takes $z_i$ and the recorded commands and outputs $\hat y_i$. We normalize each vector so the root mean square (RMS) of its entries is one. That way the model can't increase the similarity score just by making the vectors longer.

We compute a score $s_{ij}$ between every prediction $i$ and every outcome $j$. With $B=192$ examples and $d=64$ dimensions per embedding, [`predictive.py`](predictive.py) minimizes

$$
s_{ij}=\frac{\hat y_i^\top y_j}{d \cdot 0.08}, \qquad
L_{\text{train}}=\frac{1}{B}\sum_i
\left[
\frac{\|\hat y_i-y_i\|_2^2}{d}
-0.1\log\frac{\exp s_{ii}}{\sum_{j=1}^{B}\exp s_{ij}}
\right].
$$

The first term pulls the prediction toward the observed embedding. The second is the matching loss. Think of a 192 × 192 table of scores. In row 7 we want column 7 to win. We apply a softmax across the row and use cross-entropy to penalize a low probability for that answer. If every image had the same embedding, we'd get $1/192$ for every answer, so the matching loss would be $\log 192$ before weighting. That makes collapse expensive, though it doesn't guarantee we'll avoid it.

Gradients flow through the encoder on **both** frames, including the one supplying the target. We keep an exponential moving average of the weights to save at the end of training. The targets always come from the current encoder.

### What goes into the encoder and predictor?

Our [vision transformer](https://arxiv.org/abs/2010.11929) splits a 48 × 48 image into 144 patches of 4 × 4 pixels. Each patch becomes a vector, or *token*. Four transformer blocks let the tokens exchange information. We average the 144 resulting vectors, apply a learned 64 × 64 linear projection and RMS-normalize the result.

For initial training we sample pairs of frames one to five commands apart. We give the predictor five command slots and zero out any we don't need. Half the batch comes from ordinary random play. For the other half we pick from clips with large visual changes. We add independent Gaussian noise to both images with a standard deviation of one on the 0–255 scale.

The predictor learns a *residual*, the change to add to the starting embedding. It also has an input for the difference between the current and previous embeddings, which gives it some information about motion. We set this input to zero during initial training. We also zero it when planning from a stationary start.

<details>
<summary>Architecture details</summary>

The [encoder](vision.py) has width 64. Its [attention layers](transformer.py) use [rotary position embeddings](https://arxiv.org/abs/2104.09864) along both axes of the patch grid. Four query heads share a single key/value head, the multi-query case of [grouped-query attention](https://arxiv.org/abs/2305.13245). We learn the query scale and clip the lengths of the query and key vectors. A gate controls how much of the attention output gets added back to each token. The feed-forward layers use [SwiGLU](https://arxiv.org/abs/2002.05202).

The [initial predictor](predictive.py) is a multilayer perceptron with four hidden layers of 384 units each and SiLU activations.

</details>

## Why practice matters

A predictor can do well on random play and still be pretty bad at planning. Think about which plans it gets asked to predict. Out of hundreds of possibilities, we're deliberately looking for the ones it thinks will work unusually well. Some of those are going to be the ones it's most wrong about.

So we let the robot practice. We ask it to reach some goal A, it tries a plan, and it ends up at B instead. What do we do with a miss like that?

- We give the **predictor** the starting embedding and the commands we sent. Its target is the embedding of B.
- We give the **proposal model** the same starting embedding, but use **B's embedding as the goal**. We now know one sequence of commands that got us there.

That second use of the recording is called *goal relabeling*. [Ghosh et al.](https://arxiv.org/abs/1912.06088) used it to learn from an agent's own attempts. In [*Learning Latent Plans from Play*](https://arxiv.org/abs/1903.01973), Lynch et al. learned to propose plans from start and goal observations using play collected by people. Here we generate the play ourselves in the simulator.

### Training from scratch

On one RTX 5090, we estimate about **2 hours 15 minutes** to collect the training data and train all three fits. Generating the evaluation tasks and running all 12,288 attempts adds about **1 hour 30 minutes**. We plan for eight goals at a time during evaluation, so the [time to plan for a single goal](#how-long-does-planning-take) would overestimate the total. The [reproduction instructions](README.md#reproducing-the-result) show how to time a full run.

If you look through [`training/`](training/), you'll see several planners that never show up in [`planner.py`](planner.py). We need them to collect the data that later versions learn from. Here's the sequence in [`train.py`](train.py).

| Stage | What we do |
| --- | --- |
| Random play | Generate 131,072 clips of 25 commands each. We change direction at random, often keeping roughly the same direction for a few steps. Save every frame. |
| Initial prediction | Use 16,384 ordinary clips and 16,384 with large visual changes. Train three encoder–predictor pairs for 10,000 updates each, starting from seeds 51, 52 and 53. |
| First five practice rounds | Use what we've learned so far to propose and improve plans. Try four successive 25-command plans per session. Train on the results and repeat. |
| Build the ensemble | Hold the encoders fixed. For each encoder, start three predictors from the one we trained with it. Train them on different batches of play and practice data. |
| Three more practice rounds | After each round, train each encoder together with its three predictors and two models that propose actions. All three groups learn from the same recorded attempts. |
| Freeze the encoders | From here on, a given image always has the same embedding. Practice longer plans, train the final proposal models and visual checks, and train a separate set of predictors to evaluate the finalists. |

### Why make three copies of a predictor?

We wanted several forecasts of the same plan, but we'd already spent 10,000 updates teaching a predictor how its particular encoder represents the world. Could we keep what it had learned and still get some diversity?

We make three identical copies and give each 30,000 more updates. They draw their own random batches, so their forecasts gradually diverge. We do this for all three encoders. That gives us the **nine search predictors**. We also [tried spending the same parameter budget on a single larger model](#why-use-an-ensemble).

There's a small wrinkle when we reuse those weights. For planning, we subtract the mean embedding from random play and divide by a common scale. [`change_units`](training/keep_head.py) adjusts the predictor's first and last layers so it reads the new coordinates and predicts changes in those same units.

### What learns together during practice?

Take one 25-command clip. We have images at steps 0, 5, 10, 15, 20 and 25. For the push between steps 5 and 10, each predictor gets three inputs.

- The embedding at step 5.
- The difference between the embeddings at steps 5 and 0.
- The five commands we sent next.

The target is the embedding of the frame we actually saw at step 10. We measure how close the prediction comes and whether it picks out the right outcome among all the clips in the batch. We do this at every five-command interval. At this stage the distance term in the loss is a smoothed root mean square error, $\sqrt{\mathrm{MSE}+0.03^2}$.

The two proposal models get a different view of the same clip. We give them just the embeddings at steps 0 and 25 and ask how we got from one to the other. One tries to predict all 25 commands directly. The other learns a distribution over ten numbers that describe the movement. We can sample several sets of those numbers and decode each into a different sequence of 25 commands.

We let both tasks shape what the encoder pays attention to. For instance, it might be easy to predict that the T won't move in the next five steps, but hard to suggest how to push it without knowing its orientation. We [scale down the gradients](training/joint_fit.py) from the two proposal models as they enter the encoder, to 25% and 1% respectively. Each proposal model still gets the full gradient for its own weights.

The encoder is changing during these [joint updates](training/joint_fit.py). If we saved the embedding for step 10 and reused it a thousand updates later, it might mean something different. So we save the images and encode them again each time we use the clip, on both sides of the prediction.

We do 1,800 joint updates after each of the three rounds. Then we freeze the encoders. The proposal models we used for practice have also served their purpose. We train the final flow models on the longer movements we collect next.

### Learning to predict longer movements

In that last example we gave the predictor the actual image at step 5. When we're planning from a single image, how do we get that input? We have to use our own prediction. And if we're forecasting 50 commands ahead, we'll have to live with the consequences of that first prediction for another 45 commands.

We train on these *autoregressive rollouts*, feeding predictions back in and comparing them with the recorded observations every five commands. Even the evaluators that advance one command at a time learn from those same five-command observations.

For each encoder we [collect five successive plans per reset](training/collect.py) on 8,192 resets. We use the results to improve the predictors and train models that can propose plans of different lengths. Then we [try several plans from the same starting scene](training/practice.py), including plans from all three groups of models. This gives us examples of what actually happens when we execute the kinds of commands our search prefers.

We use those recordings to update the nine search predictors and train the final proposal models, evaluators and visual checks.

<details>
<summary>Training budgets and optimizers</summary>

Each final proposal model gets 16,000 updates. For each encoder we train five evaluators, three that advance one command at a time and two that advance five. Each gets 72,000 updates on 25-command sequences, followed by 24,000 at a lower learning rate on 15-command sequences. [`training/dynamics.py`](training/dynamics.py) specifies the learning rates and how we choose which saved weights to keep.

For some networks we use [Sparrow](https://arxiv.org/abs/2611.31513) to update the weight matrices in the hidden layers and [AdamW](https://arxiv.org/abs/1711.05101) for the remaining parameters. Others use AdamW throughout.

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

The three fits share 13,108,224 of those parameters. Only the proposal model and visual check change between fits. Searching again reuses the same weights.

PyTorch counts the visual check's image encoder as part of the network, but we store its frozen $160 \times 2$ command matrix separately as a buffer. Counting those 320 coefficients as well gives **15,156,160 learned values**. After training, `uv run --locked python count_parameters.py` [checks the count](count_parameters.py) on CPU.

## Why use an ensemble?

We'd expect nine small predictors to beat one small predictor. The more interesting question is whether we could spend the same number of parameters on one *larger* model and get rid of most of this complexity.

We tried that with an earlier planner that had about 9.86 million parameters and ran a single search. We made the networks wider, made them deeper, and tried splitting the budget between a search predictor and a separate evaluator. Each planner got the same 256 development goals, three fits and three search seeds per fit. That's 2,304 attempts per planner.

| Planner | Total parameters | Misses | Successful holds |
| --- | ---: | ---: | ---: |
| Earlier ensemble | 9.857M | **7** | **99.70%** |
| One wide predictor | 9.872M | 153 | 93.36% |
| One deep predictor | 9.892M | 153 | 93.36% |
| Wide predictor plus a separate evaluator | 9.882M | 48 | 97.92% |
| Deep predictor plus a separate evaluator | 9.860M | 61 | 97.35% |

The last row came within 0.04% of the ensemble's parameter count and 0.7% of its computation for forecasting and refining plans. The ensemble also won when we gave each planner about 700 ms on the same GPU. We tuned learning rates for the larger models. The ensemble still had more total training and a longer tuning history. We haven't repeated this comparison at 15.16 million parameters.

The result that convinced us to keep a separate evaluator came from changing **who picked the winner**. We saved the deep pair's 32 finalists for each attempt. When the predictor that guided search chose among them, we got 2,147 holds. Letting the evaluator choose gave us 2,237. Using both gave us 2,243.

We think the search sometimes finds ways to exploit a predictor's mistakes. A second model can catch them if it makes different mistakes. In this experiment the evaluator also made finer predictions, advancing one command at a time, so we can't tell how much each difference helped. [Chua et al.'s PETS](https://papers.nips.cc/paper/2018/hash/3de568f8597b94bda53149c7d7f5958c-Abstract.html) is an earlier example of using ensembles to plan under uncertainty.

Do we need all fifteen evaluators? We're less convinced of that. On the 3,072 fresh goals, **three evaluators actually beat fifteen** on the same initial shortlists, 3,066 holds to 3,060. We only tried the extra searches with fifteen. [The full comparison](evidence/README.md) includes the training budgets, timings, uncertainty intervals and individual outcomes.

## How long does planning take?

On an RTX 5090, we averaged **0.83 seconds to plan and 4.14 seconds to move**. For all 64 goals we timed, it took less time to plan the movement than to execute it, even excluding the final half-second hold.

| Search budget | Goals | Median planning time | Mean active movement |
| --- | ---: | ---: | ---: |
| Initial search only | 59 | 0.71 s | 3.97 s |
| Initial search plus four more in parallel | 5 | 2.27 s | 6.20 s |

That's fine for this experiment. The simulator waits for us. If we wanted to look again after each command and update the plan at 10 Hz, we'd have just 100 ms to do it. Even the ordinary search takes about seven times that long.

<details>
<summary>How we measured latency</summary>

We timed the public planner with the original weights, one goal at a time. We warmed up both search paths, then used 64 consecutive goals from the first fresh set (fit 53, goals 4–67). We synchronized the GPU before and after each call. The clock starts with both images in memory and stops when the commands are back on the CPU. It excludes loading, warm-up, camera capture and communication with a robot.

Execution time is the number of active commands divided by 10, in simulated seconds. Planning one goal at a time can give different random draws from the eight-goal batches in the viewer.

See the [per-goal measurements](evidence/timing.csv) and [timing script](time_planner.py). After training and generating the goals, run `uv run --locked python time_planner.py` with the GPU otherwise idle.

</details>

## What's still missing?

Go back to [#0518](https://scottjmaddox.github.io/push-t-solution/#grid-52-15263/518), where 31 of the 32 finalists worked. Our winning plan scored 0.0768, well below the cutoff for spending more time searching. In [#0299](https://scottjmaddox.github.io/push-t-solution/#grid-53-15261/299) the extra search found a much better push. In the run we missed, the model gave us no reason to look again.

There's still an ambiguity here. Did we predict the wrong outcome, or did the encoder think the wrong outcome looked close enough to the goal?

In a separate development experiment we saved 32 finalists for each of 6,144 goals and ran all 196,608 plans in the simulator afterwards. We ranked each set twice. First we used the predicted embeddings at the planned stop and five commands later. Then we replaced those predictions with embeddings of the images the robot actually saw at those two times. We kept the encoders, the candidates and the distance function fixed. For this comparison we left command noise and the visual check out of both final rankings.

| How often could we pick a successful plan? | 20 units and 20° | 5 units and 5° |
| --- | ---: | ---: |
| Choose by predicted embeddings | 6,122 | 4,318 |
| Choose by observed embeddings | 6,144 | 5,619 |
| At least one of the 32 plans worked | 6,144 | 5,914 |

Only the first row is available before we move. At the usual tolerance, the encoders could pick a good plan every time once we showed them the outcomes. At the tighter tolerance, substituting observations for predictions gained us **1,301 holds**. Even then, we missed 295 goals with a working plan on the shortlist. On another 230, none of the finalists worked.

That's why we're still interested in improving the forecasts. It's also why we'd be careful about reading too much into 99.87%. If we tighten both tolerances from 20 to 5 on the **current planner's 3,072 fresh goals**, the same plans succeed 2,098 times. And we've made some pretty convenient assumptions. Everything starts at rest, so a single image doesn't have to tell us anything about velocity. The scene can't change while we plan.

This repository reproduces the final controller. The earlier comparisons helped us decide what to keep, and we haven't included those experimental training pipelines.

What we'd most like to try on other robots is the same practice loop. Let the robot play around, train a world model on what happens, then give it practice predicting the outcomes of the very plans it's inclined to choose. That's where we most need it to be accurate.

## How we used AI

We used OpenAI’s Codex throughout this project, with GPT-6.3-Astra as the model and reasoning effort set to `xhigh`. Scott J. Maddox set the research direction, proposed experiments, and reviewed results and replays to spot failure modes.

Codex also proposed experiments, wrote much of the code, ran training and evaluation, and analyzed the results. We sometimes gave it several hours to explore an idea and decide what to try next based on what it found. Codex built the replay viewer and drafted the documentation.
