# Reinforcement learning and policy inference

DA-GET-BFM trains a shared robot control policy with **online, off-policy
Forward-Backward representations with Conditional Policy Regularization
(FB-CPR)**. During training, each robot collects transitions in its own
simulated environments and uses expert motion clips to guide exploration.
At inference time, the policy takes a goal pose, reference motion, or task
reward encoded as a latent vector `z`. The same actor uses that vector and
the current observation to produce one command per joint. Physics pretraining
initializes the encoder, and FB-CPR trains the control policy.
[Physics pretraining](training.md) ·
[Cross-embodiment generalization](cross_embodiment.md)

- [How FB-CPR works](#how-fb-cpr-works)
- [Comparison with BFM-Zero training](#comparison-with-bfm-zero-training)
- [Model architecture and observations](#model-architecture-and-observations)
- [Training workflow](#training-workflow)
- [Inference and control workflow](#inference-and-control-workflow)
- [Running training and reading results](#running-training-and-reading-results)

## How FB-CPR works

### Forward-Backward representation

A robot in state $s$ takes action $a$ and then follows the policy $\pi_z$.
The **successor measure** $M^{\pi_z}(X\mid s,a)$ is the discounted sum of
probabilities of visiting the state set $X$. The first state after $a$ has
weight 1, and the weight decreases by a factor of $\gamma$ at each subsequent
step. The low-rank approximation uses a forward map $F(s,a,z)$ that represents
where the policy tends to go and a backward map $B(x)$ that embeds a candidate
state $x$. The reference state distribution $\rho$ defines the approximation
and supplies the states used to estimate it.
[Forward-Backward representation paper](https://arxiv.org/abs/2103.07945) ·
[FB-CPR paper, section 2](https://arxiv.org/html/2504.11054v1#S2)

$$
M^{\pi_z}(X\mid s,a) \approx \int_X F(s,a,z)^\top B(x)\,\rho(\mathrm d x).
$$

For a state reward $r(x)$, the expected discounted return is approximated by
$F(s,a,z)^\top z_r$, where $z_r=\mathbb{E}_{x\sim\rho}[r(x)B(x)]$. To specify
a new task, estimate $z_r$ from a batch of scored states and use the learned
policy $\pi_{z_r}$ to choose actions. A goal pose uses $B(s_{\mathrm{goal}})$
directly. A motion clip uses the mean of $B$ over its reference frames.
FB learns the representation from simulated transitions, so downstream
rewards can be specified after training. Performance depends on the learned
representation, exploration coverage, and whether the goal is reachable.
[FB-CPR paper, section 2](https://arxiv.org/html/2504.11054v1#S2)

### Conditional policy regularization

The discriminator $D(s,z)$ uses `z` to distinguish expert states from states
visited by the policy. It predicts the probability that a state belongs to
the expert data and converts its log-odds into the reward
$r_D(s,z)=\log D(s,z)-\log(1-D(s,z))$. The actor increases both
$Q_{\mathrm{FB}}=F^\top z$ and $Q_D$, the expected discounted imitation
reward. Expert trajectories provide consecutive states. Replay supplies the
actions that the actor executed in simulation. A separate critic $Q_R$
estimates the discounted return from joint, contact, and actuator penalties.
[FB-CPR paper](https://arxiv.org/abs/2504.11054) ·
[BFM-Zero paper](https://arxiv.org/abs/2511.04131) ·
[Agent implementation](../model/rl/agent.py)

## Comparison with BFM-Zero training

DA-GET-BFM retains BFM-Zero's online, off-policy FB-CPR update. Both collect
transitions with a latent-conditioned policy, train a discriminator against
expert motions, relabel replay latents, update F, B, and the two critics, then
update the actor and soft-update the target networks. Both use asymmetric
observations. The actor reads sensor history, and the forward map and critics
also receive privileged state. Shared defaults include a 256-dimensional
latent, eight-step expert windows, a discount of 0.98, and 16 gradient updates
per 1,024 new environment transitions with batches of 1,024.
[BFM-Zero paper](https://arxiv.org/html/2511.04131v2) ·
[BFM-Zero update at commit `05ad611`](https://github.com/LeCAR-Lab/BFM-Zero/blob/05ad611/humanoidverse/agents/fb_cpr_aux/agent.py) ·
[BFM-Zero training configuration](https://github.com/LeCAR-Lab/BFM-Zero/blob/05ad611/humanoidverse/train.py) ·
[DA-GET-BFM configuration](../model/rl/configuration_fb_cpr.py)

| Training choice | BFM-Zero | DA-GET-BFM |
| --- | --- | --- |
| Robots and expert data | The main experiment trains on Unitree G1 in Isaac Lab with G1-retargeted LAFAN1 motions. The paper also reports a separate Booster T1 training run with T1-retargeted motions. [Paper, section 3 and appendix E](https://arxiv.org/html/2511.04131v2) | A run can train one policy on several robots with different joint counts. Each robot has its own environments, expert motions, replay, and latent buffer. Configurations can use recorded and simulated motions, with MuJoCo available for CPU training and checks. [Trainer](../model/rl/trainer.py) · [Go1/H1 configuration](../configs/rl/go1_h1_ground.json) |
| Architecture and observations | For G1, separate residual networks read fixed-size observation vectors. The public configuration uses width 2,048 and six layers for the actor, F, and both critics, with observation BatchNorm and 29 actor outputs. [Public model configuration](https://github.com/LeCAR-Lab/BFM-Zero/blob/05ad611/humanoidverse/train.py) | A shared DA-GET encoder reads per-joint observations, graph structure, and physics features. The actor cross-attends to latent tokens and outputs one action per valid joint. B and D use a state adapter plus pooling. The `small` actor and forward/critic presets use width 256 and four attention blocks. [Model implementation](../model/modeling_bfm.py) · [Model configuration](../model/configuration_bfm.py) |
| Initialization and losses | The published pipeline learns the behavior representation and policy together from simulator interactions and demonstration states. The actor optimizes the FB value, style critic, and auxiliary reward critic. [Paper, section 2.2](https://arxiv.org/html/2511.04131v2) | Training can initialize from a physics-pretrained encoder. By default, RL continues to update it with FB/critic losses and auxiliary physics supervision from offline batches or physics-labeled simulator rollouts. The actor stage updates only the actor parameters. [Agent](../model/rl/agent.py) · [Physics replay](../model/rl/physics_replay.py) |
| Sampling and FB pairs | The G1 run draws expert windows and replay transitions for the same robot and computes pairwise FB terms across that batch. [Upstream update](https://github.com/LeCAR-Lab/BFM-Zero/blob/05ad611/humanoidverse/agents/fb_cpr_aux/agent.py) | Each batch gives robots nearly equal shares in units of expert windows. Relabeling uses goals and expert latents from the same robot. By default, the FB and orthogonality losses also compare pairs within each robot. This lets the model share parameters across robots while learning reachable transitions in each robot's own state space. [Agent](../model/rl/agent.py) |
| Discriminator gradient penalty | The penalty differentiates the discriminator logits with respect to interpolated observation inputs and latent vectors. [Upstream gradient penalty](https://github.com/LeCAR-Lab/BFM-Zero/blob/05ad611/humanoidverse/agents/fb_cpr/agent.py) | The penalty interpolates pooled state embeddings and latents within each robot. It differentiates through the classification head, keeping higher-order gradients out of the encoder and readout attention. [Agent](../model/rl/agent.py) |
| Actuation and auxiliary rewards | G1 uses PD targets with a fixed torque limit and fixed reward weights, including an ankle-roll penalty. [Upstream actuator implementation](https://github.com/LeCAR-Lab/BFM-Zero/blob/05ad611/humanoidverse/envs/legged_base_task/legged_robot_base.py) · [Upstream reward configuration](https://github.com/LeCAR-Lab/BFM-Zero/blob/05ad611/humanoidverse/train.py) | The default action mapping uses a speed-dependent torque envelope. Requested torque, sustained load, and power penalties use each robot's actuator limits and adaptive per-robot weights. [Actuator limits](bfm.md#actuator-torque-limits) |

The public BFM-Zero configuration and DA-GET-BFM both default to 384 million
environment transitions. BFM-Zero paper v2, Table 1, lists about 192 million.
These are training budgets, and a multi-robot DA-GET-BFM run distributes its
budget across the configured robots. For the discriminator reward, both
implementations use log-odds, although the equation in the BFM-Zero paper
prints the odds ratio. [BFM-Zero paper v2](https://arxiv.org/html/2511.04131v2) ·
[Public training configuration](https://github.com/LeCAR-Lab/BFM-Zero/blob/05ad611/humanoidverse/train.py) ·
[Upstream discriminator implementation](https://github.com/LeCAR-Lab/BFM-Zero/blob/05ad611/humanoidverse/agents/nn_models.py) ·
[DA-GET-BFM trainer](../model/rl/trainer.py) ·
[DA-GET-BFM discriminator](../model/modeling_bfm.py)

BFM-Zero reports a trained G1 policy evaluated in simulation and on hardware.
DA-GET-BFM documents short MuJoCo runs that check the multi-robot training
pipeline. A matched performance comparison and held-out embodiment results
remain open. [BFM-Zero experiments](https://arxiv.org/html/2511.04131v2#S3) ·
[DA-GET-BFM status](../README.md#status)

## Model architecture and observations

```mermaid
flowchart LR
    Sensor[Joint sensor and IMU history] --> Policy[Policy tokens]
    Reference[Expert or ground-truth simulation states] --> State[State tokens]
    State --> Adapter[State adapter]
    Policy --> Encoder[Shared DA-GET encoder]
    Adapter --> Encoder
    Encoder -->|State embeddings| Backward[Backward map B]
    Backward --> Latent[Task vector z]
    Latent --> Actor[Actor]
    Encoder -->|Policy embeddings| Actor
    Actor --> Action[One normalized action per joint]
    Encoder -->|Policy embeddings| Values[Forward map and two critics]
    State --> Values
    Latent --> Values
    Action --> Values
    Encoder -->|State embeddings| Discriminator[Discriminator D]
    Latent --> Discriminator
```

### Observation views

`EmbodimentObserver` builds two views using the same robot graph, joint order,
rigid-body properties, and actuator specifications. In the shapes below, `N`
is the batch size, `H` is the observation history length, `J` is the number of
degrees of freedom, and `E` is the encoder output width.
[Observation implementation](../model/rl/observation.py) ·
[Encoder architecture](encoder.md)

| View | Inputs | Consumers |
| --- | --- | --- |
| Policy view | Joint history `[N, H, J, 5]` contains normalized joint positions and velocities and features of the previous control target. Base history `[N, H, 11]` contains the gravity direction, angular velocity, optional base linear velocity, and base flags. By default, training adds sensor noise and omits base linear velocity. | The actor, forward map, and both critics read the resulting policy embeddings. |
| State view | Single-frame joint features `[N, J, 5]` contain normalized joint positions and velocities and joint positions in the base frame. Base features `[N, 10]` contain the gravity direction, angular velocity, scaled linear velocity, and scaled height. When a robot's expert motions lack height or linear velocity, the observer zeroes that field for both expert and simulated states. The state view omits history, actions, and sensor noise. | The backward map and discriminator read the encoded state. The forward map and both critics also receive state tokens as privileged context during training. |

Both paths compute dynamics features `[N, J, 5]` and the full mass matrix
`[N, J, J]` from the robot model and observed state. The `state_adapter`
projects the state tokens to the policy token width before passing them to the
shared `DaGetEncoder`. If the caller omits the state mass matrix, the encoder
path constructs a diagonal matrix from the dynamics features. The previous
action features include the **requested torque**, computed from the issued
target, the joint position and velocity at issuance, and the known PD gains.
This path requires joint measurements and IMU data.
[Physics features](physics_features.md) ·
[Mass matrix in the state path](cross_embodiment.md#r6-fix)

### Model components

The encoder outputs joint embeddings of shape `[N, J, E]`. The actor, forward
and backward maps, discriminator, and critics have separate heads on that
shared encoder. Joint masks exclude padding, and the actor outputs zero for
padded joints. Consistently reordering the joints also reorders their actions
and preserves pooled outputs. During training, the agent encodes each robot
separately before padding and combining the batch.
[Model implementation](../model/modeling_bfm.py) ·
[Shape and permutation tests](../tests/test_bfm.py)

| Component | Computation | Default output |
| --- | --- | --- |
| Actor $\pi(a\mid s,z)$ | Uses joint embeddings as queries for cross-attention over `z` tokens, then applies joint self-attention and feed-forward layers. A per-joint head applies `tanh` to produce the mean of a truncated normal distribution. | `[N, J]`, with actions in `[-1, 1]` and standard deviation `0.05`. |
| Backward map $B(s)$ | Pools state embeddings with a learned attention query, concatenates the masked mean, and applies an MLP with spherical normalization. | `[N, 256]`. |
| Discriminator $D(s,z)$ | Concatenates independently pooled state embeddings with `z` and uses an MLP to compute classification logits. | `[N, 1]`. Applying `sigmoid` gives the probability. |
| Forward map $F(s,a,z)$ | Adds each joint's action embedding to its joint embedding. Attention uses latent memory from `z` and any privileged state tokens. Pooling produces the low-rank representation. | `[2, N, 256]`, with ensemble members on the first axis. |
| Critics $Q_D$ and $Q_R$ | Each critic has its own ensemble with the forward-map architecture and independent weights. | `[2, N, 1]` per critic. |

With `z_dim=256` and `norm_z=True`, nonzero `z` vectors are projected onto a
sphere of radius $\sqrt{256}=16$. The `small` preset projects one `z` into
eight latent tokens, each with a learned slot embedding. This lets different
joints attend to different parts of the prompt. The actor and forward and
critic networks each use four layers, width 256, and four attention heads.
The encoder, actor, forward map, and backward map each have independently
selectable `tiny` through `large` presets. The model interface accepts a
sequence of latent vectors. The standard tracking workflow averages $B$
over future states into one `z_t` per control step.
[Model configuration](../model/configuration_bfm.py)

## Training workflow

### Prepare data and initialize the model

1. Use `--data_config` to build each robot's joint graph, actuators,
   observations, and expert motions. Sources with the same `robot` value
   belong to the same group and must agree on joint names and order. Each RL
   robot needs expert motions. Ordinary sources serve as expert data by
   default. Sources with `type: "synthetic"` contribute only to auxiliary
   physics training by default. Use `expert` to override the source default.
   Floating-base robots require `contact_links`.
   [Data loading implementation](../model/rl/trainer.py)
2. Use `--encoder_checkpoint` to load the encoder and physics heads from
   `DaGetForPhysicsPretraining`. Match `joint_features`, `history_size`, and
   `dimensionless_inputs` to the checkpoint. Without a checkpoint, the trainer
   uses `--encoder_size` to create an encoder with the default dimensional
   observation settings. The trainer initializes the BFM heads and state
   adapter at the start of RL. [Physics pretraining](training.md)
3. Resample expert motions to the 50 Hz control rate, split them into clips of
   roughly 10 seconds, and sample windows of `seq_length` consecutive
   transitions. The default window length is eight. If the clip ends within a
   window, repeat the last available transition. Training uses expert data for
   state discrimination, latent prompts, simulator resets, and behavior
   evaluation. [Expert data and replay implementation](../model/rl/buffers.py)

### Collect simulated experience

The controller sends targets at 50 Hz. Each target remains in effect for four
200 Hz physics substeps. Environments are divided among robots as evenly as
possible. Resets can start from a random reference frame. Floating-base robots
start lying down with 30% probability by default, and falls do not end an
episode by default. Training randomizes friction, link masses, base center of
mass, and nominal pose offsets, and adds disturbances and sensor noise. The
environments that collect time-aligned physics labels retain nominal masses
and centers of mass.
[Environment implementation](../model/rl/envs.py) ·
[Isaac Lab adapter](../model/rl/isaac_env.py)

1. During warm-up, sample actions uniformly from `[-1, 1]`. After warm-up,
   sample from the actor conditioned on each environment's current `z`. By
   default, ordinary rollout latents can change every 100 episode steps. The
   agent draws from the robot's latent buffer, or samples on the sphere while
   that buffer is empty. It also assigns expert tracking latents in 250-step
   segments to approximately half of the parallel environments.
   [Rollout conditioning implementation](../model/rl/agent.py)
2. Convert actions to joint targets with `ActionMap`, advance the simulator,
   and store `(s, a, s_next, z, terminated, aux_rewards)` before resetting.
   Each robot has its own ring buffer. Replay stores policy and state views in
   half precision and packs the upper triangle of each mass matrix. The
   Bellman target stops bootstrapping on `terminated` transitions. A
   `truncated` transition resets the environment at the time limit and still
   bootstraps from the next state before reset.
   [Training loop](../model/rl/trainer.py) ·
   [Replay implementation](../model/rl/buffers.py)
3. `num_env_steps`, `num_seed_steps`, and the update interval count
   **transitions across all environments**. One rollout step adds one
   transition per environment. At each update interval, sample uniformly
   from replay and run `num_agent_updates` updates. The updates reuse earlier
   transitions and can assign a new `z` to them, making training off-policy.
   [Training loop](../model/rl/trainer.py)

### Perform one gradient update

Each microbatch divides `batch_size / seq_length` expert windows among the
robots as evenly as possible. For each robot, it draws as many replay
transitions as there are transitions in its sampled windows. The replay
transitions can come from different episodes. `batch_size` must be a multiple
of `seq_length` and large enough to allocate one expert window per robot.
[Agent implementation](../model/rl/agent.py)

1. **Update the discriminator.** For each expert window, average $B$ over its
   next states, project the result, and assign that `z` to each current state
   in the window. Replay negatives use the `z` stored during rollout. The
   discriminator uses binary cross-entropy and a gradient penalty weighted by
   10 by default. The penalty interpolates between pooled features and latents
   from expert and replay samples of the same robot. The encoder and adapter
   supply inputs without accumulating gradients in this step.
   [Discriminator update](../model/rl/agent.py)
2. **Relabel the task.** Draw a new `z` from one of three sources. By default,
   20% come from a replay next-state embedding $B(s')$ from the same robot's
   batch, 60% come from that robot's expert windows, and 20% come from
   uniform samples on the sphere. Store the new latents in their robots'
   latent buffers. With probability 80%, replace the transition's original
   `z` with the new one for the value and actor updates.
   [Latent sampling implementation](../model/rl/agent.py)
3. **Update F, B, the critics, and the trainable encoder.** FB learns the
   successor measure. The critics learn the discounted discriminator rewards
   and engineering penalties. The agent can add the auxiliary physics loss
   and backpropagate the combined losses through the shared encoder.
   [Value update](../model/rl/agent.py)
4. **Update the actor.** Use sampled actions and the latest forward map and
   critics to maximize $Q_{\mathrm{FB}} + \lambda_D Q_D + \lambda_R Q_R$.
   By default, $\lambda_D=0.05$ and $\lambda_R=0.02$. The agent scales both
   coefficients by the batch mean of $|Q_{\mathrm{FB}}|$ and holds that
   factor fixed during backpropagation. The optimizer updates the actor
   parameters in this step. [Actor update](../model/rl/agent.py)
5. **Update the target networks.** Apply
   $\bar\theta \leftarrow (1-\tau)\bar\theta+\tau\theta$ to F, B, the state
   adapter, and the trainable encoder with default $\tau=0.01$. Both critics
   use default $\tau=0.005$. The online actor supplies the next action.
   `stddev_clip` limits the Gaussian noise used in training action sampling.
   [Training hyperparameters](../model/rl/configuration_fb_cpr.py)

With `gradient_accumulation_steps=k`, each optimizer stage averages gradients
over `k` microbatches before taking one step. The order remains discriminator,
value networks, actor, and target networks. If `clip_grad_norm` is positive,
gradient clipping applies separately to F, B, and the actor after accumulation.
[Gradient accumulation implementation](../model/rl/agent.py)

### Value losses and auxiliary physics training

- **FB Bellman loss.** For replay transition $i$ and batch next state $j$,
  compute $M_{ij}=F(s_i,a_i,z_i)^\top B(s'_j)$. The target evaluates the same
  $s'_j$ using $s'_i$, the next action sampled from the online actor, and the
  target F and B. Let $\Delta_{ij}=M_{ij}-\gamma_i\bar M_{ij}$, where
  $\gamma_i$ is zero on termination and defaults to 0.98 otherwise. The loss
  squares the off-diagonal residuals and adds $-\Delta_{ii}$ on the diagonal,
  where the immediate transition actually reaches $s'_i$. The orthogonality
  penalty on B, with `ortho_coef=100`, discourages large inner products between
  distinct embeddings while maintaining their scale. By default, the loss
  compares pairs from the same robot because each transition belongs to that
  robot's state space. [FB loss implementation](../model/rl/agent.py)
- **Temporal-difference (TD) loss for both critics.** Each ensemble member
  regresses to the same target,
  $y=r+\gamma_i\operatorname{pess}(\bar Q(s'_i,a'_i,z_i))$.
  `pess` subtracts the mean absolute difference between ensemble members,
  multiplied by a penalty coefficient, from their mean value. The default
  coefficient is 0 for the FB target and 0.5 for critic targets and the actor
  objective. $Q_D$ uses the reward from the updated $D(s_i,z_i)$. $Q_R$
  weights the penalties in replay per robot and divides their sum by a
  standard deviation estimated with an exponential moving average.
  [Value loss implementation](../model/rl/agent.py)
- **Engineering penalties.** The auxiliary reward includes proximity to
  joint limits, action changes, foot slip, undesired contact, foot
  orientation, excessive torque requests, sustained torque load, and
  mechanical power above the limit. `ActionMap` limits the targets before
  they are sent. The torque monitor tracks both original requests and
  actuator behavior during physics substeps. By default, the three
  torque and power penalty weights adapt to each robot's rollout metrics,
  with targets of `0.05` for the fraction of requests outside the envelope,
  `1.0` for normalized sustained load, and `0.02` for the fraction of
  measurements exceeding the power limit.
  [Actuator limits and penalties](bfm.md#actuator-torque-limits) ·
  [Multiplier updates](../model/rl/constraints.py)
- **Auxiliary physics loss.** RL can reuse pretraining objectives for
  forward kinematics (FK), forward dynamics (FD), inverse dynamics (ID),
  contact-constrained response, inverse response, actuator feasibility, and
  action effects. Which losses apply depends on the checkpoint configuration
  and available labels. When auxiliary physics training is enabled, the
  trainer can sample offline data. Once `PhysicsReplay` is ready, it supplies
  an entire physics batch with probability `0.5` by default. MuJoCo and Isaac
  Lab with explicit actuators can supply time-aligned simulator torque and
  acceleration for exact FD and ID supervision. Kinematics-only trajectories
  train the other objectives with available labels. For checkpoints with
  `fd_context_mode="observed"`, set
  `fd_context: true` in the RL data configuration so the physics batch
  includes `fd_context`. Residual effect mode requires a reference computed
  from the current state. [Physics replay implementation](../model/rl/physics_replay.py) ·
  [Physics losses and labels](training.md#physics-pretraining)

`--train_encoder false` freezes the encoder and disables auxiliary physics
training during RL. `--encoder_rl_gradients false` restricts encoder updates
to the auxiliary physics loss while allowing the state adapter to train.
`--physics_loss_weight 0` disables the physics loss while allowing the FB and
critic losses to update the encoder. The actor update uses encoder outputs
with stopped gradients. [Training configuration](../model/rl/configuration_fb_cpr.py) ·
[Agent implementation](../model/rl/agent.py)

## Inference and control workflow

### Encode a task prompt as a latent vector

Prepare prompt states with `observer.state_view` and `observer.state_inputs`
using the target robot's model, joint order, and observation settings.
`project_z` applies spherical projection according to `norm_z`.
[Latent inference implementation](../model/modeling_bfm.py)

| Task | API and computation |
| --- | --- |
| Reach a goal pose | `goal_inference(goal)` computes `project_z(B(goal))` for each goal. Reuse the same `z` until the goal changes. |
| Track a motion | `tracking_inference(next_state)` takes a time-aligned sequence of future reference states. Starting from each row, it averages B over up to `seq_length` frames and projects the mean to produce `z_t`. The final steps use only the remaining frames. When evaluation starts at reference frame 0, `agent.tracking_latents` skips frame 0 so the first action targets frame 1. |
| Optimize a state reward | `reward_inference(next_state, reward, weight=None)` uses a batch of target-robot states and rewards of shape `[N, 1]`. It accumulates `Σ w_i r_i B(s_i)` in chunks and projects the result to a latent of shape `[1, z_dim]`. `reward_wr_inference` uses `softmax(10 * reward)` as additional weights. The caller defines and evaluates the task reward on the supplied states. |

For offline tracking, precompute `z_t` for the whole reference trajectory.
For a streaming reference, use `DaGetBfmPolicy.backward(view)` to compute B
for the supplied frames, maintain the reference window in the caller, and
apply `project_z` to its mean. For a prompt from another robot, retarget the
motion to the target robot's joint space before computing `z` with that
robot's observer. The robots share model weights and the latent space. The
FB loss and latent relabeling pair samples within each robot. Direct
cross-robot behavioral alignment remains unverified.
[Retargeting and generalization](cross_embodiment.md#g-control-and-prompting-across-embodiments)

### Run the control loop from a checkpoint

1. Load the BFM run's `checkpoint.pt` and `encoder/`. To build `DaGetBfmModel`,
   use `BfmConfig(**checkpoint["model_config"])` and the encoder and interface
   from `DaGetForPhysicsPretraining.from_pretrained(run_dir / "encoder")`.
   Then load `checkpoint["model"]`. Build an `EmbodimentObserver` with the
   robot specifications, joint order, history length, and scaling used for
   training. The evaluation script's `load_agent` shows how to reconstruct
   and load the full agent. [Checkpoint loading example](../scripts/evaluate_zero_shot.py)
2. Read joint positions `q`, joint velocities `qd`, and base-frame IMU
   signals into a `RobotState`. Use `observer.policy_step` to compute the
   observation features and append them to the history, ordered from oldest
   to newest. At startup, fill the history with the current observation and
   set the previous target to `None`. On later steps, use the previous
   target actually sent to the controller and the `q` and `qd` recorded when
   it was issued. [Observation implementation](../model/rl/observation.py)
3. Use `observer.policy_physics(sensed_state)` to compute the dynamics
   features and mass matrix. Call
   `DaGetBfmPolicy.act(local_history, global_history, dynamics, mass, z)`
   with `z` shaped `[N, z_dim]`. This step runs the encoder and actor in
   evaluation mode and returns the deterministic action means as a CPU
   tensor of shape `[N, J]`. [Deployment implementation](../model/rl/deployment.py)
4. Convert the normalized actions into position targets using `ActionMap`
   with the training robot's nominal pose, `action_scale`, and PD gains.
   The map clips `q_nominal + action_scale * a` to applicable joint limits
   and adjusts the PD targets using the torque-speed envelope at the current
   `qd`. Send the resulting targets to the actuators' position controllers.
   At each subsequent step, compute a new action from fresh measurements to
   close the loop. [Action mapping implementation](../model/rl/actions.py)

The following example computes the first control step for a goal pose.
`model` and `observer` are initialized from the training run as described
above. `goal_state` and `sensed_state` are `RobotState` instances with batch
size 1. `nominal_pose` is a NumPy array in training joint order, and
`action_scale` comes from the target robot's training environment.

```python
from model.rl import ActionMap, DaGetBfmPolicy

policy = DaGetBfmPolicy(model, observer, device="cpu")
action_map = ActionMap(observer.record, nominal_pose, action_scale)
z = model.project_z(policy.backward(observer.state_view(goal_state)))

local, base = observer.policy_step(sensed_state, None, None, None)
history = observer.history_size
local_history = local[:, None].repeat(1, history, 1, 1)
global_history = base[:, None].repeat(1, history, 1)
dynamics, mass = observer.policy_physics(sensed_state)
action = policy.act(local_history, global_history, dynamics, mass, z)
targets, _ = action_map(action.numpy(), sensed_state.q.numpy(), sensed_state.qd.numpy())
```

The deployment runner caches robot structure and static physics memory for
one robot with a fixed batch size, history length, and joint count. On CUDA,
it captures separate graphs for the actor and B paths on their first calls
and replays them on subsequent calls. After loading new weights, call
`policy.refresh()` to rebuild the cache and capture fresh graphs. The 50 Hz
control period is 20 ms. Repository latency measurements cover observation
preparation and model computation. A deployed control loop also includes
sensor and actuator communication.
[Deployment and latency measurements](bfm.md#inference-latency-at-50-hz)

## Running training and reading results

### Check the training pipeline with MuJoCo

From the repository root, install the `sim` extra and prepare the robot URDFs.
The Go1/H1 configuration generates expert data in MuJoCo. This short run
checks rollout collection, updates, logging, and output.
[Installation instructions](../README.md#installation) ·
[Go1/H1 data configuration](../configs/rl/go1_h1_ground.json)

```bash
uv run python scripts/download_urdfs.py --no_meshes
uv run python scripts/train_bfm.py \
  --data_config configs/rl/go1_h1_ground.json --output_dir runs/bfm_smoke \
  --simulator mujoco --device cpu \
  --encoder_size tiny --actor_size tiny --forward_size tiny --backward_size tiny \
  --online_parallel_envs 4 --num_env_steps 32 --num_seed_steps 8 \
  --update_agent_every 8 --num_agent_updates 1 --buffer_size 128 \
  --batch_size 16 --physics_batch_size 4 --log_every 8 --eval_every 0
```

To initialize from physics pretraining, set `--encoder_checkpoint` to a
compatible `from_pretrained` directory. The default training backend is
Isaac Lab. It requires its Python environment, a GPU, and URDFs with collision
assets. The repository documents short MuJoCo runs and Isaac Lab adapter
tests with a mock API. Full Isaac Lab runs and long-run policy performance
remain unverified. The default settings allocate `384_000_000` environment
transitions across `1024` parallel environments, with `10_240` warm-up
transitions and 16 updates per `1024` new transitions.
[Training CLI](../scripts/train_bfm.py) ·
[Isaac Lab setup](bfm.md#first-run-on-a-gpu-machine) ·
[Repository status](../README.md#status)

### Logging, evaluation, and resuming training

| Output or metric | Purpose |
| --- | --- |
| `runs/` under `--output_dir` | TensorBoard records `train/fb_loss`, `train/disc_loss`, `train/critic_loss`, `train/aux_critic_loss`, `train/actor_loss`, `train/physics/*`, and per-robot fall, torque, and power metrics. |
| `checkpoint.pt` | Stores the BFM, physics model, target networks, optimizer states, reward normalizer, current frame count, configuration, and applicable penalty multipliers. |
| `encoder/` and `embodiments.json` | The former stores the updated physics model for `from_pretrained`. The latter lists the training robots and their joint order. |
| `eval/<robot>/*` | Evaluates tracking, goal reaching, and getting up on training motions with mean actions and sensor noise and external pushes disabled. `tracking_mpjpe` and `goal_mpjpe` report the time average of the L2 error across joint positions. `tracking_emd` uses optimal matching between joint-position frames. The trainer uses this distance to give harder clips higher priority in expert sampling and resets. |

Pass `checkpoint.pt` to `--resume_from`. Recreate a compatible encoder from a
checkpoint or the matching encoder size, use the same BFM architecture, and
supply a compatible data configuration. Resuming restores the model,
optimizers, and frame count. The trainer resets the simulator and refills the
replay and latent buffers. The saved `motion_priorities` are for reference.
The trainer starts with default motion priorities and updates them at its
next evaluation. Evaluate cross-robot generalization separately using held-out
data. [Checkpoint and evaluation implementation](../model/rl/trainer.py) ·
[Held-out evaluation](cross_embodiment.md#evaluation)
