# Physics pretraining

[← Back to the README](../README.md)

The seven core tasks and optional auxiliary losses that train the encoder,
their labels, physics masking, the Hugging Face `Trainer`, and data configuration.

## Contents

- [Physics pretraining](#physics-pretraining)
  - [How the encoder learns dynamics without torque labels](#how-the-encoder-learns-dynamics-without-torque-labels)
  - [Where the labels come from](#where-the-labels-come-from)
  - [Shared notation and loss reduction](#shared-notation-and-loss-reduction)
  - [A. Forward kinematics](#a-forward-kinematics)
  - [B. Forward dynamics](#b-forward-dynamics)
  - [C. Inverse dynamics](#c-inverse-dynamics)
  - [R. Contact-constrained response](#r-contact-constrained-response)
  - [R-inv. Inverse response (R⁻¹)](#r-inv-inverse-response)
  - [D. Motor feasibility](#d-motor-feasibility)
  - [E. Action effect](#e-action-effect)
  - [Optional losses and implementation locations](#optional-losses-and-implementation-locations)
  - [Masked physics modeling](#masked-physics-modeling)
  - [Removed: F. Rigid-body dynamics consistency](#removed-f-rigid-body-dynamics-consistency)
- [Training with the Hugging Face Trainer](#training-with-the-hugging-face-trainer)
  - [Watching training in TensorBoard](#watching-training-in-tensorboard)
  - [Data config](#data-config)
  - [Values taken from papers in the shipped configs](#values-taken-from-papers-in-the-shipped-configs)
- [References](#references)
- [Paired FD angular training](#paired-fd-angular-training)
  - [What failed in the earlier FD run](#what-failed-in-the-earlier-fd-run)
  - [Reading FD logs](#reading-fd-logs)
  - [Local validation at checkpoint 40000](#local-validation-at-checkpoint-40000)
  - [Retrain from random weights](#retrain-from-random-weights)
  - [Progress bar and resuming](#progress-bar-and-resuming)

## Physics pretraining

`DaGetForPhysicsPretraining` (`model/pretraining.py`) is a Hugging Face
`PreTrainedModel` ([Transformers](#references), Wolf et al., EMNLP 2020), so
`save_pretrained`, `from_pretrained`, and `push_to_hub` all work. It wraps the GET-Zero
encoder (Patel and Song, ICRA 2025) with seven heads. $N_e$ is the number of valid
joints of a sample's robot. Every per-joint loss is averaged per robot first,
so a 29-DoF humanoid does not outweigh a 4-rotor drone. No task uses an
estimated torque ([why](dynamics.md#why-training-uses-no-estimated-torque)).

| Task | Head input | Target | Loss |
|---|---|---|---|
| **A. Forward kinematics** | $H_i$ | $p_i/L_e$ ($L_e$ = robot size) and $R_i\in SO(3)$ of every joint frame in the base frame | $\frac{1}{N_e}\sum_i[\lambda_p\lVert\hat p_i-p_i\rVert^2+\lambda_R d_{SO(3)}(\hat R_i,R_i)^2]$; `fk_orientation=False` omits orientation |
| **B. Forward dynamics** | $[H_i;E_\tau(\tau_i^{\mathrm{applied}})]$ passed through `mixing_layers` of graph action mixing | $\ddot q_t$; for a floating base also base linear and angular acceleration | $\frac{1}{N_e}\sum_i[(\hat{\ddot q}_i-\ddot q_i)/\sigma_i^a]^2$, plus $\lambda_{\mathrm{base}}$ times normalized base-acceleration MSE |
| **C. Inverse dynamics** | $[H_i;E(\ddot q_i^{\mathrm{desired}},a_{\mathrm{base}}^{\mathrm{desired}})]$ with graph mixing | The applied torque that produced that acceleration (simulated, or measured if enabled) | $\frac{1}{N_e}\sum_i[(P(\hat\tau-\tau))_i/(\tau_i^{\mathrm{cont}}+\varepsilon)]^2$; $P$ removes internal contact forces, $P=I$ without contacts |
| **R. Constrained response** | $[H_i;E(\delta\tau_i/\tau_i^{\mathrm{peak}})]$ with graph mixing | $\delta\ddot q$ and the base acceleration change, $G(q)\,\delta\tau$ with the contacts holding | $\frac{1}{N_e}\sum_i[(\widehat{\delta\ddot q}_i-\delta\ddot q_i)/s_i^R]^2$ plus $\lambda_{\mathrm{base}}$ times normalized base MSE |
| **R⁻¹. Inverse response** | $[H_i;E(\delta\ddot q_i/s_i^R,\delta a_{\mathrm{base}})]$ with graph mixing | $\delta\tau$ | $\frac{1}{N_e}\sum_i[(P(\widehat{\delta\tau}-\delta\tau))_i/\tau_i^{\mathrm{peak}}]^2$ |
| **D. Motor feasibility** | $[H_i;E(a_i^{\mathrm{proposal}})]$ | Peak and continuous feasibility flags; peak torque, continuous torque, power, speed, and joint-position margins | $\lambda_f\operatorname{BCEWithLogits}+\lambda_m\operatorname{Huber}$ |
| **E. Action effect** | $[H_i;E(a_i)]$ with graph mixing | At end-effector frames, in the base frame at $t$: $\Delta p$, $R_{t+1}$, $v_{t+1}$, $\omega_{t+1}$ | $\lambda_p\lVert\widehat{\Delta p}-\Delta p\rVert^2+\lambda_R d_{SO(3)}(\hat R,R)^2+\lambda_v\lVert\hat v-v\rVert^2+\lambda_\omega\lVert\hat\omega-\omega\rVert^2$ |

### How the encoder learns dynamics without torque labels

Joint torques cannot be estimated reliably from recorded motion: on real robots
the estimate is 43–97% off (Unitree Go1, MIPO data) and 47–72% off (ANYmal D, GrandTour
data), mostly from sources no estimator removes ([measurements](dynamics.md#how-accurate-is-it)). Training therefore never estimates a torque. The
encoder still learns each robot's own dynamics from three sources
([details](training.md#physics-pretraining)):

1. **Exact inputs.** `M(q)` (attention bias and `M_ii`), `c`, `g`, friction and
   the rigid-body and actuator features are computed from the model, never
   measured.
2. **The contact-constrained response, on every dataset.** For any recorded
   state, the collator draws a torque change `δτ` and labels it with the exact
   acceleration change `δν̇ = G(q) δτ`,
   `G = [M⁻¹ − M⁻¹Jᵀ(J M⁻¹ Jᵀ)⁻¹J M⁻¹] Sᵀ` with the contacts holding
   ([`constrained_response`](../model/dynamics.py); the constrained dynamics of Featherstone,
   2008, and Udwadia and Kalaba, 1992, see [References](#references)). `G` depends only on the
   configuration, the inertia and which feet are down: not on the applied
   torque, the contact forces or differentiated accelerations. Tasks R and R⁻¹
   learn it in both directions.
3. **Exact torques where they exist.** Simulated sources (synthetic, MuJoCo
   ground) record the applied torque together with the acceleration it produced;
   only they train forward and inverse dynamics with full torques. Torque-sensor
   data is off by default (`measured_torque_weight: 0`).

Kinematic tasks (forward kinematics, action effect, motor feasibility) run on
every dataset as before. During RL, the policy's own rollouts add response,
effect and feasibility labels with the simulator's exact contacts, and a few
label worlds per robot add exact forward and inverse dynamics labels on the
states the policy visits, walking included: torque and acceleration are read at
the start of each control step, so they belong to one instant
([physics replay](bfm.md#physics-losses-during-rl)).

### Where the labels come from

Each sample is one frame and one *action variant* of it. Variant 0 is what was
executed; simulated data adds probe variants (other torques, simulated one step);
other data adds proposal variants (random torques, for task D only). Each variant has
a torque source: `exact` (a simulator's applied torque), `measured` (a torque sensor)
or `none`.

| Data | A | B, C | R, R⁻¹ | D | E |
|---|---|---|---|---|---|
| `synthetic` source (analytic simulation; exact) | ✓ | ✓ executed and probes, weight 1 | ✓ | ✓ commands and probes | ✓ |
| `mujoco` source (ground contact; exact) | ✓ | ✓ executed and probes, weight 1 | ✓ (MuJoCo's contacts) | ✓ | ✓ |
| Recorded data with a torque sensor (`torque_key`) | ✓ | weight `measured_torque_weight` (default 0) | ✓ | ✓ | ✓ |
| Recorded data with commands (`action_key`) | ✓ | — | ✓ | ✓ commands (PD request computed) and proposals | ✓ conditioned on the command |
| Recorded motion only (mocap, retargeted) | ✓ | — | ✓ | ✓ proposals | ✓ unconditioned (next frame from the state) |
| RL rollouts, label worlds ([physics replay](bfm.md#physics-losses-during-rl)) | ✓ | ✓ start-of-step torque and acceleration, weight 1 (MuJoCo; Isaac Lab with explicit actuators) | ✓ (simulator contacts) | ✓ targets and proposals | ✓ conditioned on the target |
| RL rollouts, other worlds or implicit Isaac Lab | ✓ | — | ✓ (simulator contacts) | ✓ targets and proposals | ✓ conditioned on the target |

R and R⁻¹ need to know which feet are down, that they stick, and what holds the
base. No response labels go to frames within `contact_margin_steps` of a contact
change, frames where a foot in contact slides faster than `max_contact_slip`, frames
whose inferred contacts are not confident (`min_contact_confidence`) or leave more than
`max_contact_residual` of the weight unexplained, and floating robots without contacts,
rotors or a recorded support wrench
([details](dynamics.md#assumptions-and-checks),
[contact inference](dynamics.md#which-feet-are-down-inferring-contacts)).

### Shared notation and loss reduction

Each training sample $b$ contains one robot state and one action variant.
$i$ indexes a joint, $J_b$ is the set of its valid joints, and $N_b=|J_b|$.
$H_{b,i}$ is the encoder output. A hat marks a prediction; the unmarked
quantity is its training label. $q$, $\dot q$, and $\ddot q$ are joint
position, velocity, and acceleration. $a$ is a proposed command.
$E(\cdot)$ in the summary table denotes a learned projection of an action
or acceleration input before graph mixing. $SO(3)$ is the set of
three-dimensional rotation matrices.

**Actuator torque or force** means torque in N m for a revolute/continuous
joint, or linear force in N for a prismatic joint. It is distinct from a
position target in rad or m. For position control,
a target $a_i$ requests the PD torque or force
$\tau_i^{\mathrm{request}}=K_{p,i}(a_i-q_i)-K_{d,i}\dot q_i$,
where $K_{p,i}$ and $K_{d,i}$ are the position and velocity gains.
$\tau^{\mathrm{request}}$ is this pre-limit demand, computed from the command;
$\tau^{\mathrm{applied}}$ is the actuator output after its limits and
controller dynamics. The applied value comes only from a simulator or, if
enabled, a torque sensor. Recordings without either have no applied torque, and
nothing estimates one. The requested and applied values can differ when the
actuator saturates.

$\tau^{\mathrm{peak}}$ and $\tau^{\mathrm{cont}}$ are short-term and
sustainable actuator torque or force limits. $L_e$ is the robot's
characteristic length.
$\varepsilon=10^{-6}$ stabilizes torque or force divisions in the data labels;
the pretraining configuration also exposes an epsilon for loss calculations.

For a per-joint loss $\ell_{b,i}$, let $m_{b,i}\in\{0,1\}$ select valid
joint labels and $w_b$ weight confidence in sample $b$. The implemented
reduction averages valid joints first, then nonempty samples:

$$
\bar\ell_b =
 \frac{\sum_i m_{b,i}\ell_{b,i}}{\max(1,\sum_i m_{b,i})},
\qquad
\mathcal A(\ell,m,w)=
 \frac{\sum_{b:\,\sum_i m_{b,i}>0}w_b\bar\ell_b}
 {\sum_{b:\,\sum_i m_{b,i}>0}w_b}.
$$

If no weights are supplied, $w_b=1$; an entirely empty mask or zero total
confidence weight yields zero.
FD and ID use $w_b=1$ for exact simulated torque, $w_b=$ `measured_torque_weight`
(default 0) for torque-sensor data, and $w_b=0$ otherwise. The total objective
is $\mathcal L=\sum_{k}\alpha_k\mathcal L_k$, where $k$ runs over A, B, C, R,
R⁻¹, D and E plus any enabled optional losses below. $\alpha_k$ is the
configured task weight, 1 by default.
Every coefficient denoted $\lambda$ below defaults to 1.

The Euclidean formulas below describe `acceleration_metric="euclidean"`.
For `"mass"`, joint FD and R errors use
$e^T\widetilde M e/N_b$, with the diagonal-normalized mass matrix and masked
rows and columns, instead of mean squared error. The base terms remain MSE.
With `target_normalization="physics"`, acceleration and action-effect scales
come from the robot specification and Froude units rather than trajectory RMS;
the loss reductions stay the same. Rotation distance uses a cosine clamped to
$[-1+10^{-6},1-10^{-6}]$ for stable gradients; identical rotations therefore
have a small positive squared-error floor (approximately $2\times10^{-6}$).

### A. Forward kinematics

**Why this loss exists.** The observation token describes a joint relative
to its parent and includes the current joint state. The label is the joint
frame's pose relative to the root, which requires composing transforms
along the whole kinematic chain. Predicting it tests whether the encoder
combines graph structure and joint configuration. This can help downstream
heads reason about where a foot or hand is. The target is exactly computable
from the URDF and $q$, so this is a geometry supervision task, not new
sensor information; its downstream benefit must be checked by ablation.

**Meaning and target.** This makes $H_i$ encode the pose of its joint
frame. Forward kinematics on the URDF supplies position $p_i^{\mathrm{root}}$
and orientation $R_i\in SO(3)$ in the root frame. The position label
$p_i=p_i^{\mathrm{root}}/L_e$ normalizes robot size. The head predicts
$\hat p_i$ and $\hat R_i$; six output numbers are converted to the rotation
matrix $\hat R_i$ by Gram-Schmidt (the continuous 6D representation of Zhou et al.,
CVPR 2019). $d_{SO(3)}$ is the rotation angle of $\hat R^\top R$ (Lynch and Park, 2017,
Sec. 3.2.3.3).

$$
\ell_i^{\mathrm{FK}}=
 \lambda_p\lVert\hat p_i-p_i\rVert_2^2+
 \mathbf1_{\mathrm{orientation}}\lambda_R
 d_{SO(3)}(\hat R_i,R_i)^2,\qquad
d_{SO(3)}(\hat R,R)=
 \arccos\!\left(\operatorname{clip}
 \frac{\operatorname{tr}(\hat R^\top R)-1}{2}\right).
$$

$\lambda_p$ and $\lambda_R$ weight position and orientation.
$\mathbf1_{\mathrm{orientation}}$ is 0 when the orientation task is disabled,
otherwise 1. The clip keeps the arccos argument in
$[-1+10^{-6},1-10^{-6}]$.
$\mathcal L_{\mathrm{FK}}=\mathcal A(\ell^{\mathrm{FK}},m^{\mathrm{joint}},1)$,
where $m^{\mathrm{joint}}$ selects real, nonpadded joints.

### B. Forward dynamics

**Why this loss exists.** Two robots can receive the same command and
accelerate differently because their masses, inertia, coupling, and
actuator limits differ. Predicting acceleration from the *executed*
torque or force encourages the encoder to retain those physical
differences. Graph mixing matters because the inverse mass matrix couples
the action at one joint to motion at other joints; a floating base can move
as well. The loss may help the shared representation anticipate the
consequences of BFM actions. It trains only where the executed torque is
known: simulated data (and torque-sensor data if enabled). Task R carries the
same physics (how a torque change accelerates the robot) to every other dataset.

**Meaning and target.** This teaches how applied torque or force accelerates
the joints and, for floating robots, the base. The head receives $H_i$ and
$u_i=\operatorname{clip}(\tau_i^{\mathrm{applied}}/
(\tau_i^{\mathrm{peak}}+\varepsilon),-c,c)$, where $c=5$ is the
FD torque or force input clip. Graph mixing shares actuator commands between
joints. It predicts
$\hat y_i$ for label $y_i=\ddot q_i/\sigma_i^a$; $\sigma_i^a$ is that
robot's per-joint acceleration RMS with a positive floor.

$$
\mathcal L_{\mathrm{FD}}=
 \mathcal A((\hat y_i-y_i)^2,m^{\mathrm{FD}},w)
 +\lambda_{\mathrm{base}}\frac{1}{|B_{\mathrm{base}}|}
 \sum_{b\in B_{\mathrm{base}}}\frac{1}{6}
 \sum_{r=1}^{6}(\hat y^{\mathrm{base}}_{b,r}
                 -y^{\mathrm{base}}_{b,r})^2.
$$

$r$ indexes the three linear and three angular base-acceleration components.
$y^{\mathrm{base}}$ is each component divided by its robot-level RMS;
$\hat y^{\mathrm{base}}$ is the pooled-head prediction.
$B_{\mathrm{base}}$ contains rows with known base acceleration and eligible
applied torque or force; the second term is omitted when this set is empty.
$\lambda_{\mathrm{base}}$ controls its weight. $m^{\mathrm{FD}}$ selects
actuated joints of variants whose torque source has a positive weight $w_b$.

This is the `fd_base_loss="mse"` objective. The current local paired profile
replaces its base-angular term with the
[paired angular objective](#paired-fd-angular-training), retaining the joint and
base-linear definitions. Original angular MSE remains available for evaluation.

**Diagnose FD label scales and observability.** FD combines normalized joint
acceleration error with a separate six-dimensional base-acceleration MSE. The
base linear and angular contributions each use the denominator six; the joint
mass-metric option does not change this base loss. Large instantaneous contact
or joint-limit accelerations can remain large after the Froude scale `g / L`.
Effect's integrated next-state labels and FD's instantaneous acceleration labels
are different objectives. Replacing FD acceleration with a control-period
average while keeping instantaneous torque/ID targets would change that contract.

Use the complete validation label audit without starting training:

```bash
uv run python scripts/diagnose_fd.py \
  configs/pretraining/local_poc_large_effect_v2.json \
  --output runs/diagnostics/fd \
  --rollouts .cache/physics_data/effect-v2-poc.rollouts
```

It writes `fd_audit.json` and record/source CSVs for a **zero predictor**, not
trained-model errors. The overall result preserves original evaluation batches,
including zero components for batches without eligible torque labels. Group
tables average eligible variants within the specified source. These different
denominators matter when comparing training and evaluation curves: training
mixes sources, whereas evaluation can have many entirely unlabeled batches.
Only exact torque labels and explicitly enabled measured torque labels count.

`scripts/fd_counterfactual.py` constructs controlled MuJoCo snapshots with a
fixed joint/base twist and torque but different known external wrench or base
height relative to the floor. It compares every explicit encoder/FD input tensor
and, optionally, a frozen model's predictions. The current observation/physics
features do not directly include external wrench, absolute height above the
floor, or ground-contact parameters. The raw trajectory's
`base_external_wrench` is used in label processing, not supplied as FD input.
Consequently different contexts can require different FD targets at identical
model inputs. Histories can help infer context; this snapshot construction does
not quantify the irreducible error over physically consistent full trajectories.

For the coordinate check, `mj_objectAcceleration` must use `mjOBJ_XBODY` to
express angular acceleration in the regular base frame. `mjOBJ_BODY` uses the
principal-inertia frame. Call `mj_rnePostConstraint` first so the object API has
constraint-inclusive accelerations; see the
[MuJoCo API reference](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html).

**Observed FD conditioning.** The v3 profile
`configs/pretraining/local_poc_large_fd_context_v3.json` introduced observed FD
context. The current [v4 scratch profile](#retrain-from-random-weights) reuses
its data JSON and observed context. `fd_context_mode="observed"` adds a separate
FD-only correction to joint
embeddings before FD interface/residual readouts. The encoder, observation token
width, and other task readouts keep their input contract, so the contact head
cannot read its current contact target through this branch. Legacy checkpoints
use `fd_context_mode="none"`; the launcher rejects cross-mode resume/init rather
than silently introducing or omitting context weights.

The data option `fd_context=true` emits `fd_context [B, J, 24]`. Its first seven
fields are current base-origin force divided by `mg`, moment divided by `mgL`,
and wrench availability. The other seventeen fields are signed foot-ground gap,
gap availability, observed contact and availability, ground friction and
availability, base-frame ground normal and availability, collision radius,
foot length/width, sole offset, and geometry availability. Distances are divided
by `L`. Missing values are zero with availability zero; observed zero force has
availability one. Neither acceleration labels nor probe next states are inputs.

Prepare the small context overlay without recalculating physics labels:

```bash
uv run python scripts/prepare_fd_context.py \
  configs/pretraining/local_poc_large_fd_context_v3.json \
  --source-cache .cache/physics_data/effect-v2-poc \
  --rollouts .cache/physics_data/effect-v2-poc.rollouts
```

This preserves all selected raw IDs, labels, and train/eval partitions. The
context cache depends on the effect-v2 overlay and its original base cache;
retain both. If you move the base cache, keep its directory name and set the
training JSON's `cache_dir` to its new parent directory. For prepared caches,
each overlay first tries the same directory name under `cache_dir`, then its
recorded base path, then beside the overlay. This also supports moving an entire
overlay chain together without rewriting its metadata.
Legacy replay files did not store randomized ground friction, so
the upgrade marks it unknown. New ground simulations record the actual friction
and geometry. The new training output is
`runs/pretraining_large_selected_poc_fd_context_v3`, separate from earlier runs.

Observed mode logs `train/loss_fd_joint`, `train/loss_fd_base_linear`, and
`train/loss_fd_base_angular` (and their `eval/` equivalents), whose sum is the
original raw FD loss. In MSE mode this equals the optimization loss; paired mode
logs that raw sum as `loss_fd_raw` and optimizes a different angular objective
([metric definitions](#reading-fd-logs)). It also logs `fd_joint_label_count`,
`fd_base_label_count`,
`fd_total_variant_count`, their valid fractions, and known-wrench/geometry/contact
fractions. Counts are per-process totals over the logging interval. The
`fd_joint_valid_loss`, `fd_base_linear_valid_loss`, `fd_base_angular_valid_loss`,
and `fd_valid_loss` metrics aggregate sufficient statistics over eligible labels
instead of diluting losses with empty-label batches. These diagnostics do not
change task weights, normalization, precision, or the training loss. In
particular the base components remain divided by six and retain their configured
base coefficient; large instantaneous-acceleration loss need not become small
solely because its inputs are now more informative.

Compare a saved model with a zero predictor on the same held-out FD labels:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  uv run python scripts/diagnose_fd_model.py \
  configs/pretraining/local_poc_large_fd_context_v3.json \
  runs/pretraining_large_selected_poc_fd_context_v3/checkpoint-10000 \
  --output runs/diagnostics/fd_model_checkpoint_10000
```

The diagnostic uses CPU inference and the existing `prepared_cache`. By default,
it evaluates every validation state with eligible base-acceleration supervision.
`source.csv` separates executed and probe variants for each source, comparing
base-angular model error with zero-prediction error on identical labels. Both
losses retain the configured base coefficient and denominator six. Their ratio
is the ratio of group error sums; values below one beat zero prediction.
Physical angular RMSE averages three components and is reported in rad/s².
`frames.csv` retains individual errors and episode/frame/variant identities;
`selection.json` records coverage. These eligible-variant averages differ from
Trainer's averages of original batches, which include unlabeled batches.

Use `--frames-per-record N` for reproducible uniform sampling within eligible
records; zero, the default, selects all eligible frames. Specification noise
remains enabled as configured, while evaluation disables physics-token masking.
`--wait-seconds N` can wait for the exact requested checkpoint without changing
the running training process. No benchmark checkpoint is substituted if that
checkpoint is unavailable.

### C. Inverse dynamics

**Why this loss exists.** Forward dynamics asks what motion follows an
applied torque or force; inverse dynamics asks what torque or force a
desired motion would require. This gives a capability-oriented signal:
the same acceleration may be easy for one robot and near an actuator
limit for another. It can discourage a representation that explains
motion without encoding how costly the motion is to produce. With several
feet down, different contact forces explain the same motion, so only the
motion-determined part of the torque is supervised.

**Meaning and target.** This teaches the torque or force required for a desired
acceleration. The head receives $H_i$, desired $\ddot q_i/\sigma_i^a$,
and six normalized desired base-acceleration values. Its prediction
$\hat z_i$ and label $z_i$ are torque or force values normalized by the
continuous limit:

$$
z_i=\frac{\tau_i^{\mathrm{required}}}
         {\tau_i^{\mathrm{cont}}+\varepsilon},\qquad
e_i=\frac{
 [P((\hat z-z)\odot(\tau^{\mathrm{cont}}+\varepsilon))]_i}
 {\tau_i^{\mathrm{cont}}+\varepsilon},\qquad
\mathcal L_{\mathrm{ID}}=\mathcal A(e_i^2,m^{\mathrm{ID}},w).
$$

$\tau^{\mathrm{required}}$ is the applied torque of the variant, which produced
its acceleration. $\odot$ denotes elementwise multiplication. $P$ is the
motion-determined torque projector of the frame's contact set
(`determinate_torque_projector`); $P=I$ without contacts. A simulator's
contact solver picks one of many internal-force distributions, which the state
does not reveal, so even exact simulated torques are only supervised on
$P\tau$. $m^{\mathrm{ID}}$ selects the same samples as $m^{\mathrm{FD}}$, except
frames whose *detected* contacts fail the `max_contact_residual` check, because $P$
needs the right contact set.

### R. Contact-constrained response

**Why this loss exists.** Tasks B and C need the applied torque, which most
recorded data lacks and which cannot be estimated reliably. The response to a
torque *change* needs no torque at all: at any state,
$\delta\dot\nu=G(q)\,\delta\tau$ with
$G=[M^{-1}-M^{-1}J^\top(JM^{-1}J^\top)^{-1}JM^{-1}]S^\top$, where $J$ is the
Jacobian of the contacts that hold
([derivation](dynamics.md#the-contact-constrained-response); constrained rigid-body
dynamics, Featherstone 2008). $G$ is each robot's
own constrained inverse inertia: how hard each joint is to accelerate, how the
joints and the base couple, and how the feet on the ground change that. It depends
on $q$, the inertia (with rotor inertia) and the contact set only, so it is an
exact label for every frame of every dataset, including motion-capture data.

**Meaning and target.** `process_episode` stores $G$ (`response_operator`,
$[6+J]\times J$) per frame. The collator draws, for every sample, a torque change
$\delta\tau_i=\pm f_i\,\tau_i^{\mathrm{peak}}$ with $f_i$ log-uniform in
`response_range` (default $[0.02,1]$), random sign, zero on passive joints. The
head receives $\delta\tau_i/\tau_i^{\mathrm{peak}}$, mixes it over the graph, and
predicts $\hat y_i$ for $y_i=\delta\ddot q_i/s_i^R$, plus the six base rows from
the pooled tokens for floating robots:

$$
\mathcal L_{\mathrm R}=
 \mathcal A((\hat y_i-y_i)^2,m^{\mathrm R},1)
 +\lambda_{\mathrm{base}}\frac{1}{|B_{\mathrm R}|}
 \sum_{b\in B_{\mathrm R}}\frac16\sum_{r=1}^{6}
 (\hat y^{\mathrm{base}}_{b,r}-y^{\mathrm{base}}_{b,r})^2 .
$$

$s^R_r=\operatorname{RMS}_t\sqrt{\sum_k G_{rk}^2(\tau_k^{\mathrm{peak}})^2}$ over the
robot's valid frames is the typical acceleration change from a full-peak change
on every joint (floored at 1% of the largest joint value and at $10^{-3}$; base rows
at $10^{-2}$). $m^{\mathrm R}$ selects the valid joints of frames with response
labels (see [above](#where-the-labels-come-from)); $B_{\mathrm R}$ those of
floating robots.

### R-inv. Inverse response

**Why this loss exists.** The mirror of C for torque changes: which torque change
produces a desired change of motion. It ties accelerations back to each actuator's
scale. Torque changes that only press the feet together leave the motion
unchanged ($G(I-P)=0$), so only $P\delta\tau$ is recoverable.

**Meaning and target.** The head receives $\delta\ddot q_i/s^R_i$ and the six
normalized base rows (broadcast to every joint), mixes them over the graph, and
predicts $\hat z_i$ for $z_i=\delta\tau_i/\tau_i^{\mathrm{peak}}$:

$$
e_i=\frac{[P((\hat z-z)\odot\tau^{\mathrm{peak}})]_i}{\tau_i^{\mathrm{peak}}},\qquad
\mathcal L_{\mathrm R^{-1}}=\mathcal A(e_i^2,m^{\mathrm{R^{-1}}},1),
$$

with $m^{\mathrm{R^{-1}}}$ the actuated joints of frames with response labels.

### D. Motor feasibility

**Why this loss exists.** A position target inside the joint-angle limits
can still demand more torque or force than the motor can produce.
Feasibility labels connect a proposed command to the actuator's
short-term and sustainable limits. The continuous flag separates a
command that is briefly executable from one that can be sustained.
This is relevant to BFM's angle-target actions; the runtime limit itself is
enforced by the action map ([actuator torque limits](bfm.md#actuator-torque-limits)).
Its input already contains the requested torque or force calculated from the
command and gains; a low motor loss alone therefore does **not** prove that the
encoder or actor independently learned to use $K_p$ and $K_d$.

**Which proposals.** Recorded commands and simulated probes, and, for data
without probes, `proposal_variants` (default 2) random torque proposals per frame
(log-uniform 2–200% of peak, random sign). All labels are computed from the
proposal, the state and the actuator limits, so they are exact. A recorded frame
with neither a command nor a known torque has no executed proposal; its variant 0
is skipped by this head.

**Meaning and target.** Given $H_i$ and a proposed action, predict whether
the actuator can execute it. The three action features are requested torque
or force divided by its peak limit, normalized position target, and target
velocity divided by the speed limit. Unused command types have zero in the
corresponding slot.
For position control, $\tau_i^{\mathrm{request}}=
K_{p,i}(a_i-q_i)-K_{d,i}\dot q_i$. The labels are two feasibility flags
and five margins:

| Command mode | Requested torque or force |
|---|---|
| Torque | $a_i$ |
| Position | $K_{p,i}(a_i-q_i)-K_{d,i}\dot q_i$ |
| Velocity | $K_{d,i}(a_i-\dot q_i)$ |
| Thrust rotor | $K_{d,i}(a_i-\dot q_i)+k_{m,i}a_i\lvert a_i\rvert$ |
| Passive | $0$ |

Here $K_{p,i}$ and $K_{d,i}$ are position and velocity gains, and
$k_{m,i}$ is the rotor drag coefficient. The dataset's action type
chooses the mode, except passive and thrust joints retain their own
mode. The requested torque or force is calculated before actuator limiting.

$$
\begin{aligned}
m_i^{\mathrm{peak}}&=1-
 \frac{|\tau_i^{\mathrm{request}}|}
 {\tau_i^{\max}(\dot q_i)+\varepsilon},&
m_i^{\mathrm{cont}}&=1-
 \frac{|\tau_i^{\mathrm{request}}|}
 {\tau_i^{\mathrm{cont}}+\varepsilon},\\
m_i^{\mathrm{power}}&=1-
 \frac{|\tau_i^{\mathrm{request}}\dot q_i|}
 {P_i^{\max}+\varepsilon},&
m_i^{\mathrm{speed}}&=1-
 \frac{|\dot q_i|}{\omega_i^{\max}+\varepsilon},\\
m_i^{\mathrm{position}}&=
 \frac{\min(q_i-q_i^{\min},q_i^{\max}-q_i)}
 {(q_i^{\max}-q_i^{\min})/2}.
\end{aligned}
$$

Here $\tau_i^{\max}(\dot q_i)=
\min(\tau_i^{\mathrm{peak}},P_i^{\max}/|\dot q_i|)$ up to speed
$\omega_i^{\max}$, and zero above it; division at zero speed is stabilized.
$P_i^{\max}$ is motor power, $\omega_i^{\max}$ its speed limit, and
$q_i^{\min},q_i^{\max}$ joint position limits. Each margin is clipped to
$[-3,1]$. The position margin is undefined for continuous joints.
The peak flag is 1 when peak, power, speed, and any defined position
margins are nonnegative; the continuous flag additionally requires the
continuous margin to be nonnegative.

$$
f_i^{\mathrm{peak}}
=\mathbf1[m_i^{\mathrm{peak}}\ge0]\,
 \mathbf1[m_i^{\mathrm{power}}\ge0]\,
 \mathbf1[m_i^{\mathrm{speed}}\ge0]\,
 \mathbf1[\text{position margin undefined or }m_i^{\mathrm{position}}\ge0],
\qquad
f_i^{\mathrm{cont}}
=f_i^{\mathrm{peak}}\mathbf1[m_i^{\mathrm{cont}}\ge0].
$$

$$
\ell_i^{\mathrm{motor}}=
 \lambda_f\frac{1}{2}\sum_{r=1}^{2}
 \operatorname{BCEWithLogits}(\hat f_{i,r},f_{i,r})
 +\lambda_m
 \frac{\sum_{k=1}^{5}v_{i,k}
 \operatorname{Huber}_{\delta}(\hat m_{i,k}-m_{i,k})}
 {\max(1,\sum_{k=1}^{5}v_{i,k})},\quad
\mathcal L_{\mathrm{motor}}=
 \mathcal A(\ell^{\mathrm{motor}},m^{\mathrm{actuated}},1).
$$

$f_{i,r}$ is a binary label and $\hat f_{i,r}$ its predicted logit;
$m_{i,k}$ is a target margin, $\hat m_{i,k}$ a prediction, and
$v_{i,k}$ says whether that margin is defined. $\delta$ is the Huber
transition point. $\lambda_f,\lambda_m$ weight flags and margins.
$m^{\mathrm{actuated}}$ excludes passive and padded joints.
For logit $x$ and binary label $y$, the binary cross-entropy term is
$\operatorname{BCEWithLogits}(x,y)=\log(1+e^x)-yx$.
For residual $r$, the Huber term (Huber, 1964) is $r^2/2$ when $|r|\le\delta$, and
$\delta(|r|-\delta/2)$ otherwise. Both are the PyTorch losses
(`binary_cross_entropy_with_logits`, `huber_loss`; Paszke et al., NeurIPS 2019).
Power, speed, and mode remain in the actuator spec for label generation,
although they are not encoder actuator features. This loss predicts
feasibility but does not enforce a runtime action constraint.

### E. Action effect

**Why this loss exists.** The task-level consequence of a joint action is
often a foot, hand, or rotor moving in space, not simply a value of
$\ddot q_i$. This head connects an action to the next end-effector pose
and velocity across the robot's kinematic chain, including known base
motion. It can make the shared embedding useful for goal-reaching and
motion-tracking prompts that refer to body motion. Unlike the analytic FK
label at one instant, this target requires a transition or a simulated
one-step action probe. Its quality depends on the recorded action,
next-state alignment, and contact modelling.

**Meaning and target.** Predict an action's next-step effect at selected
end-effector frames. $\Delta p_i=p_{i,t+1}-p_{i,t}$ is displacement;
$R_{i,t+1}$, $v_{i,t+1}$, and $\omega_{i,t+1}$ are next orientation,
linear velocity, and angular velocity. All are expressed in the base
frame at time $t$, including known base motion. Displacement and linear
velocity are first divided by $L_e$. With `target_normalization="data_rms"`,
the three vector targets are then divided by their respective robot-level
RMS. With `target_normalization="physics"`, the additional displacement
scale is $\Delta t\sqrt{g/L_e}$ and the linear/angular velocity scale is
$\sqrt{g/L_e}$. In this equation the symbols mean those normalized labels
and predictions:

$$
\ell_i^{\mathrm{effect}}=
 \lambda_{\Delta p}\lVert\widehat{\Delta p}_i-\Delta p_i\rVert_2^2
 +\lambda_R d_{SO(3)}(\hat R_i,R_i)^2
 +\lambda_v\lVert\hat v_i-v_i\rVert_2^2
 +\lambda_\omega\lVert\hat\omega_i-\omega_i\rVert_2^2,\qquad
\mathcal L_{\mathrm{effect}}=
 \mathcal A(\ell^{\mathrm{effect}},m^{\mathrm{effect}},1).
$$

The four $\lambda$ values weight displacement, rotation, linear velocity,
and angular velocity. $m^{\mathrm{effect}}$ selects configured end-effectors
with a valid next state. The last executed frame has no recorded transition;
an independently simulated probe can still have a valid rollout at that frame.
The head receives the same action features as D and mixes them across joints.
When a recording has no command and no known torque, the action features are
zero (as at the first frame of an episode) and the head predicts the next frame
from the state and its history alone; the target is still exact kinematics.

**Diagnose effect errors.** Use a frozen checkpoint to compare all four
components by configured record, source-name prefix, family, and executed/probe
variant. This analysis uses CPU by default and does not change training:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  CUDA_VISIBLE_DEVICES='' uv run python scripts/diagnose_effect.py \
  configs/pretraining/local_poc_large.json /path/to/checkpoint-110000 \
  --output runs/diagnostics/effect --frames-per-record 24
```

The output includes `summary.json`, per-frame errors in `frames.csv`, and
`record.csv`, `source.csv`, `family.csv`, `variant.csv`, and `overall.csv`.
Sampling is uniform within each validation record, with inverse-probability
weights and a fixed seed. Overall metrics average variants within frames so
sources with more probes do not get extra frame weight. This approximates
Trainer's average of homogeneous evaluation batch means; it does not reproduce
mixed-batch and invalid-mask reductions exactly. Increase the frame limit or
use `--sources g1_ground --frames-per-record 100000` to inspect an entire small
source. The analysis currently requires grouped action variants and reports
the validation records actually present, not all training embodiments.

The stationary baseline holds current orientation with zero displacement and
zero velocities. Persistence holds current orientation and displacement while
preserving current velocities. Constant twist additionally integrates current
linear and angular velocity. Baselines use only current state, including known
base twist, and the checkpoint's loss coefficients and configured target
normalization. The model's diagnostic effect path is checked against its full
evaluation forward pass on the first batch.

Older caches used instantaneous-acceleration extrapolation,
`qd_next = qd + dt * qdd`, for simulated probe effects. Ground probes now fork
the integration state into a separate motor model and step through the full
control period with contact dynamics and speed/power/peak-torque limits.
The executed trajectory is not advanced by these forks. Instantaneous probe
accelerations still supervise FD/ID; recorded rollout next states supervise
effect. Probes without recorded rollout states no longer fabricate effect
labels; their FD/ID/motor supervision remains available. The cache version is
9, so older standalone caches are not silently reused by new configurations.

The repaired local profile is `configs/pretraining/local_poc_large_effect_v2.json`.
It retains the original batch size, precision, optimizer settings, schedules,
and PoC splits, with `effect_prediction_mode="residual"`. This mode predicts
corrections around the causal constant-twist baseline, composing orientation
residuals as rotations. The final output layer starts with zero vector residuals
and identity rotation, so initial predictions equal that baseline. Legacy
checkpoints retain `absolute` mode; their output weights are never silently
reinterpreted as residuals. Restart the repaired profile from scratch rather
than resuming the old optimizer. Residual mode also logs the four internally
weighted components as `train/loss_effect_position`,
`train/loss_effect_rotation`, `train/loss_effect_linear_velocity`, and
`train/loss_effect_angular_velocity`, with corresponding `eval/` tags. These
components sum to effect loss and are not added to total loss a second time.

Select this historical effect-v2 profile with
`PRETRAIN_CONFIG=configs/pretraining/local_poc_large_effect_v2.json`;
the launcher now defaults to the [v4 scratch profile](#retrain-from-random-weights).
The effect-v2 output directory is
`runs/pretraining_large_selected_poc_effect_v2`, so automatic resume does not
pick up old checkpoints. The dedicated data JSON uses `prepared_cache` to
open a fingerprint-checked offline column overlay. Prepare it with:

```bash
uv run python scripts/repair_effect_cache.py \
  configs/pretraining/local_poc_large_effect_v2.json \
  --source-cache /path/to/original/selected-only-cache --workers 2
```

This command replays represented simulated sources using their original seeds,
verifies unchanged executed states, and updates selected probe labels and
current-state references. It reuses recorded-data sources and does not
reprocess all sources. It preserves episode IDs and train/eval membership,
checkpoints progress, and publishes the new cache atomically. The original
cache is read-only and **must remain available**: the overlay stores changed
columns rather than duplicating the full dataset. This local profile's cache
and output live inside the WSL workspace. For another host, prepare a local
cache/profile instead of copying an overlay without its base data.

The bounded `scripts/validate_effect_repair.py` check freezes an existing
encoder and fits only effect parameters on two original training episodes,
evaluating on two original evaluation episodes. It checks learnability but
cannot establish full-pretraining convergence or unseen-embodiment
generalization. Inspect its full learning curve; repeated fitting on this
small diagnostic set can overfit.

### Optional losses and implementation locations

All task losses are assembled in `DaGetForPhysicsPretraining.forward` in
[`model/pretraining.py`](../model/pretraining.py). The encoder, heads, targets,
and logging have separate responsibilities:

| Loss | Prediction and reduction | Labels and eligibility |
|---|---|---|
| `fk` | `fk_head`; XYZ squared-error sum plus squared SO(3) distance; `masked_joint_mean` | `process_episode` in `model/training/episodes.py`; all valid joints |
| `fd` | Interface and/or `fd_mixer`, `fd_head`, `fd_base_head`; `_acceleration_loss` plus base MSE | `PhysicsDataCollator` in `model/training/dataset.py`; positive torque-label weight, actuated joints; separate base mask |
| `id` | Interface and/or `id_mixer`, `id_head`; torque error projected in physical units before normalization | Same collator; torque-label weight and trusted contacts |
| `response` | Interface and/or `response_mixer`, `response_head`, `response_base_head`; `_acceleration_loss` plus base MSE | Collator draws a fresh torque change and multiplies by the cached analytic response operator; trusted support/contact frames |
| `inverse_response` | Interface and/or `inverse_response_mixer`, `inverse_response_head`; projected peak-normalized torque error | Same fresh torque change; actuated joints in valid response frames |
| `motor` | `motor_head`; mean BCE over two flags plus Huber averaged over defined margins | `process_episode` motor labels, normalized/masked by the collator; actuated joints with valid proposals |
| `effect` | `effect_head`; position, rotation, linear and angular velocity errors | `process_episode` next-frame kinematics; selected end-effectors and valid transitions |
| `operator`, `consistency` | `_operator_losses`; relative Frobenius errors | Cached `response_operator`, valid response frames |
| `effect_rollout` | `_effect_rollout`; differentiable integration and analytic FK | Known-torque transitions, `effect_mask`, and `structure.graphs` |
| `contact` | `contact_head`; joint-masked BCE with logits | `_contact_labels` maps trusted per-link contact flags to owning joints |
| `centroidal` | `centroidal_head` on the pooled embedding; masked component MSE | `model/centroidal.py`, cached episode targets and collator group masks |
| `sysid` | `sysid_head`; component-masked MSE, then joint/sample reduction | Collator `_spec_noise`; valid perturbed specification fields |
| `mask` | `mask_heads`; scaled-feature reconstruction at masked joints | `_physics_token_mask` and `_mask_targets`; details below |

`PhysicsPretrainingTrainer.compute_loss` in
[`model/training/trainer.py`](../model/training/trainer.py) forwards the model's
weighted sum to the optimizer. It records detached, unweighted components as
`loss_<name>` and `eval_loss_<name>`. A missing/disabled head contributes no
component. The mask component is intentionally absent during evaluation.

**Structured interface.** `head_type="linear"` predicts a generalized response
operator $\hat G$, inverse $\hat K$, and drift $\hat f$ from the embeddings.
FD, ID, R and R⁻¹ use these readouts in `interface_units`;
`"linear_residual"` adds the graph mixer predictions as residuals.
With valid response labels, two further losses apply, where $V$ selects valid
base/joint rows and joint columns and $\widetilde G$ is the analytic response
operator converted to the same units:

$$
L_{\mathrm{operator},b}=
\frac{\|V_b\odot(\hat G_b-\widetilde G_b)\|_F^2}
{\max(\varepsilon,\|V_b\odot\widetilde G_b\|_F^2)},\qquad
L_{\mathrm{consistency},b}=
\frac{\|V_b\odot(\hat G_b\hat K_b\hat G_b-\hat G_b)\|_F^2}
{\max(\varepsilon,\|V_b\odot\hat G_b\|_F^2)}.
$$

Each is averaged over states with any valid response label. They return zero
when there are no eligible states. These losses are independent of the outer
`operator_weight` and `consistency_weight`, which multiply them in the total.

**Rollout effect.** `effect_mode="rollout"` requires an interface and adds
`effect_rollout`; it retains the direct `effect` loss. The interface predicts
acceleration, integrates $\dot q'=\dot q+\Delta t\hat{\ddot q}$,
$q'=q+\Delta t\dot q'$, and evaluates analytic FK, including predicted base
motion for floating robots. This loss averages normalized displacement error
plus squared rotation distance over joints selected by `effect_mask`, then
eligible known-torque variants. Despite evaluating FK for every joint, the
loss supervises selected end-effectors only. It does not include the direct
effect head's velocity terms or its internal lambda coefficients.

**Contact and centroidal heads.** `contact_head=true` enables BCE at joints
whose trusted contact labels are known, using the same per-joint/sample
reduction as the core tasks. `centroidal_head=true` predicts 21 dimensionless
quantities: CoM (3), linear/angular momentum (6), symmetric composite inertia
(6), and momentum rates (6). Geometry, momentum, and rate groups have separate
availability masks. Squared error is averaged over available components per
state, then over the entire batch; a state with no available components
contributes zero in this particular reduction.

**System identification.** `sysid_head=true` enables prediction of four
$\log(\mathrm{true}/\mathrm{given})$ specification factors: mass/inertia,
peak effort, continuous effort, and armature. Labels are created online by the
collator's `spec_noise`; only configured noise fields with valid nonzero
specifications are supervised. Component MSE is averaged within each joint,
then valid joints and states. Enabling the head without `spec_noise` creates
no sysid labels and hence no `sysid` component.

### Masked physics modeling

`physics_mask_ratio` enables an auxiliary reconstruction objective in the
pretraining model. It operates online on every training forward pass;
preprocessing stores the original physics features, not randomly masked data.
For example, `"physics_mask_ratio": 0.15` in the pretraining JSON selects each
valid joint independently with probability 0.15 in each of two groups:
`rigid_body` and `actuator`. The training entry point also enables the encoder's
`physics_masking` parameters. Python callers must enable both explicitly.

`_physics_token_mask` samples each group independently and excludes padding.
If all valid tokens of a group were selected for one robot, its first valid
joint is left visible. A single-joint robot is therefore never masked. The
root token, dynamics tokens, observations, and mass-matrix bias remain visible.
This is partial physics-memory masking, not removal of all information about
a joint. `joint_features="cross_embodiment"` can repeat masked attributes in
the observation tokens; use `"da_get_zero"` for the intended setup.

In `DaGetEncoder.build_physics_memory` in
[`model/modeling_da_get.py`](../model/modeling_da_get.py), selected physics
token embeddings are replaced by a learned group-specific mask embedding
before attention keys and values are projected. Tokens remain in attention;
their raw features are not replaced with zero. Linear `mask_heads` then
reconstruct each selected joint's physics features from its encoder embedding.
`_mask_targets` uses the same `PhysicsTokenizer.scaled` transformation as the
encoder: optionally divide by dimensionless units, then use
$\operatorname{asinh}(x/s)$ for components with positive schema scale $s$;
components with scale zero remain linear.

For group $g$ with $D_g$ features and sampled mask $m^g$:

$$
\ell^g_{b,i}=\frac{1}{D_g}\sum_d
(\hat x^g_{b,i,d}-\operatorname{scaled}(x^g_{b,i,d}))^2,
\qquad L_{\mathrm{mask}}=
\frac{1}{|\mathcal G'|}\sum_{g\in\mathcal G'}
\mathcal A(\ell^g,m^g,1).
$$

$\mathcal G'$ contains only groups with at least one masked token in the
batch. Each group averages masked joints per robot first, then robots with a
nonempty mask. `mask_weight` multiplies this loss in the total. No `mask`
component is emitted when nothing is selected. Masking is disabled under
`model.eval()` and at inference, so there is no `eval_loss_mask`. It does not
require a new preprocessed cache when only the ratio or weight changes.
Set `physics_mask_ratio=0` to disable masking itself; setting only
`mask_weight=0` removes the reconstruction term but still masks physics memory
for the other tasks.

The regression tests independently reconstruct the seven core task formulas
in `test_seven_losses_match_documented_formulas` (`tests/test_pretraining.py`).
`test_optional_losses_and_mask_reconstruction_formulas` and
`test_rollout_effect_matches_constant_velocity_kinematics`
(`tests/test_zero_shot.py`) check the seven optional losses, base terms,
mask-token gradients, and evaluation behavior. These are numerical checks on
small fixtures, not evidence of convergence on the full training collection.

### Removed: F. Rigid-body dynamics consistency

Task F checked whether B's predicted acceleration satisfied the fixed-base
equation of motion with the applied torque. It needed the applied torque, it
duplicated B wherever that torque is exact, and it could not handle contacts.
It was removed together with the torque estimates. A config with
`loss_weights={"rbd": ...}` is rejected with an explanation.

Weights: `--fk_weight`, `--fd_weight`, `--id_weight`, `--response_weight`,
`--inverse_response_weight`, `--motor_weight`, `--effect_weight`, plus the
`lambda_*` fields of `DaGetPhysicsPretrainingConfig` (including
`lambda_base_acceleration`, which also weights the base rows of R).

## Training with the Hugging Face Trainer

```bash
uv run python scripts/download_urdfs.py

# 1. Synthetic Go1, H1, and G1, each with fixed-base and floating-base episodes
uv run python scripts/train_physics_da_get.py \
    --data_config configs/data/synthetic_unitree.json \
    --output_dir runs/synthetic --max_steps 2000 \
    --per_device_train_batch_size 64 --learning_rate 5e-4 --warmup_steps 100

# 2. Real floating-base humanoid data (Unitree G1 whole-body teleoperation) + synthetic G1
uv run python scripts/train_physics_da_get.py \
    --data_config configs/data/g1_wbt_floating.json --output_dir runs/g1_wbt

# 3. Multirotor flight (synthetic quadrotor with randomized size and mass)
uv run python scripts/train_physics_da_get.py \
    --data_config configs/data/quadrotor_flight.json --output_dir runs/quadrotor
```

Several data configs can be merged into one by listing all their sources, for
example to pretrain on legged, humanoid, and flying robots together. Every
`TrainingArguments` flag works, including multi-GPU runs through
`accelerate launch` ([Accelerate](#references)). The script adds model flags:
- `--preset tiny|small|medium|large|da_get_zero`, plus width, depth, and head overrides;
- `--physics_cross_attention false` for an ablation;
- `--physics_layers 0,2`, `--mass_encoding`, `--mixing_layers`;
- `--fk_orientation false`, and the task weights.

**Gradient accumulation.** `--gradient_accumulation_steps k` (a `TrainingArguments`
flag) steps the optimizer once every k batches of `--per_device_train_batch_size`, so an
update sees k times more samples with the memory of one batch. The batch has no `labels`
key, so the Trainer divides each batch's loss by k and the gradient is the mean over the
k batches (checked with one SGD step in `tests/test_pretraining.py`). Each task loss is a
mean over the samples of its batch that have the task's labels (zero when none has), so
this mean equals the loss of one batch k times larger only when every batch has as many
labeled samples for each task.

The Trainer logs `loss_fk`, `loss_fd`, `loss_id`, `loss_response`,
`loss_inverse_response`, `loss_motor`, `loss_effect`, and the matching
`eval_loss_*` next to the total loss. A batch without a task's labels (for
example a recorded-only batch for FD) logs zero for that task.
`runs/<name>` then holds a `from_pretrained` checkpoint and `embodiments.json`.
Load the encoder for downstream use with:

```python
from model.pretraining import DaGetForPhysicsPretraining
model = DaGetForPhysicsPretraining.from_pretrained("runs/g1_wbt")
embeddings = model.encode(**batch)          # [B, J, hidden]; or model.encoder directly
```

### Watching training in TensorBoard

The script records every run in [TensorBoard](https://github.com/tensorflow/tensorboard)
(Apache-2.0), under
`<output_dir>/runs/<date>_<host>/`. While it trains, or afterwards:

```bash
uv run tensorboard --logdir runs    # then open http://localhost:6006
```

Pointing `--logdir` at the parent folder lets you compare several runs on one
chart, for example with and without Physics Cross Attention.

| Tag | Meaning |
|---|---|
| `train/loss`, `eval/loss` | Weighted total loss |
| `train/loss_fk`, `_fd`, `_id`, `_response`, `_inverse_response`, `_motor`, `_effect` | Mean of each task loss since the last log |
| `eval/loss_fk`, `_fd`, `_id`, `_response`, `_inverse_response`, `_motor`, `_effect` | Each task loss on held-out episodes (R and R⁻¹ use fresh torque changes each evaluation) |
| `train/learning_rate`, `train/grad_norm`, `train/epoch` | Optimizer state |
| `eval/runtime`, `eval/samples_per_second`, `eval/steps_per_second` | Evaluation speed |

The **Text** tab holds the training arguments and the model config of the run.

The script changes these `TrainingArguments` defaults so that the curves are
useful without extra flags:

| Flag | Script default | Why |
|---|---|---|
| `--report_to` | `tensorboard` | `none` turns it off; other integrations such as `wandb` also work |
| `--logging_steps` | 50 | The `transformers` default of 500 leaves few points on a short run |
| `--eval_strategy`, `--eval_steps` | `steps`, 500 | Gives a held-out curve during training. Evaluation is skipped when the data config has no eval split |

### A smaller proof-of-concept run with broad embodiment coverage

This PoC tests convergence and cross-embodiment dynamics/physics representation.
Downstream control is outside its scope.

Use `configs/pretraining/poc_large.json` on the cluster, or
`configs/pretraining/local_poc_large.json` locally. These independent profiles
reuse the original data configuration and cache. The original full-run configs
are unchanged. Model architecture, batch size, accumulation, FP32 precision,
learning rate, warmup, epoch count, and evaluation/checkpoint schedules are
copied from their respective full-run configurations. The new profiles use
four DataLoader workers, prefetch one, and 256 MiB of online cache per worker to
reduce host-memory pressure. These worker limits are not a guarantee that a
particular GPU batch fits.

The training JSON's optional `subset_config` points to
`configs/subsets/pretraining_poc.json`:

```json
{
  "version": 1,
  "seed": 0,
  "train": {
    "max_frames_per_embodiment": 50000,
    "max_episodes_per_embodiment": 64
  },
  "eval": {
    "max_frames_per_embodiment": 2000,
    "max_episodes_per_embodiment": 4
  }
}
```

Selection shuffles complete episodes independently within each existing
train/evaluation split and embodiment record. Every record with nonempty
episodes retains at least one episode. Frame budgets are soft: the final whole
episode can exceed the budget. Episode caps are hard. An omitted or null limit
is unbounded; provided limits must be positive integers. Version must be the
integer 1, seed must be a nonnegative integer, and unknown keys are rejected.
The fixed subset seed is separate from the model seed, so model-seed comparisons
can use identical data. Histories, physics labels, torque variants, and temporal
continuity are retained. No episode moves between training and evaluation.

For the existing local selected cache, metadata-only selection measured:

| Partition | Original samples | PoC samples | Represented records retained |
| --- | ---: | ---: | ---: |
| Training | 46,117,474 | 4,394,903 | 306 of 306 |
| Evaluation | 2,496,065 | 271,464 | 119 of 119 |

These are embodiment/source records, including repeated robot models from
different sources or physical parameter variants, not 306 distinct robot models.
All original represented records are retained, including procedural morphology
variation. Exact counts depend on the cache. `output_dir/subset_manifest.json`
records selection rules, original/selected counts, source cache, episode IDs,
and per-record name/family/coverage. Episode IDs are global within online/Arrow
caches; in-memory stores report view-local IDs with `episode_id_scope="view"`.
The manifest permits audit of the selected data without reading frame tensors.

With online preprocessing, selection is a view of the compact raw cache.
With `online_preprocessing=false`, selection happens **before physics label
preprocessing**: only the selected train/evaluation episodes are converted to
Arrow. The original proposal seeds and split membership are retained. Existing
raw inputs are reused without reloading the source datasets. If no compact input
cache exists, sources must first be inventoried and raw trajectories prepared to
preserve coverage and original split IDs; this does not derive unselected physics
labels. All 88 sources can still be represented in the selected episodes.

Derived caches use a separate `subset-<data-key>-<selection-key>` directory.
Changing selection rules produces a different key. Completed subset caches are
reused and interrupted conversion resumes at saved selected-episode checkpoints.
An already-complete full Arrow cache can be viewed directly in physics-unit
normalization mode without any extra preprocessing. In data-RMS mode, new subset
caches fit normalization statistics on selected training episodes only. Raw-input
RMS statistics are deferred, avoiding a full unselected physics scan.

The explicit preprocessing script reads `subset_config` from the same training
JSON, so it prepares exactly the cache later used by training:

```bash
uv run python scripts/preprocess_physics_data.py configs/pretraining/poc_large.json --workers 4
```

Set `online_preprocessing` to false in that JSON for selected-only offline Arrow
preparation. Source coverage is preserved; it is the number of processed episodes
that shrinks. Omitting `subset_config` restores ordinary full-data preparation.

Launch the independent profile from the repository root:

```bash
# Cluster: account, partition, and allocated resources must match your queue.
PRETRAIN_CONFIG="$PWD/configs/pretraining/poc_large.json" \
    sbatch -A YOUR_ACCOUNT scripts/slurm/pretrain.sbatch

# Local: choose this profile explicitly; run_pretraining.sh keeps its full-run config.
uv run python scripts/train_physics_da_get.py configs/pretraining/local_poc_large.json
```

The profiles set `require_cuda=true`: if Trainer selects CPU, the entry point
fails before data loading rather than silently attempting GPU-sized batches on
host RAM. This option defaults to false for existing CPU workflows. An existing
GPU-visibility/driver problem must still be fixed; shrinking the dataset cannot
repair that environment problem.

Preserving training diversity does not establish generalization. The existing
episode validation partition is L0 (unseen episodes of training robots); it is
not an unseen-robot test. For the PoC:

1. Compare the proposed method with a relevant ablation and random/no-pretraining
   baseline using the same selected data, optimizer-update budget, evaluation
   data, and model seeds. Keep the subset seed fixed across these runs. At least
   three model seeds give an initial view of variability, not a guarantee of
   statistical significance. Give every seed and baseline its own `output_dir`
   to avoid overwriting checkpoints and the subset manifest.
2. Report physical prediction errors separately by robot/family, including
   operator/response/contact metrics where labels exist. A lower training loss
   alone is insufficient evidence for the method.
3. Retain the external L1/L2 parameter/topology and L3/L4 family/robot exclusions
   in `configs/splits/zero_shot.json`. Use held-out validation robots for design
   choices and reserve test robots for final reporting. No such robot is added
   to training by episode selection. Run the corresponding evaluation tasks;
   preserving the manifest does not mean those experiments have been performed.
4. Compare matched frozen-encoder linear probes with a random encoder, including
   the control-task R-squared and selectivity. Dynamics features are themselves
   encoder inputs, so high probe R-squared alone can reflect copying those inputs.
   A trained head outperforming an untrained random head also does not isolate
   representation quality. Use the matched probes to test the encoder contribution.

Treat a successful smaller run as evidence to scale up. A failed small-data run
does not by itself disprove the method; reduced coverage within each record or
insufficient optimization can also explain the result. After selecting the
method, check it on the full original validation set and the reserved test robots.

#### Physics-only cross-embodiment diagnostics

`configs/data/poc_dynamics_ood.json` is **evaluation only**. It defines 32 new
procedural robots: eight quadrupeds and eight humanoids at new morphology seeds,
plus eight of each family with two knee joints instead of the training value of
one. Each robot has three 300-frame MuJoCo episodes, before any invalid-trajectory
filtering. Do not append these sources to training. The clean-description evaluation
omits specification noise; apply the same evaluation inputs to every baseline.

After producing a PoC checkpoint, run this separately from training:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
uv run python scripts/diagnose_physics_location.py \
    --checkpoint /work/apoman123/DA-GET-BFM/runs/pretraining_large_selected_poc/checkpoint-10000 \
    --data-config configs/data/poc_dynamics_ood.json \
    --cache-dir /work/apoman123/physics_data \
    --online-preprocessing --require-unseen-embodiments \
    --probe-grouping embodiment --probe-kinds linear --per-family-metrics \
    --skip-head-tests --counterfactuals 0 \
    --max-samples 2048 --operator-samples 64 --batch-size 16 \
    --seed 0 --output runs/poc_physics_ood_seed0.json
```

Adjust the checkpoint, cache, device, and output paths for the host. The tool
reports normalized response/operator errors, exact-label FD/ID errors and their
sample counts, available FK/contact metrics, per-family physics metrics, and
matched linear probes on the frozen trained and random encoders. It does not run
control policies or optimize new physical heads with these command options.
On valid nonzero response/operator targets, a zero predictor has relative error
one. Check this simple reference as well as random initialization; improving on
an untrained random head alone is a weak success criterion. FD/ID results require
nonzero exact-label sample counts and cannot be inferred from a masked zero loss.

`--probe-grouping embodiment` keeps exact configured graph/spec fingerprints in
one probe train/validation/test group, merging exact duplicate source aliases.
Fingerprints include physical graph fields and rigid/actuator/root features;
different joint subsets remain different configurations. These probe partitions
alone do not prove exclusion from encoder pretraining. The optional
`--require-unseen-embodiments` additionally checks the checkpoint's PoC
`subset_manifest.json` and original cache `records.pt`, and rejects unavailable
provenance or any exact training/evaluation graph/spec overlap. Keep that metadata
accessible when moving a checkpoint between hosts. This is an exact-specification
check, not a semantic identifier for every possible robot alias.

The online diagnostic path reuses compact caches and windows. Candidate sampling
does not allocate a list of the full dataset, and counterfactual searches are
bounded; `--counterfactuals 0` skips that optional test entirely. Keep diagnostic
seed/data fixed for checkpoint comparisons, then inspect sensitivity across model
and diagnostic seeds. The PoC should show improvement on held-out physics tasks
and useful cross-graph probe selectivity, not just a lower summed training loss.
These commands and configurations prepare the experiment; they do not establish
that the method has already converged or demonstrated generalization.

### Checkpoint scheduling in the training JSON

Checkpoint scheduling uses the standard Hugging Face fields. To save every
1,000 optimizer updates, add these fields to your training JSON:

```json
{
  "save_strategy": "steps",
  "save_steps": 1000,
  "save_total_limit": 3
}
```

To save once per epoch instead:

```json
{
  "save_strategy": "epoch",
  "save_total_limit": 3
}
```

These are fragments to merge into your existing training configuration.
`save_steps` counts optimizer updates: with gradient accumulation of four, one
save step includes four training microbatches per rank. Epoch scheduling ignores
`save_steps`. Trainer can also save the final step for step-based scheduling.
`save_total_limit` is optional; leaving it out retains all checkpoints. Its
best-checkpoint retention rules remain those of Trainer. Checkpoints contain
weights, optimizer, scheduler, random state, and Trainer state for resuming with
`resume_from_checkpoint`. Final model saving still happens after training even
with `save_strategy="no"`. Evaluation scheduling is controlled separately by
`eval_strategy` and `eval_steps`; best-model loading requires compatible save
and evaluation schedules, as validated by TrainingArguments.

### Resume with the local shell launcher

`run_pretraining.sh` automatically resumes from the highest-numbered complete
checkpoint in the configured `output_dir`. It checks Trainer metadata, model
file presence, and ZIP checksums for optimizer, scheduler, and RNG states. This
check supports this project's standard unsharded Trainer checkpoints; it does
not validate model tensor contents or compatibility with a changed training
configuration. Incomplete checkpoints are skipped without deleting them. If
checkpoints exist but none passes validation, the launcher stops instead of
silently discarding training progress. With no checkpoints, it starts a new run.

```bash
# Automatically resume the latest complete checkpoint (the default).
bash scripts/run_pretraining.sh

# Explicitly disable resume, including resume_from_checkpoint in the JSON.
bash scripts/run_pretraining.sh --no-resume

# Select a specific complete checkpoint; invalid paths stop the launcher.
bash scripts/run_pretraining.sh --resume /path/to/checkpoint-110000

# Environment alternative; command-line switches take precedence.
PRETRAIN_RESUME=off bash scripts/run_pretraining.sh
```

`--resume off` also disables resume. Disabling resume starts from the model
initialization configured in the JSON, without restoring optimizer or step
state. It does not delete existing output files; use a separate `output_dir` to
preserve an older run against future checkpoint name collisions. The launcher
does not change the JSON, output directory, or training hyperparameters.

The Python entry point also accepts a JSON config followed by `--resume
auto|off|CHECKPOINT`. Without that override, direct Python launches retain the
JSON's `resume_from_checkpoint` behavior.

### Offline acceleration and cluster launch

Set `"online_preprocessing": false` in the cluster training JSON to use the
processed Arrow cache. Automatic CUDA compilation and packed tensor transport
apply to both preprocessing modes. Offline batches coalesce overlapping Arrow
history/label reads, preserving original sampler order, labels, and independent
tensor ownership. Temporary read buffers are released after each worker batch;
no new persistent cache format is required. Offline CUDA workers use `spawn` to
avoid inheriting Arrow/CUDA thread locks after preprocessing.

Offline uniform training also uses shuffled frame windows with worker/rank
ownership. Its default visit size keeps approximately 32 windows active per worker
(eight samples per visit at batch 256). Every indexed sample is still visited once
per epoch, before normal distributed padding; batch membership/correlations change.
Use the same sampler options for method/ablation comparisons. Weighted sampling
retains its original sampler automatically.

`offline_window_frames` defaults to 128 and `offline_cache_mb` to 256 MiB per
worker/view. The read cache includes history context, returns independent sample
copies, and evicts old windows. One oversized window and current-batch/Arrow
metadata can exceed this tensor-cache budget. Persistent training and evaluation
workers have separate budgets. Set `offline_samples_per_window=0` and
`offline_cache_mb=0` for the original random-read training path. Arrow shards are
opened only when requested; keep the cache files accessible during training.
These implementation defaults require no changes to existing training JSON files
and do not rebuild or change stored physics labels.

Single-GPU offline loss-only FP32 evaluation also transfers window-sized messages
and replays evaluation CUDA graphs while retaining the original model batch size
and final partial batch. Multi-rank DDP uses TorchInductor's `default` mode for
kernel fusion and keeps the normal Accelerate evaluation sharding and DDP
communication path. Single-device training uses `reduce-overhead` capture.
Automatic compilation leaves explicit `torch_compile`, FSDP, and DeepSpeed setups
under the framework's control. `PRETRAIN_COMPILE=0` disables automatic compilation.
The inner model is compiled before framework wrapping, following the
[PyTorch compiler guidance](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/programming_model.where_to_apply_compile.html).

The Slurm launcher starts one `torchrun` agent per node and one DDP process per
allocated GPU, using the allocation's node list for rendezvous. Submit from the
repository root and select your cluster JSON explicitly:

```bash
PRETRAIN_CONFIG="$PWD/configs/pretraining/your_cluster_run.json" \
    sbatch -A YOUR_ACCOUNT scripts/slurm/pretrain.sbatch
```

All nodes need the project, Python environment, data/cache paths, and output
directory. Allocate CPUs for the workers across all ranks: four GPUs with eight
workers per rank create 32 worker processes per node. Adjust Slurm resources to
your queue. The per-device batch size, accumulation, precision, optimizer, and
epoch count come from your JSON. Cluster throughput depends on its GPU model,
storage, and interconnect; local single-GPU measurements do not establish cluster
throughput or scaling.

After preparing the processed cache, benchmark it without editing the original
training JSON:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
uv run python scripts/benchmark_pretraining.py configs/pretraining/your_cluster_run.json \
    --offline --runtime-compile --steps 128 --warmup 16 --eval-episodes 32 \
    --output-dir .cache/offline_benchmark
```

### Data config

Online pretraining now computes physics in windows instead of processing a
whole trajectory for every random cache miss. With `online_preprocessing=true`,
the training entry point defaults to 128 core frames per window and up to eight
samples per window visit. These defaults require no edits to existing training
JSON files. Model architecture, precision, microbatch size, gradient
accumulation, learning rate, worker count, and epoch count are unchanged.

Windows include the observation history plus extra temporal context for nested
finite differences, inferred-contact stability, and next-frame targets. Random
torque proposals reproduce the full episode's seeded draws. Derived tensors
remain in the existing `online_cache_mb` RAM LRU; the compact trajectory cache
format and cache key are unchanged, and no Arrow cache is created. One oversized
window can exceed the LRU budget; preprocessing temporaries and worker overhead
are additional RAM costs.

Window sampling shuffles windows and their samples each epoch, mixes several
active windows, and visits every indexed sample once before distributed batch
padding. It changes within-batch correlations, so compare held-out losses when
assessing learning quality. Temperature-weighted runs keep their weighted
sampler automatically; explicitly combining nonzero
`online_samples_per_window` with `sampling_alpha` is rejected. Accelerate still
shards batches across ranks.

Set `online_window_frames=0` and `online_samples_per_window=0` in a separate
diagnostic config to compare the old whole-episode pipeline. To retain the
original random sampler while using windows, set only
`online_samples_per_window=0`. The Python `build_physics_datasets` API retains
its whole-episode default unless `online_window_frames` is supplied explicitly.

Use a bounded benchmark without editing the training JSON:

```bash
PRETRAIN_CPU_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
uv run python scripts/benchmark_pretraining.py \
    configs/pretraining/local_selected_large.json \
    --output-dir .cache/pretraining_benchmark --steps 128 --warmup 8 \
    --runtime-compile --eval-episodes 32
```

The benchmark uses the real training entry point and preserves its model,
optimizer, precision, batch size, accumulation, and workers. It changes run
length and diagnostic output/logging, omits checkpoint scheduling and final model
saving, and optionally evaluates a bounded held-out episode view with `--eval-episodes`,
and writes `benchmark.json` with steady samples/second, per-step timings,
sampled GPU utilization, and peak CUDA allocated/reserved memory. GPU telemetry
uses `nvidia-smi` when supported; missing telemetry is reported explicitly. Do
not run competing GPU jobs during a throughput comparison. Successful short
benchmarks establish the tested memory envelope, not a guarantee for every
future workload or a convergence result.

Single-device CUDA online and offline runs automatically compile the model with TorchInductor
and CUDA Graphs. The first real microbatch allocates used gradient buffers eagerly;
later microbatches accumulate into the same buffers. This preserves accumulation
and leaves unused gradients absent. The first step includes compilation. Compiler
artifacts stay under the workspace's `.cache/` directory. `PRETRAIN_COMPILE=0`
disables automatic compilation for diagnostics.

Worker batches share one aligned byte storage, reducing IPC handles, pinning, and
device copies without changing tensor values or dtypes. Loss-only single-device
FP32 evaluation transfers complete window messages while retaining each original
model microbatch, loss reduction, and final partial batch. Each worker can compute
one future window in RAM. Fixed-shape evaluation forwards replay CUDA graphs;
parameter storage or model configuration changes invalidate captures.
`PRETRAIN_EVAL_GRAPHS=0` disables evaluation capture for diagnostics.

On an RTX 5070 Ti, 512 optimizer steps with the unchanged local large configuration
measured 773 training samples/second at 87.7% average GPU utilization after
16 warmup steps. A 38,935-sample held-out view measured 1,171 samples/second
at 93.9% utilization after warmup. Total device
memory peaked near 6 GiB. Compilation, initial queue filling, checkpoints, and
evaluation transitions can still briefly lower utilization. These are throughput
measurements, not a full-training completion or convergence claim.

For GPU input throughput, the selected large run config uses eight DataLoader
workers, pinned memory, persistent workers, two prefetched batches per worker,
and Accelerate's nonblocking device transfers. Persistent workers avoid
restarting processes at epoch boundaries. The prefetch queue can hold up to
16 batches per training process; the local configuration uses one prefetched
message per worker. Window evaluation messages contain several original model
batches. More GPUs multiply the host-memory cost.
These options improve overlap but do not eliminate CPU work in the physics
collator or shared-filesystem latency.

Both pretraining shell scripts default OpenMP, MKL, and OpenBLAS to one thread
per process, controlled by `PRETRAIN_CPU_THREADS`. Eight worker processes on
12 allocated cores should not each start a 12-thread BLAS pool. Allocate CPU
cores for all GPU processes when using distributed training.

The trainer accumulates detached per-task losses on the device and copies
them to the host together at logging intervals. This avoids the former
per-task Python scalar conversions on every batch. Loss formulas and logged
batch-mean reductions are unchanged. Validate throughput with training
samples/second over several logging intervals on the same data, batch size,
precision, and GPU count; GPU utilization alone is insufficient.

Loss reductions use fixed-shape masks instead of boolean row selection or
Python tests of GPU tensors. This avoids device-to-host synchronization in
the per-task means, floating-base supervision, operator losses, and physics
masking. Enabled mask heads and base predictions are also evaluated with empty
supervision masks, contributing differentiable zero losses. Such heads can
receive zero gradients instead of no gradients, so optimizer weight decay can
still update them. The mathematical loss reductions are unchanged.

Arrow reads cache chunk boundaries and list offsets in each worker. Only the
requested frame values are copied; this does not load whole episodes into RAM
or change the cache format. Joint padding uses native PyTorch stacking or
sequence padding where possible.

To inspect a real run, temporarily add `"profile_steps": 10` to its training
JSON (or use `--profile_steps 10` with CLI arguments). The profiler skips one
optimizer step, warms up for one, and captures the next ten, including all
gradient-accumulation microbatches and DataLoader waits. It then stops recording
while training continues. Set the option to zero or remove it for normal
throughput measurements; profiling adds overhead. Each distributed rank writes:

```text
<output_dir>/profiler/rank-<rank>/trace.json
<output_dir>/profiler/rank-<rank>/operators.txt
```

Open `trace.json` in Perfetto or Chrome tracing. Long
`enumerate(DataLoader)` spans with an empty GPU timeline indicate that input
loading is holding up training; these spans alone do not distinguish CPU
collation from storage waits. Compare disk activity and CPU utilization during
those spans. Device copy spans show transfer costs; `aten::nonzero` and
`aten::_local_scalar_dense` can expose synchronization in the model. Initial
cache preprocessing runs on the CPU before GPU training begins. Evaluation
and checkpoint writes can also cause periodic utilization dips.

A data config is JSON. Relative paths start from the config file.

```json
{
  "history_size": 3,
  "joint_features": "da_get_zero",
  "eval_fraction": 0.05,
  "seed": 0,
  "measured_torque_weight": 0.0,
  "max_contact_residual": 0.5,
  "contact_margin_steps": 2,
  "max_contact_slip": 0.1,
  "contact_detection": "dynamics",
  "min_contact_confidence": 3.0,
  "proposal_variants": 2,
  "response_range": [0.02, 1.0],
  "sources": [ { "type": "synthetic", ... }, { "type": "huggingface", ... } ]
}
```

| Key | Default | Meaning |
|---|---|---|
| `history_size` | 3 | Observation history of the tokens |
| `joint_features` | `da_get_zero` | Hardware features of the tokens (`cross_embodiment`, or `JointFeatureConfig` fields) |
| `eval_fraction`, `seed` | 0.05, 0 | Episodes held out; split and proposal seed |
| `measured_torque_weight` | 0.0 | Loss weight of FD/ID labels from torque sensors. Simulated torques always weigh 1. Off by default: sensor torques (Unitree's estimated output torque `tauEst`, for example) are themselves approximate |
| `max_contact_residual` | 0.5 | Response labels of frames whose *inferred* contacts leave more than this fraction of the weight in the base wrench unexplained are dropped |
| `contact_margin_steps` | 2 | Frames before and after a contact change without response labels |
| `max_contact_slip` | 0.1 | Frames where a foot in contact moves faster than this (m/s) get no response labels; `null` turns the check off. Needs the base linear velocity |
| `contact_detection` | `dynamics` | How contacts are inferred for data without them: `dynamics` (subset selection with kinematic prior, pushing-only forces in friction cones, minimum load, velocity consistency) or `height` (lowest-foot rule). A source can override it |
| `min_contact_confidence` | 3.0 | With `dynamics`, response labels only where the chosen foot set beats the next best by this cost margin |
| `proposal_variants` | 2 | Random torque proposals per frame (task D) for data without probes |
| `response_range` | `[0.02, 1.0]` | Torque changes of R and R⁻¹, as fractions of peak torque (log-uniform, random sign) |
| `include_probe_variants` | true | Index probe and proposal variants as samples |
| `cache_dir` | `.cache/physics_data` | Directory for processed-data cache entries. Set it in the pretraining run JSON (for example, `configs/pretraining/selected_large.json`) or the data JSON; the run setting takes precedence. Use an absolute path to keep the location independent of the launch directory. Completed sources are checkpointed and reused after an interrupted run; the source in progress is recomputed |

Keys of the earlier estimate-based pipeline (`allow_estimated_torque_for_fd`,
`use_estimated_previous_torque`, `estimated_torque_weight`,
`max_estimate_residual`) are rejected with a message naming their replacement.

Every source accepts `armature` (rotor inertia, one value or `{joint glob: value}`,
[details](dynamics.md#rotor-inertia-armature)), `actuator_overrides`, and the graph
keys (`joint_names`, `frozen_joints`, `floating_base`, ...).

**`"type": "synthetic"`** simulates a URDF robot with the analytic dynamics. Its
applied torques are exact (`exact_dynamics`). Each of `randomized_embodiments`
variants perturbs (`randomization`, defaults in brackets):
- link masses and inertias (`mass` [0.8, 1.2]);
- link centers of mass, by up to `com_offset` (0.1) of each link's radius of
  gyration per axis;
- link lengths (inertia is scaled consistently; `length` [0.9, 1.1]);
- damping and friction, as fractions of each joint's own limits, so the same
  ranges suit a finger, a knee, and a propeller (`damping`, `friction` [0, 0.02]);
- torque and speed limits (`torque`, `velocity` [0.8, 1.2]);
- each joint's rotor inertia, if the source sets one (`armature` [0.5, 1.5]).

These are true parameters of the variant: its physics tokens describe them, so
"same kinematics, different dynamics" samples teach the encoder to read the
physics tokens (dynamics randomization, Peng et al., ICRA 2018). In RL the
opposite convention holds: the simulator randomizes masses while the tokens stay
nominal, as on a real robot whose true masses are unknown.

`base_modes` is cycled over the variants:

| Mode | What is simulated |
|---|---|
| `fixed` | Base bolted down; gravity tilted per episode; PD with gravity feed-forward (Takegaki and Arimoto, 1981) tracks random joint targets. |
| `floating` | The base is free and hangs from a harness that holds the whole-body center of mass against gravity, with no moment. Base rotation and base-limb coupling are fully dynamic. PD gains use the free-base effective inertia. |
| `flight` | A multirotor flies under its own rotor thrust: a geometric controller (Lee, Leok and McClamroch, CDC 2010) tracks random waypoints and maps thrust and moments to rotor speeds through the actual rotor layout (any rotor count). It needs every actuated joint to be a `thrust` rotor. |

Commands are clipped to the torque-speed envelope before they are applied, so
labels always use the executed torque, never an unexecuted proposal. Each state
also gets `probe_torques` extra torques (log-uniform from 2% to 200% of peak,
random sign), each simulated one step. This tests action conditioning at a
fixed pose and gives the motor head infeasible proposals. The `floating` mode has
no ground contact (the harness wrench is recorded and does not depend on the
torque), so its probes and response labels are exact. This source does not
simulate ground contact; use the
[`mujoco` source](data.md#ground-contact-in-synthetic-data-mujoco) or recorded
datasets for that.

**`"type": "huggingface"`** reads any Hub dataset (`repo_id`) or local folder
or file (`path`) with Hugging Face `datasets` (Lhoest et al., EMNLP 2021) in the
LeRobot parquet layout ([LeRobot](data.md#references)), or any parquet, CSV, or JSON
table with one vector column per signal. Any column key can be a list of
columns that are concatenated in order.

| Key | Meaning |
|---|---|
| `urdf`, `joint_names` | URDF joint of each recorded state entry, in order. Unlisted joints are frozen (`frozen_joints` gives their positions, default 0). |
| `state_key`, `state_indices` | Position columns and which entries to use. A null index means the position is not recorded (rotors); it is integrated from the velocity. |
| `velocity_key`, `torque_key` | Optional columns. Without velocities, positions are finite-differenced. A torque column is a sensor (`measured`, weight `measured_torque_weight`); without one the episode has no torque labels and nothing is estimated. |
| `action_key`, `action_indices`, `action_type` | Commands (`position`, `velocity`, or `torque`; rotor joints keep the `thrust` mode). Set `actuator_defaults.kp`/`kd` for position control so requested torques are meaningful. |
| `state_scale`, `state_offset` | $q_{\mathrm{URDF}}=\mathrm{scale}\cdot q+\mathrm{offset}$, for sign, unit (degrees), or zero-offset differences. |
| `floating_base` | The base is free (legged robots, drones). Data of part of a robot whose support is not recorded (arms of a standing humanoid) should use `false`: a free base without contacts, rotors or support wrench gets no response labels. |
| `base_orientation_key` (+ `_indices`, `base_orientation_format`: `wxyz`, `xyzw`, `rpy`, `matrix`), `base_position_key` | Base pose in the world. |
| `base_linear_velocity_key`, `base_angular_velocity_key` (+ `_frame`: `base` or `world`) | Base twist; IMU gyros give angular velocity in the base frame. |
| `projected_gravity_key`, `imu_acceleration_key` | Unit gravity direction and accelerometer specific force, both in the base frame. |
| `contact_links`, `contact_key`, `contact_threshold`, `surface_contacts`, `contact_height_tolerance`, `contact_speed_tolerance` | Feet, recorded contact flags or forces, and the inference settings. |
| `contact_detection`, `detected_contact_response` | Per-source inference method (overrides the data config), and `false` to give inferred contacts no response labels at all (dynamic gaits without contact data). |
| `fps`, `episode_key`, `frame_key`, `max_episodes`, `smoothing_window`, `gravity`, `end_effectors` | Timing, grouping, size, smoothing, a constant gravity in the base frame, task-E frames. |

By default, processed features and labels are cached as Hugging Face `datasets` Arrow files in
`.cache/physics_data/<hash>/` (`model/training/frame_store.py`). The hash covers the config
and the URDF contents, so the analytic dynamics run once per dataset rather than once per
epoch. Episodes, not frames, are split between train and eval.

To build this cache locally before starting the trainer, run the preprocessing
entry point from the repository root with the same training JSON:

```bash
uv run python scripts/preprocess_physics_data.py configs/pretraining/selected_large.json
```

It reads `data_config`, `cache_dir`, and `preprocess_workers` from that JSON,
reports source and episode progress, and then exits without initializing a
model. The later training run reuses the completed cache. Use `--workers N` to
change only the number of preprocessing processes; this does not change the
cache key.
Keep `rebuild_cache` set to `false` in the training JSON so pretraining reuses
the cache prepared by this script.

For limited disk space, enable online preprocessing in the **training run JSON**
passed to `train_physics_da_get.py` (not the trajectory-source JSON):

```json
{
  "online_preprocessing": true,
  "online_cache_mb": 256
}
```

Add these fields alongside `data_config`, `cache_dir`, and the other training
arguments. `online_preprocessing` defaults to `false`; setting it to `false` or
omitting it retains the Arrow pipeline. The selected large run enables it.
`online_cache_mb` must be a positive integer and defaults to 256 MiB.

Online mode prepares `cache_dir/online-<hash>/` with compact input trajectories
(`trajectory-*.pt`), static robot records, and an episode index. It does **not**
write derived physics features or labels to Arrow. Recorded data still need to
be loaded/resampled initially, and simulated sources still generate their raw
rollouts before training. These compact inputs use disk space in addition to
any original downloads; online mode does not make source storage unnecessary.
Completed sources are checkpointed, so interrupted input preparation resumes
from the next unfinished source. Offline and online caches use separate
directories. Existing offline caches remain on disk when switching modes.

DataLoader workers compute physics features and labels when an episode is first
requested. Each dataset view in each worker keeps an LRU cache of processed
episodes; eviction triggers deterministic recomputation on the next request.
The cache is empty after worker serialization or a process fork. With
`dataloader_num_workers=0`, this work runs in the training process.
`preprocess_workers` applies to offline preprocessing; online physics work uses
`dataloader_num_workers`. `dataloader_persistent_workers=true` retains worker
caches between epochs; prefetching overlaps preparation with GPU training.

The processing unit is a **whole episode**, preserving the existing history,
finite differences, contact margins, next-frame targets, and per-episode
proposal seeds. Fetching a batch groups its requests by episode internally and
restores sampler order afterward. It does not change the train/evaluation
episode split, balancing weights, or which samples are drawn.

`online_cache_mb` budgets retained processed tensors per dataset view per
process, rather than total process RSS. Eight training workers with 256 MiB
each can retain about 2 GiB of these tensors. Evaluation workers and distributed
ranks have separate caches. At least one episode is retained even if it exceeds
the budget; physics computation, raw trajectories, static records, and
prefetched batches require additional memory. Preparation also holds one
source's raw trajectories at a time. A long episode therefore still needs
enough RAM for its full physics computation.

With `target_normalization="physics"` in the data JSON, input preparation does
not compute physics labels. With `"data_rms"`, an initial physics scan computes
the same fixed per-robot statistics as offline mode, discarding derived tensors
and keeping only the small statistics. Training still computes labels on
demand. The preprocessing script accepts the same run JSON in either mode;
in online mode it prepares only this compact cache (and RMS statistics when
required), without warming worker caches.

Online mode trades disk space for CPU work. Shuffled sampling across many
episodes can cause frequent cache misses, and GPU throughput depends on the
worker count, episode sizes, and available CPU resources. Increase the RAM
budget when practical and use the throughput profiler before a long run.

| File | Content |
|---|---|
| `frames-00000.arrow`, … | One row per frame, one list column per per-frame tensor (flattened). Each file opens with `datasets.Dataset.from_file(path)`; `ProcessedEpisodes(path).dataset()` concatenates them. |
| `episodes.json` | Per episode: robot index, file, first row, frame count, tensor shapes, `dt` |
| `records.pt` | The robot records with the data scales |
| `complete` | Written last; an entry without it is rebuilt |

**Building the cache.** Sources with at least 20,000 frames are processed by worker
processes (`--preprocess_workers`, or `workers=` of `build_physics_datasets`; by default half
the cores, at most 16; 1 processes everything in the main process). Each worker uses one
PyTorch thread, and the main process at most four when it processes a source itself: the
tensors are small, so on 32 cores 32 threads were slower than 4. Episodes keep their order
and seeds, so the cache is the same for any number of workers up to floating-point
rounding (tested to 1e-6). Building the cache
of 107 xwbc G1 clips at 50 Hz (`control_dt` 0.02; 114,024 training samples) took 359.7 s
before the changes below; it now takes 21.6 s with 16 workers and 60.8 s with one (32
cores shared with other users, load average 7–9 at the start of each run):

- `EmbodimentGraph._kinematics` and `recursive_newton_euler` keep one tensor per tree level
  (a joint's parent is in the previous level) instead of rewriting a tensor over all
  joints at every level;
- `floating_mass_matrix` computes the kinematics once and shares it between its 6 + J
  Newton-Euler passes instead of recomputing it for each;
- the `huggingface` source reads columns from Arrow without a Python loop over rows and
  finds the rows of every episode with one sort instead of one scan per episode.

The Arrow files are memory-mapped and every sample reads only the frames it needs, so the
processed data can be larger than the RAM. Sources are processed one at a time and written
as they go, so building the cache needs memory for one source's trajectories, not for all
processed frames. The disk use is about 25 KB per frame for G1 with two probe variants
(`history_size` 25, measured with a synthetic source). Reading a sample from Arrow took
1.2 ms against 0.3 ms from memory, small next to collating a batch of 64 (about 250 ms on
one CPU thread); set `--dataloader_num_workers` to hide both. Caches of earlier versions
(`<hash>.pt`) are not read; delete them.

**Preprocessing and file-descriptor limits.** A traceback in
`multiprocessing/resource_sharer.py` or `reduction.send_handle` with
`OSError: [Errno 24] Too many open files` can result from sending retained CPU
trajectory tensors through a multiprocessing queue. PyTorch's default
`file_descriptor` sharing strategy holds a descriptor per shared storage; a
bounded number of pending tasks alone does not release descriptors on the
original trajectory objects. See the
[PyTorch sharing-strategy documentation](https://docs.pytorch.org/docs/stable/multiprocessing).

`_processed_episodes` now serializes input tasks to ordinary pickle bytes
before submitting them to the process pool. Workers return NumPy arrays, so
neither direction uses PyTorch's descriptor-based tensor transport. This adds
copying/serialization overhead in exchange for avoiding descriptor accumulation
across thousands of episodes. The bytes are generated internally from loaded
objects and never accepted directly from a downloaded pickle file.

After updating the code, restart preprocessing with the same configuration and
cache directory. Keep `<hash>.incomplete/` and leave `rebuild_cache=false`.
Completed source checkpoints are reused; the source that was in progress
starts again from its first episode. For example, a failure at 84/88 sources
inside xwbc preserves the 84 completed sources, but not the 10,827 episodes of
that unfinished source. To finish a run with the previous code, use
`--workers 1` on `scripts/preprocess_physics_data.py`; serial preprocessing
avoids this process-pool tensor transport. No cache-format change is required.

### Values taken from papers in the shipped configs

JSON has no comments, so the sources of the numbers in `configs/data/*.json` are listed
here. Datasets and robot models are cited in [Training data](data.md#references).

| Config | Value | Source |
|---|---|---|
| `zero_shot.json` | `control_dt` 0.02 s | BFM-Zero controls at 50 Hz (Li et al., arXiv:2511.04131, Sec. 3); its motion library blends frames at the control step (`model/training/resampling.py`) |
| `zero_shot.json` | `history_size` 25 | 0.5 s at 50 Hz, the history length of RMA ("k = 50 which corresponds to 0.5s" at 100 Hz; Kumar et al., RSS 2021) |
| `zero_shot.json` | `sampling_alpha` 0.3 (0.2 is the alternative) | XLM-R samples languages with α = 0.3 (Conneau et al., ACL 2020); Arivazhagan et al. (2019) use temperature T = 5, i.e. α = 0.2 |
| `zero_shot.json` | `spec_noise` ranges | This repository's `DEFAULT_RANDOMIZATION` ranges (`model/training/sources.py`), not a paper's |
| `zero_shot.json` | procedural `count` 100 per family | Ai et al. (CoRL 2025): "for quadrupeds and hexapods, performance saturates around 100 training embodiments" |
| `zero_shot.json` | procedural morphology ranges | GenLoco (Feng et al., CoRL 2022) and Ai et al. (CoRL 2025), see `model/morphology.py` and [the zero-shot references](cross_embodiment.md#references) |
| every `synthetic` and `mujoco` source | `randomization` defaults | Dynamics randomization (Peng et al., ICRA 2018); the ranges are this repository's |
| `ground_contact.json`, `zero_shot.json` | `nominal_pose`, `contact_geometry` | Set in this repository; no source is given |
| `g1_wbt_floating.json`, `g1_hub_plus_synthetic.json` | `actuator_defaults` (`kp` 80, `kd` 2; `kp` 60, `kd` 1.5) | Set in this repository; no source is given |
| `quadrotor_flight.json` | rotor coefficients and limits | Set in this repository for `assets/robots/quadrotor_x.urdf`; no source is given |

## References

Checked against the publisher, proceedings, arXiv or repository on 2026-11-20.

**Models and training software**
- Austin Patel and Shuran Song. *GET-Zero: Graph Embodiment Transformer for Zero-Shot
  Embodiment Generalization.* ICRA 2025, pp. 14262–14269. DOI
  [10.1109/ICRA55743.2025.11127922](https://doi.org/10.1109/ICRA55743.2025.11127922),
  arXiv:2407.15002 (observation tokens `o_vl`, `o_vg`, `o_fl`).
- Thomas Wolf, Lysandre Debut, Victor Sanh, Julien Chaumond, Clement Delangue, Anthony
  Moi, Pierric Cistac, Tim Rault, Remi Louf, Morgan Funtowicz, Joe Davison, Sam Shleifer,
  Patrick von Platen, Clara Ma, Yacine Jernite, Julien Plu, Canwen Xu, Teven Le Scao,
  Sylvain Gugger, Mariama Drame, Quentin Lhoest, and Alexander Rush. *Transformers:
  State-of-the-Art Natural Language Processing.* EMNLP 2020 System Demonstrations, pp.
  38–45. DOI [10.18653/v1/2020.emnlp-demos.6](https://doi.org/10.18653/v1/2020.emnlp-demos.6)
  (`PreTrainedModel`, `Trainer`).
- Adam Paszke, Sam Gross, Francisco Massa, Adam Lerer, James Bradbury, Gregory Chanan,
  Trevor Killeen, Zeming Lin, Natalia Gimelshein, Luca Antiga, Alban Desmaison, Andreas
  Köpf, Edward Yang, Zachary DeVito, Martin Raison, Alykhan Tejani, Sasank Chilamkurthy,
  Benoit Steiner, Lu Fang, Junjie Bai, and Soumith Chintala. *PyTorch: An Imperative
  Style, High-Performance Deep Learning Library.* NeurIPS 2019 (Advances in Neural
  Information Processing Systems 32), arXiv:1912.01703 (`WeightedRandomSampler`, losses).
- Quentin Lhoest et al. *Datasets: A Community Library for Natural Language Processing.*
  EMNLP 2021 System Demonstrations, pp. 175–184. DOI
  [10.18653/v1/2021.emnlp-demo.21](https://doi.org/10.18653/v1/2021.emnlp-demo.21) (all 32
  authors in [Training data](data.md#references)).
- Sylvain Gugger, Lysandre Debut, Thomas Wolf, Philipp Schmid, Zachary Mueller, Sourab
  Mangrulkar, Marc Sun, and Benjamin Bossan. *Accelerate: Training and inference at scale
  made simple, efficient and adaptable.* 2022. <https://github.com/huggingface/accelerate>
  (Apache-2.0).
- Charles R. Harris, K. Jarrod Millman, Stéfan J. van der Walt, Ralf Gommers, Pauli
  Virtanen, David Cournapeau, Eric Wieser, Julian Taylor, Sebastian Berg, Nathaniel J.
  Smith, Robert Kern, Matti Picus, Stephan Hoyer, Marten H. van Kerkwijk, Matthew Brett,
  Allan Haldane, Jaime Fernández del Río, Mark Wiebe, Pearu Peterson, Pierre
  Gérard-Marchant, Kevin Sheppard, Tyler Reddy, Warren Weckesser, Hameer Abbasi,
  Christoph Gohlke, and Travis E. Oliphant. *Array programming with NumPy.* Nature
  585(7825):357–362, 2020. DOI
  [10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2) (finite
  differences equal `numpy.gradient`, unwrapping equals `numpy.unwrap`).

**Losses, rotations and dynamics**
- Yi Zhou, Connelly Barnes, Jingwan Lu, Jimei Yang, and Hao Li. *On the Continuity of
  Rotation Representations in Neural Networks.* CVPR 2019, pp. 5738–5746. DOI
  [10.1109/CVPR.2019.00589](https://doi.org/10.1109/CVPR.2019.00589).
- Kevin M. Lynch and Frank C. Park. *Modern Robotics: Mechanics, Planning, and Control.*
  Cambridge University Press, 2017. DOI
  [10.1017/9781316661239](https://doi.org/10.1017/9781316661239) (Rodrigues' formula,
  Prop. 3.11; SO(3) logarithm and rotation angle, Sec. 3.2.3.3; quaternions, App. B.3;
  friction pyramid, Sec. 12.2.1).
- Ken Shoemake. *Animating rotation with quaternion curves.* SIGGRAPH 1985, Computer
  Graphics 19(3):245–254. DOI [10.1145/325165.325242](https://doi.org/10.1145/325165.325242)
  (slerp, used when resampling base orientations).
- Peter J. Huber. *Robust Estimation of a Location Parameter.* The Annals of
  Mathematical Statistics 35(1):73–101, 1964. DOI
  [10.1214/aoms/1177703732](https://doi.org/10.1214/aoms/1177703732).
- Roy Featherstone. *Rigid Body Dynamics Algorithms.* Springer, 2008. DOI
  [10.1007/978-1-4899-7560-7](https://doi.org/10.1007/978-1-4899-7560-7).
- Firdaus E. Udwadia and Robert E. Kalaba. *A New Perspective on Constrained Motion.*
  Proceedings of the Royal Society of London A 439(1906):407–410, 1992. DOI
  [10.1098/rspa.1992.0158](https://doi.org/10.1098/rspa.1992.0158) (constrained response).
- J. Y. S. Luh, M. W. Walker, and R. P. C. Paul. *On-Line Computational Scheme for
  Mechanical Manipulators.* J. Dyn. Syst. Meas. Control 102(2):69–76, 1980. DOI
  [10.1115/1.3149599](https://doi.org/10.1115/1.3149599) (recursive Newton-Euler).
- R. McN. Alexander and A. S. Jayes. *A dynamic similarity hypothesis for the gaits of
  quadrupedal mammals.* Journal of Zoology 201(1):135–152, 1983. DOI
  [10.1111/j.1469-7998.1983.tb04266.x](https://doi.org/10.1111/j.1469-7998.1983.tb04266.x)
  (Froude scaling of `dimensionless_inputs` and the physics normalization).

**Synthetic data and contact inference**
- Xue Bin Peng, Marcin Andrychowicz, Wojciech Zaremba, and Pieter Abbeel. *Sim-to-Real
  Transfer of Robotic Control with Dynamics Randomization.* ICRA 2018, pp. 3803–3810. DOI
  [10.1109/ICRA.2018.8460528](https://doi.org/10.1109/ICRA.2018.8460528).
- Morikazu Takegaki and Suguru Arimoto. *A New Feedback Method for Dynamic Control of
  Manipulators.* J. Dyn. Syst. Meas. Control 103(2):119–125, 1981. DOI
  [10.1115/1.3139651](https://doi.org/10.1115/1.3139651) (PD with gravity compensation).
- Taeyoung Lee, Melvin Leok, and N. Harris McClamroch. *Geometric tracking control of a
  quadrotor UAV on SE(3).* CDC 2010, pp. 5420–5425. DOI
  [10.1109/CDC.2010.5717652](https://doi.org/10.1109/CDC.2010.5717652).
- Robert Mahony, Vijay Kumar, and Peter Corke. *Multirotor Aerial Vehicles: Modeling,
  Estimation, and Control of Quadrotor.* IEEE Robotics & Automation Magazine
  19(3):20–32, 2012. DOI [10.1109/MRA.2012.2206474](https://doi.org/10.1109/MRA.2012.2206474)
  (rotor thrust and drag model).
- Gilbert Feng, Hongbo Zhang, Zhongyu Li, Xue Bin Peng, Bhuvan Basireddy, Linzhu Yue,
  Zhitao Song, Lizhi Yang, Yunhui Liu, Koushil Sreenath, and Sergey Levine. *GenLoco:
  Generalized Locomotion Controllers for Quadrupedal Robots.* CoRL 2022, PMLR
  205:1893–1903 (mass-proportional PD gains, Sec. 3.1).
- Marco Camurri, Maurice Fallon, Stephane Bazeille, Andreea Radulescu, Victor Barasuol,
  Darwin G. Caldwell, and Claudio Semini. *Probabilistic Contact Estimation and Impact
  Detection for State Estimation of Quadruped Robots.* IEEE RA-L 2(2):1023–1030, 2017. DOI
  [10.1109/LRA.2017.2652491](https://doi.org/10.1109/LRA.2017.2652491).
- Gerardo Bledt, Patrick M. Wensing, Sam Ingersoll, and Sangbae Kim. *Contact Model
  Fusion for Event-Based Locomotion in Unstructured Terrains.* ICRA 2018, pp. 4399–4406.
  DOI [10.1109/ICRA.2018.8460904](https://doi.org/10.1109/ICRA.2018.8460904).
- Michael Bloesch, Marco Hutter, Mark Hoepflinger, Stefan Leutenegger, Christian Gehring,
  C. David Remy, and Roland Siegwart. *State Estimation for Legged Robots - Consistent
  Fusion of Leg Kinematics and IMU.* RSS 2012. DOI
  [10.15607/RSS.2012.VIII.003](https://doi.org/10.15607/RSS.2012.VIII.003).
- Amir Beck and Marc Teboulle. *A Fast Iterative Shrinkage-Thresholding Algorithm for
  Linear Inverse Problems.* SIAM J. Imaging Sciences 2(1):183–202, 2009. DOI
  [10.1137/080716542](https://doi.org/10.1137/080716542) (FISTA, the contact-force solver).

**Values in the shipped configs**
- Yitang Li, Zhengyi Luo, Tonghe Zhang, Cunxi Dai, Anssi Kanervisto, Andrea Tirinzoni,
  Haoyang Weng, Kris Kitani, Mateusz Guzek, Ahmed Touati, Alessandro Lazaric, Matteo
  Pirotta, and Guanya Shi. *BFM-Zero: A Promptable Behavioral Foundation Model for
  Humanoid Control Using Unsupervised Reinforcement Learning.* ICLR 2026, arXiv:2511.04131.
  Code: <https://github.com/LeCAR-Lab/BFM-Zero>.
- Ashish Kumar, Zipeng Fu, Deepak Pathak, and Jitendra Malik. *RMA: Rapid Motor
  Adaptation for Legged Robots.* RSS 2021. DOI
  [10.15607/RSS.2021.XVII.011](https://doi.org/10.15607/RSS.2021.XVII.011),
  arXiv:2107.04034.
- Alexis Conneau, Kartikay Khandelwal, Naman Goyal, Vishrav Chaudhary, Guillaume Wenzek,
  Francisco Guzmán, Edouard Grave, Myle Ott, Luke Zettlemoyer, and Veselin Stoyanov.
  *Unsupervised Cross-lingual Representation Learning at Scale.* ACL 2020, pp.
  8440–8451. DOI [10.18653/v1/2020.acl-main.747](https://doi.org/10.18653/v1/2020.acl-main.747).
- Naveen Arivazhagan, Ankur Bapna, Orhan Firat, Dmitry Lepikhin, Melvin Johnson, Maxim
  Krikun, Mia Xu Chen, Yuan Cao, George Foster, Colin Cherry, Wolfgang Macherey, Zhifeng
  Chen, and Yonghui Wu. *Massively Multilingual Neural Machine Translation in the Wild:
  Findings and Challenges.* arXiv:1907.05019, 2019.
- Bo Ai, Liu Dai, Nico Bohlinger, Dichen Li, Tongzhou Mu, Zhanxin Wu, K. Fay, Henrik I.
  Christensen, Jan Peters, and Hao Su. *Towards Embodiment Scaling Laws in Robot
  Locomotion.* CoRL 2025, PMLR 305:3483–3515, arXiv:2505.05753.

## Paired FD angular training

### What failed in the earlier FD run

The diagnosis concerns FD's base-angular output: predicted normalized base
angular acceleration given the current observation history and applied effort.
Joint and base-linear FD errors are evaluated separately. Variant 0 is the
executed effort; probe variants change effort at the same initial state. Zero
keeps the same inputs and labels and replaces the angular prediction with
\(\hat{\boldsymbol\alpha}=\mathbf 0\). Its error uses the same normalization:

\[
\ell_{\mathrm{angular}}(v)
=\frac{\lambda_{\mathrm{base}}}{6}
\left\lVert\hat{\boldsymbol\alpha}_v-\boldsymbol\alpha_v\right\rVert_2^2.
\]

The checkpoint-10000 diagnosis found two problems on eligible validation labels:

1. Executed angular MSE was 13.55, versus Zero's 5.81 (2.33 times larger).
   The readout introduced substantial executed prediction error.
2. Probes contributed 96.8% of total angular squared error. Procedural humanoid
   probes contributed 68.2% and G1 probes 22.1%; the highest-error 1% of variants
   contributed 48.6%. Shared absolute MSE therefore emphasized large probe
   residuals while executed accuracy remained poor.

Continuing the original objective showed a tradeoff: from checkpoint 30000 to
40000, probe MSE improved from 124.61 to 114.55 while executed MSE worsened from
8.71 to 10.93. This motivated separate executed anchors, paired action changes,
robust residual penalties, and source-local probe protection. Error contribution
is a squared-error statistic; gradient contribution is measured separately in
the [checkpoint-40000 audit](#local-validation-at-checkpoint-40000).

The optional `fd_base_loss: "paired"` profile separates executed anchors from
counterfactual action changes. It requires grouped variants, observed FD context,
`fd_angular_calibration: true`, and saved training-source statistics. Existing
profiles retain their MSE objective and checkpoint format.

The correction reads the action-mixed encoder pool, the original angular
prediction, and six summaries comparing current applied effort with the previous
requested effort in the causal observation history. It never reads source IDs,
executed/probe flags, acceleration labels, or future observations. Source IDs and
variant pairing affect supervision only. The correction starts as identity and
preserves the three base-linear components exactly.

For normalized angular residuals \(e_v=\hat\alpha_v-\alpha_v\), let \(v=0\)
denote the executed variant. The angular training objective is

\[
\mathcal L_{\mathrm{angular}} =
\operatorname{Huber}_1(e_0/s_c)
+0.1\operatorname{Huber}_1\left(
\frac{e_v-e_0}{\sqrt{1+\operatorname{mean}[(\alpha_v-\alpha_0)^2]}}
\right)
+0.3\operatorname{Huber}_3(e_v/p_c)
+30\operatorname{mean}_c\left[
\operatorname{ReLU}\left(
\operatorname{mean}_{v\in c,\,v>0}
\frac{e_v^2-\operatorname{stopgrad}(\tilde e_v^2)}{p_c^2}
\right)\right].
\]

Component means include angular coordinates; the second and third terms use
eligible probes. Here \(\tilde e\) is the uncalibrated readout's residual.
The positive guard is evaluated separately per source, so improvement in one
source cannot cancel a regression in another. It is a soft training penalty;
the offline publication gate separately checks every validation source.
Executed RMS scales \(s_c\) and original probe residual RMS scales \(p_c\)
are estimated only from fitting episodes, with floors \(\sqrt{0.02}\) and 1.
Inverse source population weights apply to the first three terms during normal
training. Uniform-source calibration minibatches already have balanced weights.
Joint FD and base-linear MSE retain their original definitions.

### Reading FD logs

`fd` now reports the optimization objective for this profile. `fd_raw`,
`fd_joint`, `fd_base_linear`, and `fd_base_angular` retain the original MSE
definitions; `fd_raw` equals the sum of these three components. Continue to use
the eligible-row diagnostic, rather than a Trainer mean diluted by unlabeled
batches, to compare executed/probe performance with Zero.
Paired profiles also log `fd_base_angular_SOURCE_KIND_valid_loss`, `zero_loss`,
`to_zero`, and `label_count` for each training source and executed/probe kind.
Empty groups emit counts without a misleading zero-error metric.

| Console metric | Meaning | Comparison |
| --- | --- | --- |
| `loss_fd` | Current optimization objective, including paired angular terms | Its magnitude changes when switching from MSE to paired mode |
| `loss_fd_raw` | Original joint + base-linear + base-angular MSE, averaged over logging batches | Compare only with the same normalization and batch population |
| `fd_base_angular_valid_loss` | Original angular MSE aggregated over eligible variants | Use for raw prediction quality, with source/kind diagnostics |
| `fd_base_angular_SOURCE_KIND_valid_loss` | Raw angular MSE for one source and executed/probe kind | Compare with the matching `fd_base_angular_SOURCE_KIND_zero_loss` |
| `fd_base_angular_SOURCE_KIND_to_zero` | Group error sum divided by matching Zero error sum | Below 1 beats Zero on those samples |
| `fd_base_angular_SOURCE_KIND_label_count` | Eligible variants contributing to that logging interval | Inspect counts alongside errors and ratios |

TensorBoard prefixes these training keys with `train/`. A small `loss_fd` alone
does not establish a reduction in original MSE after changing the objective.
Short training windows can contain few examples or very small Zero errors;
interpret ratios together with absolute errors and counts. Use the fixed
validation diagnostic for model comparisons. Training physics masking and input
specification noise also affect the population seen in live logs.

Prepare and verify a warm start from a complete, uncalibrated checkpoint:

```bash
python scripts/cache_fd_readout.py CONFIG CHECKPOINT --output FEATURES
python scripts/repair_fd_readout.py CHECKPOINT FEATURES --output REPAIR
python scripts/diagnose_fd_model.py CONFIG REPAIR/model --output AUDIT
```

For an exact comparison with cached features, pass
`--collator-rng-state FEATURES/eval_collator_rng.pt --batch-size 8` to the
diagnostic. This pins input specification noise independently of parameter
initialization in models with additional layers. The feature cache defaults to
all G1 training states and caps other records at the requested frame count.

The cache pins weight/configuration hashes and disjoint raw episode IDs. Fitting
uses original training episodes; `episode % 5 == 0` within that split is reserved
for choosing the calibration update. Original validation labels never enter
gradient updates. This checks held-out episodes of represented embodiments,
not generalization to unseen robots. The diagnostic still uses original labels,
all eligible validation states, and the original MSE normalization. No labels
are clipped and no high-error samples are removed.

Publication requires every source's executed error to beat Zero, every source's
probe error to improve over the same base checkpoint, and lower absolute error
on both that checkpoint's fixed worst 1% cohort and the independently selected
new worst 1% cohort. The report also includes P99 and the
new worst-1% error share: this share can increase when ordinary samples improve
faster. A robust objective controls gradient domination; it does not guarantee
that the raw long-tail error distribution becomes uniform.

The published `REPAIR/model` is model-only and is used with `init_from` in a new
output directory. Initialize a fresh optimizer because the objective and
parameter set changed. Do not optimizer-resume an MSE checkpoint into a paired
profile. Keep the original complete checkpoint, optimizer, and logs available.

### Local validation at checkpoint 40000

The December 2 repair used 70,231 original training states and all 10,792
eligible validation states (32,376 variants). Calibration update 3800 was chosen
using the internal training-episode holdout. The saved model was then evaluated
through its complete CPU forward pass with identical noise, targets, and variant
IDs. All 499 original parameter tensors remain bitwise identical; only the six
calibration parameter tensors were added.

| Source | Executed before | Executed after | Zero executed | Probe before | Probe after |
| --- | ---: | ---: | ---: | ---: | ---: |
| ANYmal | 0.0691 | 0.0177 | 0.0641 | 0.7080 | 0.3229 |
| G1 | 54.4110 | 3.2446 | 13.8208 | 216.0533 | 182.7106 |
| Go1 | 0.7054 | 0.0400 | 0.4301 | 3.3176 | 2.2137 |
| Procedural humanoid | 4.4538 | 0.5176 | 5.1496 | 138.0828 | 123.0315 |
| Procedural quadruped | 12.5499 | 0.6168 | 7.1408 | 73.5432 | 39.9275 |
| All | 10.9302 | 0.7644 | 5.8127 | 114.5504 | 95.7427 |

These are original normalized angular MSE values, not the paired objective.
The original worst 324 variants improved from 3377.96 to 2776.35 MSE (17.8%).
Selecting the worst 324 variants independently after correction gives 3046.73
(9.8% below the original worst cohort); P99 fell from 1436.09 to 1143.06.
The new top-1% error share remains 47.6%, versus 42.3% before correction, because
the overall error decreased faster than the tail. Raw long-tail concentration
has not disappeared.

On this fixed validation population, the worst 1% contributed 15.1% of summed
per-variant angular prediction-gradient norms under raw MSE, versus 0.185% under
the paired objective. Probe gradient share changed from 96.5% to 18.9%. These are
gradients with respect to predictions, not encoder parameter gradients or a
guarantee about every future training batch. The source-local MSE guard was zero
on this population; its role during training is to penalize probe regressions.

Artifacts are in `runs/diagnostics/fd_repair40000/`: `report.json` records fitting
and tail metrics; `full_model/summary.json` and `frames.csv` record the complete
model evaluation; `verification.json` records tensor and cohort equality;
`gradient_audit.json` records the gradient comparison. Earlier checkpoint-30000
candidates failed the per-source probe gate and were not published.

The warm-start profile
`configs/pretraining/local_poc_large_fd_balanced_v4.json` initializes from the
verified model at `runs/diagnostics/fd_repair40000/model`. This local profile needs
that generated warm-start artifact. It uses a fresh optimizer, peak learning rate
0.0002, 303,360 remaining encoder updates, and evaluation batches of 256. The
original checkpoint-40000 and optimizer were preserved in the v3 output
directory during migration. Historical model files may subsequently be cleaned
up; the scratch profile does not require them.
New run step numbers start at zero; add 40,000 for cumulative encoder updates.

### Retrain from random weights

The launcher defaults to
`configs/pretraining/local_poc_large_fd_balanced_v4_scratch.json`. This profile
has no `init_from`, starts all trainable weights and optimizer state afresh, and
trains for the full 20 epochs in a separate output directory. Start it with:

```bash
bash scripts/run_pretraining.sh --no-resume
```

Checkpoint frequency and retention follow `save_steps` and `save_total_limit`
in the selected JSON. With `save_total_limit` omitted, all saved checkpoints are
retained. Read the current JSON when checking these settings; local overrides
can change both values. Checkpoints are written under its configured
`output_dir`, which can be outside the repository. Existing run directories are
not cleaned by starting this profile.
Its loss statistics live in
`configs/pretraining/fd_balanced_training_statistics.json`; deleting historical
model weights does not remove this dependency. These are fixed positive scalar
scales and source weights estimated from original training episodes during the
checkpoint-40000 repair, including the training-only probe residual RMS. They
contain no model parameters or validation statistics. Prepared trajectory caches
are still required by the data configuration.

The preceding validation table describes the calibrated checkpoint-40000 model.
A randomly initialized run needs its own validation; those measured improvements
do not describe the scratch model at initialization.

### Progress bar and resuming

Both local v4 JSON profiles set `disable_tqdm: false`. Trainer reads this setting
at startup, so changing the file affects the next launch. Initial data loading
and CUDA compilation can delay the first visible training updates.

To continue an existing run with the progress bar enabled, wait for a complete
checkpoint, interrupt the current process with `Ctrl+C`, and relaunch:

```bash
bash scripts/run_pretraining.sh --resume auto
```

The launcher restores the latest complete checkpoint in the selected profile's
output directory. Updates after that checkpoint are not restored. Use
`--no-resume` to start with the selected JSON's initialization: the scratch
profile initializes randomly, while the warm-start profile loads `init_from`.
Choose an unused output directory for a separate experiment; disabling resume
does not clean an existing directory. Launch one training process per allocated
GPU unless the run was explicitly configured otherwise.

### Validation timing and checkpoint waits

The inherited Trainer option is `eval_on_start` (default `false`); this entry
point has no `eval_first` alias. Set it in the training JSON to run the complete
validation pass before the first optimizer update of a launch, including a
launch that resumes from a checkpoint. It keeps the normal `eval_strategy` and
`eval_steps` schedule. For example:

```json
{
  "per_device_eval_batch_size": 128,
  "eval_on_start": true
}
```

Merge these fields into the existing JSON. `per_device_eval_batch_size` controls
validation independently of the training batch size; `eval_on_start` evaluates
the full selected validation split, not just one batch. Both options are read
at startup.

Trainer validation evaluates the complete selected evaluation split and all
enabled task losses. It covers more states than the eligible-base-only FD
diagnostic. For the current local subset, 271,464 states at evaluation batch
size 256 require 1,061 batches. Robot joint counts and batch shapes can change
across that sequence, so progress need not advance at a constant rate.

The single-GPU FP32 evaluation path caches at most two CUDA Graph input shapes.
A cache miss runs three warmup forwards and one capture before replay. This can
cause local pauses at shape changes. It does not establish the cause of a
whole-pass slowdown: compare `eval/runtime`, `eval/samples_per_second`, and
`eval/steps_per_second` between completed passes, and inspect GPU/worker activity
while a pause occurs. High GPU utilization or little free VRAM alone does not
identify the slow operator or establish memory paging.

When evaluation and saving are scheduled at the same update, the installed
Trainer performs evaluation before saving the checkpoint. A long validation
can therefore delay the checkpoint for that update. Interrupting at that point
does not persist updates since the preceding complete checkpoint. Changing JSON
batch sizes or evaluation options affects a subsequent launch, not a process
that already read its arguments.
