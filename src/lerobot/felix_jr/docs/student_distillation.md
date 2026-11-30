# The student: distilling the teacher onto the wrist camera (plan, 2026-11-26)

The third step of the vision line (`sim2real_grasp.md`, "The vision roadmap"): the privileged teacher
(`rl_experiments.md`) distilled into a policy that sees what the robot sees: the wrist camera through the frozen
DINOv2-S and the cylinder heads, plus proprioception. Here: what the papers we follow did, what that means for us, and
the experiments in order. Nothing below is built yet.

**Where it starts (2026-11-28):** after the look's augmentations (`sim2real_grasp.md`, "The vision roadmap"), D0 and
D1 below. The student's eyes are the probe (v224 for now: 9-16 mm on the real sessions); it reads the probe's refined
cylinder, filtered across frames (the running mean, reset at contact), and proprioception, so the probe's later
improvements carry over without retraining the student's machinery.

**Step (a), the data (built 2026-11-28):** `probe_data` records with each frame the teacher's action at the state the
frame shows (its Gaussian's mean: the action executed next, before the exploration noise), the actor's whole
observation (`obs`; its columns by term in the summary's `actor_terms`: the student swaps `object_in_root`,
`object_in_pinch` and `object_size` for its estimate; the teacher's own carry its observation noise, a mm or so), the
episode (`episode`: runs of consecutive frames, `--every 1`, split at resets) and the teacher's action spread
(`action_std`: the loss's weights). **Step (b), built (2026-11-28):** `student_train`: the frozen probe over every frame once (cached; a prior head from the
head camera's simulated fit), its estimate optionally filtered over each run (`--filter mean`: the running mean in the
base frame, reset when grasped), put in the actor's object columns (pinch and base frames, the size), the teacher's
actor as the start (`load_teacher`: rebuilt from its checkpoint, the normalizer and the MLP: it gives the teacher's
recorded actions to 2e-12), the squared error weighted by 1/std^2. Reported: the teacher with its own inputs (the
floor), the teacher with the probe's estimate (the start), the student. **Step (c), built (2026-11-28):** `probe_loop --student <student.pt>`: the `student` condition (the student drives,
given the probe's estimate as it was trained: `probe_mean`, the running mean, or `probe`), beside the teacher's
conditions; the probe a prior head now too (the head camera's fit simulated at each episode's reset: the truth plus
`HeadErrors`, kept in the root frame), the frames resized to the head's size. The comparison: the teacher with the
truth, the teacher with the probe's filtered estimate (`probe_mean`), the student with the same.

**D1's first result (runs `20261129_110047`, `20261129_111232`, 2026-11-29):** the teacher `20261125_154528`
(`model_600`), one round of its rollouts on `multi2_train` (120,832 frames, `--every 3`; 30,208 held out on
`multi2_test`), the probe v224 (`iter3_separate`, a prior head), `--filter mean`, 30 epochs (seconds). The first run
had a bug: the prior head's prior (the head camera's fit) followed the object in training (`head_prior.priors`: the
truth plus the episode's error, each frame) but stayed on the table in the loop, so lifted the probe was pulled back
down (the teacher with the probe 6.5 % held at the end, held at some point 88 %). Now in both the fit moves with the
jaws once grasped (`student_train.carried_priors`, `probe_loop.Inputs._prior`). With it, the closed loop on
`multi2_test` (1024 worlds, an episode each):

| condition | held at the end | held at some point |
| --- | --- | --- |
| the teacher, the truth | 90.7 % | 98.2 % |
| the teacher, the probe's running mean | 62.4 % | 87.4 % |
| the student, the same | 52.0 % | 91.9 % |

Offline the student is far closer to the teacher's actions (held-out weighted error 6.48 for the teacher given the
probe's estimate, 0.39 for the student), yet in the loop it holds less: it grasps more often (91.9 % against 87.4 %)
and loses more holds. Cloned from the teacher's states only, it meets states of its own it never saw: the
distribution shift D2 is for. Not yet checked: seeds; more data (one round); the loop's running mean over every step
against the training's over every third frame.

**D2, built (2026-11-29):** `student_dagger`: from a D1 student (or the teacher's weights), each iteration every
training world plays an episode's length (1024 worlds), the student given the probe's running mean
(`probe_loop.Inputs("probe_mean")`), the teacher labelling every step from its own observation; who drives is drawn
per episode (the teacher with probability beta, falling linearly to 0: default 0.5 over 4 iterations), the action
with `probe_data`'s exploration noise. Every (input, label) kept (42 + 6 numbers a step: 20 iterations ~7M steps,
~1.4 GB on the GPU), the student trained 2 passes over all of it after each iteration (AdamW, 1e-4, the 1/std^2
weights from the checkpoint's `std_param`). Every 2 iterations the student alone on the held-out pool
(`probe_loop.run`); `student.pt` (`probe_loop --student` reads it), `best.pt`, `metrics.json` (per iteration: beta,
the student's share of steps, the loss on the new states before training on them, held at the end by pool, why holds
broke). First runs: from D1's student, beta 0.5 over 4 iterations against beta 0 throughout (~1 h a pod,
`cloud/scratch/scripts/dagger_run.sh`).

**D2's result (run `20261129_120349`, 2026-11-29):** from D1's student (52-54 % held at the end), 1024 worlds an
iteration, on `multi2_train`, scored alone on `multi2_test` (1024 worlds, an episode each; two scorings of the same
student differ by ~1 point):

| iteration | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| beta 0.5 falling to 0 over 4: held at the end | 53.6 | 78.2 | 81.7 | 85.3 | 84.9 | 84.3 | 86.7 | **87.1** |
| its loss on the new states (before training) | | 3.43 | 2.43 | 2.41 | 2.22 | 1.89 | 1.81 | 1.64 |
| beta 0 (the student drives from the start) | 52.4 | 77.2 | 82.7 | 85.5 | 85.4 | 85.1 | 86.4 | (stopped) |
| its loss on the new states | | 5.23 | 2.91 | 2.35 | 1.83 | 1.92 | 2.02 | |

- **DAgger closes ~90 % of the gap:** 53.6 % to 87.1 %, the teacher with the truth 90.7 %, with the probe's running mean
  62.4 %: the student given the same estimate does far better than the teacher given it. Most of it in the first 6
  iterations (~10 minutes); after, its loss on its own states still falls while held at the end creeps (85-87 %).
- **What it fixed: the tipped holds.** Held then lost 38.6 % -> 10.4 % of episodes, never held 7.8 -> 2.4 %. Of the
  broken holds, tipped past the held limit 77 % -> 42 % (29.7 % of episodes -> 4.4 %: the teacher straightening a
  bottle its estimate says leans, `sim2real_grasp.md`, "The closed-loop test"); a finger off now the larger share
  (8.5 -> 5.9 % of episodes). By start pool at iteration 20: attack 85.6, at object 94.2, in jaws 82.6, lifted 86.1.
- **The teacher's early share buys nothing from a warm start:** with beta 0 the first iteration's new states are twice
  as far from what it knew (loss 9.77 against 4.57), and by iteration 4 it is level. Later runs: beta 0.
- Not run: seeds; more worlds an iteration; the remaining gap's cause (the information gap, D4, or memory, D3).

**The image student, built (2026-11-29):** `image_student`: no privileged inputs. It reads the wrist frame through
frozen DINOv2-S (blocks 9-12's patch tokens, the probe's camera augmentations), the head camera's fit (simulated, carried
with the jaws: real information on the robot) and the actor's 28 other columns (normalized by the teacher's statistics).
The prior and the observations through an MLP (the context); 4 learned queries plus the context attend over the
projected patches (256 wide, a learned position embedding); the teacher's widths (512-256-128, ELU) to the action; an
auxiliary head to the cylinder (`probe_train.loss`, weight 0.5). Cloned on `probe_data`'s recordings (the teacher's
action weighted by 1/std^2, as the slot student), from scratch. `probe_loop --student` drives with it (the
`prior_only` inputs: the head's fit kept, the observation left as it is). Not yet: memory (D3), DAgger for it (a
rolling buffer of frames: its inputs ~150 kB a step), the deformable sampling as its first layer.

**The image student's first result (run `20261129_121437`, 2026-11-29):** cloned on one round (120,832 frames,
`multi2_train`, `--every 3`, 30,208 held out), 15 epochs (~37 s each on an RTX 4090), `--camera-augment --augment`,
the auxiliary weight 0.5. Offline the best student yet: its held-out weighted action error 0.274 (the slot student's
D1 0.386), still falling (train 0.195); its auxiliary cylinder 6.3 mm (the centre, frames in view). In the loop
(`multi2_test`, 1024 worlds): **34.3 % held at the end** (held at some point 69.5 %; held then lost 35.3 %, never
held 30.5 %), the teacher with the truth 92.5 % the same run. By start pool: attack 16.3, at object 47.0, in jaws 36.7,
lifted 36.4. Its broken holds tip (71 %), as the slot student's before DAgger. Read: distribution shift, stronger than
the slot student's (better offline, worse in the loop), and the far starts the worst (the object small; no memory
where the slot student had the running mean). Next: more rounds (data's effect), then DAgger for it.

**Data, then DAgger for the image student (runs `20261129_131803`, `20261129_132201`, 2026-11-29):** three rounds
(362,496 frames; recording ~2 minutes), 15 epochs (~100 s each): held-out action error 0.188 (one round 0.274), the
auxiliary cylinder 4.7 mm (6.3), still falling; in the loop **55.1 %** held at the end (one round 34.3 %; attack starts
48.0 %, 16.3), level with the slot student's D1 (52-54 %) with no privileged input and no probe. Then `image_dagger`
from it (beta 0; every 3rd step kept, a 120k-frame ring; 1000 batches of 256 an iteration, a quarter from the
three-round recording; ~3.7 minutes an iteration):

| iteration | 0 | 2 | 4 | 6 | 8 | 10 |
| --- | --- | --- | --- | --- | --- | --- |
| held at the end | 57.8 | 54.5 | 71.0 | 72.6 | 75.5 | **75.9** |
| held then lost | 27.5 | 31.5 | 20.4 | 19.8 | 18.1 | 15.1 |
| never held | 14.6 | 14.0 | 8.6 | 7.6 | 6.4 | 9.0 |
| its loss on the new states | | 13.7 | 7.7 | 7.4 | 3.0 | 3.2 |

- Slower than the slot student's DAgger (81.7 % by iteration 4, 87.1 % at 20): its loss on its own states rose for the
  first iterations (10.9, 13.7: the ring holds about one iteration, new states each time) before falling.
- The grasps came first (never held 14.6 -> 6-9 %; attack starts 52 -> 72 %); the holds are what is left (held then
  lost 15 %, the slot student's after DAgger 10 %), of them tipped 59 %, a finger off 40 %.
- Its loss on its own states (~3) still twice the slot student's at the end (1.6): continued 10 more iterations
  (`20261129_144535`, from its student: the ring and the optimizer start afresh).

**Ten more iterations (run `20261129_144535`, from the iteration-10 student; the ring and the optimizer afresh):**

| iteration (continued) | 0 | 2 | 4 | 6 | 8 | 10 |
| --- | --- | --- | --- | --- | --- | --- |
| held at the end | 75.2 | 74.9 | 80.8 | 79.2 | 84.3 | **84.9** |
| held then lost | 16.2 | 18.9 | 15.1 | 14.6 | 11.4 | 10.9 |
| never held | 8.6 | 6.2 | 4.1 | 6.3 | 4.3 | 4.2 |
| its loss on the new states | | 3.74 | 3.45 | 2.86 | 3.04 | 2.37 |

- **The image student at 84.9 %** after 20 DAgger iterations (~75 minutes), the slot student 87.1 % (it reads the
  probe), the teacher with the truth 91.5-92.5 %: no privileged input, no probe. By start pool: attack 81.7, at object
  87.9, in jaws 82.2, lifted 87.6. Its broken holds (10.9 % of episodes): a finger off 62 %, tipped 40 % (the slot
  student's tipping, fixed for it too).
- Still rising (its loss on its own states 2.4, the slot student's 1.6): more iterations, more worlds an iteration, a
  bigger ring are each cheap.
- Its frozen DINOv2-S reads simulated frames: on the robot what counts is the real frames' look (the probe's measured
  gap: `sim2real_grasp.md`), now for a policy rather than an estimate.
- Films: `probe_loop --student <image student.pt> --film 16` (the wrist frame with the true axis green and its
  auxiliary cylinder red: what it sees, not what it acts on).

**The image students on the real sessions (2026-11-29): not a fair test.** On the dev sessions (probe3_cyl50_sheet,
probe2_cyl50) and their twins (`probe_twin`, now with each twin's actor observation, the robot still), the auxiliary
cylinder is 58-92 mm off on the twins as on the real frames (the depth 6-8 cm short), where on its own rollouts it is
4-6 mm (checked on frames recorded here: 4.3 mm cloned, 5.8 after DAgger). The sessions' views are 8-17 cm from the
object (median 10 cm: chosen for the probe, whose view-pose data matched them); the student's training frames are the
teacher's rollouts, 1-10 cm (median 2.3, 90 % under 5.5; the attack starts 4-10 cm, closing in). Real frames moved its
action 5-8x more than the twins' looks did (DAgger 20: 1.3-1.8 against 0.24-0.27, weighted), but out of its range.
Needed: a real session at the policy's distances (from the attack pose in, 1-10 cm), the same two measures (the
auxiliary cylinder against the truth, real and twin; the action real against twin).

**Caveat to the real-session check above (found 2026-11-30):** `probe_twin` saved each twin's observation with mjlab's
`observation_manager.compute()`, which returns the observation cached at the reset unless asked to update
(`update_history=True`): the students were given the reset pose's joints, not each frame's, for the real frames and
their twins alike. The comparison was consistent with itself, not representative; fixed (and checked against
`robot_student.Observer`, built apart: the same columns for the same pose).

**On the robot (built 2026-11-30):** the policy runs on the Mac. The Raspberry Pi (`infer_bench`: DINOv2-S and the
image student, a frame) takes 261 ms a step on its CPU (3.8 Hz; int8 358 ms), the Mac 22 ms (CPU, 4 threads; the
GPU 18 ms but a 72 ms p90), the students trained at 34 ms (29.4 Hz).
- **The server's `policy_step`** (`server/motion.py`, `MotionController.policy_step`): one request a step: the goals
  written to the arm's six servos together and the joints read (positions, loads; past the gripper's overload flag,
  which then opens it 5 units), with the wrist camera's newest frame (JPEG) and its time. Each goal kept within 5 deg
  (an arm joint) or 10 units (the gripper: where its servo holds a grip) of the last reading; not while a motion runs;
  between steps the servos hold the last goals.
- **The runner** (`sim2real/robot_student.py`): the harness to the attack point as for a pick (`place_object`, the
  head's fit, a side grasp with the wrist camera above the jaws, `execute(hold=True)`), then the student each step as
  in the simulator: the 28 columns (`Observer`: the joints relative to the simulator's rest pose, its order and units;
  the fingers' give 0, no sensor; velocities from the readings; the gripper's load through the grip trials' fit, the
  arm's 0 by default; the last action), the head's fit as the prior carried with the jaws once the gripper stalls on
  the object (`Prior`, `stalled`), the frame undistorted and resized (`FramePrep`), the delta targets as the
  simulator's action term (`Targets`). `--mode shadow` first: the arm follows the plan (attack to grasp, the jaws
  closed to a stall, the lift), the student runs and is recorded; `--mode drive`: its targets sent. Stopped by the
  steps, the pinch point within 1 cm of the table, an overload, Ctrl+C. Every step recorded (`steps.npz`, `frames/`,
  `inputs.npy`, `trial.json`): a real test set to replay any student on offline.
- **Rehearsed against the fake robot** (`--fake`: no object to place, the calibration's table, its servos' check
  skipped): planning, the attack point, 60 shadow steps at 36 ms a step (the student 22 ms, the socket 1 ms), saved.
- **Placing:** the object's measurements confirmed first (`--object LABEL DIAMETER_MM HEIGHT_MM`, measured); each
  spot's outline shown by the head (`place_object`), the object stood on the printed sheet's ticks (`--target
  sheet`, the default): the head sees the sheet (the trial's truth, `trial.json`'s `sheet_truth`) and the fit is
  checked against it (more than 4 cm off the sheet's middle, or no sheet seen: placed again, asked).
- **The students on the dev sessions, the observation fixed** (the closest frames, 8-9 cm: the edge of their range):
  DAgger 20's cylinder on the right bottle across the frame, too near in depth (38-60 mm off; the 3-round clone
  65-85 mm); over all the sessions' frames 50 / 56 mm (sheet / board; twins 38 / 48), the real look moving its action
  5-7 x the looks' own spread. Not their range: the robot's runs record frames where they act.
- Known gaps: the robot acts on a frame ~1 step old (the inference's time; the simulator's none), the camera's own
  latency on top; the arm's loads uncalibrated (left at 0); the velocities from differences of readings.

**Two students, in order (decided 2026-11-28):** first the teacher's own actor with its object columns (14 of its 42
inputs: `object_in_root`, `object_in_pinch`, `object_size`) filled from the probe's estimate, started from the teacher's
weights: cheap, interpretable (perception and action apart), the machinery's check. Then, the one expected to be better
in the long run: **a student on the image itself**, from scratch, with no privileged fields: DINO's patch features
(frozen) through an attention head (the deformable sampling kept as its first layer) beside the robot's own readings (the
other 28 columns) to the action, the cylinder kept as an auxiliary output (a regularizer, and a check that it sees the
object). The same data serves both (each frame's image, observation and teacher's action). For it the real error must
come in through the image (the rendered cylinder offset from the physical one, the look's work), and DAgger matters more
(from scratch, cloning drifts further).

## What the papers did

**OmniReset** ("Emergent Dexterity via Diverse Resets and Large-Scale Reinforcement Learning", arXiv 2603.15789; our
start pools follow its resets): **offline behavior cloning, no DAgger.**

- 80k teacher rollouts recorded with synchronized images and actions, under heavy visual randomization (920 HDR
  lightings, 957 textures, the camera's pose and field of view jittered, color jitter, blur, grayscale, noise).
- The student: an ImageNet ResNet-18 per camera (front, side, wrist; 224 x 224), the last 5 observations, a Gaussian
  MLP head, end-effector pose deltas at 10 Hz. Deployed on the Gaussian's mean.
- The loss: **KL to the teacher's action distribution plus a pose-reconstruction term**, which together did best.
  About 350k iterations, ~2 days on one H200.
- From 10k to 80k trajectories, the simulator's numbers barely moved, but **the real robot's improved markedly**.
- DAgger and RL fine-tuning from images are left as future work.

**SGS** ("A Balanced Data Diet: Addressing the Exploration Bottleneck in Mega-Scale RL for Robot Control", arXiv
2610.12465): SGS itself is the reset sampler, not the distillation.

- The sampler: a fixed set of configurations (32,768 for manipulation), each one's success over its last 100
  episodes, the next start drawn from a softmax over a Beta-shaped score peaked at a target success (0.5 for
  manipulation; temperature 2; an epsilon keeps every configuration sampled). Training stays at the frontier of what
  the policy can do.
- The teacher: RL on the joints, the last action, a point cloud in the gripper frame (the critic privileged too).
- The student: side and wrist RGB (a ResNet-18 each), the joints, the end-effector pose, the last action.
- **Online DAgger**, in their words instead of OmniReset's collect-then-clone: each iteration "collects one step
  across all environments, updates the student toward the teacher's actions, and discards the data"; 6.67 % of the
  environments held out for evaluation. Not stated: the loss, and whether the student or a mixture acts (DAgger
  implies the student).
- On a UR5e, zero-shot: gear mesh 94 %, rod in hole 61 %, nut and bolt 37.5 %, with the student close to the teacher
  in simulation (96.4 / 93.4 / 89.1 %): what is lost is lost crossing to the robot.

## Why DAgger matters more for us

The closed-loop test (`sim2real_grasp.md`, "The closed-loop test") gave experiment A's teacher the probe's estimates
in place of the truth: 96.7 % held at the end fell to 74.6 %. Grasps were as good as with the truth; holds broke
afterwards: the teacher steers by its object inputs once holding, and the probe's errors drift slowly (step-to-step
correlation 0.94-0.99), so it straightened a bottle told to lean, or stopped lifting short. Matched noise did the same
(77.9 %), smoothing did nothing (74.1 %).

So a student cloned from the teacher's own rollouts learns from states where its estimate was never wrong; on its own
rollouts it drifts into states the data never had. DAgger trains it on its own states, labeled by the teacher, so it
learns what to do when its view is off: rely on the gripper's pose once holding, not on the drifting estimate.

## The design choices

- **Who acts:** the student, mixed with the teacher at first (with probability beta the teacher's action executes;
  beta from 1 to 0 over the first iterations). The teacher labels every step from the privileged state.
- **The loss:** KL to the teacher's Gaussian (or MSE to its mean; the teacher is PPO's Gaussian, delta joint targets),
  plus the cylinder heads' loss as OmniReset's reconstruction term: the heads keep training on the student's frames.
- **What the student sees:** the wrist frame through frozen DINO; the cylinder estimate (head prior, refined;
  `sim2real_grasp.md`, sub-experiments 0-6) or the head's features directly; proprioception (joints, velocities, the
  gripper's load, the last action). Not the finger contacts (experiment A's teacher does without them).
- **Memory:** the running mean of the per-frame refinements in the base frame (independent per frame, reset at
  contact: `sim2real_grasp.md`, "Across frames"), or a short history (OmniReset's 5 frames), or a recurrent state.
  Without memory, DAgger has to teach the policy to recover from noise a filter would remove.
- **The information gap:** the teacher knows the pose exactly; the student sometimes cannot (the object half out of
  view, occluded by the fingers, or a distractor). Imitating a teacher that knows gives averaged, hesitant actions.
  Two fixes, after a first look: a teacher trained (or fine-tuned) with the probe's error structure on its object
  inputs (`probe_loop`'s matched noise), so what it does is achievable from what the student knows; or the student
  fine-tuned by RL with a BC term after DAgger (both papers' future-work direction).
- **Starts:** our four pools (OmniReset's reset kinds), drawn with SGS's sampler on the student's own success, so
  distillation spends its steps on the starts it still fails (near misses, poor grips).
- **Online, not recorded:** the environment, the renderer, DINO, the heads and the student together on the GPU, every
  frame new (`sim2real_grasp.md`, "Later: training online from the simulator"). A recorded held-out set kept for
  comparisons, and held-out placements as for the teacher.

## The experiments, in order

Each one's measure is the closed-loop test's table: held at the end, held then lost, never held, on the held-out
placements, against the teacher with the truth (96.7 %) and with the probe (74.6 %).

- **D0. The online loop:** the environment, renders, DINO, heads and a student stepping together; the teacher's
  labels per step; throughput against the recorded `probe_data` path. The machinery the rest needs.
- **D1. Behavior cloning (the baseline):** the student trained on the teacher's rollouts only (beta = 1 throughout:
  OmniReset's recipe on our recorded data or the online loop). Measures what distribution shift costs us.
- **D2. DAgger:** beta decaying to 0. The gap from D1 is what distribution shift was costing. Variations: the decay's
  length; the loss (KL or MSE); the auxiliary heads on or off.
- **D3. Memory:** no memory, the running mean, a short history, a recurrent state. Expected to matter most for the
  holds.
- **D4. The information gap:** the student's failures broken down (out of view, occluded, distractor); if they
  cluster where the student cannot know, the teacher trained with matched noise and D2 again.
- **D5. SGS's sampler** over the starts, on the student's success.
- **D6. Scale:** more distillation steps and looks before more architecture (OmniReset: data bought the real robot's
  transfer when the simulator's numbers had stopped moving). Distractors (`sim2real_grasp.md`) in by then.
- **D7. RL fine-tuning of the student** (PPO with a BC term), only if D2-D6 leave a gap to the teacher in simulation.
- **Then the robot:** the student on the real arm, against the baseline by hand (`wrist_contacts`).

## Open questions

- Is the student's object input the cylinder estimate (interpretable, the filter's natural input, the heads'
  accuracy measurable on the robot) or the head's features (more information, nothing to check)? D1 can try both.
- Whether the teacher needs retraining for the information gap at all, or DAgger on the student's states is enough.
- The left arm: a second student, the same student mirrored, or one trained on both.
- The robot's ground truth (bottles at measured spots on a printed grid, `sim2real_grasp.md`) for the estimate's
  bias, which no filter or DAgger removes.
