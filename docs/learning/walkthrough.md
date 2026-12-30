# MicroDuck learning walkthrough (MacBook M3 + cloud GPU)

Work through the stages in order. Each one has a goal, commands, a **Done when** check and a few
questions to answer in your own words before moving on.

Run every command from the repo root (`microduck_rl/`).

- [ ] Stage 0: Understand the pieces
- [ ] Stage 1: Set up the Mac
- [ ] Stage 2: Look at the robot
- [ ] Stage 3: Run pretrained policies
- [ ] Stage 4: Observations, actions and rewards
- [ ] Stage 5: Train on the Mac (tiny run)
- [ ] Stage 6: First cloud GPU run
- [ ] Stage 7: Reproduce the walking baseline
- [ ] Stage 8: Experiments
- [ ] Stage 9: Cameras, audio and beyond

**What has been tested:** the commands in stages 1–5 and the camera snippet in stage 9 were run on
an M3 Pro (2026-12-25, `develop` branch), checking terminal output rather than the viewer windows.
The cloud commands in stages 6–8 were checked against the code and the current docs but **not run**,
because no Hugging Face login was set up.

---

## Stage 0: Understand the pieces

| Repository | What it is | Do you need it? |
|---|---|---|
| [`microduck_rl`](https://github.com/pollen-robotics/microduck_rl) | Simulation, training, export (Python) | Yes, this one |
| [`microduck`](https://github.com/pollen-robotics/microduck) | Software that runs on the real robot (Rust) | Not for learning RL |

The loop you will be learning:

```
MuJoCo simulation ──obs──▶ policy (neural net) ──action──▶ simulated servos
        ▲                                                         │
        └───────────── PPO improves the policy from reward ◀──────┘
                                   │
                          export to ONNX ──▶ run it anywhere (your Mac, a real duck)
```

| Where | What you do there |
|---|---|
| Your Mac | View the robot, run policies, export, short sanity-check training on the CPU |
| Cloud GPU | Real training (thousands of simulated robots in parallel) |

MuJoCo is the physics engine. [mjlab](https://github.com/mujocolab/mjlab) runs many copies of it in
parallel (through MuJoCo Warp). PPO (from the `rsl_rl` library) is the learning algorithm.

**Questions:** What does the policy receive, and what does it output? Why does training need many
robots at once, while running a policy needs only one?

---

## Stage 1: Set up the Mac

Install [uv](https://docs.astral.sh/uv/) if you don't have it (`brew install uv`), then:

```bash
uv sync           # creates .venv with Python 3.12 and all dependencies
uv run list-envs  # prints every task you can train or play
```

`uv run <command>` runs a command inside `.venv`, so you never need to activate it.

You do not need CUDA, the `microduck` repo, or any global Python packages.

> Your checkout has uncommitted changes to `pyproject.toml` and `uv.lock` (a `mujoco>=3.10.0`
> line). `mjlab` already installs MuJoCo, so if you added it only to get the viewer working, you can
> undo it with `git restore pyproject.toml uv.lock`.

**Done when:** `list-envs` shows tasks such as `Mjlab-Velocity-Flat-MicroDuck`.

---

## Stage 2: Look at the robot

```bash
uv run python -m mujoco.viewer --mjcf="$PWD/src/mjlab_microduck/robot/microduck/scene_walk.xml"
```

Two things matter on macOS:

- Use `python`, not `mjpython` (which crashes this viewer).
- Keep the `$PWD/` so the path is absolute. Opening the window changes Python's working folder, so a
  relative path fails with `ParseXML: Error opening file` and leaves an empty scene.

Try this in the viewer:

- Space pauses and resumes. Backspace resets.
- Double-click a body to select it, then Ctrl + right-drag to push it.
- Open the right panel and move the **Control** sliders to drive individual joints.

No policy is running here, so the robot only holds (or fails to hold) the positions you give it.

Print the joints and their limits:

```bash
uv run python - <<'EOF'
import mujoco
m = mujoco.MjModel.from_xml_path("src/mjlab_microduck/robot/microduck/scene_walk.xml")
print("joints driven:", m.nu, "| mass (kg):", round(float(sum(m.body_mass)), 3))
for i in range(m.nu):
    j = m.actuator_trnid[i, 0]
    low, high = m.jnt_range[j]
    print(f"{i:2d} {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j):16s} [{low:+.2f}, {high:+.2f}] rad")
EOF
```

You should see 15 joints and about 0.82 kg:

| Index | Group | Joints |
|---|---|---|
| 0–4 | Left leg | hip_yaw, hip_roll, hip_pitch, knee, ankle |
| 5–8 | Neck and head | neck_pitch, head_pitch, head_yaw, head_roll |
| 9 | Mouth | mouth |
| 10–14 | Right leg | hip_yaw, hip_roll, hip_pitch, knee, ankle |

The XML viewer uses simple position actuators. Training uses a more realistic motor model, **BAM**
(voltage, friction, delay), which is a large part of what lets a policy work on real hardware.

**Done when:** you can name the joints and have moved a few of them.

**Questions:** Which joints matter most for walking? Why might the head's weight make balance harder?

---

## Stage 3: Run pretrained policies

Download the official policies (small files, git ignores them):

```bash
uv run hf download pollen-robotics/microduck-policies \
  velstand.onnx alpha_walking.onnx alpha_stand.onnx \
  --local-dir policies
```

Run `velstand` (walks, stands still, and gets up after falling):

```bash
uv run mjpython scripts/infer_policy.py --walking policies/velstand.onnx --new-cmd-obs
```

Here you **do** need `mjpython`. **Type the keys in the terminal**, not in the viewer window.

| Key | Effect |
|---|---|
| Up / Down | Walk forward / backward |
| Left / Right | Step sideways |
| A / E | Turn |
| Space | Stop |
| P | Push the robot |
| H, then arrows | Move the head (H again to leave) |
| Q | Quit |

The terminal prints achieved against commanded speed once a second. In the test run, a 0.30 m/s
command produced about 0.15 m/s. A command is a request, and the policy only approximates it.

**Policy shapes.** The official policies take 61 numbers and output 14 (made before the mouth
joint existed). This repo now trains 65 inputs and 15 outputs. `infer_policy.py` handles both.

**Done when:** the robot walks, survives a push or gets back up, and stops on Space.

**Questions:** What happens after a hard push? How is achieved speed different from commanded speed?

---

## Stage 4: Observations, actions and rewards

This is the core of the project. Read these files alongside the tables:

- [`layout.py`](../../src/mjlab_microduck/core/layout.py): the exact order of every input and output
- [`tasks/velocity/`](../../src/mjlab_microduck/tasks/velocity): the walking task (`task.py`) and its numbers (`settings.py`)
- [`mdp/`](../../src/mjlab_microduck/mdp): custom reward and observation functions (standard ones, such as `air_time`, come from mjlab)
- [`architecture.md`](../architecture.md): how the code is organised
- [`AGENTS.md`](../../AGENTS.md): lessons learned the hard way (read "Reward design")

**Timing:** physics runs every 5 ms, and the policy acts every 4 physics steps (50 Hz). A training
episode lasts up to 20 s.

**Observation (65 numbers, what the policy "senses"):**

| Slice | Content | Size |
|---|---|---|
| 0–2 | Angular velocity (gyroscope) | 3 |
| 3–5 | Gravity direction in the body frame (which way is down) | 3 |
| 6–20 | Joint angles relative to the home pose | 15 |
| 21–35 | Joint velocities | 15 |
| 36–50 | Previous action | 15 |
| 51–53 | Velocity command (forward, sideways, turn) | 3 |
| 54–57 | Head pose command | 4 |
| 58–63 | Body pose command | 6 |
| 64 | Mouth command | 1 |

There is no camera and no direct measurement of walking speed. The **critic** (used only during
training) does get extra information, such as true velocity.

**Action (15 numbers):** `target joint angle = home angle + action`. The motor model then tries to
reach that angle.

These are not probabilities of choosing between actions. Each number is a continuous value for one
joint, and all 15 are applied together, once every 20 ms. During training, each value is drawn from
a bell curve (Gaussian): the network gives the centre, and a learned spread sets how much it
explores. The exported policy uses only the centre, so the same input gives the same output.

**Rewards** of the walking task (positive weight = encouraged):

| Term | Weight | Meaning |
|---|---|---|
| `track_linear_velocity` | 2.0 | Move at the commanded speed |
| `track_angular_velocity` | 2.0 | Turn at the commanded rate |
| `upright` | 2.0 | Keep the body level |
| `air_time` | 3.0 | Lift the feet, don't shuffle |
| `head_pose_tracking` | 2.0 | Follow the head command |
| `pose` | 1.0 | Stay near a natural posture |
| `action_rate_l2` | -0.1 | Don't jitter |
| `foot_clearance` | -2.0 | Don't drag the feet |

**Domain randomization** varies mass, friction, motor strength, sensor errors and pushes during
training, so the policy doesn't depend on one exact simulator.

**Curricula** change weights and ranges as training progresses (an easy task first).

**Questions:** Why is the previous action an input? A *shuffling gait* means sliding the feet along
the floor instead of lifting them: which rewards prevent it? Which inputs tell the policy that it is
falling?

---

## Stage 5: Train on the Mac (tiny run)

The goal is to see the whole pipeline work, not to get a walking robot.

```bash
uv run train Mjlab-Velocity-Flat-MicroDuck \
  --env.scene.num-envs 64 --agent.max_iterations 5 \
  --agent.logger tensorboard --gpu-ids None
```

| Flag | Meaning |
|---|---|
| `--env.scene.num-envs 64` | 64 robots in parallel |
| `--agent.max_iterations 5` | 5 PPO updates |
| `--agent.logger tensorboard` | Log locally instead of to Weights & Biases |
| `--gpu-ids None` | Use the CPU |

Each iteration collects 24 steps from every robot (64 × 24 = 1536 samples), then updates the
network. This took about one minute in total here, at about 370 steps per second.

A baseline run is about 4096 envs × 24 × 4000 iterations ≈ 390 million steps. At 370 steps/s that
is about 12 days, which is why real training goes to a GPU.

Look at the logs (open <http://localhost:6006>, stop with Ctrl+C):

```bash
uv run tensorboard --logdir logs/rsl_rl
```

Watch your checkpoint in the browser (open <http://localhost:8080>):

```bash
CKPT=$(ls -t logs/rsl_rl/velocity/*/model_*.pt | head -1)
uv run play Mjlab-Velocity-Flat-MicroDuck --checkpoint-file "$CKPT" --num-envs 1 --viewer viser
```

Export it to ONNX and run it like the pretrained one:

```bash
uv run scripts/export.py Mjlab-Velocity-Flat-MicroDuck \
  --checkpoint-file "$CKPT" --num-envs 1 --device cpu --onnx-file policies/smoke.onnx
uv run mjpython scripts/infer_policy.py --walking policies/smoke.onnx --new-cmd-obs
```

It will fall over. That is correct after 5 iterations.

A `.pt` file is a training checkpoint (needed to continue training). An `.onnx` file is the finished
policy (only for running). Always create ONNX with `scripts/export.py`: it includes the input
normalization the network depends on.

**Done when:** you have a `model_4.pt`, a curve in TensorBoard and a `smoke.onnx` that loads.

**Questions:** What is the difference between an environment, a step and an iteration?

---

## Stage 6: First cloud GPU run

Use **Hugging Face Jobs**: the repo supports it directly (`--hf-jobs`). It uploads your code, runs
it on a GPU, saves checkpoints to a private Hub repo and exports the ONNX when training succeeds.

| Option | Price on 2026-12-25 | Notes |
|---|---|---|
| HF Jobs `l4x1` (repo default) | $0.80/h | Built in, start here |
| HF Jobs `t4-small` | $0.40/h | Cheaper and slower, less RAM, not tried with this repo |
| Modal L4 / T4 | about $0.74 / $0.54 per hour, plus CPU and RAM | $30/month free compute on the Starter plan, but this repo has no Modal integration |

Check current prices: [HF Jobs](https://huggingface.co/docs/hub/jobs-pricing), [Modal](https://modal.com/pricing).
At $0.80/h, €100 is more than 100 GPU hours. Modal's free credits are worth adding later, as an
exercise, once the HF route works.

### 6.1 Accounts

1. Hugging Face: add prepaid credits at <https://huggingface.co/settings/billing> (start with about $10).
2. Create a token with **write** access and **Jobs** permission at
   <https://huggingface.co/settings/tokens>, then log in:
   ```bash
   uv run hf auth login
   ```
3. Weights & Biases (training curves). A key already exists in `~/.netrc` on this Mac. On another
   machine: `uv run wandb login`.

The job receives both keys as secrets.

> **The upload includes every file in the repo that git does not ignore**, committed or not.
> `.env` is **not** ignored here, so never keep secrets in this folder.

### 6.2 Dry run (costs nothing)

```bash
uv run train Mjlab-Velocity-Flat-MicroDuck \
  --env.scene.num-envs 4096 --agent.max_iterations 50 \
  --hf-jobs --timeout 30m --run-name duck-smoke --dry-run
```

### 6.3 Smoke run

Remove `--dry-run` and run it again. The timeout limits the worst-case cost to about $0.40.

Ctrl+C only stops the log display. **The job keeps running and billing.** To manage jobs:

```bash
uv run hf jobs ps                # running jobs
uv run hf jobs logs -f <job-id>  # follow logs
uv run hf jobs cancel <job-id>   # stop (and stop paying)
```

In the logs, note **`Steps per second`**. Use it to price every later run:

```
hours = num_envs × 24 × iterations ÷ steps_per_second ÷ 3600
cost  = hours × price_per_hour
```

Allow some extra minutes for startup.

**Done when:** the job completes and `https://huggingface.co/<you>/duck-smoke` contains
checkpoints and `exported/policy.onnx`.

---

## Stage 7: Reproduce the walking baseline

Always set `--agent.max_iterations`: the task's default is 50,000. The upstream notes say walking
tasks need roughly 4000–6000 iterations. Compute the cost from Stage 6 first, and set `--timeout`
above your estimate (the repo default is 12h).

```bash
uv run train Mjlab-Velocity-Flat-MicroDuck \
  --env.scene.num-envs 4096 --agent.max_iterations 4000 \
  --hf-jobs --timeout <estimate-plus-margin> --run-name duck-baseline
```

If a job hits its timeout, you keep the checkpoints uploaded so far, but there is no automatic ONNX
export.

While it runs, watch in Weights & Biases (project `mjlab_microduck`):

- Mean reward and episode length should rise.
- `track_linear_velocity` should grow (the robot really walks, not only stands).
- Every penalty (negative-weight term) must stay ≤ 0.

Then bring it home:

```bash
uv run hf download <you>/duck-baseline --local-dir logs/cloud/duck-baseline
uv run mjpython scripts/infer_policy.py \
  --walking logs/cloud/duck-baseline/exported/policy.onnx --new-cmd-obs
```

**Done when:** your own policy walks on your Mac. Compare it with `velstand.onnx`, keeping in mind
that `velstand` also went through further training stages
([velstand_policy.md](../velstand_policy.md)).

---

## Stage 8: Experiments

Rules that make results meaningful:

1. Change **one thing** per run.
2. Keep the same `--agent.seed` and total environment steps.
3. Write your prediction **before** you run it.
4. Judge by watching the policy and its tracking metrics. Total reward is not comparable after you
   change reward weights.

| Experiment | Flag | Question |
|---|---|---|
| Learning rate | `--agent.algorithm.learning-rate 3e-4 --agent.algorithm.schedule fixed` | Is it slower, or more stable? |
| Exploration | `--agent.algorithm.entropy-coef 0.005` | Does it settle too early? |
| Horizon | `--agent.algorithm.gamma 0.97` | Does it become short-sighted? |
| Parallelism | `--env.scene.num-envs 2048` (double the iterations) | Speed and quality? |
| Gait reward | `--env.rewards.air-time.weight 0` | Does it shuffle? |
| Tracking reward | `--env.rewards.track-linear-velocity.weight 4.0` | Faster, but less careful? |

Two traps:

- With the default `adaptive` schedule, the learning rate is adjusted automatically, so changing
  only its starting value shows little. That is why the first row also sets `fixed`.
- Curricula overwrite some weights during training (`action_rate_l2`, `head_pose_bias`). A
  command-line value for those does not last.

Simulation settings such as friction, pushes and randomization are the `ENABLE_*` switches and
ranges at the top of the task file.

Compare against a baseline trained with the same iteration count and seed. Test each new flag on the
Mac first (Stage 5 command plus the flag): it catches typos for free, but says nothing about
learning.

| Run name | Change | Prediction | Iterations | Cost | Result (what you saw) |
|---|---|---|---|---|---|
| duck-baseline | none | | | | |
| | | | | | |

---

## Stage 9: Cameras, audio and beyond

Only after stage 8. The walking policy is blind, so these are new problems, not new flags.

**Camera.** The model already has a `head_camera`:

```bash
uv run python - <<'EOF'
import mujoco, matplotlib.image
m = mujoco.MjModel.from_xml_path("src/mjlab_microduck/robot/microduck/scene_walk.xml")
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "STAND"))
mujoco.mj_forward(m, d)
with mujoco.Renderer(m, height=480, width=640) as renderer:
    renderer.update_scene(d, camera="head_camera")
    matplotlib.image.imsave("logs/head_camera.png", renderer.render())
EOF
open logs/head_camera.png
```

(`logs/` exists after stage 5.) The first render is largely blocked by the robot's own head parts,
and working out why is a good first exercise.

**Simulated duck with the real robot software.** The `microduck` repo can run its daemons against
this repo's MuJoCo body, including a simulated camera:
[simulation guide](https://github.com/pollen-robotics/microduck/blob/main/docs/robot/simulation.md)
(not tested here).

**Audio.** This repo does not simulate audio. A practical start is a separate program that listens
to your Mac's microphone and sets the velocity or head commands of a running policy.

**Other ideas:** the other tasks from `uv run list-envs` (stand up, roulade, ball kick, rollers).

---

## When something fails

Note the exact command, the last 30 lines of output and the stage, and ask. Change one thing at a
time.
