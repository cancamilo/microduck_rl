# Custom project: the dancing duck

A policy that didn't exist before: the duck stands on the spot, bounces its knees, nods and tilts
its head from side to side to a slow beat.
This is separate from the [walkthrough](walkthrough.md), which covers the predefined tasks.
Do walkthrough stages 1–5 first.

- [ ] Step 1: Choreograph, no learning
- [ ] Step 2: Train a policy to dance without falling (task built, not fully trained yet)
- [ ] Step 3: Train over a range of tempos
- [ ] Step 4: Let your Mac's microphone set the beat

Run every command from the repo root.

## How it works

```
clock (where we are in the loop) ──▶ choreography: which pose we want now
                                 └──▶ policy: sees the clock, moves the joints, keeps balance
reward = how close the duck is to the pose + staying upright on its feet
```

The clock goes in the three input slots normally used for walking speed, as `[cos, sin, 0]`. The
repo's ground pick task does the same, so the policy keeps 65 inputs and 15 outputs.

To see each piece with plots, videos and values you can change, open
[`dance_explorer.ipynb`](dance_explorer.ipynb). It needs `uv sync --group notebook` once, then
select the project's `.venv` as the notebook kernel.

## The choreography

Both feet stay on the floor. The tempo is **90 BPM** and one loop is two beats (1.33 s).

| Move | Rhythm | Joint offset from home |
|---|---|---|
| Knee bounce, about 28 mm | down and up once per beat | knees 1.0 rad; hip pitches and ankles 0.5 rad to keep the feet flat |
| Head nod | with the bounce | head_pitch 0.5 rad |
| Head tilt | left on one beat, right on the next | head_roll ±0.3 rad |

The right leg uses opposite signs because its joint axes are mirrored. The numbers live in
[`choreography.py`](../../src/mjlab_microduck/core/choreography.py), which the preview, the training reward and the
playback all use. If you change them, train again.

## Step 1: Choreograph

**Watch the moves.** The duck is posed like a puppet: no gravity, no motors.

```bash
uv run mjpython scripts/dance_preview.py
```

Change the style and look again:

```bash
uv run mjpython scripts/dance_preview.py --bpm 60 --knee-bend 0.6 --head-tilt 0.4
```

**Turn on physics.** Now the same targets drive the simulated motors, and nothing keeps balance.

```bash
uv run mjpython scripts/dance_preview.py --physics
```

The duck falls. Now find out why, using numbers only (no window):

```bash
# standing still, no dance
uv run python scripts/dance_preview.py --headless 30 --knee-bend 0 --head-nod 0 --head-tilt 0
# standing still, ankles adjusted
uv run python scripts/dance_preview.py --headless 30 --knee-bend 0 --head-nod 0 --head-tilt 0 --ankle-trim 0.06
# dancing, ankles adjusted
uv run python scripts/dance_preview.py --headless 30 --ankle-trim 0.06
```

What we measured (2026-12-26):

| Test | Result |
|---|---|
| Stand still | Tips forward, falls at 1.3 s |
| Stand still, ankle trim 0.05 | Falls at 23 s |
| Stand still, ankle trim 0.06 | Stays up for 30 s |
| Stand still, ankle trim 0.07 | Falls at 3.5 s |
| Head tilt only, ankle trim 0.06 | Stays up for 30 s |
| Full dance, ankle trim 0.04–0.07 | Falls in under 1 s |

**The lesson:** a fixed adjustment can balance a still duck, barely. It can't balance this dance,
because the right correction changes every instant. Producing that correction from what the duck
senses is the job of the policy.

**Done when:** you have watched the puppet dance, seen it fall with physics, and are happy with
the moves.

**Questions:** The head tilt alone doesn't topple the duck, but the full dance does. Why? What
would the policy need to sense to correct it in time?

## Step 2: Train

The task is `Mjlab-Dance-Flat-MicroDuck`
([code](../../src/mjlab_microduck/tasks/dance/task.py), its numbers in
[`settings.py`](../../src/mjlab_microduck/tasks/dance/settings.py)). It is the walking recipe,
with the same randomisation and random pushes, but the walking rewards are replaced:

| Reward | Weight | Why |
|---|---|---|
| `dance_legs`: leg joints match the pose | 4 | The bounce |
| `dance_head`: nod and tilt joints match the pose | 3 | The head moves, scored separately so they can't be ignored |
| `dance_l1`: distance to the pose | 2 | Still points the way when the duck is far off |
| `rest_joints_l1`: other joints stay at home | 0.5 | No extra wiggling |
| `feet_grounded` | 2 | No stepping or hopping |
| `upright`, smoothness and collision penalties | from walking | Don't fall, don't jerk |

On the pose terms alone, standing still scores 2.3 out of 7, so ignoring the music doesn't pay.

**Check that it runs** (about a minute, learns nothing):

```bash
uv run train Mjlab-Dance-Flat-MicroDuck \
  --env.scene.num-envs 64 --agent.max_iterations 5 \
  --agent.logger tensorboard --gpu-ids None
```

**Train in the cloud.** Read [cloud_jobs.md](cloud_jobs.md) first: login, budget, what to watch
and when to stop. Do a short run, read `Steps per second` and price the long run from it:

```bash
uv run train Mjlab-Dance-Flat-MicroDuck \
  --env.scene.num-envs 4096 --agent.max_iterations 50 \
  --hf-jobs --timeout 30m --run-name duck-dance-smoke
```

```bash
uv run train Mjlab-Dance-Flat-MicroDuck \
  --env.scene.num-envs 4096 --agent.max_iterations 3000 \
  --hf-jobs --timeout <estimate-plus-margin> --run-name duck-dance
```

3000 iterations is a starting guess, not a measured number. Watch:

- `Mean episode length` rising towards 1000 (20 s without falling)
- `dance_legs` rising towards 4 and `dance_head` towards 3
- every penalty staying at or below 0

You can also train on this Mac by swapping `--hf-jobs ...` for `--agent.logger tensorboard
--gpu-ids None` with 256 robots. That runs at about 700 steps per second, so 1500 iterations take
roughly 4 hours.

**Play it:**

```bash
uv run hf download <you>/duck-dance --local-dir logs/cloud/duck-dance
uv run mjpython scripts/infer_policy.py \
  --dance logs/cloud/duck-dance/exported/policy.onnx --new-cmd-obs
```

For a checkpoint trained on this Mac, export it first:

```bash
CKPT=$(ls -t logs/rsl_rl/dance/*/model_*.pt | head -1)
uv run scripts/export.py Mjlab-Dance-Flat-MicroDuck \
  --checkpoint-file "$CKPT" --num-envs 1 --device cpu --onnx-file policies/dance.onnx
uv run mjpython scripts/infer_policy.py --dance policies/dance.onnx --new-cmd-obs
```

Press `P` to push the duck while it dances. `--dance-bpm` changes the tempo, but the policy has
only learned 90.
