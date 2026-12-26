# Custom project: the dancing duck

A policy that doesn't exist yet: the duck bounces its knees and bobs its head to a slow beat.
This is separate from the [walkthrough](walkthrough.md), which covers the predefined tasks.
Do walkthrough stages 1–5 first.

- [ ] Step 1: Choreograph, no learning (ready to run)
- [ ] Step 2: Train a policy to dance without falling (not built yet)
- [ ] Step 3: Train over a range of tempos
- [ ] Step 4: Let your Mac's microphone set the beat

Run every command from the repo root.

## How it will work

```
clock (where we are in the beat) ──▶ choreography: which pose we want now
                                 └──▶ policy: sees the clock, moves the joints, keeps balance
reward = how close the duck is to the pose + staying upright on its feet
```

The clock goes in the three input slots normally used for walking speed, as `[cos, sin, 0]`. The
repo's ground pick task already does this, so the policy keeps 65 inputs and 15 outputs.

## Version 1: the choreography

Both feet stay on the floor. One cycle is one beat at **90 BPM** (0.67 s): the duck goes down
halfway through the beat and is back up at the end.

| Joint | Offset from home at the bottom | Effect |
|---|---|---|
| knees | 0.5 rad | bounce of about 12 mm |
| hip pitches and ankles | 0.25 rad | keeps the feet flat under the body |
| head_pitch | 0.3 rad | head bob |

The right leg uses opposite signs because its joint axes are mirrored. The numbers live in
[`dance.py`](../../src/mjlab_microduck/dance.py), which training will reuse.

## Step 1: Choreograph

**Watch the moves.** The duck is posed like a puppet: no gravity, no motors.

```bash
uv run mjpython scripts/dance_preview.py
```

Change the style and look again:

```bash
uv run mjpython scripts/dance_preview.py --bpm 60 --knee-bend 0.8 --head-nod 0.5
```

**Turn on physics.** Now the same targets drive the simulated motors, and nothing keeps balance.

```bash
uv run mjpython scripts/dance_preview.py --physics
```

The duck falls. Now find out why, using numbers only (no window):

```bash
# standing still, no dance
uv run python scripts/dance_preview.py --headless 30 --knee-bend 0 --head-nod 0
# standing still, ankles adjusted
uv run python scripts/dance_preview.py --headless 30 --knee-bend 0 --head-nod 0 --ankle-trim 0.06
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
| Full dance, ankle trim 0.03–0.07 | Falls in under 1 s |
| Head bob only, same trims | Falls in about 1–3 s |
| Knee bounce only, same trims | Falls in under 1 s |

**The lesson:** a fixed adjustment can balance a still duck, barely. It can't balance a moving one,
because the right correction changes every instant. Producing that correction from what the duck
senses is the job of the policy.

**Done when:** you have watched the puppet dance, seen it fall with physics, and are happy with
the moves.

**Questions:** Why does the head bob alone make it fall? What would the policy need to sense to
correct it in time?

## Step 2: Train (draft, to design together)

Starting point: [`microduck_ground_pick_env_cfg.py`](../../src/mjlab_microduck/tasks/microduck_ground_pick_env_cfg.py),
which already follows a pose driven by a clock.

| Reward | Why |
|---|---|
| Match the choreography pose at the current clock | This is the dance |
| Keep the body upright | Don't fall |
| Keep both feet on the floor | Version 1 has no foot taps |
| Penalise abrupt action changes | Smooth motion, kinder to real servos |
| Penalise self-collisions | Physically valid motion |

Still to do: the task file and its tests, a small CPU check, then a short cloud run to measure
speed and cost (walkthrough stage 6). Playing the finished policy in `infer_policy.py` will also
need a looping option: its ground pick mode runs a single cycle and stops at 70% of it.
