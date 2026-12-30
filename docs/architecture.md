# Architecture

How the code in `src/mjlab_microduck/` is organised, and where to make a change.
The rules for the robot itself (observation layout, rewards, sim2real) are in
[AGENTS.md](../AGENTS.md).

## Folders

| Folder | What is in it |
|---|---|
| `core/` | Facts about the duck: joint and observation layout, servo models, dance choreography. No torch, no mjlab. |
| `robot/` | MuJoCo models and robot configs. |
| `actuator/` | The BAM servo actuator used in simulation. |
| `mdp/` | Building blocks used by more than one task: commands, observations, rewards, events, curriculums, terminations. |
| `framework/` | What every task is built from: the base class, shared features, PPO config, mjlab patches. |
| `tasks/` | One folder per task, plus the list of tasks. |
| `deploy/` | Runs exported ONNX policies in plain MuJoCo on the CPU. |
| `tools/` | Command-line tools: export, publish, HF Jobs, checkpoints. |
| `sim/` | A simulated body that the real robot daemon can drive. |
| `pickup/` | A small detector for "a person is holding the duck", trained in sim. |

Scripts in `scripts/` are run by hand. Most of them are benches and viewers.

## What may import what

```text
core  <-  mdp  <-  framework  <-  tasks
core  <-  deploy
```

- `core/` imports nothing from the rest of the package.
- `deploy/` uses `core/` only, so it starts without loading torch or mjlab.
- `mdp/` does not import from `framework/` or `tasks/`.
- A task may use another task's recipe (see below), not another task's rewards.

One oddity: importing mjlab loads `mjlab_microduck.tasks` as a plugin. To avoid a
half-loaded import loop, `mdp/__init__.py` and `framework/__init__.py` import the
tasks package first. Keep those lines.

## How a task is built

A task is a class with a settings dataclass:

```text
tasks/ball_kick/
├── task.py       how the task is built
├── settings.py   its numbers, with the reasons for them
├── rewards.py    functions only this task uses
├── events.py
└── observations.py
```

Only `task.py` and `settings.py` are required. StandUp and SitStand are large, so
their reward list and training schedule are in `reward_terms.py` and `curriculum.py`.
`rewards.py` defines reward functions; `reward_terms.py` picks them and sets weights.
A task folder can hold other code of its own, such as `velstand/distill.py`
(teacher-student training) or `roller_slope/terrain.py`.

Every task inherits `MicroduckTask` (`framework/task.py`). `build(play)` calls
these steps in this order:

1. `base_cfg` - the starting config
2. `add_scene` - robot, objects, sensors
3. `add_commands`
4. `add_rewards`
5. `add_observations`
6. `add_events` - resets, pushes, domain randomization
7. `add_terminations`
8. `add_curriculum`
9. `make_play` - only when `play=True`

A task overrides the steps it needs. `rl_cfg` returns the PPO settings.

The order of terms inside rewards and events matters: it changes random numbers
and rounding, so moving a line can change a training run.

### Starting configs

A task starts either from mjlab's velocity template or from another task:

| Starts from | Tasks |
|---|---|
| mjlab template | velocity, standup, sitstand, ground_pick, ball_kick, roulade, rollers, roller_crouch, spin |
| `VelocityTask` | velstand, dance |
| `RollersTask` | swizzle, roller_slope, roller_standup |

Building on another task is done by calling it in `base_cfg`, not by inheritance:

```python
def base_cfg(self, play):
    return VelocityTask().build(play)
```

Variations of one task are constructor options, not subclasses:
`VelocityTask(rough=True)`, `BallKickTask(kick_foot="left")`.

### Registration

`tasks/__init__.py` is the list of all tasks. `tasks/registry.py` has two helpers:

- `register(task)`
- `register_backlash(task, robot_cfg)` adds the gear-play twin of a task.

It also applies the mjlab patches, which live in `framework/patches.py`.

## Shared code in framework/

`framework/features/` holds functions that add one thing to a config, such as
`add_velocity_pushes` or `add_mouth_command`. A task calls the ones it wants. There
are features for sensors, observations, domain randomization, the mouth, the NaN
guard, the BAM actuator, rough terrain and pose command timing.

The rest of `framework/`:

- `task.py` - the `MicroduckTask` base class
- `training.py` - the PPO runner and its config
- `patches.py` - every change made to mjlab at runtime
- `backlash.py` - turns a task into its gear-play twin
- `symmetry.py` - mirror augmentation for PPO
- `legacy_ckpt.py` - loads checkpoints from before the mouth joint

## Where to change things

| To change | Edit |
|---|---|
| A weight, range or duration of a task | `tasks/<task>/settings.py` |
| Which rewards a task has | `tasks/<task>/task.py` (or `reward_terms.py`) |
| A reward used by one task | `tasks/<task>/rewards.py` |
| A reward used by several tasks | `mdp/rewards/` |
| Domain randomization for many tasks | `framework/features/domain_randomization.py` |
| PPO defaults | `framework/training.py` |
| Joint order or observation layout | `core/layout.py` (the robot daemon must agree) |
| The dance | `core/choreography.py` |
| Keys and modes of the CPU rehearsal | `deploy/key_bindings.py`, `deploy/modes.py` |

When a second task needs a function from a task folder, move it to `mdp/`.

## Adding a task

1. Create `tasks/wave/` with an empty-docstring `__init__.py`, `settings.py` and `task.py`.
2. Write the class:

   ```python
   class WaveTask(MicroduckTask):
       task_id = "Mjlab-Wave-Flat-MicroDuck"
       settings_cls = WaveSettings
       settings: WaveSettings

       def base_cfg(self, play):
           return VelocityTask().build(play)

       def add_rewards(self, cfg):
           ...

       def rl_cfg(self):
           return ppo_runner_cfg("wave", max_iterations=self.settings.max_iterations)
   ```

3. Add `register(WaveTask())` to `tasks/__init__.py`.
4. Add `tests/test_wave_cfg.py`, then run the smoke test from AGENTS.md.

`tasks/dance/` is the shortest complete example.

## Checking that a cleanup changed nothing

`scripts/refactor_check.py` records, for every task, the full config and a short
simulation with fixed actions.

```bash
uv run scripts/refactor_check.py save                   # before the change
uv run scripts/refactor_check.py check                  # after it
uv run scripts/refactor_check.py check --only BallKick  # simulate fewer tasks, faster
```

The records are in `.refactor_baseline/` (not in git) and can only be compared on
the same machine. After a change that is meant to alter behaviour, run `save` again.
