# Plan A: clean architecture

Status: **all steps done on branch `architectural-refactoring`.** How the result is organised:
[architecture.md](../architecture.md).

Differences from the text below:

- The choreography is in `core/choreography.py`, not in `tasks/dance/`: `deploy/` needs it and
  must not load the training stack.
- The final check exported and played back an existing Dance checkpoint. No new training run.

## Goal

Make the code easy to read and to extend: small files, clear folders, every task built the same way.

Pulling updates from Pollen easily is **not** a goal. This becomes our own version.

**The one rule:** a refactor changes where code lives, not what the duck does.

## Where we are today (measured)

| Problem | Evidence |
|---|---|
| One giant file | `tasks/mdp.py`: about 8,000 lines, 240 functions, 13 classes, 5 patches to mjlab |
| Giant functions | task config functions of 300 to 970 lines |
| Giant script | `scripts/infer_policy.py`: 2,000 lines; one class is 780 lines |
| Copy and paste | the same sensors and randomization switches in 9 task files; 12 training configs |
| Dead code | 33 definitions in `mdp.py` that no other line mentions |
| No linter | `ruff` is configured but not installed |
| A hidden bug | both `Velocity ... Rollers` tasks crash on the first step |

Baseline: 371 tests pass, 4 are skipped. The crash above is not caught by any of them.

## Target layout

```text
src/mjlab_microduck/
├── core/          facts about the duck: joint layout, paths, servo models
├── robot/         MuJoCo models (unchanged)
├── actuator/      BAM actuator (unchanged)
├── mdp/           reusable building blocks, grouped by subject
│   ├── observations/   rewards/   events/
│   ├── commands/       curriculums/   terminations/
│   └── joints.py
├── framework/     the shared skeleton
│   ├── task.py         MicroduckTask (base class)
│   ├── features/       sensors, domain randomization, NaN guard, mouth
│   ├── training.py     runner and PPO config builder
│   └── patches.py      all mjlab patches, in one visible place
├── tasks/         one folder per skill, all with the same shape
│   ├── registry.py
│   ├── dance/     task.py, settings.py, rewards.py, choreography.py
│   └── standup/   task.py, settings.py, rewards.py
├── deploy/        CPU rehearsal: simulator, policy, observations, modes
└── tools/         export, publish, HF jobs, checkpoints
```

**Symmetry** here means: once you understand one task folder, you understand all of them.

**Where does a function go?** Used by one task: in that task's folder. Used by two or more: in `mdp/`.

## The class design

```python
class MicroduckTask(ABC):
    name: str
    settings: TaskSettings          # a dataclass, instead of loose constants

    def build(self, play=False):    # the same order for every task
        cfg = self.base_cfg()
        self.add_scene(cfg)         # robot, objects, sensors
        self.add_commands(cfg)
        self.add_rewards(cfg)       # before observations: see below
        self.add_observations(cfg)
        self.add_events(cfg)        # includes domain randomization
        self.add_terminations(cfg)
        self.add_curriculum(cfg)
        if play:
            self.make_play(cfg)
        return cfg
```

Rewards run before observations because the mouth feature adds both an observation and a reward,
and every task puts that reward after its own.

**Use classes where they help:**

| Thing | Shape | Why |
|---|---|---|
| Tasks | classes | shared steps, different details |
| Settings | dataclasses | typed, visible, easy to change |
| Commands | classes | they keep state (a clock, a target) |
| Deploy modes (walk, stand, dance) | classes with one interface | replaces long `if` chains |
| Rewards, observations, events | **plain functions** | mjlab expects this; a class would add code and no value |

**Keep it simple:**
- At most two levels of inheritance (`MicroduckTask` → `RollerTask` → a task).
- Shared behaviour is added by composing features, not by deeper inheritance.
- Backlash, rough terrain and left foot are options, not subclasses.

## What must not change

- Task IDs (`Mjlab-Dance-Flat-MicroDuck`, ...).
- Observation names, sizes and order. Old checkpoints are matched by these names.
- Action (joint) order and ONNX metadata, so exported policies still run.
- Reward names, so training charts stay comparable.
- Commands: `train`, `play`, `publish`, `share-training`, `duck-body`, and the `infer_policy.py` options.
- Environment variables such as `MICRODUCK_WARM_START` and `MICRODUCK_PLASTIC_GEARS`.

## How we prove nothing changed

Two "before" photos, taken once and compared after every step:

1. **Config snapshot.** Write each task's full config (terms, weights, parameters, PPO settings) to a text file. Functions are recorded by name, not by module, so moving them is allowed. A difference shows as a readable diff.
2. **Behaviour fingerprint.** Run 4 ducks for 10 steps with fixed random actions and hash the observations and rewards.

The fingerprint was tried on this Mac: 34 of 36 tasks gave identical values in two runs (the other 2 are the crash), in about a minute. Compare only on the same machine, because other hardware can round differently.

One trap: the **order** of events and rewards affects random numbers and rounding. Shared features must add terms in the same order as today.

## Steps

Each step is one or a few commits, and ends with tests and both checks green.

| # | Step | Done when |
|---|---|---|
| 0a | Own remote (fork), tag `pre-refactor`, work on a branch | you can push and go back |
| 0b | Fix the roller crash (the pose reward has no setting for the `mouth` joint), in its own commit | all 36 tasks step |
| 0c | Add the snapshot, the fingerprint and a "every task can step" test | "before" photos saved |
| 0d | Add `ruff` (lint first; format each file only when it moves) | `ruff check` runs |
| 1 | Move the patches and split `mdp.py` into `mdp/`, moving only | photos identical |
| 2 | Delete dead code, after checking each name | tests green |
| 3 | Extract shared features and the training config builder | copies gone |
| 4 | Pilot: turn **Dance** into the first class. **We review the design together here.** | you like how it reads |
| 5 | Convert one standalone task (BallKick) to prove the features fit | photos identical |
| 6 | Convert the other standalone tasks, one per commit | photos identical |
| 7 | Convert Velocity, then the tasks built on it and on rollers | photos identical |
| 8 | Split `infer_policy.py` into `deploy/`; the script stays as a small entry point | same options; dance plays |
| 9 | Group the tools; remove temporary import shortcuts; update `AGENTS.md`, docs and the notebook | no old paths left |

During steps 1 to 8, the old `mdp.py` import path keeps working and just re-exports the new modules, so we can move in small pieces.

**Final check:** a short Dance training run, export, and playback.

## Room for later skills

New work should only need a new folder in `tasks/`. So the design leaves these open:
- extra objects in the scene (`add_scene`),
- new command types (classes),
- skill-specific rewards kept next to the skill,
- a new deploy mode without editing the others.

## Quality targets

- Files under about 500 lines, functions under about 80. Guides, not hard limits.
- Type hints on public functions.
- Comments explain **why**. Keep the existing tuning notes: they are lessons that were expensive to learn.
- Tests next to the behaviour they protect.

## Main risks

| Risk | Protection |
|---|---|
| Silent change in behaviour | snapshot and fingerprint after every step |
| Breaking old checkpoints or policies | names and order frozen; export compared |
| A huge change nobody can review | small commits, moves separate from edits |
| Over-engineering | pilot review at step 4; plain functions stay functions |
