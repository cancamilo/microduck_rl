"""Tunable numbers of the Rollers task.

For domain randomization and pushes, a range of None switches that one off.
Curricula are (iteration, value) stages. Reward weights sit next to their tuning
notes in task.py.
"""

from dataclasses import dataclass, field

from mjlab_microduck.framework.task import TaskSettings

Range = tuple[float, float]


# passive_.*: 999.0 → passive wheel joints are matched but effectively ignored
def _std_standing() -> dict[str, float]:
    return {
        r".*hip_yaw.*": 0.05,
        r".*hip_roll.*": 0.05,
        r".*hip_pitch.*": 0.05,
        r".*knee.*": 0.05,
        r".*ankle.*": 0.05,
        r".*neck.*": 0.05,
        r".*head.*": 0.05,
        r".*passive_.*": 999.0,
    }


def _std_walking() -> dict[str, float]:
    return {
        r".*hip_yaw.*": 0.3,
        r".*hip_roll.*": 0.6,  # loosened: skating requires wide lateral push
        r".*hip_pitch.*": 0.4,
        r".*knee.*": 0.4,
        r".*ankle.*": 0.25,
        r".*neck.*": 0.05,
        r".*head.*": 0.05,
        r".*passive_.*": 999.0,
    }


def _std_running() -> dict[str, float]:
    return {
        r".*hip_yaw.*": 0.5,
        r".*hip_roll.*": 0.8,  # loosened: skating requires wide lateral push
        r".*hip_pitch.*": 0.8,
        r".*knee.*": 0.8,
        r".*ankle.*": 0.5,
        r".*neck.*": 0.05,
        r".*head.*": 0.05,
        r".*passive_.*": 999.0,
    }


@dataclass(frozen=True)
class RollersSettings(TaskSettings):
    # Symmetry — OFF: SYMMETRY_CFG's obs permutation is hardcoded for the old 51D
    # layout and breaks on the 61D obs (same situation as all other v1.5+ envs).
    symmetry: bool = False

    # ── Pose reward stds ──────────────────────────────────────────────────────
    std_standing: dict[str, float] = field(default_factory=_std_standing)
    std_walking: dict[str, float] = field(default_factory=_std_walking)
    std_running: dict[str, float] = field(default_factory=_std_running)

    # ── Domain randomisation (matched to the velocity env unless roller-specific)
    com_range: float | None = 0.003  # ±3mm initial, ramped via curriculum
    head_com_range: float | None = 0.003
    mass_inertia_range: Range | None = (0.95, 1.05)
    joint_friction_range: Range | None = (0.9, 1.1)  # BAM friction budget per-env (legs)
    armature_range: Range | None = (0.9, 1.1)  # legs only — NOT the wheel bearings
    wheel_friction_randomization: bool = True  # bearing frictionloss on passive wheels
    push_interval_s: Range = (3.0, 6.0)
    push_range: Range | None = (-0.2, 0.2)  # roller-specific: gentler than walk ±0.3
    imu_misalignment_deg: float | None = 6.0  # obs-level per-env rotation
    encoder_bias_range: Range | None = (-0.015, 0.015)

    # ── Curricula ─────────────────────────────────────────────────────────────
    # action_rate penalty raised (-0.5/-0.8/-1.0 -> -1.0/-1.5/-2.0) for a CALMER
    # gait: this is the main "less movement" lever — it penalises fast/large action
    # changes, so motions become smaller, smoother AND less frequent (rapid
    # alternation = big action change = penalised). Dial back if it gets sluggish
    # / can't push enough to move.
    action_rate_stages: tuple[tuple[int, float], ...] = ((0, -1.0), (250, -1.5), (500, -2.0))
    # Wheel bearing drag (frictionloss). Delayed + softened ramp: the previous
    # schedule started adding bearing drag at iter 750 — right when wheel_speed
    # peaked — and reached 0.003, which (with the heading ramp) pushed the policy
    # off skating into a heading-farming local optimum. Keep the wheels free until
    # skating is robust, then add gentle, realistic drag.
    wheel_friction_stages: tuple[tuple[int, Range], ...] = (
        (0, (0.0000, 0.0000)),
        (2000, (0.0005, 0.0005)),
        (3500, (0.0010, 0.0010)),
        (5000, (0.0015, 0.0015)),
    )
    # CoM randomization curricula — velocity's ramp, capped lower for the
    # balance-sensitive skating task (audit lesson: ±30 mm forced a nervous
    # gait on the walker; skates are even less forgiving).
    com_range_stages: tuple[float, ...] = (0.003, 0.005, 0.01)

    # ── PPO ───────────────────────────────────────────────────────────────────
    entropy_coef: float = 0.03  # roller-specific: higher exploration than the walk envs
    max_iterations: int = 50_000
