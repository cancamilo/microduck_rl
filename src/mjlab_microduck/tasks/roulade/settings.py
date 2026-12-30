"""Tunable numbers of the roulade task.

For domain randomization, a range of None switches that one off.
"""

import math
from dataclasses import dataclass, field

from mjlab_microduck.core import layout
from mjlab_microduck.framework.task import TaskSettings

Range = tuple[float, float]

# Tuck anchor: legs folded (crouch-anchor values from the velstand crouch
# reset) + CHIN TUCK (run-5: neck_pitch −1 / head_pitch +1 puts the flat head
# top squarely on the floor — measured axis_z −0.99 vs +0.6 for the passive
# face-plant; the head-top latch requires this, so mid-roll spawns must
# demonstrate the tucked configuration). Keyed by joint name (layout.by_name);
# mid-roll spawns lerp HOME→tuck by a per-env factor.
TUCK_OVERRIDES = layout.by_name({
    "left_hip_pitch":  -1.15,
    "left_knee":        1.25,
    "left_ankle":       1.05,
    "neck_pitch":      -1.0,   # chin tuck
    "head_pitch":       1.0,   # chin tuck
    "right_hip_pitch":  1.15,
    "right_knee":      -1.25,
    "right_ankle":     -1.05,
})


@dataclass(frozen=True)
class RouladeSettings(TaskSettings):
    # Symmetry — the roll is sagittal / left-right symmetric; the mirror loss
    # directly fights the sideways-collapse failure seen in run 2. Enabled after
    # migrating symmetry.py to the 61-dim layout (2026-08-13, includes the
    # "policy" → "actor" output-key fix; roulade is the first env to use it).
    symmetry: bool = True

    # Episode: a CONTROLLED roll takes ~2 s + rise ~1.5 s + settle. Run-3: 4 → 5 s
    # (4 s left no room for the rise after a paced roll).
    episode_length_s: float = 5.0

    # Empirically-measured standing trunk height (standup lesson: don't guess).
    stand_z: float = 0.115

    # ── Élan (run-up) hook ────────────────────────────────────────────────────
    # (0, 0) = roll from a standstill (run 1). Widen to e.g. (0.0, 0.3) to train
    # rolls entered with forward momentum — standing spawns then get a random
    # initial forward base velocity, approximating a hand-off from the walking
    # policy without simulating the walk itself.
    forward_vel_range: Range = (0.0, 0.0)

    # ── Mid-roll spawn (reverse curriculum) ───────────────────────────────────
    # 90° = balanced on the head, 180° = on the back, 270° = supine, ~340° = seated
    # leaning back, >260° opens the landing gate. Run-3 change: MAX widened
    # 185° → 340° — run-2 wandb showed the second half of the roll (supine →
    # seated → rise) was never spawned and never learned; spawns past ~300° open
    # the landing gate at birth, giving dense on-policy data on the crouch→stand
    # last mile (the velstand run-5 crouch-basin lesson).
    midroll_pitch_min: float = math.radians(50.0)
    midroll_pitch_max: float = math.radians(340.0)
    midroll_omega_range: Range = (0.0, 3.0)  # rad/s forward momentum at spawn
    tuck_overrides: dict[int, float] = field(default_factory=lambda: dict(TUCK_OVERRIDES))

    # Rotation thresholds (rad) for the state-based gates.
    landing_gate_lo: float = math.radians(260.0)
    landing_gate_hi: float = math.radians(330.0)
    rise_gate_lo: float = math.radians(180.0)
    rise_gate_hi: float = math.radians(260.0)

    # ── Domain randomisation (matched to standup/velocity for sim2real parity) ──
    # No velocity pushes: a push mid-roll is incoherent.
    com_range: float | None = 0.003  # ramped to 0.015 via curriculum
    head_com_range: float | None = 0.003  # ramped to 0.01 via curriculum
    kp_range: Range | None = None  # match velocity (OFF); (0.85, 1.15) if enabled
    kd_range: Range | None = None  # match velocity (OFF); (0.9, 1.1) if enabled
    mass_inertia_range: Range | None = (0.95, 1.05)
    armature_range: Range | None = (0.9, 1.1)
    joint_friction_range: Range | None = (0.9, 1.1)
    imu_misalignment_deg: float | None = 6.0
    encoder_bias_range: Range | None = (-0.015, 0.015)

    max_iterations: int = 10_000
