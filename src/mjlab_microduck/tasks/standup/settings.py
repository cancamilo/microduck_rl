"""Tunable numbers of the StandUp task.

For domain randomisation and pushes, a range of None switches that one off.
"""

import math
from dataclasses import dataclass, field

from mjlab_microduck.core import layout
from mjlab_microduck.framework.task import TaskSettings

Range = tuple[float, float]

# ── Sitting source pose (asset.data.joint_pos index → angle in rad) ───────────
# Must match the *actual end-state* of the sit policy. Mirrors the sit env's
# SITTING_TARGET_OVERRIDES (tasks/sitstand/settings.py) — the swept stable
# equilibrium pose (knee ±1.35 ≈ 77°, hip_pitch ∓0.4079 = slight fwd lean,
# ankles 0). Keep the two in sync: this reset IS the sit→stand hand-off.
# Neck/head intentionally omitted → reset stays at HOME so the standup policy
# starts from exactly where the sit policy converges.
# Keyed by joint name (layout.by_name → servo index): raw indices broke twice, when the
# passive jaw joints left the articulation and when the mouth joined it (2026-12).
SITTING_JOINT_OVERRIDES = layout.by_name({
    "left_hip_roll":    0.0,      # HOME -0.0873
    "left_hip_pitch":  -0.4079,   # HOME -0.4579; +0.05 = slight fwd lean
    "left_knee":        1.35,     # HOME -0.0049
    "left_ankle":       0.0,      # HOME +0.4530
    "right_hip_roll":   0.0,      # HOME +0.0873
    "right_hip_pitch":  0.4079,   # HOME +0.4579
    "right_knee":      -1.35,     # HOME +0.0049
    "right_ankle":      0.0,      # HOME -0.4530
})


@dataclass(frozen=True)
class StandUpSettings(TaskSettings):
    # Episode length: long enough for a gentle rise + brief stabilisation.
    episode_length_s: float = 6.0
    sitting_joint_overrides: dict[int, float] = field(default_factory=lambda: SITTING_JOINT_OVERRIDES)

    # ── Trunk height targets (m) ──────────────────────────────────────────────
    # sit_z matches the sit env's measured seated equilibrium (trunk z at rest in
    # the swept stable pose above). Was 0.07 (old robot); keep in sync with
    # tasks/sitstand/settings.py.
    sit_z: float = 0.060
    # stand_z = empirically-measured trunk z at the natural standing equilibrium
    # (HOME joint pose, vertical trunk). Previously was 0.120 — 5 mm above
    # what's mechanically reachable at HOME — which forced the policy into a
    # back-lean compromise to satisfy the impossible height target. Measured
    # via the velocity policy holding the robot still at zero command: 115 mm.
    stand_z: float = 0.115

    # ── Body pose command (reintroduced 2026-07-29) ───────────────────────────
    # Master toggle. OFF restores the previous env exactly: no body_pose command,
    # zero-padded body_command obs slot (obs stays 61D either way), no tracking
    # reward, no body-control curricula (including the conflict-relax stages on
    # height_stand_sharp / upright_sharp / standing_composite).
    enable_body_control: bool = True
    # 6D command slot [x, y, z, roll, pitch, yaw] for obs parity with velocity/
    # velstand, but only z/roll/pitch are tracked (axis_weights) — the same
    # 3 axes as the original standup body control and the runtime interface.
    # x/y/yaw stay at a tiny "alive" range forever: the policy learns to ignore
    # them (they're reward-uncorrelated noise) instead of leaving dead weights.
    # z range is ASYMMETRIC: stand_z is the natural equilibrium at HOME, so there
    # is plenty of crouch below it but only ~1 cm of leg extension above it.
    # Angles capped at ±15°: velocity body-control run 1 showed ±20° trains
    # twitchy/overdriven tilting.
    body_cmd_max_z_down: float = 0.04  # m, crouch below stand_z
    body_cmd_max_z_up: float = 0.030  # m, extend above stand_z
    body_cmd_max_angle: float = math.radians(15)  # rad, trunk pitch/roll
    body_cmd_alive_xy: float = 0.005  # m, permanent x/y noise range
    body_cmd_alive_angle: float = 0.05  # rad, stage-0 / permanent-yaw range
    # Exact-zero command probability at resample: keeps the deployment idle case
    # ("stand at nominal, no command") trained (velocity run-1 lesson — uniform
    # sampling never produces the all-zero command).
    body_cmd_zero_prob: float = 0.3

    # ── Domain randomisation (matched to the velocity env for sim2real parity) ─
    com_range: float | None = 0.003  # ramped to 0.015 via com_range curriculum (velocity's 2026-07 audit cap; was 0.02 here)
    # match velocity: randomize head-assembly CoM
    head_com_range: float | None = 0.003  # ramped to 0.01 via head_com_range curriculum
    kp_range: Range | None = None  # match velocity (OFF); (0.85, 1.15) when on
    kd_range: Range | None = None  # match velocity (OFF); (0.9, 1.1) when on
    mass_inertia_range: Range | None = (0.95, 1.05)  # match velocity: dr.pseudo_inertia (mass+inertia)
    armature_range: Range | None = (0.9, 1.1)  # match velocity: reflected rotor inertia
    joint_friction_range: Range | None = (0.9, 1.1)  # match velocity: FrictionDRBamActuator.friction_scale
    # match velocity: obs-level per-env misalignment (was 2.0 — pre-audit value; real IMU has ~5°
    # systematic pitch error + estimator drift, 2° trained too narrow a band)
    imu_misalignment_deg: float | None = 6.0
    encoder_bias_range: Range | None = (-0.015, 0.015)  # match velocity: per-env joint encoder offset (actor obs)
    push_interval_s: Range = (3.0, 6.0)
    # Match velocity's ±0.3 (velocity was itself softened from ±0.5 in the 2026-07
    # audit). The push curriculum still ramps 0 → ±0.08 → this final value so
    # the sit-rise bootstrap isn't shoved around from step 0 (velocity pushes at
    # full strength from step 0, but it starts standing, not seated/prone).
    push_range: Range | None = (-0.3, 0.3)

    # ── PPO ───────────────────────────────────────────────────────────────────
    enable_symmetry: bool = False
    max_iterations: int = 15_000
