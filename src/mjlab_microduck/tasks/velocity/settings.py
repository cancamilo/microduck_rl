"""Tunable numbers of the velocity (walking) task.

For domain randomization and pushes, a range of None switches that one off.
Curriculum stages are (iteration, value) pairs.
"""

from dataclasses import dataclass, field

from mjlab_microduck.framework.features.pose_commands import HEAD_YAW_CMD_MAX
from mjlab_microduck.framework.task import TaskSettings

Range = tuple[float, float]
Ranges = tuple[Range, ...]

# Initial (and, for the body, only) command ranges: small but non-zero, so the
# input neurons stay alive from step 0.
HEAD_POSE_ALIVE_RANGES: Ranges = (
    (-0.05, 0.05),  # neck_pitch
    (-0.05, 0.05),  # head_pitch
    (-0.07, 0.07),  # head_yaw
    (-0.015, 0.015),  # head_roll (tighter — much smaller mechanical range)
)
BODY_POSE_ALIVE_RANGES: Ranges = (
    (-0.005, 0.005),  # x (m)
    (-0.005, 0.005),  # y (m)
    (-0.005, 0.005),  # z (m)
    (-0.05, 0.05),  # roll (rad)
    (-0.05, 0.05),  # pitch (rad)
    (-0.05, 0.05),  # yaw (rad)
)


def _std_standing() -> dict[str, float]:
    return {
        # Lower body — tighter to keep the robot in home pose when standing
        r".*hip_yaw.*": 0.1,
        r".*hip_roll.*": 0.05,  # 0.1→0.06→0.05 — hold the 5°-inward stance (sole sits flat), stop leg splay
        r".*hip_pitch.*": 0.15,
        r".*knee.*": 0.15,
        r".*ankle.*": 0.1,
    }


def _std_walking() -> dict[str, float]:
    return {
        # Lower body
        r".*hip_yaw.*": 0.3,
        r".*hip_roll.*": 0.05,  # 0.1→0.06→0.05 — hold the 5°-inward stance, stop the leg splay to vertical
        r".*hip_pitch.*": 0.4,
        r".*knee.*": 0.4,
        r".*ankle.*": 0.25,  # was 0.15
    }


@dataclass(frozen=True)
class VelocitySettings(TaskSettings):
    # ── Pose reward ───────────────────────────────────────────────────────────
    std_standing: dict[str, float] = field(default_factory=_std_standing)  # used when command=0
    std_walking: dict[str, float] = field(default_factory=_std_walking)

    # ── Commands ──────────────────────────────────────────────────────────────
    # Fraction of envs commanded to spin on the spot (lin=0, |ang| ∈ [0.4·max, max]).
    turn_in_place_fraction: float = 0.15
    # Head/body pose command tracking (replaces the old neck-offset disturbance scheme).
    # Head pose: 4D deltas-from-HOME on neck/head joints; vel env tracks these as a
    # primary objective. Body pose: 6D delta in [x, y, z, roll, pitch, yaw]; vel env
    # samples small ranges + tiny reward weight so input neurons stay alive but
    # tracking isn't the priority (standup env raises the weight).
    head_pose_ranges: Ranges = HEAD_POSE_ALIVE_RANGES
    body_pose_ranges: Ranges = BODY_POSE_ALIVE_RANGES

    # ── Observations ──────────────────────────────────────────────────────────
    use_projected_gravity: bool = True  # If False, use the raw accelerometer instead

    # ── Symmetry ──────────────────────────────────────────────────────────────
    symmetry: bool = False

    # ── Domain randomization ──────────────────────────────────────────────────
    # Conservative ranges proven to be stable - can increase gradually if needed
    com_range: float | None = 0.003  # ±3mm initial, ramped to ±15mm via curriculum
    # Head CoM randomization: applied per-episode to every body of the head assembly
    # (framework.features.domain_randomization.HEAD_BODY_NAMES), same non-accumulating
    # mechanism as the trunk CoM randomization above.
    head_com_range: float | None = 0.003  # ±3mm initial, ramped via curriculum
    # ±5% applied to BOTH mass and inertia together. Can enable once walking is stable.
    mass_inertia_range: Range | None = (0.95, 1.05)
    kp_range: Range | None = None  # off; was (0.85, 1.15), ±15%
    kd_range: Range | None = None  # off; was (0.9, 1.1), ±10% (can increase to 0.8-1.2)
    # Scales BAM's friction budget per-env via FrictionDRBamActuator.friction_scale
    joint_friction_range: Range | None = (0.9, 1.1)
    joint_damping_range: Range | None = None  # off; was (0.9, 1.1)
    # ±10% reflected rotor inertia (microban: dr.joint_armature, same range). DOES affect
    # BAM (armature is set, not zeroed).
    armature_range: Range | None = (0.9, 1.1)
    # up-to-6° random-axis IMU mounting error. NOTE: zero-centered (random axis) — trains
    # tolerance to misalignment *magnitude*, NOT a pitch bias. The real board's systematic
    # ~5° pitch offset is corrected at the source in the runtime (imu-pitch-offset), not here.
    imu_misalignment_deg: float | None = 6.0
    # ±0.86° per-joint encoder offset (constant per env); actor obs sees joint_pos + bias
    encoder_bias_range: Range | None = (-0.015, 0.015)
    # Random initial tilt (max_pitch_deg, max_roll_deg) to force reactive behavior.
    # Off; was (10.0, 5.0): ±10° forward/backward, ±5° side-to-side at episode start.
    base_orientation_max_deg: Range | None = None

    # ── Pushes ────────────────────────────────────────────────────────────────
    push_interval_s: Range = (3.0, 6.0)  # Apply pushes every 3-6 seconds
    # Velocity change range in m/s. Was ±0.5 — an ADDITIVE kick larger than max walk
    # speed (0.4) every 3-6 s trains a permanently nervous fall-recovery gait (2026-07
    # audit). ±0.3 keeps push robustness while letting a calmer gait be optimal.
    push_range: Range | None = (-0.3, 0.3)

    # ── Curricula ─────────────────────────────────────────────────────────────
    # action_rate weight ramp: gentle smoothing while the gait bootstraps, then
    # tighten to -1.0 by iter 1500.
    action_rate_stages: tuple[tuple[int, float], ...] = (
        (0, -0.1),
        (500, -0.2),
        (750, -0.4),
        (1000, -0.6),
        (1250, -0.8),
        (1500, -1.0),
    )
    # Gradually increase standing env fraction after walking is established
    standing_env_stages: tuple[tuple[int, float], ...] = (
        (0, 0.02),
        (500, 0.05),
        (750, 0.1),
        (1000, 0.15),
        (1500, 0.2),
        (2000, 0.25),
    )
    # Head pose command range curriculum — per-joint, scaled to each joint's
    # reachable delta from HOME (with ~10% margin from XML limits). Same 5-stage
    # shape as before (5% → 15% → 35% → 65% → 100% of each joint's final cap).
    # neck/head pitch final ±1.10 rad, head_yaw ±2.96 (170°), head_roll ±0.31.
    # head_yaw: the joint turns ±170° (±2.97 rad) in every model; the cap was ±1.40
    # (80°) on the false belief that it stopped at ±π/2, and past ~90° the robot
    # walked BACKWARD (VS-1 on the robot, 2026-12): out-of-distribution commands.
    # Earlier stages keep their values; only the final cap moves. head_yaw is also left
    # out of dof_pos_limits (task.py): its soft limit (0.9 × range = 153°) would tax the
    # very commands this range asks for.
    # Each stage: (iteration, (neck_pitch, head_pitch, head_yaw, head_roll))
    head_pose_range_stages: tuple[tuple[int, Ranges], ...] = (
        (0, HEAD_POSE_ALIVE_RANGES),
        (500, ((-0.17, 0.17), (-0.17, 0.17), (-0.21, 0.21), (-0.047, 0.047))),
        (1000, ((-0.39, 0.39), (-0.39, 0.39), (-0.49, 0.49), (-0.11, 0.11))),
        (1500, ((-0.72, 0.72), (-0.72, 0.72), (-0.91, 0.91), (-0.20, 0.20))),
        (2000, ((-1.10, 1.10), (-1.10, 1.10), (-HEAD_YAW_CMD_MAX, HEAD_YAW_CMD_MAX), (-0.31, 0.31))),
    )
    # head_pose_bias ramp: OFF until iter 600, then 1.0 → 3.0 by iter 1500.
    # Held at 0 early because a posture-precision term is a distraction before
    # a gait exists. At weight 3.0 a 15° residual bias costs 0.79/step and a
    # 2° bias costs 0.10/step.
    head_pose_bias_stages: tuple[tuple[int, float], ...] = (
        (0, 0.0),
        (600, 1.0),
        (1000, 2.0),
        (1500, 3.0),
    )

    max_iterations: int = 50_000
