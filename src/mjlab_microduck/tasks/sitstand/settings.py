"""Tunable numbers of the SitStand task.

For domain randomisation and pushes, a range of None switches that one off.
"""

from dataclasses import dataclass, field

from mjlab_microduck.core import layout
from mjlab_microduck.framework.task import TaskSettings

Range = tuple[float, float]

# ── SIT keyframe (joint_pos index → angle in rad). Single fixed target. ─────
# STABILITY-VERIFIED 2026-07-27 (sit env, scratchpad sweep_sit_pose2.py):
# knee ±1.35, hip_pitch = HOME ∓ 0.05 lean, ankle 0, hip_roll 0 settles at
# 3-5° tilt for 95-100% of noisy resets. The old keyframe (knee ±1.0472,
# hip_pitch HOME) is NOT statically stable — it tips to ~88° in 1 s and
# silently drove the sit env's whole hop/back-flop/plank exploit chain.
# If the robot or keyframe changes, RE-RUN THE SWEEP — verify tilt, not z.
# Keep in sync with tasks/standup/settings.py SITTING_JOINT_OVERRIDES.
SITTING_TARGET_OVERRIDES = layout.by_name({
    "left_hip_roll":    0.0,      # HOME -0.0873
    "left_hip_pitch":  -0.4079,   # HOME -0.4579; +0.05 = slight fwd lean
    "left_knee":        1.35,     # HOME -0.0049
    "left_ankle":       0.0,      # HOME +0.4530
    # neck/head intentionally omitted → steered by the head_pose command.
    "right_hip_roll":   0.0,      # HOME +0.0873
    "right_hip_pitch":  0.4079,   # HOME +0.4579
    "right_knee":      -1.35,     # HOME +0.0049
    "right_ankle":      0.0,      # HOME -0.4530
})


@dataclass(frozen=True)
class SitStandSettings(TaskSettings):
    # ── Posture command ───────────────────────────────────────────────────────
    # Episode length: room for 2-3 posture segments (dwell 3.5-6.5 s each), i.e.
    # at least one full sit → rest → rise → rest cycle per episode.
    episode_length_s: float = 12.0
    # Dwell time in each commanded posture before a resample may flip it. The
    # lower bound must comfortably exceed a gentle transition (~1.5 s) plus some
    # rest, so "arrive, then hold still" is always trained.
    posture_dwell_s: Range = (3.5, 6.5)
    # Probability a resample commands SIT (vs STAND). 0.5 → all four combinations
    # of (reset state × command) get equal coverage, including both holds.
    sit_prob: float = 0.5

    sitting_target_overrides: dict[int, float] = field(default_factory=lambda: SITTING_TARGET_OVERRIDES)

    # ── Trunk height targets (m) ──────────────────────────────────────────────
    # Both MEASURED in sim, never carried across robot or keyframe changes (sit
    # run-1 / standup lessons).
    stand_z: float = 0.115
    sit_z: float = 0.060

    # Upright gating window for ``upright_while_tall``: full upright incentive
    # above stand_upright_z, fades to 0 at sit_upright_z (committed to the sit).
    # Blocks the "tip backward while still high" descent exploit; the always-on
    # upright_linear floor covers the seated regime.
    stand_upright_z: float = 0.10
    sit_upright_z: float = 0.075

    # ── Gentleness ────────────────────────────────────────────────────────────
    # Target-ramp duration (s): the command term slews an internal target blend
    # STAND↔SIT over this time, and the posture rewards track the MOVING target.
    # THE anti-crash mechanism (run-1 failure: near-instant transitions). With a
    # binary target, arriving early pays the full goal jackpot (~7/step) for
    # every step saved, while the linear speed caps integrate to a bounded
    # excess-distance cost (~50 total for an instant drop) — crashing won ~7×.
    # With the ramp, being AHEAD of the setpoint zeroes the height/composite
    # stack for the ramp remainder, so tracking the slow setpoint is the argmax.
    # 55 mm over 2 s ≈ 0.028 m/s, comfortably under both caps below.
    posture_ramp_s: float = 2.0

    # Vertical-speed caps (m/s) — now BACKSTOPS for overshoot/bounce around the
    # slewed target (see posture_ramp_s), not the primary gentleness mechanism.
    # The rise cap is looser (rising against gravity needs some momentum to get
    # over the heels) and is introduced by curriculum only after the rise motion
    # has been discovered — see the rise_speed_weight curriculum.
    max_descent_speed: float = 0.05
    max_rise_speed: float = 0.08

    # ── Seated fall-back hardening (2026-10) ──────────────────────────────────
    # Real robot: an abrupt head move while seated tips it BACKWARD; it stays
    # leaned ~30° in the sit pose and the neck servo overloads. Sim battery
    # (claude_experiments/sitstand_head_bench.py, r78hyhck@1250): fast head
    # wiggles / pitch-down+yaw jumps tip 30-45% of seated robots, none recover,
    # neck |τ| 0.13-0.19 Nm vs 0.02 calm. A backward kick of |ω| ≈ 3 rad/s leaves
    # 69% stuck leaned (claude_experiments/sitstand_tip_probe.py), ≥ 4 rad/s
    # flops to ~65° on the back. Training had neither fast head commands (the
    # head command only resamples every few s) nor any leaned-back seated state.
    #  - seated_head_jerk: abrupt head-command jumps / sign flips while seated.
    #  - seated_tip: backward pitch kicks while seated → recovery frontier.
    #  - neck_strain_leaned: neck torque cost while leaned BACK in the sit.
    # Both events are introduced by curriculum only once the sit exists (the
    # push-ramp lesson: perturbing an unconsolidated transition unlearns it).
    enable_seated_fallback_hardening: bool = True
    seated_head_jerk_interval_s: Range = (0.3, 0.8)
    seated_tip_interval_s: Range = (3.0, 6.0)

    # ── Domain randomisation (matched to the velocity env for sim2real parity) ─
    com_range: float | None = 0.003  # ramped to 0.015 via com_range curriculum
    # match velocity: randomize head-assembly CoM
    head_com_range: float | None = 0.003  # ramped to 0.01 via head_com_range curriculum
    kp_range: Range | None = None  # match velocity (OFF); (0.85, 1.15) when on
    kd_range: Range | None = None  # match velocity (OFF); (0.9, 1.1) when on
    mass_inertia_range: Range | None = (0.95, 1.05)  # match velocity: dr.pseudo_inertia (mass+inertia)
    armature_range: Range | None = (0.9, 1.1)  # match velocity: reflected rotor inertia
    joint_friction_range: Range | None = (0.9, 1.1)  # match velocity: FrictionDRBamActuator.friction_scale
    imu_misalignment_deg: float | None = 6.0  # match velocity (obs-level, zero-centered random axis)
    encoder_bias_range: Range | None = (-0.015, 0.015)  # match velocity: per-env joint encoder offset (actor obs)
    push_interval_s: Range = (3.0, 6.0)
    # Final magnitude matches velocity's ±0.3 but the ramp is DELAYED (see the
    # push_magnitude curriculum): the sit env's lesson — pushes mid-descent before
    # the transition motions have consolidated make the policy unlearn them and
    # converge to "just stand doing nothing".
    push_range: Range | None = (-0.3, 0.3)

    # ── PPO ───────────────────────────────────────────────────────────────────
    enable_symmetry: bool = False
    max_iterations: int = 15_000
