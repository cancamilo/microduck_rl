"""Tunable numbers of the BallKick task.

For domain randomization and pushes, a range of None switches that one off.
"""

from dataclasses import dataclass

from mjlab_microduck.framework.task import TaskSettings

Range = tuple[float, float]


@dataclass(frozen=True)
class BallKickSettings(TaskSettings):
    # ── Episode and ball ──────────────────────────────────────────────────────
    # Long enough for kick + several seconds of ball-rolling reward + settle-back.
    episode_length_s: float = 5.0
    # 70mm-diameter / 15g ball (see ball.xml).
    ball_radius: float = 0.035
    # Nominal ball-center offset in the robot's yaw frame. Measured at HOME: foot
    # centers at (0, ±0.042), toe tip x≈0.034. With radius 0.035 and ±0.015 noise
    # the ball's rear surface is at worst x=0.040 → always ≥6mm clear of the toe.
    # (0.08 ± 0.02 allowed spawn-penetration with the toe: the solver ejected the
    # ball at reset — free "kick" reward with no kick.)
    # The lateral sign follows the kicking foot (right = -y, left = +y).
    ball_offset_x: float = 0.09
    ball_offset_abs_y: float = 0.042
    # Uniform ± placement noise per axis. This is the DR that makes the BLIND
    # policy's swing robust to real-world aiming error.
    ball_pos_noise_xy: float = 0.015

    # ── Kick ──────────────────────────────────────────────────────────────────
    # Target kick speed (m/s). History: linear reward capped at 5 m/s (kicked far
    # too hard) → target 1.0 (the 2026-09 deployed kicks: ball peak 1.35 m/s, ~5 m
    # roll, bang-bang legs) → 0.5 (2026-12, K-1: "they don't need to kick that hard";
    # measured 0.6 m/s / 2.3 m — "a little too soft" on the DVT) → 0.8 (K-2, aiming at 0.9).
    #
    # Why the ball overshoots the target: the capped reward pays every step the ball
    # rolls at ≥ target, and the 15 g ball decelerates only ~0.18 m/s², so a harder
    # kick buys more steps at the cap. At the optimum, d(return)/d(kick speed) = 0:
    #     KICK_W · (time below target) = OVERSHOOT_W · (time above target)
    # so the ball stays above target for a fraction KICK_W / (KICK_W + OVERSHOOT_W) of
    # the post-kick episode. 12 / 4 (target 1.0) put it ~3 s above → peak ≈ target +
    # 0.5 m/s, as measured. A 1:2 ratio puts it ~1.5 s above; measured at target 0.5:
    # peak 0.6 m/s (the ball decelerates faster than the 0.18 m/s² estimate at low speed).
    ball_target_speed: float = 0.8
    # Kick reward per step at the target speed (kept from the 1.0 m/s recipe).
    at_target_payoff: float = 12.0

    # ── Smoothness (K-1, 2026-12) ─────────────────────────────────────────────
    # The deployed kicks were harsh (leg |Δaction| ~1.5 rad per 20 ms step, kick
    # leg 10-12 rad/s, trunk |ω| 4-6 rad/s). Fine-tuned from the deployed kicks,
    # so these act from step 0 (the skill already exists).
    leg_joint_vel_weight: float = -0.01  # Σ q̇² over the 10 leg joints
    neck_joint_vel_weight: float = -0.02
    body_ang_vel_weight: float = -0.2  # was -0.05
    action_rate_final: float = -1.5  # was -1.0 (velocity's ramp end)

    # ── Start pose ────────────────────────────────────────────────────────────
    # Head start (K-1): kicks are triggered from a walk with the head wherever the
    # head command left it, and the deployed kicks did odd things away from HOME (hit
    # 63% instead of 100%). The episode starts with the neck/head offset from HOME by
    # U(±range) [rad] (neck_pitch, head_pitch, head_yaw, head_roll) in head_start_prob
    # of the envs; the neck pose reward brings it home, the neck speed penalty slowly.
    # Same ranges as scripts/kick_bench.py --head random.
    head_start_range: tuple[float, float, float, float] = (0.6, 0.6, 1.5, 0.25)
    head_start_prob: float = 0.75
    # Trunk standing height (measured natural equilibrium at HOME — see standup env).
    stand_z: float = 0.115

    # ── Domain randomisation (matched to velocity / standup) ──────────────────
    com_range: float | None = 0.003  # ramped to 0.015 via curriculum
    head_com_range: float | None = 0.003  # ramped to 0.01 via curriculum
    kp_range: Range | None = None  # off
    kd_range: Range | None = None  # off
    mass_inertia_range: Range | None = (0.95, 1.05)
    armature_range: Range | None = (0.9, 1.1)
    joint_friction_range: Range | None = (0.9, 1.1)
    imu_misalignment_deg: float | None = 6.0
    encoder_bias_range: Range | None = (-0.015, 0.015)
    push_interval_s: Range = (3.0, 6.0)
    push_range: Range | None = (-0.3, 0.3)  # ramped in via push curriculum

    max_iterations: int = 10_000

    @property
    def ball_kick_weight(self) -> float:
        return self.at_target_payoff / self.ball_target_speed

    @property
    def ball_overshoot_weight(self) -> float:
        return -2.0 * self.ball_kick_weight
