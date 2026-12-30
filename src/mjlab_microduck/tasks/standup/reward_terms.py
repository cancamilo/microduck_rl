"""The StandUp reward set: which terms, with which weights.

Minimum-viable set for an organic standup policy. Single fixed target (STAND =
HOME pose + stand_z), active from t=0. No trajectory, no waypoints, no
episode-progress gating. The policy is free to discover any rise path that
satisfies:
  (1) end-state matches the HOME pose + stand_z
  (2) rise is gentle (low |a_z| throughout)
  (3) trunk stays upright throughout (failure mode: tip backward while
      extending legs; no "low z is safe" regime as in sit)
  (4) joint/action motion stays smooth (sim2real regularisers)

2026-07 TRANSFER FIX (violent/shaky on the real robot): ALL task weights
below divided by 4 (8→2, 30→7.5, 15→3.75, …) so the total task mass
(~12) matches velocity's (~11) and the shared sim2real regularisers act
at the same RELATIVE strength as in the well-transferring velocity env.
Previously the task mass was ~49, so nominally-identical regulariser
weights were effectively ~4× weaker here → jitter/limit-cycle around the
standing point was nearly free. Internal ratios between task terms are
unchanged (uniform scaling), so the per-term rationale comments below
still hold — just read their absolute reward numbers ×4. PPO normalises
advantages, so the global scale itself doesn't matter; only the
task↔regulariser ratio does.
"""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp

from mjlab_microduck.core import layout
from mjlab_microduck.framework.features.sensors import self_collision_sensor
from mjlab_microduck.mdp.rewards.command_tracking import (
    body_pose_tracking_locomotion,
    head_pose_bias_penalty,
    head_pose_tracking,
)
from mjlab_microduck.mdp.rewards.poses import pose_l1_penalty, pose_target_match
from mjlab_microduck.mdp.rewards.posture import (
    body_ang_vel_at_height,
    body_upright_linear,
    height_l1_penalty,
    height_target_gaussian,
    standing_composite_score,
    trunk_vertical_accel_penalty,
    upright_gaussian_at_height,
)
from mjlab_microduck.mdp.rewards.recovery import com_upward_velocity
from mjlab_microduck.mdp.rewards.regularization import joint_torque_rate_l2
from mjlab_microduck.tasks.standup.settings import StandUpSettings

LEG_JOINTS = list(layout.LEGS)  # servo view, layout.py

WALKING_REWARDS = (
    "track_linear_velocity",
    "track_angular_velocity",
    "air_time",
    "foot_clearance",
    "foot_swing_height",
    "foot_slip",
    "pose",
)


def _trunk() -> SceneEntityCfg:
    return SceneEntityCfg("robot", body_names=("trunk_base",))


def add_standup_rewards(cfg: ManagerBasedRlEnvCfg, s: StandUpSettings) -> None:
    for name in WALKING_REWARDS:
        cfg.rewards.pop(name, None)

    _add_pose_rewards(cfg)
    _add_height_rewards(cfg, s)
    _add_rise_rewards(cfg)
    _add_upright_rewards(cfg, s)
    if s.enable_body_control:
        _add_body_pose_reward(cfg, s)
    _add_regularizers(cfg)

    # Drop only the base "upright" Gaussian — standup uses its own
    # upright_linear/upright_sharp instead. (angular_momentum kept above to match
    # velocity; soft_landing/hip_yaw_roll_deviation dropped to match velocity.)
    cfg.rewards.pop("upright", None)


def _add_pose_rewards(cfg: ManagerBasedRlEnvCfg) -> None:
    # Pose target — legs+hips+knees+ankles. target_overrides=None → HOME.
    cfg.rewards["pose_stand_legs"] = RewardTermCfg(
        func=pose_target_match,
        weight=2.0,
        params={
            "std": 0.5,
            "joint_indices": LEG_JOINTS,
            "target_overrides": None,  # HOME = standing
        },
    )

    # Head pose tracking (commandable head control, like the velocity env).
    # Replaces the old pose_stand_neck reward (which pinned the neck/head to HOME)
    # — the neck/head are now steered by the head_pose command instead. Removed
    # from pose_stand_l1 / standing_composite for the same reason, so no
    # reward fights head_pose_tracking's gradient.
    cfg.rewards["head_pose_tracking"] = RewardTermCfg(
        func=head_pose_tracking,
        weight=0.75,
        params={"command_name": "head_pose", "std": 0.5},
    )

    # Head DC-droop penalty (velocity's fix, standup-adapted). L1 on a 1 s EMA
    # of the head tracking error — prices only the sustained gravity sag the
    # policy can cancel by biasing the neck command up; transient motion
    # averages out. TWO standup-specific safeties, both mandatory here:
    #  - UPRIGHT GATE (same values as arrival_damping): the gate multiplies the
    #    error feeding the EMA, so the ground/rising phase accumulates NOTHING
    #    — no reward wall at the finish line, no tax on the head-pivot flip
    #    (the retired head_impact_penalty froze the policy exactly that way).
    #  - STARTS AT 0, introduced at iter 3000 by the curriculum — same
    #    discovery-vs-refinement timing as arrival_damping/torque_rate.
    cfg.rewards["head_pose_bias"] = RewardTermCfg(
        func=head_pose_bias_penalty,
        weight=0.0,  # ramped by head_pose_bias_weight curriculum
        params={
            "command_name": "head_pose",
            "tau_s": 1.0,
            "gate_height_low": 0.09,
            "gate_height_high": 0.11,
            "gate_tilt_full_deg": 20.0,
            "gate_tilt_zero_deg": 45.0,
        },
    )

    # L1 bootstrap — constant gradient even when far from HOME.
    # Bumped 2 → 5: at convergence the policy parks ~0.18 rad off-HOME (mostly
    # bent knees) costing only -0.35/step at weight 2 — cheap enough to ignore.
    # At weight 5 that error costs -0.9/step, forcing the policy to actually
    # close the gap on the remaining joints.
    cfg.rewards["pose_stand_l1"] = RewardTermCfg(
        func=pose_l1_penalty,
        weight=1.25,
        params={
            # Legs only — neck/head are steered by head_pose_tracking.
            "joint_indices": LEG_JOINTS,
            "target_overrides": None,
        },
    )


def _add_height_rewards(cfg: ManagerBasedRlEnvCfg, s: StandUpSettings) -> None:
    # Trunk height target — two-layer Gaussian to get both bootstrap reach
    # AND a sharp peak at stand_z.
    #  - ``height_stand``: wide std (0.04), for the bootstrap pull from sit.
    #  - ``height_stand_sharp``: narrow std (0.015), creates a strong gradient
    #    in the final cm. Earlier runs converged at z ≈ 0.109 because the
    #    wide-std Gaussian was already saturated (0.93/1.0) — no gradient to
    #    pull the last cm. The sharp layer adds 0.36→1.0 reward jump in that
    #    same range, ~3× the marginal pull.
    cfg.rewards["height_stand"] = RewardTermCfg(
        func=height_target_gaussian,
        weight=1.0,
        params={
            "std": 0.04,
            "target_height": s.stand_z,
            "asset_cfg": _trunk(),
        },
    )
    cfg.rewards["height_stand_sharp"] = RewardTermCfg(
        func=height_target_gaussian,
        weight=1.0,
        params={
            "std": 0.015,
            "target_height": s.stand_z,
            "asset_cfg": _trunk(),
        },
    )
    # L1 bumped 10 → 30: previous run plateaued sitting still because the
    # static-sit basin (-0.5 reward from L1 + everything else positive) was
    # net positive. At weight 30, sitting still costs -1.5/step — net cost
    # of "stay sitting" forces exploration.
    cfg.rewards["height_stand_l1"] = RewardTermCfg(
        func=height_l1_penalty,
        weight=7.5,
        params={
            "target_height": s.stand_z,
            "asset_cfg": _trunk(),
        },
    )


def _add_rise_rewards(cfg: ManagerBasedRlEnvCfg) -> None:
    # Reward upward CoM velocity below stand_z — pays for the *motion* of
    # rising, not just for the destination. Critical bootstrap: with only
    # destination rewards, "stay sitting upright collecting most-of-pose +
    # upright" was the dominant local optimum. Rewarding vz > 0 directly
    # makes any rise attempt immediately positive. Gates off above
    # max_height so the policy can't farm it by bobbing.
    # max_height set just above stand_z (0.12 → 0.125) so the reward stays
    # active through the final cm of rise. Earlier 0.11 caused the policy to
    # park at ~0.108 (gate-off altitude) and never finish the climb.
    # NO max_vz cap (reverted 2026-07-24, second broken run): capping the
    # rewarded rise speed — even at a generous 0.30 — shrinks the payoff of
    # noisy recovery ATTEMPTS during the discovery phase, and face-up/face-down
    # recovery never got learned. Both broken runs shared the same wandb
    # signature regardless of cap value (0.15 or 0.30) and gate tuning:
    # standing metrics drop at the ground_state_mix stages (1500/2500) instead
    # of recovering like the reference run. Smoothing is now done by the
    # LATE-phased penalty curricula instead (see arrival_damping /
    # smoothness_polish comments).
    cfg.rewards["com_upward_velocity"] = RewardTermCfg(
        func=com_upward_velocity,
        weight=0.75,
        params={
            "asset_cfg": _trunk(),
            "max_height": 0.125,
        },
    )

    # Gentle rise — penalty on |a_z|. Compatible with com_upward_velocity:
    # constant positive vz collects upward-velocity reward AND has a_z = 0,
    # so the two pressures together select for smooth constant-velocity rise.
    # NOTE this term is GLOBAL (not phase-gated): prone flips pay it in full
    # (impacts + push-off are |a_z| spikes). The 2026-07-24 attempt to double
    # it to -0.01 contributed to the face-up freeze; -0.005 is the ceiling
    # unless it gets a height/tilt gate like arrival_damping.
    # ⚠️ POSITIVE weight: trunk_vertical_accel_penalty ALREADY returns -|a_z|.
    # The previous -0.005 double-negated into a (small) reward for vertical
    # shocks — the same sign bug roller_standup found and fixed in its
    # gentle_rise, confirmed again on the sitstand run 7ev90yd9 (its
    # Episode_Reward/gentle_motion logged POSITIVE). Keep magnitude small:
    # |a_z| is unavoidable during prone flips, a big weight is a motion-blocker.
    cfg.rewards["gentle_rise"] = RewardTermCfg(
        func=trunk_vertical_accel_penalty,
        weight=0.005,
        params={"asset_cfg": _trunk()},
    )

    # Arrival damper — trunk ω_xy², gated on height AND tilt (zero above 45°
    # tilt / below 0.09 m, full below 20° tilt / above 0.11 m). Targets the
    # real-robot failure loop: rise → overshoot vertical → tip → retry.
    #
    # STARTS AT WEIGHT 0 — introduced at iter 3000 by the arrival_damping
    # curriculum. Two broken runs (2026-07-24) proved that ANY
    # attempt-tax active during the recovery DISCOVERY phase (ground_state_mix
    # ramps face-down/face-up until iter 2500) prevents the flip from being
    # found at all: exploration of the hard poses is noisy thrash, taxing it
    # makes attempts net-negative, "do nothing" wins. Gate refinement (tilt
    # gating, halved weight, generous vz cap) did NOT change the failure
    # signature — the fix is timing, not magnitude. From iter 3000 the skills
    # already exist and keep being exercised by prone resets, so the damping
    # fine-tunes their execution instead of blocking their discovery.
    cfg.rewards["arrival_damping"] = RewardTermCfg(
        func=body_ang_vel_at_height,
        weight=0.0,
        params={
            "height_low": 0.09,
            "height_high": 0.11,
            "tilt_full_deg": 20.0,
            "tilt_zero_deg": 45.0,
            "asset_cfg": _trunk(),
        },
    )


def _add_upright_rewards(cfg: ManagerBasedRlEnvCfg, s: StandUpSettings) -> None:
    # Upright — two-layer like the height reward.
    #  - ``upright_linear``: cos(tilt). Strong gradient at high tilt (e.g.,
    #    while inverted at the start of a recovery), weak near vertical.
    #    Provides bootstrap pull from any orientation.
    #  - ``upright_sharp``: exp(-tilt²/std²) with std ≈ 6°. Gradient is
    #    STRONGEST in the near-vertical regime where the linear version
    #    runs out of steam. Previous run converged at ~37° back-lean because
    #    the linear pull at small tilt becomes weak; this term punishes that
    #    exact regime.
    cfg.rewards["upright_linear"] = RewardTermCfg(
        func=body_upright_linear,
        weight=1.5,
        params={"asset_cfg": _trunk()},
    )
    # Sharp Gaussian upright, gated by trunk z. Pays only when the robot is
    # actually at the standing height — prevents the "crouch low and vertical"
    # exploit. Broadened std 0.1 → 0.3 (≈17°): too sharp before, scored
    # near-zero at the lean basin (no gradient). With 0.3, the lean basin
    # at z=0.111 (smoothstep ~0.91) and tilt 37° (gaussian ~0.11) scores
    # ~0.1 = visible gradient that pulls toward vertical.
    cfg.rewards["upright_sharp"] = RewardTermCfg(
        func=upright_gaussian_at_height,
        weight=1.5,
        params={
            "std": 0.3,
            "height_low": s.sit_z,
            "height_high": s.stand_z,
            "asset_cfg": _trunk(),
        },
    )

    # Smooth multiplicative goal-state score (broad stds).
    # The previous tight stds (height=0.015, upright=0.15, pose=0.20) had
    # the composite at ~5e-5 at the lean basin — invisible to the policy,
    # zero gradient. Broadening so the lean basin scores ~0.2 (visible
    # gradient) while the goal still scores ~1.0 (clear attractor).
    cfg.rewards["standing_composite"] = RewardTermCfg(
        func=standing_composite_score,
        weight=3.75,
        params={
            "target_height": s.stand_z,
            "height_std": 0.04,  # 4cm — broad, covers the climb
            "upright_std": 0.40,  # ≈ 23° — lean basin scores ~0.3
            "pose_std": 0.40,  # joint-RMS, broad enough for partial pose
            "joint_indices": LEG_JOINTS,  # neck/head steered by head_pose_tracking
            "target_overrides": None,
            "asset_cfg": _trunk(),
        },
    )


def _add_body_pose_reward(cfg: ManagerBasedRlEnvCfg, s: StandUpSettings) -> None:
    # Body pose tracking — z/roll/pitch only (axis_weights), the runtime
    # body-control axes. Locomotion variant (not body_pose_tracking_6d) so the
    # unused x/y axes wouldn't reference the spawn origin, which the robot
    # leaves during prone flips. Weight starts at 0; body_pose_tracking_weight
    # ramps it in from iter 2500 (after ground_state_mix finishes) so recovery
    # discovery is untouched. While prone/rising the reward is ≈0 on all
    # tracked axes, so before the robot stands it is just another standing
    # attractor — unlike motion penalties, it can't tax flip/rise attempts.
    # Tight stds on purpose (standup phase-2 lesson): at 1 cm z error with
    # z_std=0.01 the axis reward drops to 0.37 (real gradient); 0.02 → 0.78.
    cfg.rewards["body_pose_tracking"] = RewardTermCfg(
        func=body_pose_tracking_locomotion,
        weight=0.0,
        params={
            "command_name": "body_pose",
            "nominal_height": s.stand_z,
            "z_std": 0.01,
            "angle_std": math.radians(5),
            "axis_weights": (0.0, 0.0, 1.0, 1.0, 1.0, 0.0),
            "vel_gate_command_name": None,
        },
    )


def _add_regularizers(cfg: ManagerBasedRlEnvCfg) -> None:
    # ── Sim2real regularisers — MATCHED to velocity (2026-07) ───────────────
    # velocity's exact set and absolute weights:
    #   • action_rate_l2: -0.1 at stage 0, ramped -0.1 → -1.0 by iter 1500
    #     (action_rate_weight curriculum, velocity's exact stages)
    #   • body_ang_vel -0.05, angular_momentum -0.02
    #   • microduck-only extras DROPPED, like velocity drops them:
    #     neck_action_rate_l2, joint_torques_l2, joint_torque_rate_l2, soft_landing
    # Parity is made REAL by the ÷4 task-stack scaling above — previously the
    # same absolute weights were ~4× weaker relative to the ~49 task mass.
    #
    # HISTORY / RISK: at the OLD task scale, raising body_ang_vel to -0.15 and
    # the action_rate end to -1.2 killed back-recovery (both are motion-blockers
    # for the flip). At the new ÷4 scale, body_ang_vel -0.05 ≈ -0.2 old-units —
    # WATCH face-down/face-up recovery as ground_state_mix ramps them in
    # (iters 600–2500). If recovery freezes: halve body_ang_vel to -0.025
    # first, then soften the action_rate curriculum end to -0.6.
    #
    # 2026-07 smoothness polish (rise violent + overshoot-retry loop on the
    # real robot after the ÷4 rescale): joint_torque_rate_l2 (anti-jitter:
    # penalizes torque CHANGE, not magnitude/rotation) + arrival_damping
    # (rise rewards above). BOTH start at weight 0 and are introduced at iter
    # 3000 by the smoothness-polish curricula — the reward set is
    # IDENTICAL to the working 2026-07-23 run until then. See the
    # arrival_damping comment for why timing (discovery vs fine-tuning), not
    # magnitude, is what decides whether these terms break recovery.
    cfg.rewards["action_rate_l2"] = RewardTermCfg(func=mdp.action_rate_l2, weight=-0.1)
    cfg.rewards["joint_torque_rate_l2"] = RewardTermCfg(func=joint_torque_rate_l2, weight=0.0)

    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk_base",)
    cfg.rewards["body_ang_vel"].weight = -0.05  # motion-blocker: kept LIGHT (velocity value)
    cfg.rewards["angular_momentum"].weight = -0.02  # velocity value
    cfg.rewards.pop("soft_landing", None)  # velocity removes it

    cfg.rewards["self_collisions"] = RewardTermCfg(
        func=mdp.self_collision_cost,
        weight=-1.0,
        params={"sensor_name": self_collision_sensor().name},
    )
