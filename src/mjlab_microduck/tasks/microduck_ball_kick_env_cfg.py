"""Microduck BallKick task — kick a ball forward with one foot (KICK_FOOT flag).

Episodic policy: the robot starts STANDING (HOME pose + noise) with a 70mm /
15g ball sitting just in front of its kicking foot (KICK_FOOT below — train a
right-footed and a left-footed policy as two separate runs). The goal is to
kick the ball forward (robot's heading at reset) at BALL_TARGET_SPEED while
keeping balance and staying robust to external pushes, then settle back into
a clean stand.

Key design decisions:
  - The policy is BLIND to the ball (no ball obs in the actor): the real robot
    has no ball sensing — the operator aims the robot at the ball. Robustness
    to placement error comes from ±2cm ball-position DR at reset instead. The
    CRITIC does see ball pos/vel (asymmetric actor-critic) so the value
    function can anticipate the kick payoff.
  - No phase command: the kick reward is available from t=0 and an earlier
    kick collects more ball-rolling reward, so the policy kicks immediately.
    At deployment: hard ONNX swap to this policy (à la jump/ground-pick), it
    kicks, then auto-swap back after ~2s.
  - Right-foot kick is enforced geometrically + economically: the ball spawns
    at the right toe, and an always-on LEFT-foot-grounded reward makes the
    left leg the support leg (lifting it costs reward every step; anti-hop).
  - Kick reward is LINEAR in ball forward speed (clamped at 5 m/s), not a
    saturating tanh — "as hard as possible" needs gradient at high speeds.
  - Obs layout is the unified 61D actor layout (twist + zero-padded head/body
    command slots) so the runtime can hard-swap ONNX files with one buffer.

DR / noise / regularization: velocity-parity, copied from the standup env
(which is itself matched to velocity — the recipe with proven transfer).
Task reward mass ~10 ≈ velocity's ~11, so the shared regularizer weights act
at the same relative strength.
"""

import math

# ── Kicking foot: "right" or "left" ───────────────────────────────────────────
# Flips the ball spawn side and the support-foot (anti-hop) sensor. Everything
# else is left/right symmetric (HOME pose has mirrored signs). Train the two
# policies as separate runs — wandb experiment/run name follows this flag.
KICK_FOOT = "right"
assert KICK_FOOT in ("right", "left")

# Symmetry — must stay OFF: the kick task is inherently one-footed.
ENABLE_SYMMETRY = False

# ── Domain randomisation (matched to velocity / standup) ─────────────────────
ENABLE_COM_RANDOMIZATION             = True
ENABLE_HEAD_COM_RANDOMIZATION        = True
ENABLE_KP_RANDOMIZATION              = False
ENABLE_KD_RANDOMIZATION              = False
ENABLE_MASS_INERTIA_RANDOMIZATION    = True
ENABLE_JOINT_FRICTION_RANDOMIZATION  = True
ENABLE_ARMATURE_RANDOMIZATION        = True
ENABLE_VELOCITY_PUSHES               = True
ENABLE_IMU_ORIENTATION_RANDOMIZATION = True
ENABLE_ENCODER_BIAS                  = True

# ── Ranges (matched to velocity / standup) ───────────────────────────────────
COM_RANDOMIZATION_RANGE             = 0.003           # ramped to 0.015 via curriculum
HEAD_COM_RANDOMIZATION_RANGE        = 0.003           # ramped to 0.01 via curriculum
MASS_INERTIA_RANDOMIZATION_RANGE    = (0.95, 1.05)
ARMATURE_RANDOMIZATION_RANGE        = (0.9, 1.1)
JOINT_FRICTION_RANDOMIZATION_RANGE  = (0.9, 1.1)
ENCODER_BIAS_RANGE                  = (-0.015, 0.015)
KP_RANDOMIZATION_RANGE              = (0.85, 1.15)    # unused (kp DR off)
KD_RANDOMIZATION_RANGE              = (0.9, 1.1)      # unused (kd DR off)
VELOCITY_PUSH_INTERVAL_S            = (3.0, 6.0)
VELOCITY_PUSH_RANGE                 = (-0.3, 0.3)     # ramped in via push curriculum
IMU_ORIENTATION_RANDOMIZATION_ANGLE = 6.0

# ── Task constants ────────────────────────────────────────────────────────────
# Long enough for kick + several seconds of ball-rolling reward + settle-back.
EPISODE_LENGTH_S = 5.0

# 70mm-diameter / 15g ball (see ball.xml).
BALL_RADIUS = 0.035
# Nominal ball-center offset in the robot's yaw frame. Measured at HOME: foot
# centers at (0, ±0.042), toe tip x≈0.034. With radius 0.035 and ±0.015 noise
# the ball's rear surface is at worst x=0.040 → always ≥6mm clear of the toe.
# (0.08 ± 0.02 allowed spawn-penetration with the toe: the solver ejected the
# ball at reset — free "kick" reward with no kick.)
# The lateral sign follows the kicking foot (right = -y, left = +y).
BALL_OFFSET_X     = 0.09
BALL_OFFSET_ABS_Y = 0.042
# Uniform ± placement noise per axis. This is the DR that makes the BLIND
# policy's swing robust to real-world aiming error.
BALL_POS_NOISE_XY = 0.015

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
# The at-target payoff (KICK_W · target = 12/step) is kept from the 1.0 recipe.
BALL_TARGET_SPEED = 0.8
BALL_KICK_WEIGHT = 12.0 / BALL_TARGET_SPEED
BALL_OVERSHOOT_WEIGHT = -2.0 * BALL_KICK_WEIGHT

# ── Smoothness (K-1, 2026-12): the deployed kicks were harsh (leg |Δaction| ~1.5
# rad per 20 ms step, kick leg 10-12 rad/s, trunk |ω| 4-6 rad/s). Fine-tuned from
# the deployed kicks, so these act from step 0 (the skill already exists).
LEG_JOINT_VEL_WEIGHT  = -0.01   # Σ q̇² over the 10 leg joints
BODY_ANG_VEL_WEIGHT   = -0.2    # was -0.05
ACTION_RATE_FINAL     = -1.5    # was -1.0 (velocity's ramp end)

# ── Head start (K-1): kicks are triggered from a walk with the head wherever the
# head command left it, and the deployed kicks did odd things away from HOME (hit
# 63% instead of 100%). The episode starts with the neck/head offset from HOME by
# U(±range) [rad] (neck_pitch, head_pitch, head_yaw, head_roll) in HEAD_START_PROB
# of the envs; the neck pose reward brings it home, the neck speed penalty slowly.
# Same ranges as scripts/kick_bench.py --head random.
HEAD_START_RANGE = (0.6, 0.6, 1.5, 0.25)
HEAD_START_PROB  = 0.75
NECK_JOINT_VEL_WEIGHT = -0.02

# Trunk standing height (measured natural equilibrium at HOME — see standup env).
STAND_Z = 0.115

from mjlab_microduck import layout as _layout
_LEG_JOINTS  = list(_layout.LEGS)  # servo view, layout.py
_NECK_JOINTS = list(_layout.NECK)

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

from mjlab_microduck.framework.features.actuator import add_action_history_reset, add_bam_friction_fields
from mjlab_microduck.framework.features.domain_randomization import (
    add_armature_randomization,
    add_com_randomization,
    add_com_range_curriculum,
    add_head_com_range_curriculum,
    add_head_com_randomization,
    add_joint_friction_randomization,
    add_mass_inertia_randomization,
    add_motor_gain_randomization,
    add_velocity_pushes,
)
from mjlab_microduck.framework.features.mouth import add_mouth_command
from mjlab_microduck.framework.features.nan_guard import add_nan_termination
from mjlab_microduck.framework.features.observations import (
    add_actor_sensor_realism,
    add_zero_command_slots,
    use_deployable_observations,
)
from mjlab_microduck.framework.features.sensors import FOOT_GEOM_NAMES, feet_ground_sensor, self_collision_sensor
from mjlab_microduck.framework.training import ppo_runner_cfg
from mjlab_microduck.robot.microduck_constants import (
    MICRODUCK_BALL_CFG,
    MICRODUCK_STANDUP_ROBOT_CFG,
)
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.symmetry import SYMMETRY_CFG


def make_microduck_ball_kick_env_cfg(
    play: bool = False,
    kick_foot: str | None = None,
) -> ManagerBasedRlEnvCfg:
    """Create the Microduck BallKick environment configuration.

    ``kick_foot`` overrides the module-level KICK_FOOT flag (used by tests);
    normal training just sets the flag at the top of this file.
    """
    kick_foot = kick_foot or KICK_FOOT
    assert kick_foot in ("right", "left")
    support_foot = "left" if kick_foot == "right" else "right"

    feet_ground_cfg = feet_ground_sensor()

    # Support-foot sensor: the non-kicking foot must stay planted through the kick.
    support_foot_ground_cfg = ContactSensorCfg(
        name="support_foot_ground_contact",
        primary=ContactMatch(
            mode="geom",
            pattern=rf"^{support_foot}_foot_collision$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",),
        reduce="netforce",
        num_slots=1,
    )

    self_collision_cfg = self_collision_sensor()

    foot_frictions_geom_names = FOOT_GEOM_NAMES

    # ── Base config ───────────────────────────────────────────────────────────
    cfg = make_velocity_env_cfg()

    # Full-collision robot (same spec as standup/ground-pick): the ball must be
    # able to contact the whole leg, not just the foot pads of the walk model.
    # Robot MUST stay the first entity (set_random_ground_state and the base
    # reset events write robot root state at qpos[:, 0:7]).
    cfg.scene.entities = {
        "robot": MICRODUCK_STANDUP_ROBOT_CFG,
        "ball":  MICRODUCK_BALL_CFG,
    }
    cfg.scene.sensors = (feet_ground_cfg, support_foot_ground_cfg, self_collision_cfg)
    cfg.viewer.body_name = "trunk_base"

    cfg.episode_length_s = EPISODE_LENGTH_S

    # Extra contact headroom for the ball (ball-terrain + ball-robot contacts
    # on top of the full-collision robot's budget).
    cfg.sim.nconmax = 50

    # ── Actions ───────────────────────────────────────────────────────────────
    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = 1.0

    # ── Rewards: drop walking-specific terms ──────────────────────────────────
    for name in [
        "track_linear_velocity",
        "track_angular_velocity",
        "air_time",
        "foot_clearance",
        "foot_swing_height",
        "foot_slip",
        "pose",           # gait-conditioned; replaced by pose_target_match below
        "soft_landing",   # velocity removes it
    ]:
        if name in cfg.rewards:
            del cfg.rewards[name]

    # ── Rewards: kick objective — TARGET speed, not max speed ────────────────
    # Two-sided landscape around BALL_TARGET_SPEED (see the constants at the top
    # for why the weight RATIO sets how far the ball overshoots):
    #   • ball_forward_velocity, linear and CAPPED at the target: dense
    #     bootstrap gradient from the first touch, at-target payoff 12/step.
    #   • ball_speed_overshoot_penalty: each m/s above target costs every step
    #     it persists. The cap alone does NOT tame the kick — a harder kick keeps
    #     the ball at the cap for more steps.
    # Not kicking forfeits ~12/step for the whole episode, so even the steep
    # overshoot side keeps "kick a bit hard" far better than "don't kick".
    cfg.rewards["ball_forward_velocity"] = RewardTermCfg(
        func=microduck_mdp.ball_forward_velocity,
        weight=BALL_KICK_WEIGHT,
        params={"asset_name": "ball", "max_speed": BALL_TARGET_SPEED},
    )
    cfg.rewards["ball_speed_overshoot"] = RewardTermCfg(
        func=microduck_mdp.ball_speed_overshoot_penalty,
        weight=BALL_OVERSHOOT_WEIGHT,
        params={"asset_name": "ball", "target_speed": BALL_TARGET_SPEED},
    )

    # Support foot: binary +1 while the non-kicking foot touches the ground.
    # Always-on anti-hop — swinging the kicking leg is free, lifting the
    # support foot costs this every step. Also suppresses walking/dribbling
    # exploits (any gait loses this reward half the time).
    cfg.rewards["support_foot_grounded"] = RewardTermCfg(
        func=microduck_mdp.single_foot_grounded_reward,
        weight=2.0,
        params={"sensor_name": support_foot_ground_cfg.name},
    )

    # ── Rewards: stand cleanly before/after the kick ──────────────────────────
    # Legs at HOME. std=0.5 is deliberately loose: the kick itself is a big
    # transient leg deviation and must stay affordable.
    cfg.rewards["pose_stand_legs"] = RewardTermCfg(
        func=microduck_mdp.pose_target_match,
        weight=2.0,
        params={
            "std": 0.5,
            "joint_indices": _LEG_JOINTS,
            "target_overrides": None,   # HOME = standing
        },
    )

    # Neck/head at HOME (no head command in this task; tighter std — the head
    # takes no part in the kick).
    cfg.rewards["pose_stand_neck"] = RewardTermCfg(
        func=microduck_mdp.pose_target_match,
        weight=1.0,
        params={
            "std": 0.3,
            "joint_indices": _NECK_JOINTS,
            "target_overrides": None,
        },
    )

    # Upright — velocity's exact recipe (weight 2.0, std²=0.05).
    cfg.rewards["upright"].params["asset_cfg"].body_names = ("trunk_base",)
    cfg.rewards["upright"].weight = 2.0
    cfg.rewards["upright"].params["std"] = math.sqrt(0.05)

    # Trunk at standing height — discourages crouching/squatting as a kick prep.
    cfg.rewards["height_stand"] = RewardTermCfg(
        func=microduck_mdp.height_target_gaussian,
        weight=1.0,
        params={
            "std":           0.04,
            "target_height": STAND_Z,
            "asset_cfg":     SceneEntityCfg("robot", body_names=("trunk_base",)),
        },
    )

    # ── Sim2real regularisers — velocity parity (see standup env rationale) ──
    cfg.rewards["action_rate_l2"].weight = -0.1  # stage-0; curriculum ramps to -1.0
    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk_base",)
    cfg.rewards["body_ang_vel"].weight = BODY_ANG_VEL_WEIGHT
    cfg.rewards["angular_momentum"].weight = -0.02

    # K-1 smoothness: a slower swing (leg joint speed) and a head that returns
    # home slowly from a non-HOME start (a 38%-of-mass head whipped home is what
    # unbalanced the deployed kicks).
    cfg.rewards["leg_joint_vel_l2"] = RewardTermCfg(
        func=microduck_mdp.leg_joint_vel_l2, weight=LEG_JOINT_VEL_WEIGHT,
    )
    cfg.rewards["neck_joint_vel_l2"] = RewardTermCfg(
        func=microduck_mdp.neck_joint_vel_l2, weight=NECK_JOINT_VEL_WEIGHT,
    )

    cfg.rewards["self_collisions"] = RewardTermCfg(
        func=mdp.self_collision_cost,
        weight=-1.0,
        params={"sensor_name": self_collision_cfg.name},
    )

    # ── Observations (unified 61D actor layout, ball-blind) ───────────────────
    # Flat only: no terrain-height sensor, so the sensor-backed terms go.
    use_deployable_observations(cfg)
    add_actor_sensor_realism(
        cfg,
        imu_misalignment_deg=IMU_ORIENTATION_RANDOMIZATION_ANGLE if ENABLE_IMU_ORIENTATION_RANDOMIZATION else None,
        encoder_bias_range=ENCODER_BIAS_RANGE if ENABLE_ENCODER_BIAS else None,
    )

    # Command obs slots — unified layout parity: [twist(3), head(4), body(6)],
    # head/body zero-padded (no head/body pose control in this task).
    add_zero_command_slots(cfg)

    # Mouth command: obs slot LAST in the command block (65-D layout, layout.py) + tracking reward.
    add_mouth_command(cfg)

    # CRITIC-ONLY ball state (asymmetric actor-critic): the actor stays blind
    # to the ball (no ball sensing on the real robot), the critic uses it to
    # predict the kick payoff.
    cfg.observations["critic"].terms["ball_position"] = ObservationTermCfg(
        func=microduck_mdp.ball_pos_in_base, params={"asset_name": "ball"},
    )
    cfg.observations["critic"].terms["ball_velocity"] = ObservationTermCfg(
        func=microduck_mdp.ball_vel_in_base, params={"asset_name": "ball"},
    )

    # ── Command: tiny noise around zero (obs-shape parity only) ───────────────
    command = cfg.commands["twist"]
    command.rel_standing_envs = 0.0
    command.rel_heading_envs  = 0.0
    command.heading_command   = False
    command.ranges.heading    = None
    command.resampling_time_range = (EPISODE_LENGTH_S, EPISODE_LENGTH_S * 2)
    command.debug_vis = False
    command.ranges.lin_vel_x = (-0.01, 0.01)
    command.ranges.lin_vel_y = (-0.01, 0.01)
    command.ranges.ang_vel_z = (-0.05, 0.05)
    cfg.commands["twist"] = microduck_mdp.VelocityCommandCommandOnlyCfg(**vars(command))

    # ── Terminations ──────────────────────────────────────────────────────────
    # fell_over KEPT (robot starts standing and must stay up through the kick).
    add_nan_termination(cfg)

    # ── Events ────────────────────────────────────────────────────────────────
    add_bam_friction_fields(cfg)
    add_action_history_reset(cfg)
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = foot_frictions_geom_names
    cfg.events["foot_friction"].params["ranges"] = (0.7, 1.3)  # match velocity

    # Joint noise on the standing start: deployment hands off from the walk /
    # velstand policy, whose settled stand won't match HOME exactly.
    cfg.events["reset_robot_joints"].params["position_range"] = (-0.05, 0.05)

    # Standing-only start (reuses the standup env's ground-state machinery for
    # the noisy upright spawn: random yaw ± tilt noise, z near equilibrium).
    cfg.events["set_ground_state"] = EventTermCfg(
        func=microduck_mdp.set_random_ground_state,
        mode="reset",
        params={
            "face_down_prob":   0.0,
            "face_up_prob":     0.0,
            "sitting_prob":     0.0,
            "standing_prob":    1.0,
            "sitting_tilt_max": math.radians(5),  # ±5° pitch/roll on the stand
            "standing_z_min":   0.11,
            "standing_z_max":   0.12,
        },
    )

    # Neck/head start away from HOME (after reset_robot_joints, which it
    # overrides on the neck only).
    cfg.events["head_start"] = EventTermCfg(
        func=microduck_mdp.randomize_neck_start,
        mode="reset",
        params={"offset_range": HEAD_START_RANGE, "prob": HEAD_START_PROB},
    )

    # Ball placement — MUST come after set_ground_state (events run in dict
    # insertion order; the ball position derives from the final robot pose).
    # Also stores the per-env kick direction (robot heading at reset).
    ball_offset_y = -BALL_OFFSET_ABS_Y if kick_foot == "right" else BALL_OFFSET_ABS_Y
    cfg.events["reset_ball"] = EventTermCfg(
        func=microduck_mdp.reset_ball_in_front_of_foot,
        mode="reset",
        params={
            "offset":      (BALL_OFFSET_X, ball_offset_y),
            "noise_xy":    BALL_POS_NOISE_XY,
            "ball_radius": BALL_RADIUS,
            "asset_name":  "ball",
        },
    )

    if ENABLE_VELOCITY_PUSHES:
        interval = (0.5, 1.0) if play else VELOCITY_PUSH_INTERVAL_S
        add_velocity_pushes(cfg, interval, VELOCITY_PUSH_RANGE)

    if ENABLE_COM_RANDOMIZATION:
        add_com_randomization(cfg, COM_RANDOMIZATION_RANGE)

    if ENABLE_HEAD_COM_RANDOMIZATION:
        add_head_com_randomization(cfg, HEAD_COM_RANDOMIZATION_RANGE)

    if ENABLE_ARMATURE_RANDOMIZATION:
        add_armature_randomization(cfg, ARMATURE_RANDOMIZATION_RANGE)

    add_motor_gain_randomization(
        cfg,
        kp_range=KP_RANDOMIZATION_RANGE if ENABLE_KP_RANDOMIZATION else None,
        kd_range=KD_RANDOMIZATION_RANGE if ENABLE_KD_RANDOMIZATION else None,
    )

    if ENABLE_MASS_INERTIA_RANDOMIZATION:
        add_mass_inertia_randomization(cfg, MASS_INERTIA_RANDOMIZATION_RANGE)

    if ENABLE_JOINT_FRICTION_RANDOMIZATION:
        add_joint_friction_randomization(cfg, JOINT_FRICTION_RANDOMIZATION_RANGE)

    # ── Terrain: flat only (a ball on rough terrain is a different task) ──────
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None

    # ── Curriculum ────────────────────────────────────────────────────────────
    del cfg.curriculum["terrain_levels"]
    del cfg.curriculum["command_vel"]

    # action_rate ramp — velocity's exact stages (-0.1 → -1.0 by iter 1500).
    # NOTE: the kick is a fast one-shot swing; if the converged kick is too
    # weak, softening the ramp end (-1.0 → -0.6) is the first knob to try
    # (motion-blocker vs dynamic-task tradeoff, see standup regularization notes).
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name":   "action_rate_l2",
            "weight_stages": [
                {"step": 0,          "weight": -0.1},
                {"step": 500 * 24,   "weight": -0.2},
                {"step": 750 * 24,   "weight": -0.4},
                {"step": 1000 * 24,  "weight": -0.6},
                {"step": 1250 * 24,  "weight": -0.8},
                {"step": 1500 * 24,  "weight": -1.0},
                {"step": 1750 * 24,  "weight": ACTION_RATE_FINAL},
            ],
        },
    )

    if ENABLE_COM_RANDOMIZATION:
        add_com_range_curriculum(cfg, (0.003, 0.005, 0.01, 0.015))

    if ENABLE_HEAD_COM_RANDOMIZATION:
        add_head_com_range_curriculum(cfg)

    if ENABLE_VELOCITY_PUSHES:
        # Ramp pushes in AFTER the kick skill starts forming: a full-strength
        # shove during the one-legged strike phase at iter 0 would tax the
        # discovery of the swing itself (same timing lesson as standup).
        cfg.curriculum["push_magnitude"] = CurriculumTermCfg(
            func=microduck_mdp.push_curriculum,
            params={
                "event_name": "push_robot",
                "push_stages": [
                    {"step": 0,         "velocity_range": {"x": (0.0, 0.0),    "y": (0.0, 0.0)}},
                    {"step": 500 * 24,  "velocity_range": {"x": (-0.08, 0.08), "y": (-0.08, 0.08)}},
                    {"step": 1000 * 24, "velocity_range": {"x": VELOCITY_PUSH_RANGE, "y": VELOCITY_PUSH_RANGE}},
                ],
            },
        )

    return cfg


# ── RL runner config ──────────────────────────────────────────────────────────

def _ball_kick_rl_cfg(kick_foot: str) -> RslRlOnPolicyRunnerCfg:
    return ppo_runner_cfg(
        f"ball_kick_{kick_foot}",
        max_iterations=10_000,
        symmetry_cfg=SYMMETRY_CFG if ENABLE_SYMMETRY else None,
    )


MicroduckBallKickRlCfg = _ball_kick_rl_cfg(KICK_FOOT)
MicroduckBallKickLeftRlCfg = _ball_kick_rl_cfg("left")
