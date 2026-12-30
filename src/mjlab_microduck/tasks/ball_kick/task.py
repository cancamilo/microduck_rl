"""The BallKick task: kick a ball forward with one foot, then stand again.

Episodic policy: the robot starts STANDING (HOME pose + noise) with a 70mm /
15g ball sitting just in front of its kicking foot (`kick_foot` — the right and
left kicks are two tasks, trained as two separate runs). The goal is to kick the
ball forward (robot's heading at reset) at `ball_target_speed` while keeping
balance and staying robust to external pushes, then settle back into a clean
stand.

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
  - Kick reward is LINEAR in ball forward speed (capped at the target), not a
    saturating tanh — the kick needs gradient all the way up to the target.
  - Obs layout is the unified actor layout (twist + zero-padded head/body
    command slots) so the runtime can hard-swap ONNX files with one buffer.
  - Flat terrain only: a ball on rough terrain is a different task.
  - Symmetry stays OFF: the kick is inherently one-footed.

DR / noise / regularization: velocity-parity, copied from the standup env
(which is itself matched to velocity — the recipe with proven transfer).
Task reward mass ~10 ≈ velocity's ~11, so the shared regularizer weights act
at the same relative strength.
"""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import CurriculumTermCfg, EventTermCfg, ObservationTermCfg, RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

from mjlab_microduck.core import layout
from mjlab_microduck.framework.features.actuator import add_action_history_reset, add_bam_friction_fields
from mjlab_microduck.framework.features.domain_randomization import (
    add_armature_randomization,
    add_com_randomization,
    add_com_range_curriculum,
    add_head_com_randomization,
    add_head_com_range_curriculum,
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
from mjlab_microduck.framework.task import MicroduckTask
from mjlab_microduck.framework.training import NUM_STEPS_PER_ENV, ppo_runner_cfg
from mjlab_microduck.mdp.commands.velocity import VelocityCommandCommandOnlyCfg
from mjlab_microduck.mdp.curriculums.events import push_curriculum
from mjlab_microduck.mdp.curriculums.general import reward_weight
from mjlab_microduck.mdp.events.spawn_states import set_random_ground_state
from mjlab_microduck.mdp.rewards.poses import pose_target_match
from mjlab_microduck.mdp.rewards.posture import height_target_gaussian
from mjlab_microduck.robot.microduck_constants import MICRODUCK_BALL_CFG, MICRODUCK_STANDUP_ROBOT_CFG
from mjlab_microduck.tasks.ball_kick.events import randomize_neck_start, reset_ball_in_front_of_foot
from mjlab_microduck.tasks.ball_kick.observations import ball_pos_in_base, ball_vel_in_base
from mjlab_microduck.tasks.ball_kick.rewards import (
    ball_forward_velocity,
    ball_speed_overshoot_penalty,
    leg_joint_vel_l2,
    neck_joint_vel_l2,
    single_foot_grounded_reward,
)
from mjlab_microduck.tasks.ball_kick.settings import BallKickSettings

TASK_IDS = {"right": "Mjlab-BallKick-Flat-MicroDuck", "left": "Mjlab-BallKickLeft-Flat-MicroDuck"}
# The non-kicking foot must stay planted through the kick.
SUPPORT_SENSOR = "support_foot_ground_contact"
WALKING_REWARDS = (
    "track_linear_velocity",
    "track_angular_velocity",
    "air_time",
    "foot_clearance",
    "foot_swing_height",
    "foot_slip",
    "pose",  # gait-conditioned; replaced by pose_stand_legs / pose_stand_neck
    "soft_landing",  # velocity removes it
)


class BallKickTask(MicroduckTask):
    settings_cls = BallKickSettings
    settings: BallKickSettings

    def __init__(self, kick_foot: str = "right", settings: BallKickSettings | None = None) -> None:
        super().__init__(settings)
        self.kick_foot = kick_foot
        self.support_foot = {"right": "left", "left": "right"}[kick_foot]
        self.task_id = TASK_IDS[kick_foot]

    def base_cfg(self, play: bool) -> ManagerBasedRlEnvCfg:
        return make_velocity_env_cfg()

    # ── Scene ─────────────────────────────────────────────────────────────────

    def add_scene(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # Full-collision robot (same spec as standup/ground-pick): the ball must be
        # able to contact the whole leg, not just the foot pads of the walk model.
        # Robot MUST stay the first entity (set_random_ground_state and the base
        # reset events write robot root state at qpos[:, 0:7]).
        cfg.scene.entities = {"robot": MICRODUCK_STANDUP_ROBOT_CFG, "ball": MICRODUCK_BALL_CFG}
        cfg.scene.sensors = (feet_ground_sensor(), self._support_foot_sensor(), self_collision_sensor())
        cfg.scene.terrain.terrain_type = "plane"
        cfg.scene.terrain.terrain_generator = None
        cfg.viewer.body_name = "trunk_base"
        cfg.episode_length_s = self.settings.episode_length_s
        # Extra contact headroom for the ball (ball-terrain + ball-robot contacts
        # on top of the full-collision robot's budget).
        cfg.sim.nconmax = 50

        joint_pos_action = cfg.actions["joint_pos"]
        assert isinstance(joint_pos_action, JointPositionActionCfg)
        joint_pos_action.scale = 1.0

    def _support_foot_sensor(self) -> ContactSensorCfg:
        return ContactSensorCfg(
            name=SUPPORT_SENSOR,
            primary=ContactMatch(mode="geom", pattern=rf"^{self.support_foot}_foot_collision$", entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found",),
            reduce="netforce",
            num_slots=1,
        )

    # ── Rewards ───────────────────────────────────────────────────────────────

    def add_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        for name in WALKING_REWARDS:
            cfg.rewards.pop(name, None)
        self._add_kick_rewards(cfg)
        self._add_stand_rewards(cfg)
        self._add_regularizers(cfg)

    def _add_kick_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # TARGET speed, not max speed. Two-sided landscape around the target (see
        # settings.py for why the weight RATIO sets how far the ball overshoots):
        #   • ball_forward_velocity, linear and CAPPED at the target: dense
        #     bootstrap gradient from the first touch, at-target payoff 12/step.
        #   • ball_speed_overshoot: each m/s above target costs every step it
        #     persists. The cap alone does NOT tame the kick — a harder kick keeps
        #     the ball at the cap for more steps.
        # Not kicking forfeits ~12/step for the whole episode, so even the steep
        # overshoot side keeps "kick a bit hard" far better than "don't kick".
        s = self.settings
        cfg.rewards["ball_forward_velocity"] = RewardTermCfg(
            func=ball_forward_velocity,
            weight=s.ball_kick_weight,
            params={"asset_name": "ball", "max_speed": s.ball_target_speed},
        )
        cfg.rewards["ball_speed_overshoot"] = RewardTermCfg(
            func=ball_speed_overshoot_penalty,
            weight=s.ball_overshoot_weight,
            params={"asset_name": "ball", "target_speed": s.ball_target_speed},
        )
        # Binary +1 while the support foot touches the ground. Always-on anti-hop:
        # swinging the kicking leg is free, lifting the support foot costs this
        # every step. Also suppresses walking/dribbling exploits (any gait loses
        # this reward half the time).
        cfg.rewards["support_foot_grounded"] = RewardTermCfg(
            func=single_foot_grounded_reward,
            weight=2.0,
            params={"sensor_name": SUPPORT_SENSOR},
        )

    def _add_stand_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        """Stand cleanly before and after the kick."""
        # Legs at HOME. std=0.5 is deliberately loose: the kick itself is a big
        # transient leg deviation and must stay affordable.
        cfg.rewards["pose_stand_legs"] = RewardTermCfg(
            func=pose_target_match,
            weight=2.0,
            params={"std": 0.5, "joint_indices": list(layout.LEGS), "target_overrides": None},
        )
        # Neck/head at HOME (no head command in this task; tighter std — the head
        # takes no part in the kick).
        cfg.rewards["pose_stand_neck"] = RewardTermCfg(
            func=pose_target_match,
            weight=1.0,
            params={"std": 0.3, "joint_indices": list(layout.NECK), "target_overrides": None},
        )
        # Upright — velocity's exact recipe (weight 2.0, std²=0.05).
        upright = cfg.rewards["upright"]
        upright.params["asset_cfg"].body_names = ("trunk_base",)
        upright.weight = 2.0
        upright.params["std"] = math.sqrt(0.05)
        # Trunk at standing height — discourages crouching/squatting as a kick prep.
        cfg.rewards["height_stand"] = RewardTermCfg(
            func=height_target_gaussian,
            weight=1.0,
            params={
                "std": 0.04,
                "target_height": self.settings.stand_z,
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
            },
        )

    def _add_regularizers(self, cfg: ManagerBasedRlEnvCfg) -> None:
        """Sim2real regularizers, velocity parity (see the standup env rationale)."""
        s = self.settings
        cfg.rewards["action_rate_l2"].weight = -0.1  # stage 0; the curriculum ramps it
        cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk_base",)
        cfg.rewards["body_ang_vel"].weight = s.body_ang_vel_weight
        cfg.rewards["angular_momentum"].weight = -0.02
        # K-1 smoothness: a slower swing (leg joint speed) and a head that returns
        # home slowly from a non-HOME start (a 38%-of-mass head whipped home is what
        # unbalanced the deployed kicks).
        cfg.rewards["leg_joint_vel_l2"] = RewardTermCfg(func=leg_joint_vel_l2, weight=s.leg_joint_vel_weight)
        cfg.rewards["neck_joint_vel_l2"] = RewardTermCfg(func=neck_joint_vel_l2, weight=s.neck_joint_vel_weight)
        cfg.rewards["self_collisions"] = RewardTermCfg(
            func=mdp.self_collision_cost,
            weight=-1.0,
            params={"sensor_name": self_collision_sensor().name},
        )

    # ── Observations, command, termination ────────────────────────────────────

    def add_observations(self, cfg: ManagerBasedRlEnvCfg) -> None:
        s = self.settings
        # Flat only: no terrain-height sensor, so the sensor-backed terms go.
        use_deployable_observations(cfg)
        add_actor_sensor_realism(
            cfg, imu_misalignment_deg=s.imu_misalignment_deg, encoder_bias_range=s.encoder_bias_range
        )
        # Unified command block [twist(3), head(4), body(6)], head/body zero-padded
        # (no head/body pose control in this task), then the mouth command LAST.
        add_zero_command_slots(cfg)
        add_mouth_command(cfg)
        # CRITIC-ONLY ball state: the actor stays blind to the ball (no ball sensing
        # on the real robot), the critic uses it to predict the kick payoff.
        for name, func in (("ball_position", ball_pos_in_base), ("ball_velocity", ball_vel_in_base)):
            cfg.observations["critic"].terms[name] = ObservationTermCfg(func=func, params={"asset_name": "ball"})

    def add_commands(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # Tiny noise around zero: the twist slot only keeps the obs shape.
        command = cfg.commands["twist"]
        command.rel_standing_envs = 0.0
        command.rel_heading_envs = 0.0
        command.heading_command = False
        command.ranges.heading = None
        command.resampling_time_range = (self.settings.episode_length_s, self.settings.episode_length_s * 2)
        command.debug_vis = False
        command.ranges.lin_vel_x = (-0.01, 0.01)
        command.ranges.lin_vel_y = (-0.01, 0.01)
        command.ranges.ang_vel_z = (-0.05, 0.05)
        cfg.commands["twist"] = VelocityCommandCommandOnlyCfg(**vars(command))

    def add_terminations(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # fell_over KEPT (the robot starts standing and must stay up through the kick).
        add_nan_termination(cfg)

    # ── Events ────────────────────────────────────────────────────────────────

    def add_events(self, cfg: ManagerBasedRlEnvCfg) -> None:
        self._add_resets(cfg)
        self._add_randomization(cfg)

    def _add_resets(self, cfg: ManagerBasedRlEnvCfg) -> None:
        s = self.settings
        add_bam_friction_fields(cfg)
        add_action_history_reset(cfg)
        cfg.events["foot_friction"].params["asset_cfg"].geom_names = FOOT_GEOM_NAMES
        cfg.events["foot_friction"].params["ranges"] = (0.7, 1.3)  # match velocity
        # Joint noise on the standing start: deployment hands off from the walk /
        # velstand policy, whose settled stand won't match HOME exactly.
        cfg.events["reset_robot_joints"].params["position_range"] = (-0.05, 0.05)
        # Standing-only start (reuses the standup env's ground-state machinery for
        # the noisy upright spawn: random yaw ± tilt noise, z near equilibrium).
        cfg.events["set_ground_state"] = EventTermCfg(
            func=set_random_ground_state,
            mode="reset",
            params={
                "face_down_prob": 0.0,
                "face_up_prob": 0.0,
                "sitting_prob": 0.0,
                "standing_prob": 1.0,
                "sitting_tilt_max": math.radians(5),  # ±5° pitch/roll on the stand
                "standing_z_min": 0.11,
                "standing_z_max": 0.12,
            },
        )
        # Neck/head start away from HOME (after reset_robot_joints, which it
        # overrides on the neck only).
        cfg.events["head_start"] = EventTermCfg(
            func=randomize_neck_start,
            mode="reset",
            params={"offset_range": s.head_start_range, "prob": s.head_start_prob},
        )
        # Ball placement — MUST come after set_ground_state (events run in dict
        # insertion order; the ball position derives from the final robot pose).
        # Also stores the per-env kick direction (robot heading at reset).
        offset_y = -s.ball_offset_abs_y if self.kick_foot == "right" else s.ball_offset_abs_y
        cfg.events["reset_ball"] = EventTermCfg(
            func=reset_ball_in_front_of_foot,
            mode="reset",
            params={
                "offset": (s.ball_offset_x, offset_y),
                "noise_xy": s.ball_pos_noise_xy,
                "ball_radius": s.ball_radius,
                "asset_name": "ball",
            },
        )

    def _add_randomization(self, cfg: ManagerBasedRlEnvCfg) -> None:
        s = self.settings
        if s.push_range is not None:
            add_velocity_pushes(cfg, s.push_interval_s, s.push_range)
        if s.com_range is not None:
            add_com_randomization(cfg, s.com_range)
        if s.head_com_range is not None:
            add_head_com_randomization(cfg, s.head_com_range)
        if s.armature_range is not None:
            add_armature_randomization(cfg, s.armature_range)
        add_motor_gain_randomization(cfg, kp_range=s.kp_range, kd_range=s.kd_range)
        if s.mass_inertia_range is not None:
            add_mass_inertia_randomization(cfg, s.mass_inertia_range)
        if s.joint_friction_range is not None:
            add_joint_friction_randomization(cfg, s.joint_friction_range)

    # ── Curriculum, play, PPO ─────────────────────────────────────────────────

    def add_curriculum(self, cfg: ManagerBasedRlEnvCfg) -> None:
        s = self.settings
        del cfg.curriculum["terrain_levels"]
        del cfg.curriculum["command_vel"]

        # action_rate ramp — velocity's stages (-0.1 → -1.0 by iter 1500), then lower.
        # NOTE: the kick is a fast one-shot swing; if the converged kick is too
        # weak, softening the ramp end (-1.0 → -0.6) is the first knob to try
        # (motion-blocker vs dynamic-task tradeoff, see standup regularization notes).
        stages = ((0, -0.1), (500, -0.2), (750, -0.4), (1000, -0.6), (1250, -0.8), (1500, -1.0))
        cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "action_rate_l2",
                "weight_stages": [
                    {"step": iteration * NUM_STEPS_PER_ENV, "weight": weight}
                    for iteration, weight in (*stages, (1750, s.action_rate_final))
                ],
            },
        )

        if s.com_range is not None:
            add_com_range_curriculum(cfg, (0.003, 0.005, 0.01, 0.015))
        if s.head_com_range is not None:
            add_head_com_range_curriculum(cfg)
        if s.push_range is not None:
            self._add_push_curriculum(cfg)

    def _add_push_curriculum(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # Ramp pushes in AFTER the kick skill starts forming: a full-strength
        # shove during the one-legged strike phase at iter 0 would tax the
        # discovery of the swing itself (same timing lesson as standup).
        full = self.settings.push_range
        stages = ((0, (0.0, 0.0)), (500, (-0.08, 0.08)), (1000, full))
        cfg.curriculum["push_magnitude"] = CurriculumTermCfg(
            func=push_curriculum,
            params={
                "event_name": "push_robot",
                "push_stages": [
                    {"step": iteration * NUM_STEPS_PER_ENV, "velocity_range": {"x": xy, "y": xy}} for iteration, xy in stages
                ],
            },
        )

    def make_play(self, cfg: ManagerBasedRlEnvCfg) -> None:
        if self.settings.push_range is not None:
            cfg.events["push_robot"].interval_range_s = (0.5, 1.0)

    def rl_cfg(self) -> RslRlOnPolicyRunnerCfg:
        return ppo_runner_cfg(f"ball_kick_{self.kick_foot}", max_iterations=self.settings.max_iterations)
