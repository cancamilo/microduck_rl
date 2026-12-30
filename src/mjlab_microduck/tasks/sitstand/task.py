"""Microduck *sitstand* task (v1.5, mjlab 1.3.0) — commanded sit ↔ stand, GENTLY.

One policy, both directions, driven by a posture command:
    cmd (twist slot) = [sit_flag, 0, 0]   sit_flag ∈ {0 = STAND, 1 = SIT}
"Stand" is the all-zero command — the same deployment idle as every other
policy. The command flips mid-episode with a dwell time of a few seconds, so
each episode trains descents, seated rest, rises and standing rest, plus
"hold what you're already doing" (reset state × command are independent).

2026-08 rebuild from scratch (the old phase-cycle env predates the 1.3.0
migration and every sit/standup lesson). Design synthesis:
  - Posture-conditioned single-target rewards (mdp posture_*): the sit env's
    minimum-viable "organic discovery" stack, but the target (SIT keyframe +
    sit_z vs HOME + stand_z) is selected per env from the live command. No
    trajectory, no waypoints, no phase timing — the policy discovers its own
    transition path, in as many steps as it likes (knee-down first, head
    assist, etc. are all allowed: full-collision model, no head-ground
    penalty, no fall termination).
  - Gentleness both ways: descent-speed cap (sit env's proven recipe, -10
    from step 0) AND a mirrored rise-speed cap (introduced by curriculum
    AFTER the rise is discovered — the standup attempt-tax lesson), plus the
    |a_z| shock penalty throughout.
  - Rest quality: posture_stillness (velocity-Gaussian at the commanded
    height, tilt-gated) + posture_composite (multiplicative height·upright·
    pose vs the commanded target — partial-sum exploits like plank/flop/lean
    collapse to ~0).
  - Head commandable in BOTH postures (head_pose command + tracking, exactly
    like velocity/standup), body_command slot zero-padded → 61D obs parity.
  - Sim2real: velocity-parity DR / obs noise / delays / regularisers (the
    transferring recipe), sit env's contact-solver hardening (nconmax=200,
    iters 30/50 — seated contact NaN fix), delayed push ramp (pushes early
    made the sit env unlearn sitting).

Keyframes (stability-verified, keep in sync with sit/standup envs):
  SIT  = knee ±1.35, hip_pitch ∓0.4079, ankle/hip_roll 0, trunk z 0.060
         (swept 2026-07-27 — the old keyframe tipped over; verify TILT in sim
         before changing this pose).
  STAND = HOME joints, trunk z 0.115 (measured standing equilibrium).

Joint layout (14 actuated joints):
    0-4 : left  leg (hip_yaw, hip_roll, hip_pitch, knee, ankle)
    5-8 : neck/head (neck_pitch, head_pitch, head_yaw, head_roll)
    9-13: right leg (hip_yaw, hip_roll, hip_pitch, knee, ankle)
"""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import EventTermCfg, ObservationTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

from mjlab_microduck.framework.features.actuator import add_action_history_reset, add_bam_friction_fields
from mjlab_microduck.framework.features.domain_randomization import (
    add_armature_randomization,
    add_com_randomization,
    add_head_com_randomization,
    add_joint_friction_randomization,
    add_mass_inertia_randomization,
    add_motor_gain_randomization,
    add_velocity_pushes,
)
from mjlab_microduck.framework.features.mouth import add_mouth_command
from mjlab_microduck.framework.features.nan_guard import add_nan_termination
from mjlab_microduck.framework.features.observations import add_actor_sensor_realism, use_deployable_observations
from mjlab_microduck.framework.features.pose_commands import HEAD_POSE_CMD_RESAMPLE_S
from mjlab_microduck.framework.features.sensors import FOOT_GEOM_NAMES, feet_ground_sensor, self_collision_sensor
from mjlab_microduck.framework.features.terrain import MICRODUCK_ROUGH_TERRAINS_CFG
from mjlab_microduck.framework.task import MicroduckTask
from mjlab_microduck.framework.training import ppo_runner_cfg
from mjlab_microduck.mdp.commands.pose import UniformPoseCommandCfg
from mjlab_microduck.mdp.commands.sitstand import SitStandCommandCfg
from mjlab_microduck.mdp.events.spawn_states import set_random_ground_state
from mjlab_microduck.mdp.observations.command import zero_command_padding
from mjlab_microduck.tasks.sitstand.rewards import seated_backward_tip, seated_head_command_jerk
from mjlab_microduck.robot.microduck_constants import MICRODUCK_STANDUP_ROBOT_CFG
from mjlab_microduck.tasks.sitstand.curriculum import add_sitstand_curriculum
from mjlab_microduck.tasks.sitstand.reward_terms import add_sitstand_rewards
from mjlab_microduck.tasks.sitstand.settings import SitStandSettings
from mjlab_microduck.framework.symmetry import SYMMETRY_CFG

TASK_IDS = {False: "Mjlab-SitStand-Flat-MicroDuck", True: "Mjlab-SitStand-Rough-MicroDuck"}


class SitStandTask(MicroduckTask):
    settings_cls = SitStandSettings
    settings: SitStandSettings

    def __init__(self, rough: bool = False, settings: SitStandSettings | None = None) -> None:
        super().__init__(settings)
        self.rough = rough
        self.task_id = TASK_IDS[rough]

    def base_cfg(self, play: bool) -> ManagerBasedRlEnvCfg:
        return make_velocity_env_cfg()

    # ── Scene ─────────────────────────────────────────────────────────────────

    def add_scene(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # Standup robot variant: full collision meshes — the body must physically
        # rest on the ground while seated, and knees/head may touch mid-transition.
        cfg.scene.entities = {"robot": MICRODUCK_STANDUP_ROBOT_CFG}
        cfg.scene.sensors = (feet_ground_sensor(), self_collision_sensor())
        cfg.viewer.body_name = "trunk_base"
        cfg.episode_length_s = self.settings.episode_length_s

        joint_pos_action = cfg.actions["joint_pos"]
        assert isinstance(joint_pos_action, JointPositionActionCfg)
        joint_pos_action.scale = 1.0

        # MuJoCo physics robustness (sit env's contact NaN fix). The standup XML
        # has full collisions on every body; the seated pose puts trunk + folded
        # legs + head all in close ground/self contact. Default nconmax=35 and
        # solver iters=10 overflow the contact solver on sit attempts → NaN →
        # nan_state terminations that punish the descent itself ("learn then
        # unlearn by iter 500" pattern).
        cfg.sim.nconmax = 200
        cfg.sim.mujoco.iterations = 30
        cfg.sim.mujoco.ls_iterations = 50

        if not self.rough:
            cfg.scene.terrain.terrain_type = "plane"
            cfg.scene.terrain.terrain_generator = None
        else:
            cfg.scene.terrain.terrain_type = "generator"
            cfg.scene.terrain.terrain_generator = MICRODUCK_ROUGH_TERRAINS_CFG

    # ── Rewards ───────────────────────────────────────────────────────────────

    def add_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        add_sitstand_rewards(cfg, self.settings)

    # ── Commands and observations ─────────────────────────────────────────────

    def add_commands(self, cfg: ManagerBasedRlEnvCfg) -> None:
        self._add_head_pose_command(cfg)
        self._add_posture_command(cfg)

    def _add_head_pose_command(self, cfg: ManagerBasedRlEnvCfg) -> None:
        """Commandable head control, like velocity/standup."""
        cfg.commands["head_pose"] = UniformPoseCommandCfg(
            resampling_time_range=HEAD_POSE_CMD_RESAMPLE_S,
            ranges=(
                (-0.05, 0.05),  # neck_pitch
                (-0.05, 0.05),  # head_pitch
                (-0.07, 0.07),  # head_yaw
                (-0.015, 0.015),  # head_roll
            ),
        )

    def _add_posture_command(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # Sit/stand posture flag in the twist slot: cmd = [sit_flag, 0, 0];
        # dwell-time resampling flips the posture mid-episode. "Stand" is the
        # all-zero command (deployment idle parity). The runtime drives this by
        # writing 0/1 into the vx slot of the command buffer. Internally the term
        # slews a target blend over posture_ramp_s that the posture rewards track
        # (see the setting's comment); the OBS stays the raw binary flag.
        s = self.settings
        command = cfg.commands["twist"]
        command.rel_standing_envs = 0.0
        command.rel_heading_envs = 0.0
        command.heading_command = False
        command.ranges.heading = None
        command.resampling_time_range = s.posture_dwell_s
        command.debug_vis = False
        cfg.commands["twist"] = SitStandCommandCfg(
            **{
                **vars(command),
                "sit_prob": s.sit_prob,
                "ramp_s": s.posture_ramp_s,
                "sit_z": s.sit_z,
                "stand_z": s.stand_z,
            }
        )

    def add_observations(self, cfg: ManagerBasedRlEnvCfg) -> None:
        """Same layout as the walking / sit / standup policies."""
        s = self.settings
        # Sitstand has no terrain-height sensor (and drops the walking foot rewards).
        use_deployable_observations(cfg)
        add_actor_sensor_realism(
            cfg, imu_misalignment_deg=s.imu_misalignment_deg, encoder_bias_range=s.encoder_bias_range
        )
        # head_command is the real head_pose command; body_command stays
        # zero-padded (body control not used here).
        # Layout parity with velocity/standup: [twist(3), head_pose(4), body_pose(6)].
        for group in ("actor", "critic"):
            cfg.observations[group].terms["head_command"] = ObservationTermCfg(
                func=mdp.generated_commands, params={"command_name": "head_pose"}
            )
            cfg.observations[group].terms["body_command"] = ObservationTermCfg(
                func=zero_command_padding, params={"dim": 6}
            )
        # Mouth command: obs slot LAST in the command block (65-D layout, layout.py) + tracking reward.
        add_mouth_command(cfg)

    # ── Events and terminations ───────────────────────────────────────────────

    def add_events(self, cfg: ManagerBasedRlEnvCfg) -> None:
        self._add_resets(cfg)
        self._add_pushes_and_perturbations(cfg)
        self._add_randomization(cfg)

    def _add_resets(self, cfg: ManagerBasedRlEnvCfg) -> None:
        s = self.settings
        add_bam_friction_fields(cfg)
        add_action_history_reset(cfg)
        cfg.events["foot_friction"].params["asset_cfg"].geom_names = FOOT_GEOM_NAMES
        cfg.events["foot_friction"].params["ranges"] = (0.7, 1.3)  # match velocity

        # Base reset: standing, just above the measured equilibrium (stand_z=0.115).
        cfg.events["reset_base"].params["pose_range"]["z"] = (0.11, 0.12)

        # Reset-state mix: 50% standing / 50% already seated (SIT keyframe with
        # joint/tilt noise). Combined with the independent 50/50 posture command
        # this trains all four cases — sit-from-stand, rise-from-sit, hold-stand,
        # hold-sit — and hands the policy both goal states' values directly (the
        # sit env's discovery-bootstrap lesson, extended to both ends).
        cfg.events["set_ground_state"] = EventTermCfg(
            func=set_random_ground_state,
            mode="reset",
            params={
                "face_down_prob": 0.0,
                "face_up_prob": 0.0,
                "sitting_prob": 0.5,
                "standing_prob": 0.5,
                "sitting_joint_overrides": s.sitting_target_overrides,
                "sitting_joint_noise_std": 0.10,  # ≈ 6° per joint
                "sitting_tilt_max": math.radians(8),
                "sitting_z_min": 0.06,  # settles to the 0.060 rest
                "sitting_z_max": 0.075,
                "standing_z_min": 0.11,
                "standing_z_max": 0.12,
            },
        )

    def _add_pushes_and_perturbations(self, cfg: ManagerBasedRlEnvCfg) -> None:
        s = self.settings
        if s.push_range is not None:
            add_velocity_pushes(cfg, s.push_interval_s, s.push_range)
        if not s.enable_seated_fallback_hardening:
            return
        # Both start disabled (prob 0 / zero kick) and are ramped by the
        # seated_head_jerk_prob / seated_tip_range curricula.
        cfg.events["seated_head_jerk"] = EventTermCfg(
            func=seated_head_command_jerk,
            mode="interval",
            interval_range_s=s.seated_head_jerk_interval_s,
            params={"prob": 0.0, "flip_frac": 0.5},
        )
        cfg.events["seated_tip"] = EventTermCfg(
            func=seated_backward_tip,
            mode="interval",
            interval_range_s=s.seated_tip_interval_s,
            params={
                "ang_vel_range": (0.0, 0.0),
                "prob": 0.5,
                "lateral_frac": 0.3,
            },
        )

    def _add_randomization(self, cfg: ManagerBasedRlEnvCfg) -> None:
        s = self.settings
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
        # NOTE: IMU mounting-misalignment is applied at the OBSERVATION level
        # (matching velocity) — the old event-based randomize_imu_orientation wrote
        # site_quat, which under mjlab 1.3.0 is neither per-env nor read by the obs.

    def add_terminations(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # No fall termination: wobbles/tips during transitions must play out so the
        # policy experiences the impact/upright costs instead of a truncated episode.
        cfg.terminations.pop("fell_over", None)
        add_nan_termination(cfg)

    # ── Curriculum, play, PPO ─────────────────────────────────────────────────

    def add_curriculum(self, cfg: ManagerBasedRlEnvCfg) -> None:
        add_sitstand_curriculum(cfg, self.settings, self.rough)

    def make_play(self, cfg: ManagerBasedRlEnvCfg) -> None:
        if self.settings.push_range is not None:
            cfg.events["push_robot"].interval_range_s = (0.5, 1.0)
        if self.rough:
            cfg.scene.terrain.terrain_generator.curriculum = False
            cfg.scene.terrain.terrain_generator.num_cols = 5
            cfg.scene.terrain.terrain_generator.num_rows = 5

    def rl_cfg(self) -> RslRlOnPolicyRunnerCfg:
        s = self.settings
        return ppo_runner_cfg(
            "microduck_sitstand",
            max_iterations=s.max_iterations,
            symmetry_cfg=SYMMETRY_CFG if s.enable_symmetry else None,
        )
