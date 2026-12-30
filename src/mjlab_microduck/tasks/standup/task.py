"""Microduck *stand* task (v1.5) — specialized: sitting pose → standing.

Episodic policy that gently rises from the sitting keyframe to the standing
keyframe. Companion to the sit env — together they form a clean sit↔stand
pair, each policy doing one direction.

Reset:  sitting keyframe (trunk z ≈ 0.07, knees/ankles bent, head at HOME).
Target: standing keyframe (trunk z ≈ 0.12, HOME joints).
Reward design (mirror of sit env): a single fixed target is rewarded from
t=0 to end of episode; gentleness is enforced via |a_z| only; smoothness is
enforced by the usual sim2real regularisers. No trajectory waypoints, no
episode-progress gating — the policy is free to discover its own rise path.

Body control (reintroduced 2026-07-29): once standing, the policy tracks a
commanded trunk delta [z, roll, pitch] from the nominal stand (the real
body_pose command in the previously zero-padded 6D obs slot). Kicks in at
iter 2500 via the body-control curricula in curriculum.py, after
the ground_state_mix recovery curriculum has finished ramping.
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
from mjlab_microduck.framework.features.nan_guard import add_nan_termination, make_critic_sensor_obs_nan_safe
from mjlab_microduck.framework.features.observations import add_actor_sensor_realism, use_deployable_observations
from mjlab_microduck.framework.features.pose_commands import BODY_POSE_CMD_RESAMPLE_S, HEAD_POSE_CMD_RESAMPLE_S
from mjlab_microduck.framework.features.sensors import FOOT_GEOM_NAMES, feet_ground_sensor, self_collision_sensor
from mjlab_microduck.framework.features.terrain import MICRODUCK_ROUGH_TERRAINS_CFG
from mjlab_microduck.framework.task import MicroduckTask
from mjlab_microduck.framework.training import ppo_runner_cfg
from mjlab_microduck.mdp.commands.pose import UniformPoseCommandCfg
from mjlab_microduck.mdp.commands.velocity import VelocityCommandCommandOnlyCfg
from mjlab_microduck.mdp.events.spawn_states import set_random_ground_state
from mjlab_microduck.mdp.observations.command import zero_command_padding
from mjlab_microduck.robot.microduck_constants import MICRODUCK_STANDUP_ROBOT_CFG
from mjlab_microduck.tasks.standup.curriculum import add_standup_curriculum
from mjlab_microduck.tasks.standup.reward_terms import add_standup_rewards
from mjlab_microduck.tasks.standup.settings import StandUpSettings
from mjlab_microduck.framework.symmetry import SYMMETRY_CFG

TASK_IDS = {False: "Mjlab-StandUp-Flat-MicroDuck", True: "Mjlab-StandUp-Rough-MicroDuck"}


class StandUpTask(MicroduckTask):
    settings_cls = StandUpSettings
    settings: StandUpSettings

    def __init__(self, rough: bool = False, settings: StandUpSettings | None = None) -> None:
        super().__init__(settings)
        self.rough = rough
        self.task_id = TASK_IDS[rough]

    def base_cfg(self, play: bool) -> ManagerBasedRlEnvCfg:
        return make_velocity_env_cfg()

    # ── Scene ─────────────────────────────────────────────────────────────────

    def add_scene(self, cfg: ManagerBasedRlEnvCfg) -> None:
        cfg.scene.entities = {"robot": MICRODUCK_STANDUP_ROBOT_CFG}
        cfg.scene.sensors = (feet_ground_sensor(), self_collision_sensor())
        cfg.viewer.body_name = "trunk_base"
        cfg.episode_length_s = self.settings.episode_length_s

        joint_pos_action = cfg.actions["joint_pos"]
        assert isinstance(joint_pos_action, JointPositionActionCfg)
        joint_pos_action.scale = 1.0

        if not self.rough:
            cfg.scene.terrain.terrain_type = "plane"
            cfg.scene.terrain.terrain_generator = None
        else:
            cfg.scene.terrain.terrain_type = "generator"
            cfg.scene.terrain.terrain_generator = MICRODUCK_ROUGH_TERRAINS_CFG

    # ── Rewards ───────────────────────────────────────────────────────────────

    def add_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        add_standup_rewards(cfg, self.settings)

    # ── Commands and observations ─────────────────────────────────────────────

    def add_commands(self, cfg: ManagerBasedRlEnvCfg) -> None:
        self._add_head_pose_command(cfg)
        if self.settings.enable_body_control:
            self._add_body_pose_command(cfg)
        self._add_twist_command(cfg)

    def _add_head_pose_command(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # 4D deltas-from-HOME on neck/head joints: [neck_pitch, head_pitch, head_yaw,
        # head_roll]. Tracked by head_pose_tracking; ranges widened by the
        # head_pose_range curriculum. Same per-joint caps as the velocity env.
        cfg.commands["head_pose"] = UniformPoseCommandCfg(
            resampling_time_range=HEAD_POSE_CMD_RESAMPLE_S,
            ranges=(
                (-0.05, 0.05),  # neck_pitch
                (-0.05, 0.05),  # head_pitch
                (-0.07, 0.07),  # head_yaw
                (-0.015, 0.015),  # head_roll
            ),
        )

    def _add_body_pose_command(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # 6D delta from nominal standing: [x, y, z, roll, pitch, yaw]. Only
        # z/roll/pitch are tracked (see body_pose_tracking); x/y/yaw are permanent
        # alive-range noise. Ranges start tiny; the body_pose_range curriculum widens
        # z/roll/pitch once the recovery skills exist (ground_state_mix final at 2500).
        s = self.settings
        alive_xy = (-s.body_cmd_alive_xy, s.body_cmd_alive_xy)
        alive_angle = (-s.body_cmd_alive_angle, s.body_cmd_alive_angle)
        cfg.commands["body_pose"] = UniformPoseCommandCfg(
            resampling_time_range=BODY_POSE_CMD_RESAMPLE_S,
            zero_command_prob=s.body_cmd_zero_prob,
            ranges=(
                alive_xy,  # x (m)
                alive_xy,  # y (m)
                (-0.005, 0.005),  # z (m)
                alive_angle,  # roll
                alive_angle,  # pitch
                alive_angle,  # yaw
            ),
        )

    def _add_twist_command(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # Tiny noise around zero (kept for obs-shape parity).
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

    def add_observations(self, cfg: ManagerBasedRlEnvCfg) -> None:
        """Same layout as the walking / sit policies."""
        s = self.settings
        # Standup has no terrain-height sensor (and drops the walking foot rewards).
        use_deployable_observations(cfg)
        # Standup lands and flips constantly, so degenerate contacts are MORE likely.
        make_critic_sensor_obs_nan_safe(cfg)
        add_actor_sensor_realism(
            cfg, imu_misalignment_deg=s.imu_misalignment_deg, encoder_bias_range=s.encoder_bias_range
        )
        self._add_command_slots(cfg)
        # Mouth command: obs slot LAST in the command block (65-D layout, layout.py) + tracking reward.
        add_mouth_command(cfg)

    def _add_command_slots(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # head_command is the real head_pose command; the body_command slot carries
        # the real body_pose command when body control is enabled, and zero padding
        # otherwise (obs shape identical either way).
        # Layout parity with velocity/velstand: [twist(3), head_pose(4), body_pose(6)].
        for group in ("actor", "critic"):
            cfg.observations[group].terms["head_command"] = ObservationTermCfg(
                func=mdp.generated_commands, params={"command_name": "head_pose"}
            )
            if self.settings.enable_body_control:
                cfg.observations[group].terms["body_command"] = ObservationTermCfg(
                    func=mdp.generated_commands, params={"command_name": "body_pose"}
                )
            else:
                cfg.observations[group].terms["body_command"] = ObservationTermCfg(
                    func=zero_command_padding, params={"dim": 6}
                )

    # ── Events and terminations ───────────────────────────────────────────────

    def add_events(self, cfg: ManagerBasedRlEnvCfg) -> None:
        self._add_resets(cfg)
        self._add_randomization(cfg)

    def _add_resets(self, cfg: ManagerBasedRlEnvCfg) -> None:
        s = self.settings
        add_bam_friction_fields(cfg)
        add_action_history_reset(cfg)
        cfg.events["foot_friction"].params["asset_cfg"].geom_names = FOOT_GEOM_NAMES
        cfg.events["foot_friction"].params["ranges"] = (0.7, 1.3)  # match velocity

        # Start in the sitting keyframe with noise on joints + trunk tilt. Real
        # deployment hand-off from the sit policy won't reproduce the SIT
        # keyframe exactly — the standup policy must be robust to a band of
        # plausible "sit-ish" starts. Without noise the policy was overfitting
        # to the exact canonical SIT pose.
        cfg.events["set_ground_state"] = EventTermCfg(
            func=set_random_ground_state,
            mode="reset",
            params={
                # Initialize from any pose, 25% each: front (face-down), back
                # (face-up), sitting keyframe, and already-standing (so the policy
                # also learns to *hold* a stand, not only to rise).
                # Initial mix = curriculum stage 0 (easy); the ground_state_mix
                # curriculum ramps these easy→hard over training. Face-up (back) starts
                # at 0 and is introduced late (hardest recovery).
                "face_down_prob": 0.20,  # belly to floor (+90° pitch)
                "face_up_prob": 0.00,  # back to floor (-90° pitch) — introduced late
                "sitting_prob": 0.40,  # sit keyframe (deployment hand-off)
                "standing_prob": 0.40,  # already upright at standing height
                # Prone reset height: trunk rests at ~0.044 m face-down (measured), so
                # spawn just above the ground rather than the 0.20–0.25 default (which
                # would free-fall ~15 cm before landing).
                "prone_z_min": 0.05,
                "prone_z_max": 0.09,
                # Partial-roll noise on face-up spawns (±90° about the body long
                # axis): back-recovery was seed-lucky (1 success / 3 failures with
                # equivalent rewards) because the reward landscape from flat
                # supine to prone is flat — no gradient until the roll completes.
                # Near-on-side spawns put starts partway along the roll → built-in
                # reverse curriculum. See set_random_ground_state in mdp.
                "face_up_roll_max": math.radians(90),
                "sitting_joint_overrides": s.sitting_joint_overrides,
                "sitting_joint_noise_std": 0.12,  # ≈ 7° per joint
                "sitting_tilt_max": math.radians(10),  # ±10° pitch/roll
                # Seated equilibrium is sit_z=0.060 — band is −1cm/+3cm around it
                # (same spread as when equilibrium was 0.07 with 0.06–0.10).
                "sitting_z_min": 0.05,
                "sitting_z_max": 0.09,
                # Standing init: trunk just above the measured equilibrium (stand_z=0.115).
                "standing_z_min": 0.11,
                "standing_z_max": 0.12,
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
        # NOTE: IMU mounting-misalignment is applied at the OBSERVATION level
        # (matching velocity) — the old event-based randomize_imu_orientation wrote
        # site_quat, which under mjlab 1.3.0 is neither per-env nor read by the obs.

    def add_terminations(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # Robot starts seated — tilt-based fall termination doesn't apply here.
        cfg.terminations.pop("fell_over", None)
        add_nan_termination(cfg, sensor_names=("feet_ground_contact",))

    # ── Curriculum, play, PPO ─────────────────────────────────────────────────

    def add_curriculum(self, cfg: ManagerBasedRlEnvCfg) -> None:
        add_standup_curriculum(cfg, self.settings, self.rough)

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
            "microduck_stand",
            max_iterations=s.max_iterations,
            symmetry_cfg=SYMMETRY_CFG if s.enable_symmetry else None,
        )
