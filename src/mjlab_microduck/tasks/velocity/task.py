"""Microduck velocity (walking) environment.

The main locomotion task: velocity-command tracking + head-pose commands.
The reward/regularization recipe is locomotion-focused (lean tracking +
gait/feet terms, curriculum-ramped action-rate smoothing), with:

  - foot_slip kept at -0.1 (deliberately weak — stronger was too restrictive
    for this robot's pivot-heavy turning)
  - fixed, modest command ranges (ang ±1.0 makes turning learnable) instead of
    a widening curriculum that outpaced the robot's capability
  - turn-in-place: 15% of envs get lin=0 + |ang| ∈ [0.4, 1.0] (2026-07 audit:
    independent uniform sampling makes spin-on-the-spot ~2% of data → untrained)
  - head_pose_tracking as a primary objective, plus an EMA-based head_pose_bias
    penalty that prices only the escapable DC head droop (see below)
  - body_pose tracking infra kept intact but DISABLED (weight 0) so the obs
    slot stays alive for envs that use it
"""

import math
from copy import deepcopy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import CurriculumTermCfg, EventTermCfg, ObservationTermCfg, RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.sensor import ObjRef, RingPatternCfg, TerrainHeightSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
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
from mjlab_microduck.framework.features.nan_guard import add_nan_termination, make_critic_sensor_obs_nan_safe
from mjlab_microduck.framework.features.observations import add_actor_sensor_realism, use_deployable_observations
from mjlab_microduck.framework.features.pose_commands import BODY_POSE_CMD_RESAMPLE_S, HEAD_POSE_CMD_RESAMPLE_S
from mjlab_microduck.framework.features.sensors import FOOT_GEOM_NAMES, feet_ground_sensor, self_collision_sensor
from mjlab_microduck.framework.features.terrain import MICRODUCK_ROUGH_TERRAINS_CFG, _soften_terrain_contacts
from mjlab_microduck.framework.task import MicroduckTask
from mjlab_microduck.framework.training import NUM_STEPS_PER_ENV, ppo_runner_cfg
from mjlab_microduck.mdp.commands.pose import UniformPoseCommandCfg
from mjlab_microduck.mdp.commands.velocity import VelocityCommandCommandOnlyCfg
from mjlab_microduck.mdp.curriculums.commands import pose_command_range_curriculum, standing_envs_curriculum
from mjlab_microduck.mdp.curriculums.general import reward_weight
from mjlab_microduck.mdp.events.domain_randomization import randomize_dof_field_scaled
from mjlab_microduck.mdp.events.spawn_states import randomize_base_orientation
from mjlab_microduck.mdp.observations.imu import raw_accelerometer
from mjlab_microduck.mdp.rewards.command_tracking import (
    body_pose_tracking_6d,
    head_pose_bias_penalty,
    head_pose_tracking,
)
from mjlab_microduck.robot.microduck_constants import MICRODUCK_WALK_ROBOT_CFG
from mjlab_microduck.framework.symmetry import SYMMETRY_CFG
from mjlab_microduck.tasks.velocity.settings import VelocitySettings

SITE_NAMES = ["left_foot", "right_foot"]


def _foot_height_scan_sensor() -> TerrainHeightSensorCfg:
    # mjlab 1.3.0: foot_height obs + foot_clearance/foot_swing_height rewards are
    # now driven by a per-foot terrain-height ray sensor (was site_pos based).
    # Mirrors microban's foot_height_scan.
    return TerrainHeightSensorCfg(
        name="foot_height_scan",
        frame=tuple(ObjRef(type="site", name=s, entity="robot") for s in SITE_NAMES),
        pattern=RingPatternCfg.single_ring(radius=0.04, num_samples=2),
        ray_alignment="yaw",
        max_distance=1.0,
        exclude_parent_body=True,
        include_geom_groups=(0,),
        debug_vis=False,
    )


class VelocityTask(MicroduckTask):
    settings_cls = VelocitySettings
    settings: VelocitySettings

    def __init__(self, rough: bool = False, settings: VelocitySettings | None = None) -> None:
        super().__init__(settings)
        self.rough = rough
        self.task_id = f"Mjlab-Velocity-{'Rough' if rough else 'Flat'}-MicroDuck"

    def base_cfg(self, play: bool) -> ManagerBasedRlEnvCfg:
        return make_velocity_env_cfg()

    # ── Scene ─────────────────────────────────────────────────────────────────

    def add_scene(self, cfg: ManagerBasedRlEnvCfg) -> None:
        cfg.scene.entities = {"robot": MICRODUCK_WALK_ROBOT_CFG}
        cfg.scene.sensors = (feet_ground_sensor(), self_collision_sensor(), _foot_height_scan_sensor())
        cfg.viewer.body_name = "trunk_base"

        joint_pos_action = cfg.actions["joint_pos"]
        assert isinstance(joint_pos_action, JointPositionActionCfg)
        joint_pos_action.scale = 1.0

        self._add_terrain(cfg)

    def _add_terrain(self, cfg: ManagerBasedRlEnvCfg) -> None:
        if not self.rough:
            cfg.scene.terrain.terrain_type = "plane"
            cfg.scene.terrain.terrain_generator = None
            return

        cfg.scene.terrain.terrain_type = "generator"
        cfg.scene.terrain.terrain_generator = MICRODUCK_ROUGH_TERRAINS_CFG

        # Soften terrain box contacts: adjacent boxes at different heights create
        # hard edges that destabilise the contact solver and produce NaN forces.
        cfg.scene.spec_fn = _soften_terrain_contacts

        # The velocity env default nconmax=35 is tight for rough terrain: when the
        # robot falls and multiple body links hit multiple boxes simultaneously,
        # contacts overflow → some are silently dropped → sudden decompression → NaN.
        cfg.sim.nconmax = 200  # was 35

        # The velocity env uses only 10 solver iterations (vs the default 100),
        # which is too few to resolve edge contacts on rough box terrain.
        # Tripling iterations significantly reduces contact resolution failures
        # with a modest compute cost on GPU (MJWarp parallelises across envs).
        cfg.sim.mujoco.iterations = 30  # was 10
        cfg.sim.mujoco.ls_iterations = 50  # was 20

    # ── Commands ──────────────────────────────────────────────────────────────

    def add_commands(self, cfg: ManagerBasedRlEnvCfg) -> None:
        self._add_twist_command(cfg)
        self._add_pose_commands(cfg)

    def _add_twist_command(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # deepcopy to avoid shared-state corruption from other env cfgs
        # (make_velocity_env_cfg() returns objects with shared mutable references;
        # standup/ground_pick envs mutate commands["twist"] in place, zeroing ranges)
        command: UniformVelocityCommandCfg = deepcopy(cfg.commands["twist"])
        cfg.commands["twist"] = command
        command.rel_standing_envs = 0.02  # small but non-zero from the start, ramped up by curriculum
        command.rel_heading_envs = 0.0
        # Modest, FIXED command ranges (no widening curriculum): a ramp to
        # lin ±0.4 / ang ±2.0 outpaced the robot's capability and tracked a
        # post-iter-1000 reward/episode-length decline. ang ±1.0 is the big
        # change — it makes turning learnable.
        command.ranges.lin_vel_x = (-0.4, 0.4)
        command.ranges.lin_vel_y = (-0.3, 0.3)
        command.ranges.ang_vel_z = (-1.0, 1.0)
        command.viz.z_offset = 0.5
        cfg.commands["twist"] = VelocityCommandCommandOnlyCfg(**vars(command))
        # Explicit turn-in-place bucket (see settings.turn_in_place_fraction).
        cfg.commands["twist"].rel_turn_in_place_envs = self.settings.turn_in_place_fraction

    def _add_pose_commands(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # Head pose command (4D deltas from HOME, in joint order:
        #   neck_pitch, head_pitch, head_yaw, head_roll). Tracked as a primary
        # reward — see "head_pose_tracking" below. Initial ranges are small
        # non-zero so input neurons stay alive from step 0; curriculum widens them.
        # Per-joint final caps reflect each joint's mechanically reachable delta
        # from HOME (XML limits minus HOME offset, with ~10% safety margin):
        #   neck_pitch / head_pitch: ±1.10 rad (limit ±π/2 with HOME=±20°)
        #   head_yaw                : ±2.96 rad = ±170°, the full joint range (was ±1.40 on a wrong ±π/2 assumption)
        #   head_roll               : ±0.31 rad (limit ±20°)
        cfg.commands["head_pose"] = UniformPoseCommandCfg(
            resampling_time_range=HEAD_POSE_CMD_RESAMPLE_S,
            ranges=self.settings.head_pose_ranges,
        )
        # Body pose command (6D delta from nominal standing: [x, y, z, roll, pitch, yaw]).
        # Vel env carries this slot for runtime obs-shape parity; tracked at a tiny
        # weight to keep the input neurons alive but not steer the policy. The
        # standup env raises the weight + widens the ranges.
        cfg.commands["body_pose"] = UniformPoseCommandCfg(
            resampling_time_range=BODY_POSE_CMD_RESAMPLE_S,
            ranges=self.settings.body_pose_ranges,
        )

    # ── Rewards ───────────────────────────────────────────────────────────────

    def add_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # The pose tracking rewards come later (_add_pose_tracking_rewards): they
        # sit after the mouth reward.
        self._tune_posture_rewards(cfg)
        self._tune_gait_rewards(cfg)

    def _tune_posture_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        s = self.settings
        pose = cfg.rewards["pose"]
        pose.params["std_standing"] = s.std_standing  # tight when command=0
        pose.params["std_walking"] = s.std_walking
        pose.params["std_running"] = s.std_walking
        # Pose reward operates on LEG joints only. Head/neck are command-driven
        # (head_pose_tracking) — if they were in this reward too, it would pull
        # them to HOME while head_pose_tracking pulls them to the command, and the
        # policy converges to "ignore the command" because pose reward dominates
        # once head_pose_tracking's gradient dies at large commands.
        pose.params["asset_cfg"] = SceneEntityCfg(
            "robot",
            joint_names=(r"^(?!passive_|.*neck.*|.*head.*|mouth$).*",),  # legs only (mouth: its own tracking reward)
        )
        pose.params["walking_threshold"] = 0.01
        pose.weight = 1.0
        # head_yaw turns ±170° and is commanded over that whole range (HEAD_YAW_CMD_MAX): keep it
        # out of the soft joint-limit penalty, which starts at 0.9 × range (153°). Every other
        # servo keeps it; passive_* (wheels, backlash hinges) were never meant to be in it.
        cfg.rewards["dof_pos_limits"].params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=(r"^(?!passive_|head_yaw$).*",)
        )

        cfg.rewards["upright"].params["asset_cfg"].body_names = ("trunk_base",)
        # upright: deliberately strong (2.0 / std²=0.05, was 1.0 / std²=0.1).
        # 2026-07 pitch-vs-speed eval: the policy walks with a +2-4° steady forward
        # lean (p90 ~6-8°) and ~2/3 of push-induced falls at speed are FORWARD. At
        # weight 1.0 / std²=0.1 a 4° lean cost ~0.05/step — effectively free. At
        # 2.0 / std²=0.05 it costs ~0.19/step: enough gradient to hold the trunk
        # level in steady gait while transient lean (push recovery, accel) stays
        # affordable.
        cfg.rewards["upright"].weight = 2.0
        cfg.rewards["upright"].params["std"] = math.sqrt(0.05)

    def _tune_gait_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # In mjlab 1.3.0 foot_swing_height is fully sensor-driven (no asset_cfg);
        # only foot_clearance/foot_slip still carry an asset_cfg whose site_names
        # select the feet.
        for reward_name in ["foot_clearance", "foot_slip"]:
            cfg.rewards[reward_name].params["asset_cfg"].site_names = SITE_NAMES

        cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk_base",)

        # foot_slip deliberately weak (-0.1, not -1.0): -1.0 was too restrictive
        # for this robot's pivot-heavy turning.
        cfg.rewards["foot_slip"].weight = -0.1
        cfg.rewards["foot_slip"].params["command_threshold"] = 0.01

        cfg.rewards.pop("soft_landing", None)

        # Self-collision penalty: discourages legs from crashing into the trunk
        # battery holder (the self_collision_only-classed geoms on leg, leg_2,
        # battery_holder). With proper joint-range limits the policy can't actually
        # reach the body, but a positive signal here keeps it well clear.
        cfg.rewards["self_collisions"] = RewardTermCfg(
            func=mdp.self_collision_cost,
            weight=-1.0,
            params={"sensor_name": self_collision_sensor().name},
        )

        # air_time window [0.125, 0.300] s. NOTE: standing still at zero command is
        # taught by the standing_envs curriculum (→25% standing envs by ~iter 2000),
        # not by an explicit stillness/no-stepping term.
        cfg.rewards["air_time"].weight = 3.0
        cfg.rewards["air_time"].params["command_threshold"] = 0.01
        cfg.rewards["air_time"].params["threshold_min"] = 0.125
        cfg.rewards["air_time"].params["threshold_max"] = 0.300

        cfg.rewards["body_ang_vel"].weight = -0.05
        cfg.rewards["angular_momentum"].weight = -0.02

        # Velocity tracking rewards
        cfg.rewards["track_linear_velocity"].weight = 2.0
        cfg.rewards["track_linear_velocity"].params["std"] = math.sqrt(0.1)
        cfg.rewards["track_angular_velocity"].weight = 2.0
        cfg.rewards["track_angular_velocity"].params["std"] = math.sqrt(0.5)

        # Action smoothness: stage-0 value; the action_rate_weight curriculum
        # ramps it -0.1 → -1.0 by iter 1500.
        cfg.rewards["action_rate_l2"].weight = -0.1

        cfg.rewards["foot_clearance"].params["command_threshold"] = 0.01
        cfg.rewards["foot_clearance"].params["target_height"] = 0.02  # Increased from 0.01 to penalize dragging

        cfg.rewards["foot_swing_height"].params["command_threshold"] = 0.01
        cfg.rewards["foot_swing_height"].params["target_height"] = 0.02  # Increased from 0.01 to force foot lifting

        # NOTE: no neck-only action-rate term — the shared action_rate_l2 sums over
        # ALL action dims (neck included), and head_pose_tracking gives the
        # 4 neck/head DOFs a position objective, so the neck is fully shaped.

    def _add_pose_tracking_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # head_pose: primary objective in vel env — the whole point of the rewrite.
        # std=0.5 with per-joint Gaussian (see head_pose_tracking in mdp/): at the
        # full ±1.0 rad command, a non-tracking policy still sees per-joint reward
        # exp(-(1/0.5)²)=exp(-4)≈0.018 — a small but non-zero gradient — so the
        # curriculum widening doesn't kill the signal. Final reward is the mean
        # over 4 joints, so partial tracking is partial reward (no all-or-nothing).
        cfg.rewards["head_pose_tracking"] = RewardTermCfg(
            func=head_pose_tracking,
            weight=2.0,
            params={"command_name": "head_pose", "std": 0.5},
        )
        # body_pose: infra kept intact but DISABLED (weight 0) — the obs slot and
        # command stay alive for envs that raise the weight (standup).
        cfg.rewards["body_pose_tracking"] = RewardTermCfg(
            func=body_pose_tracking_6d,
            weight=0.0,
            params={
                "command_name": "body_pose",
                "nominal_height": 0.095,
                "xy_std": 0.05,
                "z_std": 0.02,
                "angle_std": math.radians(15),
            },
        )

        # Head droop fix (2026-08-20). The head walks pitched ~15° down (measured:
        # run ww1g2198 head_pose_tracking 1.544/2.0 → 14.6° mean joint error).
        # DO NOT fix this by tightening head_pose_tracking's std: run 5yay13u4 tried
        # fine_std=0.1 and the policy stopped walking entirely by iter 300 (air_time
        # 1.01 → 0.02, peak foot height 15 mm → 2 mm, entropy collapsed 10.9 → 1.9).
        # An instantaneous tight tolerance taxes walking 0.77/step — 76% of the whole
        # air_time reward — and is UNESCAPABLE, since a 280 g head (38% of robot
        # mass) must oscillate while stepping. Standing still scored higher, so it
        # stood still.
        # The DC bias, unlike the oscillation, IS escapable (bias the neck command up
        # to cancel gravity sag), so price only that: L1 on a 1 s EMA of the error.
        # At the optimum this costs a walking policy nothing.
        cfg.rewards["head_pose_bias"] = RewardTermCfg(
            func=head_pose_bias_penalty,
            weight=0.0,  # ramped by the head_pose_bias_weight curriculum
            params={"command_name": "head_pose", "tau_s": 1.0},
        )

    # ── Observations ──────────────────────────────────────────────────────────

    def add_observations(self, cfg: ManagerBasedRlEnvCfg) -> None:
        self._add_proprioception(cfg)

        # Append head + body command obs terms to both policy and critic groups.
        # Order matters for the runtime obs layout: [twist(3), head_pose(4), body_pose(6)].
        for group in ("actor", "critic"):
            cfg.observations[group].terms["head_command"] = ObservationTermCfg(
                func=mdp.generated_commands,
                params={"command_name": "head_pose"},
            )
            cfg.observations[group].terms["body_command"] = ObservationTermCfg(
                func=mdp.generated_commands,
                params={"command_name": "body_pose"},
            )

        # Mouth command: obs slot LAST in the command block (65-D layout, layout.py) + tracking reward.
        add_mouth_command(cfg)
        self._add_pose_tracking_rewards(cfg)

    def _add_proprioception(self, cfg: ManagerBasedRlEnvCfg) -> None:
        s = self.settings
        use_deployable_observations(cfg, keep_foot_height=True)

        gravity_term_name = "projected_gravity" if s.use_projected_gravity else "raw_accelerometer"
        if not s.use_projected_gravity:
            del cfg.observations["actor"].terms["projected_gravity"]
            cfg.observations["actor"].terms["raw_accelerometer"] = ObservationTermCfg(
                func=raw_accelerometer,
                scale=1.0,
            )

        make_critic_sensor_obs_nan_safe(cfg)

        # IMU orientation randomization (mounting error) is applied at the OBSERVATION
        # level (per-env constant rotation of projected_gravity + base_ang_vel).
        # The old event-based randomize_imu_orientation wrote site_quat, which under
        # mjlab 1.3.0 is neither per-env expanded nor read by these obs — a no-op.
        add_actor_sensor_realism(
            cfg,
            imu_misalignment_deg=s.imu_misalignment_deg,
            encoder_bias_range=s.encoder_bias_range,
            gravity_term=gravity_term_name,
        )

    # ── Events and terminations ───────────────────────────────────────────────

    def add_events(self, cfg: ManagerBasedRlEnvCfg) -> None:
        add_bam_friction_fields(cfg)
        add_action_history_reset(cfg)

        cfg.events["foot_friction"].params["asset_cfg"].geom_names = FOOT_GEOM_NAMES
        cfg.events["foot_friction"].params["ranges"] = (0.7, 1.3)  # Grippier footpad — narrowed from (0.3, 1.2)

        cfg.events["reset_base"].params["pose_range"]["z"] = (0.12, 0.13)

        # Velocity-based pushes for robustness training
        if self.settings.push_range is not None:
            add_velocity_pushes(cfg, self.settings.push_interval_s, self.settings.push_range)

        self._add_randomization(cfg)

    def _add_randomization(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # Domain randomization — re-sampled per episode at reset. In mjlab 1.3.0 the
        # stock dr.* ops with operation="add"/"scale" read from the compile-time
        # default field each reset (Operation.uses_defaults=True), so they are
        # NON-accumulating natively — this upstream behavior replaces microduck's old
        # custom restore-then-add functions that worked around the accumulation footgun.
        s = self.settings
        if s.com_range is not None:
            add_com_randomization(cfg, s.com_range)
        if s.head_com_range is not None:
            add_head_com_randomization(cfg, s.head_com_range)
        add_motor_gain_randomization(cfg, kp_range=s.kp_range, kd_range=s.kd_range)
        if s.mass_inertia_range is not None:
            add_mass_inertia_randomization(cfg, s.mass_inertia_range)
        if s.joint_friction_range is not None:
            add_joint_friction_randomization(cfg, s.joint_friction_range)
        if s.joint_damping_range is not None:
            # Randomize joint damping (lubrication, temperature effects).
            # Custom non-accumulating scaler. NOTE: no-op under BAM (dof_damping
            # zeroed in edit_spec); only affects the XML position actuator.
            cfg.events["randomize_joint_damping"] = EventTermCfg(
                func=randomize_dof_field_scaled,
                mode="reset",
                domain_randomization=True,
                params={
                    "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*",)),
                    "field": "dof_damping",  # required by domain_randomization=True
                    "scale_range": s.joint_damping_range,
                },
            )
        if s.armature_range is not None:
            add_armature_randomization(cfg, s.armature_range)
        # Base orientation randomization (forces reactive behavior)
        if s.base_orientation_max_deg is not None:
            max_pitch_deg, max_roll_deg = s.base_orientation_max_deg
            cfg.events["randomize_base_orientation"] = EventTermCfg(
                func=randomize_base_orientation,
                mode="reset",
                params={
                    "asset_cfg": SceneEntityCfg("robot"),
                    "max_pitch_deg": max_pitch_deg,
                    "max_roll_deg": max_roll_deg,
                },
            )

    def add_terminations(self, cfg: ManagerBasedRlEnvCfg) -> None:
        add_nan_termination(cfg, sensor_names=(feet_ground_sensor().name,))

    # ── Curriculum, play, PPO ─────────────────────────────────────────────────

    def add_curriculum(self, cfg: ManagerBasedRlEnvCfg) -> None:
        s = self.settings
        cfg.curriculum["action_rate_weight"] = self._weight_curriculum("action_rate_l2", s.action_rate_stages)
        self._add_command_curricula(cfg)

        # CoM randomization range curriculum - start small, ramp up
        if s.com_range is not None:
            # Capped at ±15 mm (2026-07 audit): the previous ramp to ±30 mm exceeded
            # the foot support polygon (heel is only 20 mm behind the ankle) — the
            # randomized CoM could sit entirely outside support, forcing a wide/fast
            # hyper-reactive gait and making BACKWARD balance untrainable. Regression
            # timeline matched the ramp increases: 0.015 → 0.02 → 0.03 as policies got
            # worse.
            add_com_range_curriculum(cfg, (0.003, 0.005, 0.01, 0.015))

        # Head CoM randomization range curriculum - start small, ramp up
        if s.head_com_range is not None:
            add_head_com_range_curriculum(cfg)

        # Disable default curriculum
        if not self.rough:
            del cfg.curriculum["terrain_levels"]
        del cfg.curriculum["command_vel"]

        cfg.curriculum["head_pose_bias_weight"] = self._weight_curriculum("head_pose_bias", s.head_pose_bias_stages)

    def _weight_curriculum(self, reward_name: str, stages: tuple[tuple[int, float], ...]) -> CurriculumTermCfg:
        return CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": reward_name,
                "weight_stages": [
                    {"step": iteration * NUM_STEPS_PER_ENV, "weight": weight} for iteration, weight in stages
                ],
            },
        )

    def _add_command_curricula(self, cfg: ManagerBasedRlEnvCfg) -> None:
        s = self.settings
        cfg.curriculum["standing_envs"] = CurriculumTermCfg(
            func=standing_envs_curriculum,
            params={
                "command_name": "twist",
                "standing_stages": [
                    {"step": iteration * NUM_STEPS_PER_ENV, "rel_standing_envs": fraction}
                    for iteration, fraction in s.standing_env_stages
                ],
            },
        )

        # NOTE: no velocity-command-range curriculum — ranges are fixed (see
        # _add_twist_command).

        cfg.curriculum["head_pose_range"] = CurriculumTermCfg(
            func=pose_command_range_curriculum,
            params={
                "command_name": "head_pose",
                "range_stages": [
                    {"step": iteration * NUM_STEPS_PER_ENV, "ranges": ranges}
                    for iteration, ranges in s.head_pose_range_stages
                ],
            },
        )

        # Body pose command range curriculum: stay small in vel env. Standup env
        # overrides this curriculum with wide ranges + heavy reward weight.
        cfg.curriculum["body_pose_range"] = CurriculumTermCfg(
            func=pose_command_range_curriculum,
            params={
                "command_name": "body_pose",
                "range_stages": [{"step": 0, "ranges": s.body_pose_ranges}],
            },
        )

    def make_play(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # Shorter push interval for better visibility
        if self.settings.push_range is not None:
            cfg.events["push_robot"].interval_range_s = (0.5, 1.0)
        if self.rough:
            cfg.scene.terrain.terrain_generator.curriculum = False
            cfg.scene.terrain.terrain_generator.num_cols = 5
            cfg.scene.terrain.terrain_generator.num_rows = 5

    def rl_cfg(self) -> RslRlOnPolicyRunnerCfg:
        return ppo_runner_cfg(
            "velocity",
            max_iterations=self.settings.max_iterations,
            symmetry_cfg=SYMMETRY_CFG if self.settings.symmetry else None,
        )
