"""Microduck velocity environment — roller skate variant.

MIGRATED to mjlab 1.3.0 + canonical BAM (2026-07), matching the velocity env's
sim2real machinery, and updated for the NEW roller model:

  - `get_walk_rollers_spec` now loads `robot_groundcontact_rollers.xml`
    (it silently loaded the wheel-less standup model before): 14 actuated
    joints + 4 passive wheels (passive_{L,R}{F,R}wheel), two per blade,
    INTERSPERSED in the joint order (after each ankle) — everything resolves
    joints by NAME, never by index.
  - Legs run the canonical BAM actuator like every other variant (was a plain
    XML PD — an actuator-physics mismatch, and no joint-friction DR).
  - Obs migrated to the unified 61D layout (twist + zero-padded head/body
    command slots) so roller policies load through the runtime's
    --new-cmd-obs path. Symmetry OFF (SYMMETRY_CFG is hardcoded for the old
    51D layout).
  - DR/noise/delays matched to the velocity env's FIXED (non-accumulating,
    per-env-verified) versions; wheel-bearing frictionloss DR kept
    (dr.dof_frictionloss on the passive wheels + existing curriculum).

Task design (unchanged — the roller recipe):
  cmd_x semantics: 0 = coast, >0 = push to accelerate, <0 = brake.
  cmd[2] = heading error via RelativeHeadingVelocityCommand.
  Sole positive task reward is wheel_speed — the robot must actually spin its
  wheels; braking/skating_air_time/forward_lean/heading_tracking shape the
  skating style.

Standing height on this model, measured (AGENTS.md rule 2): trunk_base world z
settles at 0.1386 m at HOME ctrl, and reset_base spawns in [0.1335, 0.1435].
``com_height_target``'s band must contain both — it did not until 2026-09, and
the term paid the policy to crouch instead. See its comment below. Variants that
build on this task inherit the band, so re-measure on THEIR model before
assuming it still fits.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import CurriculumTermCfg, ObservationTermCfg, RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

from mjlab_microduck.framework.features.actuator import add_action_history_reset, add_bam_friction_fields
from mjlab_microduck.framework.features.domain_randomization import (
    add_armature_randomization,
    add_com_randomization,
    add_com_range_curriculum,
    add_head_com_randomization,
    add_head_com_range_curriculum,
    add_joint_friction_randomization,
    add_mass_inertia_randomization,
    add_velocity_pushes,
    add_wheel_friction_randomization,
)
from mjlab_microduck.framework.features.mouth import add_mouth_command
from mjlab_microduck.framework.features.nan_guard import add_nan_termination
from mjlab_microduck.framework.features.observations import (
    add_actor_sensor_realism,
    add_zero_command_slots,
    use_deployable_observations,
)
from mjlab_microduck.framework.features.sensors import roller_feet_ground_sensor, self_collision_sensor
from mjlab_microduck.framework.task import MicroduckTask
from mjlab_microduck.framework.training import NUM_STEPS_PER_ENV, ppo_runner_cfg
from mjlab_microduck.mdp.commands.velocity import RelativeHeadingVelocityCommandCfg
from mjlab_microduck.mdp.curriculums.events import wheel_friction_curriculum
from mjlab_microduck.mdp.curriculums.general import reward_weight
from mjlab_microduck.mdp.rewards.locomotion import heading_hold_reward
from mjlab_microduck.mdp.rewards.posture import com_height_target
from mjlab_microduck.mdp.rewards.regularization import (
    action_over_limit_penalty,
    joint_deviation_l1,
    joint_torques_l2,
    neck_action_rate_l2,
    neck_joint_pos_l2,
)
from mjlab_microduck.mdp.rewards.rollers import (
    braking_reward,
    feet_flat_penalty,
    forward_lean_reward,
    gait_symmetry_penalty,
    glide_reward,
    single_support_reward,
    skating_air_time_reward,
    wheel_speed_reward,
)
from mjlab_microduck.robot.microduck_constants import MICRODUCK_WALK_ROLLERS_ROBOT_CFG
from mjlab_microduck.tasks.rollers.settings import RollersSettings
from mjlab_microduck.framework.symmetry import SYMMETRY_CFG

KEPT_TEMPLATE_REWARDS = ("pose", "upright", "body_ang_vel", "angular_momentum", "action_rate_l2")
WHEEL_JOINTS = r"^passive_.*wheel"


class RollersTask(MicroduckTask):
    task_id = "Mjlab-Velocity-Flat-MicroDuck-Rollers"
    settings_cls = RollersSettings
    settings: RollersSettings

    def base_cfg(self, play: bool) -> ManagerBasedRlEnvCfg:
        return make_velocity_env_cfg()

    # ── Scene and command ─────────────────────────────────────────────────────

    def add_scene(self, cfg: ManagerBasedRlEnvCfg) -> None:
        cfg.scene.entities = {"robot": MICRODUCK_WALK_ROLLERS_ROBOT_CFG}
        cfg.scene.sensors = (roller_feet_ground_sensor(), self_collision_sensor())
        cfg.viewer.body_name = "trunk_base"
        cfg.scene.terrain.terrain_type = "plane"
        cfg.scene.terrain.terrain_generator = None

        joint_pos_action = cfg.actions["joint_pos"]
        assert isinstance(joint_pos_action, JointPositionActionCfg)
        joint_pos_action.scale = 1.0
        # NOTE: an env-side action clip was tried here to bound the target, but the
        # deployment pipeline (infer_policy.py) does NOT clip → the clip would only
        # exist in sim, a train/deploy mismatch. The over-command deterrent lives
        # policy-side instead (action_over_limit reward below), baked into the network
        # so it transfers with the ONNX.

    def add_commands(self, cfg: ManagerBasedRlEnvCfg) -> None:
        command: UniformVelocityCommandCfg = cfg.commands["twist"]
        command.rel_standing_envs = 0.0
        command.rel_heading_envs = 0.0
        command.heading_command = False  # RelativeHeadingVelocityCommand handles heading internally
        command.ranges.heading = None    # must be None when heading_command=False
        # cmd_x semantics: 0=coast, >0=push to accelerate, <0=brake to stop
        command.ranges.lin_vel_x = (-0.5, 0.6)
        command.ranges.lin_vel_y = (0.0, 0.0)
        # ang_vel_z range is the clip limit for cmd[2] = heading error (rad).
        # Set to 0 → cmd[2] is always 0 → no turning demand (straight-line focus).
        command.ranges.ang_vel_z = (0.0, 0.0)
        command.viz.z_offset = 0.5
        cfg.commands["twist"] = RelativeHeadingVelocityCommandCfg(**vars(command))

    # ── Rewards ───────────────────────────────────────────────────────────────

    def add_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        self._configure_template_rewards(cfg)
        self._add_posture_rewards(cfg)
        self._add_skating_rewards(cfg)
        self._add_stride_rewards(cfg)

    def _configure_template_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        for name in list(cfg.rewards.keys()):
            if name not in KEPT_TEMPLATE_REWARDS:
                del cfg.rewards[name]

        s = self.settings
        pose = cfg.rewards["pose"]
        pose.params["std_standing"] = dict(s.std_standing)
        pose.params["std_walking"] = dict(s.std_walking)
        pose.params["std_running"] = dict(s.std_running)
        # The mouth has its own tracking reward (and no std above).
        pose.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=(r"^(?!mouth$).*",))
        pose.params["walking_threshold"] = 0.01
        pose.params["running_threshold"] = 0.5
        pose.weight = 2.0

        cfg.rewards["upright"].params["asset_cfg"].body_names = ("trunk_base",)
        cfg.rewards["upright"].weight = 2.0

        cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk_base",)
        cfg.rewards["body_ang_vel"].weight = -0.05
        cfg.rewards["angular_momentum"].weight = -0.02
        cfg.rewards["action_rate_l2"].weight = -1.0

    def _add_posture_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        """Height, collisions, blade and joint posture, effort."""
        # Height band, MEASURED on this model (AGENTS.md rule 2), not carried over:
        # trunk_base world z at HOME ctrl, settled on scene_rollers.xml, is 0.1386 m.
        # The band this replaces ([0.0935, 0.1235]) came from the FOOTED recipe
        # (stand z ~0.115) and was never re-measured when the roller model arrived.
        # Its ceiling sat 15 mm BELOW the roller stance, so the term paid +2/step for
        # a 2-4 cm crouch and -0.0005 for standing normally — it was rewarding a
        # flexed posture nobody asked for, and the whole reset_base spawn range
        # [0.1335, 0.1435] started out-of-band too.
        # The floor leaves ~13.5 mm of flexion (a skating crouch stays paid,
        # collapsing does not) and the ceiling clears the spawn max.
        # Note the penalty side is negligible at this scale (squared metres): the
        # term is in practice a binary +2 gate, not a gradient — do not rely on it
        # to punish a fall. Locked by tests/test_com_height_band.py.
        cfg.rewards["com_height_target"] = RewardTermCfg(
            func=com_height_target,
            weight=2.0,
            params={"target_height_min": 0.125, "target_height_max": 0.145},
        )
        cfg.rewards["self_collisions"] = RewardTermCfg(
            func=mdp.self_collision_cost,
            weight=-1.0,
            params={"sensor_name": "self_collision"},
        )
        # Gated to the STANCE foot only (sensor_name) so lifting the swing foot is no
        # longer punished — the old ungated -5.0 was minimised by keeping both blades
        # flat on the ground (the swizzle) and actively fought the stride. Weight also
        # softened -5.0 -> -2.0 to leave room for a slightly angled push.
        cfg.rewards["feet_flat"] = RewardTermCfg(
            func=feet_flat_penalty,
            weight=-2.0,
            params={
                "asset_cfg": SceneEntityCfg("robot", site_names=("left_foot", "right_foot")),
                "sensor_name": "feet_ground_contact",
            },
        )
        cfg.rewards["neck_action_rate_l2"] = RewardTermCfg(func=neck_action_rate_l2, weight=-0.5)
        cfg.rewards["neck_joint_pos_l2"] = RewardTermCfg(func=neck_joint_pos_l2, weight=-0.5)
        cfg.rewards["joint_torques_l2"] = RewardTermCfg(func=joint_torques_l2, weight=-1e-3)
        # Deter OVER-COMMANDING a joint past its hard stop (policy-side, transfers via
        # the ONNX). hip_roll's ±0.38 rad limit vs the ±10 rad ctrlrange let the low-kp
        # servo be commanded far past the stop and slam it with max torque — a fragile
        # sim-only trick. This penalises only the COMMAND beyond (limit + 0.3 overshoot),
        # so the joint keeps its full reachable range (a qpos penalty stole that range
        # and broke the gait) while the wild over-drive is discouraged.
        cfg.rewards["action_over_limit"] = RewardTermCfg(
            func=action_over_limit_penalty,
            weight=-0.5,
            params={"action_name": "joint_pos", "overshoot": 0.3},
        )
        # Pull hip_roll back toward neutral so the stance stops resting splayed on the
        # hip_roll limits. L1 = constant gradient: it gently closes the legs AT REST,
        # but the strong stride rewards (wheel_speed, single_support, air_time) easily
        # overpower it during an active push → closes the posture WITHOUT preventing
        # the lateral push stroke. Tune: raise if still splayed, lower if it flattens
        # the stride. (Physics caveat: if the soft hip_roll servo can't hold a narrow
        # stance under body weight, the policy will bend knees / lower CoM to unload
        # it — or, if no stable narrow stance exists, it stays partly splayed.)
        cfg.rewards["hip_roll_neutral"] = RewardTermCfg(
            func=joint_deviation_l1,
            weight=-2.0,  # -1.0 -> -2.0: stronger centring pull. Sim already keeps hip_roll
                          # narrow, but a stronger corrective may help the REAL robot resist
                          # whatever spreads the legs (deployment/disturbance). Lower if it
                          # flattens the push.
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=(r".*hip_roll.*",))},
        )

    def _add_skating_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        """Wheel speed, braking, swing and glide."""
        # Sole positive task reward — robot must spin wheels to get anything
        # vel_scale 0.5 -> 0.3: the tanh target speed. Measured on a trained ckpt, the
        # policy only reaches ~0.33 m/s at max push, so a 0.5 target sat on the
        # un-saturated tanh slope and kept pushing it to go faster than it can (over-
        # reach -> launch instability). 0.3 saturates near the achievable speed, so it
        # is 'content' there instead of over-driving.
        cfg.rewards["wheel_speed"] = RewardTermCfg(
            func=wheel_speed_reward,
            weight=10.0,
            params={"command_name": "twist", "vel_scale": 0.3},
        )
        # Brake: reward stopping when cmd_x < 0. Silent at cmd_x >= 0 (coast/push).
        cfg.rewards["braking"] = RewardTermCfg(
            func=braking_reward,
            weight=1.0,
            params={"command_name": "twist", "vel_std": 0.3},
        )
        # Air time during push: pay the recovery-foot lift, but ONLY when the body is
        # actually moving forward (vel_gate_ref) — otherwise a fast in-place flutter
        # farmed this. threshold_min raised 0.15 → 0.25 to forbid ultra-short swings
        # (caps the frantic kick cadence); glide below rewards the slow phase.
        # air_time rewards each swing → drives swing FREQUENCY; glide rewards staying
        # on one blade → drives commitment. Balance tilted toward glide (3.0) over
        # air_time (2.0) because the cadence was still too fast. air_time kept high
        # enough (2.0) that lifting the foot stays worthwhile.
        # Calm gait: the aggressive [0.40, 1.00] window forced big long swings ->
        # violent kicks that tipped the real robot. Back to a gentle [0.15, 0.45]
        # (small swings allowed, none forced long) and weight 2.0 -> 1.5 so swinging
        # is less incentivised (lower cadence). glide (below) rewards the coast, so it
        # pushes only occasionally.
        cfg.rewards["skating_air_time"] = RewardTermCfg(
            func=skating_air_time_reward,
            weight=1.5,
            params={
                "sensor_name": "feet_ground_contact",
                "command_name": "twist",
                "threshold_min": 0.15,
                "threshold_max": 0.45,
                "vel_gate_ref": 0.2,
            },
        )
        # Glide phase (single-support REQUIRED, unlike the earlier broken attempt):
        # reward coasting on one blade with quiet legs so the policy commits to each
        # stroke instead of kicking frantically. Weight raised 1.5 → 3.0 to actually
        # out-weigh the swing-frequency pull of air_time.
        cfg.rewards["glide"] = RewardTermCfg(
            func=glide_reward,
            weight=4.0,
            params={
                "sensor_name": "feet_ground_contact",
                "command_name": "twist",
                "vel_ref": 0.2,
            },
        )
        # NOTE: a recover_pose reward (reward default leg pose + quiet + coasting during
        # the pause) was tried to get "stroke -> recover-to-neutral -> stroke", but
        # rewarding the SYMMETRIC default posture + dropping single_support's double
        # penalty re-opened the symmetric swizzle -> reverted. A proper retry must be
        # PHASE-GATED (reward the neutral only briefly right after a stroke, not
        # continuously) and keep the double-support penalty.

    def _add_stride_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        """Alternating stride, lean and heading."""
        # Single-support stride vs double-support swizzle. Rewards exactly-one-blade-
        # down and penalises both-down while pushing — the core anti-swizzle signal.
        # Gated on forward speed too, so stepping that doesn't propel earns nothing.
        cfg.rewards["single_support"] = RewardTermCfg(
            func=single_support_reward,
            weight=3.0,
            params={
                "sensor_name": "feet_ground_contact",
                "command_name": "twist",
                "vel_gate_ref": 0.2,
            },
        )
        # Balance left/right leg usage. With symmetry augmentation OFF nothing stops a
        # lopsided stride (pushing mostly with one leg) that veers and destabilises,
        # esp. at launch. Penalises the cumulative swing-time imbalance |L-R|/(L+R);
        # the instantaneous one-foot-swinging asymmetry of a real stride is fine.
        cfg.rewards["gait_symmetry"] = RewardTermCfg(
            func=gait_symmetry_penalty,
            weight=-1.0,
            params={"sensor_name": "feet_ground_contact"},
        )
        # NOTE: a contact_frequency penalty was tried here to slow the cadence, but it
        # penalises contact CHANGES — minimised by never lifting a foot (the swizzle),
        # so it pushes toward exactly the gait we fought to leave. Reverted; the
        # widened air-time window above is the safe cadence-slower (it forbids short
        # swings without rewarding not-stepping).
        # Encourage slight forward lean when pushing to counteract backward torque.
        cfg.rewards["forward_lean"] = RewardTermCfg(
            func=forward_lean_reward,
            weight=1.5,
            params={"command_name": "twist", "target_pitch": 0.262, "std": 0.1},
        )
        # Heading command DISABLED (straight-line focus), but we hold the heading so it
        # doesn't drift: heading_hold rewards the yaw ANGLE staying near the spawn
        # heading. Corrective (allows yaw to steer back) — unlike a yaw-RATE penalty,
        # which froze the yaw and made drift WORSE (tried and reverted). Re-add real
        # heading_tracking (turning) once the stride is solid.
        cfg.rewards["heading_hold"] = RewardTermCfg(
            func=heading_hold_reward,
            weight=1.0,
            params={"std": 0.4, "asset_cfg": SceneEntityCfg("robot")},
        )

    # ── Observations, events, termination ─────────────────────────────────────

    def add_observations(self, cfg: ManagerBasedRlEnvCfg) -> None:
        s = self.settings
        # Unified 61D layout. The roller env has no terrain-height sensor.
        use_deployable_observations(cfg)
        add_actor_sensor_realism(
            cfg, imu_misalignment_deg=s.imu_misalignment_deg, encoder_bias_range=s.encoder_bias_range
        )

        # Privileged wheel speeds for the critic (4 wheels in the new model).
        wheel_cfg = SceneEntityCfg("robot", joint_names=(WHEEL_JOINTS,))
        cfg.observations["critic"].terms["wheel_vel"] = ObservationTermCfg(
            func=mdp.joint_vel_rel,
            scale=1.0,
            params={"asset_cfg": wheel_cfg},
        )

        # Command obs parity with the 61D family layout: head/body slots zero-padded
        # (the roller task drives heading through the twist slot instead).
        add_zero_command_slots(cfg)

        # Mouth command: obs slot LAST in the command block (65-D layout, layout.py) + tracking reward.
        add_mouth_command(cfg)

    def add_events(self, cfg: ManagerBasedRlEnvCfg) -> None:
        s = self.settings
        add_bam_friction_fields(cfg)
        add_action_history_reset(cfg)

        del cfg.events["foot_friction"]  # wheels roll; ground friction lives in the XML

        if s.push_range is not None:
            add_velocity_pushes(cfg, s.push_interval_s, s.push_range)

        cfg.events["reset_base"].params["pose_range"]["z"] = (0.1335, 0.1435)

        # Wheel-bearing friction DR: real bearings have a little drag; the XML keeps
        # frictionloss=0 for trainability and the curriculum ramps it in. mjlab 1.3.0
        # stock dr op (operation="abs" writes the value directly; non-accumulating).
        if s.wheel_friction_randomization:
            add_wheel_friction_randomization(cfg, WHEEL_JOINTS)

        self._add_randomization(cfg)

    def _add_randomization(self, cfg: ManagerBasedRlEnvCfg) -> None:
        """DR matched to the velocity env's FIXED versions."""
        s = self.settings
        if s.com_range is not None:
            add_com_randomization(cfg, s.com_range)
        if s.head_com_range is not None:
            add_head_com_randomization(cfg, s.head_com_range)
        if s.mass_inertia_range is not None:
            add_mass_inertia_randomization(cfg, s.mass_inertia_range)
        if s.joint_friction_range is not None:
            add_joint_friction_randomization(cfg, s.joint_friction_range)
        if s.armature_range is not None:
            # Legs/head only — the wheel bearings' tiny armature is excluded (its DR
            # is the frictionloss event above).
            add_armature_randomization(cfg, s.armature_range, joint_names=(r"^(?!passive_).*",))

    def add_terminations(self, cfg: ManagerBasedRlEnvCfg) -> None:
        add_nan_termination(cfg)

    # ── Curriculum, PPO ───────────────────────────────────────────────────────

    def add_curriculum(self, cfg: ManagerBasedRlEnvCfg) -> None:
        s = self.settings
        del cfg.curriculum["terrain_levels"]
        del cfg.curriculum["command_vel"]

        cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "action_rate_l2",
                "weight_stages": [
                    {"step": iteration * NUM_STEPS_PER_ENV, "weight": weight}
                    for iteration, weight in s.action_rate_stages
                ],
            },
        )

        if s.wheel_friction_randomization:
            cfg.curriculum["wheel_friction"] = CurriculumTermCfg(
                func=wheel_friction_curriculum,
                params={
                    "event_name": "randomize_wheel_friction",
                    "ranges_stages": [
                        {"step": iteration * NUM_STEPS_PER_ENV, "ranges": ranges}
                        for iteration, ranges in s.wheel_friction_stages
                    ],
                },
            )

        # (heading_tracking_weight curriculum removed — heading is disabled while we
        # focus on straight-line skating. Re-add together with the reward above.)

        if s.com_range is not None:
            add_com_range_curriculum(cfg, s.com_range_stages)
        if s.head_com_range is not None:
            add_head_com_range_curriculum(cfg)

    def rl_cfg(self) -> RslRlOnPolicyRunnerCfg:
        s = self.settings
        return ppo_runner_cfg(
            "velocity_rollers",
            max_iterations=s.max_iterations,
            symmetry_cfg=SYMMETRY_CFG if s.symmetry else None,
            entropy_coef=s.entropy_coef,
        )
