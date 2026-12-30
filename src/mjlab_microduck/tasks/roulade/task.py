"""Microduck forward-roll (roulade) task — attempt 3, run 2.

Episodic policy: robot starts standing, rolls forward over the flat top of
its head, and lands back on its feet. Triggered at deployment like sit/standup
(policy switch = roll starts immediately; no phase clock, no reference motion).

RUN-2 REWORK (run 1 learned a violent ballistic "breakdance" whip — optimal
under the run-1 rewards: same 2π, sooner, no cost): rotation now only counts
while the robot touches the ground (support-gated accumulator — a roulade
never leaves the floor), the landing annuity requires an over-the-head
contact latch, paid progress rate is capped at 3 rad/s (faster forfeits the
excess), an overspeed penalty taxes |ω| > 4 rad/s, and the impact/smoothness
penalties are active from step 0 (discovery in this env is easy; style is
the scarce resource, not exploration).

Design (see the roulade section of mdp.py for the full history):
  • ONE dense progress signal — paid increments of the max-so-far cumulative
    forward rotation (potential-based: full roll pays 2π worth total, camping
    anywhere pays zero per step).
  • Landing rewards gated on ROLL COMPLETION (rotation frontier ≥ ~260°), not
    on a clock — "do nothing" earns nothing, the standing spawn cannot farm
    them, and no upright/height pressure ever opposes the flip.
  • Reverse curriculum via mid-roll spawns (the trick that fixed face-up
    recovery in standup): a slice of episodes starts 50°–185° into the roll,
    tucked, with forward angular momentum, accumulator pre-set to the spawn
    angle. The second half of a roulade IS the face-up recovery problem, which
    we know is learnable.
  • Élan hook for later: reset_roulade_state.forward_vel_range gives standing
    spawns an initial forward base velocity — set
    RouladeSettings.forward_vel_range to e.g. (0.0, 0.3) to train rolls out of
    a walk. (0, 0) = standstill-only.

DR / obs / regularisers mirror the standup env (velocity sim2real parity),
with the motion-blockers (body_ang_vel, |a_z|, arrival damping) kept near zero
during discovery and introduced late by curriculum — the roll IS a large
angular-velocity, large-impact event; taxing attempts prevents discovery
(proven twice on standup).
"""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import CurriculumTermCfg, EventTermCfg, RewardTermCfg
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
    add_head_com_range_curriculum,
    add_head_com_randomization,
    add_joint_friction_randomization,
    add_mass_inertia_randomization,
    add_motor_gain_randomization,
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
from mjlab_microduck.mdp.curriculums.events import event_param_curriculum
from mjlab_microduck.mdp.curriculums.general import reward_weight
from mjlab_microduck.tasks.roulade.events import reset_roulade_state
from mjlab_microduck.mdp.rewards.posture import body_ang_vel_at_height, trunk_vertical_accel_penalty
from mjlab_microduck.mdp.rewards.regularization import joint_torque_rate_l2
from mjlab_microduck.tasks.roulade.rewards import (
    roulade_flatness_penalty,
    roulade_head_pivot,
    roulade_height_after_roll,
    roulade_landing_composite,
    roulade_landing_sharp,
    roulade_lateral_velocity_penalty,
    roulade_overspeed_penalty,
    roulade_progress,
    roulade_rise_velocity,
    roulade_sagittal_penalty,
    roulade_stand_tax,
    roulade_upright_after_roll,
)
from mjlab_microduck.robot.microduck_constants import MICRODUCK_STANDUP_ROBOT_CFG
from mjlab_microduck.tasks.roulade.settings import RouladeSettings
from mjlab_microduck.framework.symmetry import SYMMETRY_CFG

WALKING_REWARDS = (
    "track_linear_velocity",
    "track_angular_velocity",
    "air_time",
    "foot_clearance",
    "foot_swing_height",
    "foot_slip",
    "pose",
)


def _head_ground_sensor() -> ContactSensorCfg:
    # Head-ground contact — the roll's pivot signal. jaw_soft is the body that
    # carries the head collision geoms (top_head_shell = the flat top, jaw,
    # bottom_head_shell) in robot_groundcontact.xml. NAME IS LOAD-BEARING:
    # _update_roulade_accum reads it for the over-the-head latch.
    return ContactSensorCfg(
        name="head_ground_contact",
        primary=ContactMatch(mode="body", pattern=r"^(bottom_head_shell|jaw)$", entity="robot"),  # head (2026-09: jaw_soft, jaw merged in)
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )


def _robot_ground_sensor() -> ContactSensorCfg:
    # Whole-robot ground contact — the SUPPORT GATE (run-2 fix): the rotation
    # accumulator only integrates while some robot geom touches the terrain,
    # so ballistic flips ("breakdance") earn no progress and never complete.
    # NAME IS LOAD-BEARING: _update_roulade_accum reads it.
    return ContactSensorCfg(
        name="robot_ground_contact",
        primary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )


class RouladeTask(MicroduckTask):
    task_id = "Mjlab-Roulade-Flat-MicroDuck"
    settings_cls = RouladeSettings
    settings: RouladeSettings

    def base_cfg(self, play: bool) -> ManagerBasedRlEnvCfg:
        return make_velocity_env_cfg()

    # ── Scene ─────────────────────────────────────────────────────────────────

    def add_scene(self, cfg: ManagerBasedRlEnvCfg) -> None:
        cfg.scene.entities = {"robot": MICRODUCK_STANDUP_ROBOT_CFG}
        cfg.scene.sensors = (
            feet_ground_sensor(),
            self_collision_sensor(),
            _head_ground_sensor(),
            _robot_ground_sensor(),
        )
        cfg.viewer.body_name = "trunk_base"
        cfg.episode_length_s = self.settings.episode_length_s

        joint_pos_action = cfg.actions["joint_pos"]
        assert isinstance(joint_pos_action, JointPositionActionCfg)
        joint_pos_action.scale = 1.0

        cfg.scene.terrain.terrain_type = "plane"
        cfg.scene.terrain.terrain_generator = None

    # ── Command ───────────────────────────────────────────────────────────────

    def add_commands(self, cfg: ManagerBasedRlEnvCfg) -> None:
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

    # ── Rewards ───────────────────────────────────────────────────────────────

    def add_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        for name in WALKING_REWARDS:
            if name in cfg.rewards:
                del cfg.rewards[name]
        self._add_roll_rewards(cfg)
        self._add_landing_rewards(cfg)
        self._add_rise_and_straightness_rewards(cfg)
        self._add_regularizers(cfg)

    def _add_roll_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # Progress increments — the one dense task signal during the roll. During
        # a 1.5 s roll it averages ~0.7/step; total payout per full roll from a
        # standing spawn ≈ weight × (episode steps it took) × mean ≈ weight × 50.
        cfg.rewards["roulade_progress"] = RewardTermCfg(
            func=roulade_progress,
            weight=8.0,
            # max_paid_rate: run-4 raised 3 → 5 rad/s. Measured physics (run-3
            # checkpoint eval): the over-the-top transit runs at 3.5–5.5 rad/s —
            # this robot is 10 cm tall, its natural tumble timescale is fast, and
            # the 3 rad/s cap was forfeiting most of the physically-necessary
            # rotation. Style pressure lives in |a_z| / action_rate / the support
            # gate, not in fighting gravity's clock.
            params={"target_angle": 2 * math.pi, "max_paid_rate": 5.0},
        )

        # Whip-speed tax — run-4 threshold 4 → 7 rad/s (above the measured p90
        # transit speed of ~5.5): taxes genuine whips, not the natural tumble.
        cfg.rewards["roulade_overspeed"] = RewardTermCfg(
            func=roulade_overspeed_penalty,
            weight=-0.1,
            params={"omega_max": 7.0},
        )

        # Head-as-pivot shaping: contact × mid-roll window × forward-rate factor
        # (the rate factor kills the "rest face-down with head on floor" farm).
        cfg.rewards["roulade_head_pivot"] = RewardTermCfg(
            func=roulade_head_pivot,
            weight=0.5,
            params={
                "sensor_name": _head_ground_sensor().name,
                "angle_lo": math.radians(30.0),
                "angle_hi": math.radians(240.0),
                "rate_norm": 2.0,
            },
        )

    def _add_landing_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        """Paid only once the rotation frontier says the roll is complete."""
        s = self.settings
        # Completion-gated standing annuity — the dominant attractor. Broad stds
        # (standup composite lesson: partial landing must score visibly, ~0.2+).
        cfg.rewards["roulade_landing_composite"] = RewardTermCfg(
            func=roulade_landing_composite,
            weight=4.0,
            params={
                "target_height":    s.stand_z,
                "height_std":       0.04,
                "upright_std":      0.40,
                "pose_std":         0.40,
                "joint_indices":    list(layout.LEGS),  # servo view, layout.py
                "gate_lo":          s.landing_gate_lo,
                "gate_hi":          s.landing_gate_hi,
                "target_overrides": None,
            },
        )

        # Completion-gated bootstrap layers (gradient far from the goal, where the
        # composite product is ≈0): linear upright + broad height Gaussian.
        cfg.rewards["roulade_upright_after_roll"] = RewardTermCfg(
            func=roulade_upright_after_roll,
            weight=1.5,
            params={"gate_lo": s.landing_gate_lo, "gate_hi": s.landing_gate_hi},
        )
        cfg.rewards["roulade_height_after_roll"] = RewardTermCfg(
            func=roulade_height_after_roll,
            weight=1.0,
            params={
                "target_height": s.stand_z,
                "std":           0.04,
                "gate_lo":       s.landing_gate_lo,
                "gate_hi":       s.landing_gate_hi,
            },
        )

        # Sharp landing layer (run-4): tight-std upright × height product on top
        # of the broad composite. Run-3 eval showed EVERY completed episode
        # parking at the same z≈0.105 / 27°-lean pose — the broad stds score ~0.5
        # there, no gradient to finish. Sharp layer: ~0.1 at the basin, ~1.0
        # upright — 10× differential across the last mile.
        cfg.rewards["roulade_landing_sharp"] = RewardTermCfg(
            func=roulade_landing_sharp,
            weight=2.0,
            params={
                "target_height": s.stand_z,
                "height_std":    0.015,
                "upright_std":   0.3,
                "gate_lo":       s.landing_gate_lo,
                "gate_hi":       s.landing_gate_hi,
            },
        )

        # Completion-gated stand tax (run-3, THE standup lesson): once the
        # rotation is done, every step spent below stand_z costs — "crumple in a
        # heap after the roll" flips from free to net-negative, the same fix that
        # broke standup's static-sit basin (its height L1 at ÷4-scaled weight
        # 7.5). Gate closed during the roll, so the roll itself is never taxed;
        # mid/late-roll spawns are born with it active, which is the point.
        cfg.rewards["roulade_stand_tax"] = RewardTermCfg(
            func=roulade_stand_tax,
            weight=5.0,
            params={
                "target_height": s.stand_z,
                "gate_lo":       s.landing_gate_lo,
                "gate_hi":       s.landing_gate_hi,
            },
        )

    def _add_rise_and_straightness_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        s = self.settings
        # Exit-rise bootstrap: upward CoM velocity, gated to the late-roll region
        # (supine → up is the face-up-recovery problem; end-state rewards have zero
        # gradient at zero motion there — standup lesson #2).
        cfg.rewards["roulade_rise_velocity"] = RewardTermCfg(
            func=roulade_rise_velocity,
            weight=0.75,
            params={
                "max_height": s.stand_z + 0.01,
                "gate_lo":    s.rise_gate_lo,
                "gate_hi":    s.rise_gate_hi,
            },
        )

        # Straightness — run-5: the run-4 policy rolled over the SHOULDER (lower
        # energy path than straight over the head — it avoids the fully-inverted
        # configuration, same cheat human beginners default to). The structural
        # fix is the flatness gate on the accumulator + the head-top latch (side
        # rolls no longer count as rotation at all); these penalties provide the
        # dense per-step gradient back toward the plane, weights raised 5× from
        # the run-2 values that were noise against progress@8.
        cfg.rewards["roulade_sagittal"] = RewardTermCfg(
            func=roulade_sagittal_penalty,
            weight=-0.1,
        )
        cfg.rewards["roulade_lateral_vel"] = RewardTermCfg(
            func=roulade_lateral_velocity_penalty,
            weight=-0.5,
        )
        cfg.rewards["roulade_flatness"] = RewardTermCfg(
            func=roulade_flatness_penalty,
            weight=-0.5,
        )

    def _add_regularizers(self, cfg: ManagerBasedRlEnvCfg) -> None:
        """Sim2real regularisers."""
        # Motion-blockers stay near zero during discovery (the roll IS a large
        # angular-velocity + impact event); the settle/polish pressure comes from
        # the LATE-introduced gated terms below (arrival_damping, |a_z|, torque
        # rate) — the standup timing lesson.
        cfg.rewards["action_rate_l2"] = RewardTermCfg(func=mdp.action_rate_l2, weight=-0.1)
        cfg.rewards["joint_torque_rate_l2"] = RewardTermCfg(func=joint_torque_rate_l2, weight=0.0)

        cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk_base",)
        cfg.rewards["body_ang_vel"].weight = -0.002  # must stay ≈0: the roll is ω
        cfg.rewards["angular_momentum"].weight = -0.001
        cfg.rewards.pop("soft_landing", None)

        # Arrival damper — trunk ω_xy² gated on standing height AND low tilt, so
        # the roll itself is never taxed; introduced at 0 and ramped by curriculum.
        cfg.rewards["arrival_damping"] = RewardTermCfg(
            func=body_ang_vel_at_height,
            weight=0.0,
            params={
                "height_low":    0.09,
                "height_high":   0.11,
                "tilt_full_deg": 20.0,
                "tilt_zero_deg": 45.0,
                "asset_cfg":     SceneEntityCfg("robot", body_names=("trunk_base",)),
            },
        )

        # |a_z| impact shaping — active from step 0 (run-2 change: run 1
        # discovered a violent solution under zero impact cost and locked it in;
        # discovery is easy in this env, so shaping the style from the start is
        # the priority). Curriculum ramps it further.
        # NOTE: trunk_vertical_accel_penalty is SELF-NEGATING (returns -|a_z|) →
        # POSITIVE weight (penalty sign convention; a negative weight here would
        # reward violence — caught in the run-2 smoke test, sum was positive).
        cfg.rewards["gentle_landing"] = RewardTermCfg(
            func=trunk_vertical_accel_penalty,
            weight=0.002,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",))},
        )

        # Self-collision — LIGHT: a tucked roll needs body-on-body contact
        # (knees against trunk); standup's -1.0 would fight the tuck.
        cfg.rewards["self_collisions"] = RewardTermCfg(
            func=mdp.self_collision_cost,
            weight=-0.1,
            params={"sensor_name": self_collision_sensor().name},
        )

        # Always-on upright would oppose the flip (the old attempt's core failure);
        # landing uprightness is handled by the completion-gated terms above.
        if "upright" in cfg.rewards:
            del cfg.rewards["upright"]

    # ── Observations, termination ─────────────────────────────────────────────

    def add_observations(self, cfg: ManagerBasedRlEnvCfg) -> None:
        """Identical layout to walking / standup policies."""
        s = self.settings
        use_deployable_observations(cfg)
        add_actor_sensor_realism(
            cfg, imu_misalignment_deg=s.imu_misalignment_deg, encoder_bias_range=s.encoder_bias_range
        )

        # Command obs slots: zero padding for BOTH head (4) and body (6) — the head
        # is part of the task (it's the pivot), so no head_pose command here, but
        # the 61D obs layout parity with velocity/standup is kept so the runtime
        # stack works unchanged (send zeros).
        add_zero_command_slots(cfg)

        # Mouth command: obs slot LAST in the command block (65-D layout, layout.py) + tracking reward.
        add_mouth_command(cfg)

    def add_terminations(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # Falling over is the task — keep only the NaN guard + timeout.
        if "fell_over" in cfg.terminations:
            del cfg.terminations["fell_over"]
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
        cfg.events["foot_friction"].params["ranges"] = (0.7, 1.3)

        # Standing start + mid-roll reverse-curriculum spawns; also resets the
        # rotation accumulator (must run after reset_robot_joints — dict insertion
        # order — since mid-roll tuck lerps FROM the HOME pose it wrote).
        cfg.events["set_roulade_state"] = EventTermCfg(
            func=reset_roulade_state,
            mode="reset",
            params={
                "standing_prob":      0.5,
                "midroll_prob":       0.5,
                "standing_z_min":     0.11,
                "standing_z_max":     0.12,
                "standing_tilt_max":  math.radians(5.0),
                "forward_vel_range":  s.forward_vel_range,
                "midroll_pitch_min":  s.midroll_pitch_min,
                "midroll_pitch_max":  s.midroll_pitch_max,
                "midroll_z_min":      0.05,
                "midroll_z_max":      0.10,
                "midroll_omega_range": s.midroll_omega_range,
                "tuck_overrides":     s.tuck_overrides,
                "tuck_factor_range":  (0.3, 1.0),
                "joint_noise_std":    0.08,
            },
        )

        if "push_robot" in cfg.events:
            del cfg.events["push_robot"]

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

    # ── Curriculum, PPO ───────────────────────────────────────────────────────

    def add_curriculum(self, cfg: ManagerBasedRlEnvCfg) -> None:
        s = self.settings
        if "terrain_levels" in cfg.curriculum:
            del cfg.curriculum["terrain_levels"]
        del cfg.curriculum["command_vel"]

        self._add_spawn_mix_curriculum(cfg)
        if s.com_range is not None:
            add_com_range_curriculum(cfg, (0.003, 0.005, 0.01, 0.015))
        if s.head_com_range is not None:
            add_head_com_range_curriculum(cfg)
        self._add_weight_curricula(cfg)

    def _add_spawn_mix_curriculum(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # Reverse-curriculum mix: heavy mid-roll early (the completion sub-task is
        # learnable from day 0 — it overlaps face-up recovery), shift toward
        # standing starts as the full roll gets discovered. Mid-roll never goes to
        # zero: it keeps the second half practiced and is realistic DR anyway.
        # Run-3: stages pushed 1500/3000 → 3000/6000 — run 2 shifted away from
        # mid-roll BEFORE standing-spawn rolls were mastered (progress episode-sum
        # was ~20% of a full roll at iter 1876; curriculum-pacing failure, same
        # family as the 2026-07-28 standup regression).
        cfg.curriculum["roulade_spawn_mix"] = CurriculumTermCfg(
            func=event_param_curriculum,
            params={
                "event_name": "set_roulade_state",
                "param_stages": [
                    {"step": 0,                         "params": {"standing_prob": 0.50, "midroll_prob": 0.50}},
                    {"step": 3000 * NUM_STEPS_PER_ENV,  "params": {"standing_prob": 0.65, "midroll_prob": 0.35}},
                    {"step": 6000 * NUM_STEPS_PER_ENV,  "params": {"standing_prob": 0.80, "midroll_prob": 0.20}},
                ],
            },
        )

    def _add_weight_curricula(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # action_rate ramp — run-4: ceiling softened -0.6 → -0.4 and the -0.4
        # stage pushed 2000 → 3000. Run-3's landing metrics peaked at ~iter 2700
        # then declined, tracking the -0.4/-0.6 stages — the tightening was
        # squeezing the rise. (Run-2 note still holds: -0.1 minimum from step 0,
        # run 1 bred violence under near-zero smoothing.)
        self._add_weight_curriculum(cfg, "action_rate_weight", "action_rate_l2",
                                    ((0, -0.1), (1500, -0.2), (3000, -0.4)))

        # Smoothness polish — introduced only after the roll skill exists (standup
        # timing lesson: any attempt-tax active during discovery prevents the
        # maneuver from being found at all; fix is timing, not magnitude).
        self._add_weight_curriculum(cfg, "arrival_damping_weight", "arrival_damping",
                                    ((0, 0.0), (2500, -0.025), (3500, -0.05)))
        self._add_weight_curriculum(cfg, "torque_rate_weight", "joint_torque_rate_l2",
                                    ((0, 0.0), (2500, -5e-4), (3500, -1e-3)))
        # POSITIVE weights: the func is self-negating (returns -|a_z|).
        self._add_weight_curriculum(cfg, "gentle_landing_weight", "gentle_landing",
                                    ((0, 0.002), (2500, 0.005)))

    def _add_weight_curriculum(
        self,
        cfg: ManagerBasedRlEnvCfg,
        name: str,
        reward_name: str,
        stages: tuple[tuple[int, float], ...],
    ) -> None:
        """`stages` are (iteration, weight) pairs."""
        cfg.curriculum[name] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": reward_name,
                "weight_stages": [
                    {"step": iteration * NUM_STEPS_PER_ENV, "weight": weight} for iteration, weight in stages
                ],
            },
        )

    def rl_cfg(self) -> RslRlOnPolicyRunnerCfg:
        return ppo_runner_cfg(
            "microduck_roulade",
            max_iterations=self.settings.max_iterations,
            symmetry_cfg=SYMMETRY_CFG if self.settings.symmetry else None,
        )
