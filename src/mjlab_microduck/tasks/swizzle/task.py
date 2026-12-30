"""Microduck roller SWIZZLE environment — clean classic swizzle.

A separate roller task producing a CLASSIC SWIZZLE: both blades stay on the ground,
the legs spread out and pull back in SYMMETRICALLY (hourglass pattern), propelling
the duck forward. Simpler / more stable alternative to the alternating stride
(`Mjlab-Velocity-Flat-MicroDuck-Rollers`), which does not transfer well to the real
robot. The stride env is left untouched.

Approach A (see docs/superpowers/specs/2026-07-23-swizzle-env-design.md): the base
roller recipe NATURALLY converges to a swizzle, so we reuse the stride env wholesale
(robot, 61D obs, command, full DR, curricula, sim2real — deploys identically with
`--roller`) and only swap the reward recipe:
  - REMOVE the anti-swizzle / stride terms.
  - ADD leg_symmetry (legs mirror) + grounded (both blades down).
"""

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg, ObservationTermCfg, RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.velocity import mdp

from mjlab_microduck.framework.task import MicroduckTask
from mjlab_microduck.framework.training import NUM_STEPS_PER_ENV
from mjlab_microduck.mdp.commands.pose import UniformPoseCommandCfg
from mjlab_microduck.mdp.curriculums.commands import pose_command_range_curriculum
from mjlab_microduck.mdp.curriculums.general import reward_weight
from mjlab_microduck.mdp.rewards.command_tracking import head_pose_tracking
from mjlab_microduck.mdp.rewards.locomotion import heading_tracking_reward
from mjlab_microduck.mdp.rewards.rollers import grounded_reward, leg_symmetry_reward
from mjlab_microduck.tasks.rollers.task import RollersTask
from mjlab_microduck.tasks.swizzle.settings import SwizzleSettings

# Stride / anti-swizzle rewards to drop for the swizzle task.
ANTI_SWIZZLE_REWARDS = ("single_support", "glide", "skating_air_time", "gait_symmetry", "hip_roll_neutral")


def _weight_curriculum(reward_name: str, stages: tuple[tuple[int, float], ...]) -> CurriculumTermCfg:
    return CurriculumTermCfg(
        func=reward_weight,
        params={
            "reward_name": reward_name,
            "weight_stages": [
                {"step": iteration * NUM_STEPS_PER_ENV, "weight": weight} for iteration, weight in stages
            ],
        },
    )


class SwizzleTask(MicroduckTask):
    """The stride env minus its anti-swizzle terms, plus symmetry and grounded rewards.

    Everything else (robot, obs, command, DR) is identical.
    """

    task_id = "Mjlab-Velocity-Swizzle-MicroDuck"
    settings_cls = SwizzleSettings
    settings: SwizzleSettings

    def base_cfg(self, play: bool) -> ManagerBasedRlEnvCfg:
        return RollersTask().build(play)

    def add_commands(self, cfg: ManagerBasedRlEnvCfg) -> None:
        s = self.settings
        # --- Backward locomotion (option A): cmd_x < 0 means GO BACKWARD (not brake) ---
        # wheel_speed rewards wheel spin in the COMMANDED direction (fwd for +, back for
        # -); the braking reward is dropped (negative no longer means "stop"); command
        # range symmetrised so forward and backward get equal push range. To stop, command
        # cmd_x ~ 0 (coast). grounded uses |cmd_x| so it holds the blades down both ways.
        cfg.commands["twist"].ranges.lin_vel_x = s.lin_vel_x_range
        # --- Heading curriculum: go STRAIGHT first, then FOLLOW a commanded direction ---
        # The stride env disabled heading (ang_vel_z=(0,0), heading_hold, no heading_tracking).
        # Re-enable the heading command so cmd[2] carries the heading error to a sampled
        # target, and add heading_tracking (starts at 0). A curriculum then swaps the two:
        #   phase 1 (straight): heading_hold dominant, heading_tracking off
        #   phase 2 (follow):   heading_hold -> 0, heading_tracking -> up
        cfg.commands["twist"].ranges.ang_vel_z = s.heading_error_range

        # --- Head-pose control (Y button): the policy produces the head pose ---------
        # Head-pose command (4D deltas from HOME: [neck_pitch, head_pitch, head_yaw,
        # head_roll]). Ported from the velocity env; ranges start small (widened by the
        # curriculum below). Resample every 2-5 s.
        cfg.commands["head_pose"] = UniformPoseCommandCfg(
            resampling_time_range=s.head_pose_resample_s,
            ranges=s.head_pose_initial_ranges,
        )

    def add_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        self._swap_stride_for_swizzle(cfg)
        self._add_direction_and_head_rewards(cfg)
        self._scope_pose_to_legs(cfg)

    def _swap_stride_for_swizzle(self, cfg: ManagerBasedRlEnvCfg) -> None:
        for name in ANTI_SWIZZLE_REWARDS:
            if name in cfg.rewards:
                del cfg.rewards[name]

        # Legs mirror each other (the swizzle's defining symmetry).
        cfg.rewards["leg_symmetry"] = RewardTermCfg(
            func=leg_symmetry_reward,
            weight=2.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        # Keep both blades on the ground (classic swizzle: no lifting).
        cfg.rewards["grounded"] = RewardTermCfg(
            func=grounded_reward,
            weight=1.0,
            params={"sensor_name": "feet_ground_contact", "command_name": "twist"},
        )

        cfg.rewards["wheel_speed"].params["bidirectional"] = True
        if "braking" in cfg.rewards:
            del cfg.rewards["braking"]

    def _add_direction_and_head_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        cfg.rewards["heading_tracking"] = RewardTermCfg(
            func=heading_tracking_reward,
            weight=0.0,  # ramped up by the curriculum below (must match its step-0 value)
            params={"command_name": "twist", "std": 0.5},
        )
        # Reward the head tracking its command. Weight 0 here — ramped in LATE by the
        # curriculum so it doesn't disturb the swizzle before it's solid.
        cfg.rewards["head_pose_tracking"] = RewardTermCfg(
            func=head_pose_tracking,
            weight=0.0,
            params={"command_name": "head_pose", "std": 0.5},
        )

    def _scope_pose_to_legs(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # Reconcile the two HOME-pullers that would fight head_pose_tracking:
        #  1) neck_joint_pos_l2 pulls the neck/head joints to HOME -> remove it.
        if "neck_joint_pos_l2" in cfg.rewards:
            del cfg.rewards["neck_joint_pos_l2"]
        #  2) the pose reward includes neck/head -> scope it to LEG joints only.
        # Remove neck/head/passive patterns from std dicts to match scoped asset_cfg.
        for std_key in ["std_standing", "std_walking", "std_running"]:
            if std_key in cfg.rewards["pose"].params:
                std_dict = cfg.rewards["pose"].params[std_key]
                # Keep only leg joint patterns (filter out neck, head, passive)
                cfg.rewards["pose"].params[std_key] = {
                    k: v for k, v in std_dict.items()
                    if "neck" not in k and "head" not in k and "passive" not in k
                }
        # Scope asset_cfg to LEG joints only (excludes neck, head, passive wheels)
        cfg.rewards["pose"].params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=(r"^(?!passive_|.*neck.*|.*head.*|mouth$).*",)  # legs only (mouth: its own tracking reward)
        )

    def add_observations(self, cfg: ManagerBasedRlEnvCfg) -> None:
        # Feed the REAL head command into the obs (replaces zero_command_padding) on
        # both groups. body_command stays zero-padded (no body-pose control here).
        for group in ("actor", "critic"):
            cfg.observations[group].terms["head_command"] = ObservationTermCfg(
                func=mdp.generated_commands,
                params={"command_name": "head_pose"},
            )

    def add_curriculum(self, cfg: ManagerBasedRlEnvCfg) -> None:
        s = self.settings
        cfg.curriculum["heading_hold_weight"] = _weight_curriculum("heading_hold", s.heading_hold_stages)
        cfg.curriculum["heading_tracking_weight"] = _weight_curriculum("heading_tracking", s.heading_tracking_stages)
        cfg.curriculum["head_pose_tracking_weight"] = _weight_curriculum(
            "head_pose_tracking", s.head_pose_tracking_stages
        )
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

    def rl_cfg(self) -> RslRlOnPolicyRunnerCfg:
        # Same PPO hyperparameters as the stride roller task, new experiment/run name.
        return dataclasses.replace(
            RollersTask().rl_cfg(),
            experiment_name="velocity_swizzle",
            run_name="velocity_swizzle",
        )
