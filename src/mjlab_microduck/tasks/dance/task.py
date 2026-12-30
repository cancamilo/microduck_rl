"""The dance task, built on the walking recipe.

Robot, obs layout, domain randomization and pushes are the walking ones. The
twist command slot carries the beat clock [cos(2π·phase), sin(2π·phase), 0]
instead of a speed (one phase cycle = one full loop of the choreography), and the
walking rewards are replaced by choreography tracking.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import RewardTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg

from mjlab_microduck import dance as choreography
from mjlab_microduck.framework.task import MicroduckTask
from mjlab_microduck.framework.training import ppo_runner_cfg
from mjlab_microduck.mdp.commands.phase import GroundPickPhaseCommandCfg
from mjlab_microduck.mdp.rewards.locomotion import feet_grounded_reward
from mjlab_microduck.tasks.dance.rewards import dance_pose_l1, dance_pose_track
from mjlab_microduck.tasks.dance.settings import DANCE_JOINTS, REST_JOINTS, DanceSettings
from mjlab_microduck.tasks.microduck_velocity_env_cfg import make_microduck_velocity_env_cfg

WALKING_REWARDS = (
    "pose",
    "track_linear_velocity",
    "track_angular_velocity",
    "air_time",
    "foot_clearance",
    "foot_swing_height",
    # The choreography drives the head, so there is no head or body command.
    "head_pose_tracking",
    "head_pose_bias",
    "body_pose_tracking",
)
# The unused head_pose / body_pose commands keep their tiny initial ranges.
WALKING_CURRICULA = ("standing_envs", "head_pose_range", "head_pose_bias_weight")


class DanceTask(MicroduckTask):
    task_id = "Mjlab-Dance-Flat-MicroDuck"
    settings_cls = DanceSettings
    settings: DanceSettings

    def base_cfg(self, play: bool) -> ManagerBasedRlEnvCfg:
        return make_microduck_velocity_env_cfg(play=play)

    def add_commands(self, cfg: ManagerBasedRlEnvCfg) -> None:
        twist = cfg.commands["twist"]
        cfg.commands["twist"] = GroundPickPhaseCommandCfg(
            entity_name=twist.entity_name,
            resampling_time_range=twist.resampling_time_range,
            ranges=twist.ranges,
            heading_command=twist.heading_command,
            period=choreography.cycle_period(),
        )

    def add_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        for name in WALKING_REWARDS:
            del cfg.rewards[name]

        s = self.settings
        cfg.rewards["dance_legs"] = RewardTermCfg(
            func=dance_pose_track,
            weight=s.legs_weight,
            params={"joint_names": choreography.LEG_JOINTS, "std": s.legs_std},
        )
        cfg.rewards["dance_head"] = RewardTermCfg(
            func=dance_pose_track,
            weight=s.head_weight,
            params={"joint_names": choreography.HEAD_JOINTS, "std": s.head_std},
        )
        # Self-negating L1 terms: positive weights.
        cfg.rewards["dance_l1"] = RewardTermCfg(
            func=dance_pose_l1,
            weight=s.pose_l1_weight,
            params={"joint_names": DANCE_JOINTS},
        )
        cfg.rewards["rest_joints_l1"] = RewardTermCfg(
            func=dance_pose_l1,
            weight=s.rest_l1_weight,
            params={"joint_names": REST_JOINTS},
        )
        cfg.rewards["feet_grounded"] = RewardTermCfg(
            func=feet_grounded_reward,
            weight=s.feet_grounded_weight,
            params={"sensor_name": "feet_ground_contact"},
        )

    def add_curriculum(self, cfg: ManagerBasedRlEnvCfg) -> None:
        for name in WALKING_CURRICULA:
            del cfg.curriculum[name]

    def rl_cfg(self) -> RslRlOnPolicyRunnerCfg:
        return ppo_runner_cfg("dance", max_iterations=self.settings.max_iterations)
