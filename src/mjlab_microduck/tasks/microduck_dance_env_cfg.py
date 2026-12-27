"""Dance task: stand on the spot and follow the choreography in dance.py to a fixed beat.

Built on the velocity recipe, so the robot, the obs layout, the domain
randomisation and the pushes are the walking ones. The twist command slot carries
the beat clock [cos(2π·phase), sin(2π·phase), 0] instead of a speed (one phase
cycle = one full loop of the choreography), and the walking rewards are replaced
by choreography tracking.
"""

from copy import deepcopy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import RewardTermCfg

from mjlab_microduck import dance, layout
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    MicroduckRlCfg,
    make_microduck_velocity_env_cfg,
)

LEGS_WEIGHT = 4.0
HEAD_WEIGHT = 3.0
LEGS_STD = 0.25  # rad; standing still at the bottom of the beat is 2-4 std away
HEAD_STD = 0.2
DANCE_L1_WEIGHT = 2.0
REST_L1_WEIGHT = 0.5
FEET_GROUNDED_WEIGHT = 2.0

DANCE_JOINTS = dance.LEG_JOINTS + dance.HEAD_JOINTS
REST_JOINTS = tuple(n for n in layout.JOINT_NAMES if n not in DANCE_JOINTS and n != "mouth")

_WALKING_REWARDS = (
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
_WALKING_CURRICULA = ("standing_envs", "head_pose_range", "head_pose_bias_weight")


def make_microduck_dance_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_velocity_env_cfg(play=play)

    for name in _WALKING_REWARDS:
        del cfg.rewards[name]
    for name in _WALKING_CURRICULA:
        del cfg.curriculum[name]

    twist = cfg.commands["twist"]
    cfg.commands["twist"] = microduck_mdp.GroundPickPhaseCommandCfg(
        entity_name=twist.entity_name,
        resampling_time_range=twist.resampling_time_range,
        ranges=twist.ranges,
        heading_command=twist.heading_command,
        period=dance.cycle_period(),
    )

    cfg.rewards["dance_legs"] = RewardTermCfg(
        func=microduck_mdp.dance_pose_track,
        weight=LEGS_WEIGHT,
        params={"joint_names": dance.LEG_JOINTS, "std": LEGS_STD},
    )
    cfg.rewards["dance_head"] = RewardTermCfg(
        func=microduck_mdp.dance_pose_track,
        weight=HEAD_WEIGHT,
        params={"joint_names": dance.HEAD_JOINTS, "std": HEAD_STD},
    )
    # Self-negating L1 terms: positive weights.
    cfg.rewards["dance_l1"] = RewardTermCfg(
        func=microduck_mdp.dance_pose_l1,
        weight=DANCE_L1_WEIGHT,
        params={"joint_names": DANCE_JOINTS},
    )
    cfg.rewards["rest_joints_l1"] = RewardTermCfg(
        func=microduck_mdp.dance_pose_l1,
        weight=REST_L1_WEIGHT,
        params={"joint_names": REST_JOINTS},
    )
    cfg.rewards["feet_grounded"] = RewardTermCfg(
        func=microduck_mdp.feet_grounded_reward,
        weight=FEET_GROUNDED_WEIGHT,
        params={"sensor_name": "feet_ground_contact"},
    )

    return cfg


MicroduckDanceRlCfg = deepcopy(MicroduckRlCfg)
MicroduckDanceRlCfg.experiment_name = "dance"
MicroduckDanceRlCfg.run_name = "dance"
MicroduckDanceRlCfg.max_iterations = 3000
