"""Tunable numbers of the dance task."""

from dataclasses import dataclass

from mjlab_microduck.core import choreography
from mjlab_microduck.core import layout
from mjlab_microduck.framework.task import TaskSettings

DANCE_JOINTS = choreography.LEG_JOINTS + choreography.HEAD_JOINTS
REST_JOINTS = tuple(n for n in layout.JOINT_NAMES if n not in DANCE_JOINTS and n != "mouth")


@dataclass(frozen=True)
class DanceSettings(TaskSettings):
    legs_weight: float = 4.0
    head_weight: float = 3.0
    legs_std: float = 0.25  # rad; standing still at the bottom of the beat is 2-4 std away
    head_std: float = 0.2
    pose_l1_weight: float = 2.0
    rest_l1_weight: float = 0.5
    feet_grounded_weight: float = 2.0
    max_iterations: int = 3000
