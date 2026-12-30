import math
from types import SimpleNamespace

import torch

from mjlab_microduck.core import choreography as dance
from mjlab_microduck.core import layout
from mjlab_microduck.tasks.dance.rewards import dance_pose_l1, dance_pose_track
from mjlab_microduck.tasks.dance.settings import DANCE_JOINTS, DanceSettings
from mjlab_microduck.tasks.dance.task import DanceTask


def _env(phase, joint_offsets):
    """One env whose servo joints sit at HOME + joint_offsets (HOME = 0 here)."""
    asset = SimpleNamespace(
        data=SimpleNamespace(
            joint_pos=torch.tensor(joint_offsets, dtype=torch.float32).unsqueeze(0),
            default_joint_pos=torch.zeros(1, layout.N_JOINTS),
        ),
        find_joints=lambda _: (list(range(layout.N_JOINTS)), list(layout.JOINT_NAMES)),
    )
    angle = 2 * math.pi * phase
    cmd = torch.tensor([[math.cos(angle), math.sin(angle), 0.0]])
    return SimpleNamespace(scene={"robot": asset}, command_manager=SimpleNamespace(get_command=lambda _: cmd))


def test_reward_follows_the_choreography_at_the_clock_phase():
    for phase in (0.0, 0.25, 0.75, 0.9):
        target = dance.target_pose(phase, 0.0, dance.bounce_offsets(), dance.tilt_offsets())
        on_beat = _env(phase, target)
        assert dance_pose_track(on_beat, DANCE_JOINTS, std=0.2).item() > 0.999
        assert abs(dance_pose_l1(on_beat, DANCE_JOINTS).item()) < 1e-5

    # Holding the first tilt on the second beat (head on the wrong side) must pay less.
    wrong_side = _env(0.75, dance.target_pose(0.25, 0.0, dance.bounce_offsets(), dance.tilt_offsets()))
    assert dance_pose_track(wrong_side, dance.HEAD_JOINTS, std=0.2).item() < 0.6
    assert dance_pose_l1(wrong_side, dance.HEAD_JOINTS).item() < 0.0


def test_dance_task_swaps_walking_for_the_beat_clock():
    cfg = DanceTask().build()
    assert cfg.commands["twist"].period == dance.cycle_period()
    for walking_term in ("track_linear_velocity", "air_time", "pose", "head_pose_tracking"):
        assert walking_term not in cfg.rewards
    assert "standing_envs" not in cfg.curriculum
    # Self-negating L1 terms need positive weights.
    assert cfg.rewards["dance_l1"].weight > 0 and cfg.rewards["rest_joints_l1"].weight > 0
    assert "mouth" not in cfg.rewards["rest_joints_l1"].params["joint_names"]


def test_settings_reach_the_cfg():
    cfg = DanceTask(DanceSettings(legs_std=0.5, max_iterations=10)).build()
    assert cfg.rewards["dance_legs"].params["std"] == 0.5
    assert DanceTask(DanceSettings(max_iterations=10)).rl_cfg().max_iterations == 10
