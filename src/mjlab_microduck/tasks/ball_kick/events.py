"""Reset events: the ball in front of the kicking foot, and the head start pose."""

import torch
from mjlab.entity import Entity
from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_microduck.core import layout as _layout
from mjlab_microduck.mdp.common import _DEFAULT_ASSET_CFG
from mjlab_microduck.mdp.joints import _servo_joint_ids
from mjlab_microduck.tasks.ball_kick.rewards import _ball_kick_dir


def randomize_neck_start(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    offset_range: tuple = (0.6, 0.6, 1.5, 0.25),
    prob: float = 1.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
):
    """Start the neck/head joints (layout.NECK order: neck_pitch, head_pitch, head_yaw,
    head_roll) away from HOME: with probability ``prob`` per env, each joint is offset
    from its default by U(-r, r) (``offset_range`` [rad], clamped to the joint limits),
    velocity zeroed. Episodic skills are triggered from a walk with the head wherever
    the head command left it; the policy must cope with any head start.

    Run it AFTER ``reset_robot_joints`` (which it overrides on the neck only)."""
    asset: Entity = env.scene[asset_cfg.name]
    servo = _servo_joint_ids(env, asset)
    ids = torch.as_tensor([servo[i] for i in _layout.NECK], device=env.device, dtype=torch.long)
    n = len(env_ids)
    lim = torch.as_tensor(offset_range, device=env.device, dtype=torch.float32)
    off = (torch.rand(n, len(ids), device=env.device) * 2.0 - 1.0) * lim
    off = off * (torch.rand(n, 1, device=env.device) < prob).float()
    target = asset.data.default_joint_pos[env_ids][:, ids] + off
    jl = asset.data.joint_pos_limits[env_ids][:, ids]
    target = torch.minimum(torch.maximum(target, jl[..., 0]), jl[..., 1])
    pos = asset.data.joint_pos[env_ids].clone()
    vel = asset.data.joint_vel[env_ids].clone()
    pos[:, ids] = target
    vel[:, ids] = 0.0
    asset.write_joint_position_to_sim(pos, env_ids=env_ids)
    asset.write_joint_velocity_to_sim(vel, env_ids=env_ids)


def reset_ball_in_front_of_foot(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    offset: tuple = (0.09, -0.042),
    noise_xy: float = 0.015,
    ball_radius: float = 0.035,
    asset_name: str = "ball",
):
    """Place the ball in front of the (right) foot; store the kick direction.

    ``offset`` is the nominal ball-center position in the robot's yaw frame:
    at HOME the right foot is centered at (0, -0.042) with the toe tip at
    x≈0.034, so (0.08, -0.042) puts a 35mm-radius ball ~1cm in front of the
    toe. ``noise_xy`` (uniform ± per axis) is the placement DR: the policy is
    BLIND to the ball, so this is what forces a swing that works across the
    real-world placement error.

    Reads the robot root from qpos directly (root_link_pos_w lags until the
    next forward()); must be registered AFTER reset_base / set_ground_state
    (events run in dict insertion order) so the robot pose is final.
    """
    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device)
    robot: Entity = env.scene["robot"]
    ball: Entity = env.scene[asset_name]

    root = env.sim.data.qpos[env_ids][:, robot.indexing.free_joint_q_adr]
    qw, qx, qy, qz = root[:, 3], root[:, 4], root[:, 5], root[:, 6]
    yaw = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    cos_y, sin_y = torch.cos(yaw), torch.sin(yaw)

    n = len(env_ids)
    off = torch.tensor(offset, device=env.device, dtype=torch.float).repeat(n, 1)
    off += (torch.rand(n, 2, device=env.device) * 2.0 - 1.0) * noise_xy

    pose = torch.zeros(n, 7, device=env.device)
    pose[:, 0] = root[:, 0] + cos_y * off[:, 0] - sin_y * off[:, 1]
    pose[:, 1] = root[:, 1] + sin_y * off[:, 0] + cos_y * off[:, 1]
    pose[:, 2] = env.scene.terrain.env_origins[env_ids, 2] + ball_radius
    pose[:, 3] = 1.0  # identity quat
    ball.write_root_link_pose_to_sim(pose, env_ids)
    ball.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=env.device), env_ids)

    kick_dir = _ball_kick_dir(env)
    kick_dir[env_ids, 0] = cos_y
    kick_dir[env_ids, 1] = sin_y
