"""How closely the duck follows the choreography."""

import torch
from mjlab.entity import Entity
from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_microduck.core import choreography
from mjlab_microduck.core import layout as _layout
from mjlab_microduck.mdp.common import _DEFAULT_ASSET_CFG
from mjlab_microduck.mdp.joints import _servo_default_joint_pos, _servo_joint_pos


def _dance_pose_error(
    env: ManagerBasedRlEnv,
    joint_names: tuple,
    command_name: str,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Joint position minus the choreography at the current beat clock."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    phase = (torch.atan2(cmd[:, 1], cmd[:, 0]) / (2 * torch.pi)) % 1.0
    ids = [_layout.JOINT_NAMES.index(n) for n in joint_names]
    home = _servo_default_joint_pos(env, asset)[:, ids]
    bounce = home.new_tensor(choreography.bounce_offsets()[ids])
    tilt = home.new_tensor(choreography.tilt_offsets()[ids])
    target = (
        home
        + choreography.beat_depth(phase, torch.cos).unsqueeze(-1) * bounce
        + choreography.tilt_wave(phase, torch.sin).unsqueeze(-1) * tilt
    )
    return _servo_joint_pos(env, asset)[:, ids] - target


def dance_pose_track(
    env: ManagerBasedRlEnv,
    joint_names: tuple,
    std: float,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Gaussian per joint on the choreography pose, averaged over `joint_names`."""
    error = _dance_pose_error(env, joint_names, command_name, asset_cfg)
    return torch.exp(-((error / std) ** 2)).mean(dim=-1)


def dance_pose_l1(
    env: ManagerBasedRlEnv,
    joint_names: tuple,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Negative mean joint error (use a POSITIVE weight). Keeps a gradient far from the target."""
    return -_dance_pose_error(env, joint_names, command_name, asset_cfg).abs().mean(dim=-1)
