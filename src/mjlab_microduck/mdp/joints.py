"""Servo-joint views that stay correct on models with passive (wheel, backlash) joints."""

import torch
from mjlab.entity import Entity
from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv

from mjlab_microduck.core import layout as _layout

# Name patterns matching the 4 neck/head actuated joints. Used by head_pose
# tracking reward and by UniformPoseCommand asset hookups.
_NECK_JOINT_PATTERNS = [r".*neck_pitch.*", r".*head_pitch.*", r".*head_yaw.*", r".*head_roll.*"]


def _servo_joint_ids(env: "ManagerBasedRlEnv", asset: Entity) -> list:
    """Entity-local indices of the servo (non-``passive_``) joints, cached.

    All joint-index-based reward/event params in this module (``joint_indices``,
    ``target_overrides``, qpos-column math) are written against the canonical
    15-servo layout of ``mjlab_microduck.core.layout`` (mouth at 9 since 2026-12).
    On models with extra unactuated joints — backlash hinges, roller wheels,
    all named ``passive_*`` — the entity joint array is wider and interleaved,
    so raw indices would select the wrong joints. Index through this list to
    recover the servo-only view; on plain models it is the identity.

    The servo joints must be exactly ``layout.JOINT_NAMES`` in that order: every
    index in the code base assumes it, so anything else is an error here rather
    than silently wrong rewards.
    """
    cache = env.__dict__.setdefault("_servo_joint_ids_cache", {})
    key = id(asset)
    ids = cache.get(key)
    if ids is None:
        ids, names = asset.find_joints(r"^(?!passive_).*")
        if tuple(names) != _layout.JOINT_NAMES:
            raise ValueError(
                f"servo joints {list(names)} != layout.JOINT_NAMES {list(_layout.JOINT_NAMES)}: "
                "the joint-index layout (mjlab_microduck/core/layout.py) does not match this model"
            )
        cache[key] = ids
    return ids


def _servo_joint_pos(env: "ManagerBasedRlEnv", asset: Entity) -> torch.Tensor:
    return asset.data.joint_pos[:, _servo_joint_ids(env, asset)]


def _servo_joint_vel(env: "ManagerBasedRlEnv", asset: Entity) -> torch.Tensor:
    return asset.data.joint_vel[:, _servo_joint_ids(env, asset)]


def _servo_default_joint_pos(env: "ManagerBasedRlEnv", asset: Entity) -> torch.Tensor:
    return asset.data.default_joint_pos[:, _servo_joint_ids(env, asset)]
