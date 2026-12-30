"""The mouth command, its observation slot and its tracking reward."""

import os

import torch
from mjlab.entity import Entity
from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
from mjlab.managers import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_microduck import layout as _layout
from mjlab_microduck.mdp.commands.pose import UniformPoseCommandCfg
from mjlab_microduck.mdp.common import _DEFAULT_ASSET_CFG


# ─────────────────────────────────────────────────────────────────────────────
# Mouth (2026-12): the mouth is a policy joint with its own command slot, the
# LAST obs column (layout.OBS["mouth"]). The runtime writes the mouth target
# there (talking, emotions) and the policy moves the mouth while keeping its
# balance. Every env of the policy family calls add_mouth_command right after
# its body_command obs term, so the 65-D layout holds everywhere.
# ─────────────────────────────────────────────────────────────────────────────

MOUTH_CMD_RESAMPLE_S = (0.1, 2.0)  # syllable-fast changes as well as held open/closed


MOUTH_ZERO_PROB = 0.2              # exact idle = CLOSED (-5 deg): what the daemon commands when nobody


                                   # drives the mouth; by design it squeezes what the mouth holds
# Control experiments: MICRODUCK_MOUTH_FROZEN=1 pins the mouth command at HOME (the obs
# slot stays, so the 65-D layout and checkpoints are unchanged; the tracking reward then
# just holds the mouth at HOME). Isolates "training the mouth" from everything else.
MOUTH_FROZEN_ENV = "MICRODUCK_MOUTH_FROZEN"


def mouth_tracking(
    env: ManagerBasedRlEnv,
    command_name: str = "mouth",
    std: float = 0.15,
    fine_std: float | None = None,
    fine_weight: float = 0.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Gaussian reward for the mouth matching its commanded angle (delta from HOME).

    Measured like head_pose_tracking: on backlash models the output side
    (mouth + passive_mouth_backlash), which is what the encoder obs reports.
    std 0.15 rad: the travel is 0.61 rad, so far commands still give gradient.
    `fine_std` blends in a narrow Gaussian, as head_pose_tracking does: with the
    wide one alone a 5 deg error still pays 70 %, and VS-1 (2026-12) flapped its
    jaw +-6 deg with the gait under a constant command, on the robot too.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, 0]
    if not hasattr(env, "_mouth_ids"):
        name_to_id = {n: i for i, n in enumerate(asset.joint_names)}
        env._mouth_ids = (name_to_id[_layout.MOUTH_NAME], name_to_id.get(f"passive_{_layout.MOUTH_NAME}_backlash"))
    j, bl = env._mouth_ids
    measured = asset.data.joint_pos[:, j] + (asset.data.joint_pos[:, bl] if bl is not None else 0.0)
    err = measured - asset.data.default_joint_pos[:, j] - cmd
    r = torch.exp(-(err / std) ** 2)
    if fine_std is not None:
        r = (1.0 - fine_weight) * r + fine_weight * torch.exp(-(err / fine_std) ** 2)
    return r


MOUTH_FINE_STD = 0.035  # rad (2 deg): prices the gait-coupled jaw flapping (VS-1, 2026-12)


def add_mouth_command(cfg, reward_weight: float = 1.0, std: float = 0.15,
                      fine_std: float | None = MOUTH_FINE_STD) -> None:
    """Mouth command + its obs slot (appended LAST to actor and critic) + tracking reward.

    Call right after the env's body_command obs term: the obs layout is
    [..., twist, head_pose, body_pose, mouth] (layout.OBS). Ranges are the full
    mouth travel from step 0 (no curriculum: a plain resume stays valid).
    """
    from mjlab.managers import ObservationTermCfg
    from mjlab.envs.mdp import generated_commands

    frozen = os.environ.get(MOUTH_FROZEN_ENV, "") not in ("", "0")
    cfg.commands["mouth"] = UniformPoseCommandCfg(
        resampling_time_range=MOUTH_CMD_RESAMPLE_S,
        ranges=((0.0, 0.0),) if frozen else
               ((_layout.MOUTH_CLOSED - _layout.MOUTH_HOME, _layout.MOUTH_OPEN - _layout.MOUTH_HOME),),
        zero_command_prob=1.0 if frozen else MOUTH_ZERO_PROB,
        idle_value=None if frozen else (_layout.MOUTH_CLOSED - _layout.MOUTH_HOME,),
    )
    if frozen:
        print(f"[mdp] {MOUTH_FROZEN_ENV}=1: mouth command pinned at HOME (control experiment)")
    for group in ("actor", "critic"):
        if group in cfg.observations:
            cfg.observations[group].terms["mouth_command"] = ObservationTermCfg(
                func=generated_commands, params={"command_name": "mouth"},
            )
    cfg.rewards["mouth_tracking"] = RewardTermCfg(
        func=mouth_tracking, weight=reward_weight,
        params={"command_name": "mouth", "std": std, "fine_std": fine_std},
    )
