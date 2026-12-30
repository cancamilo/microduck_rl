"""The mouth command and its obs slot, appended to every task of the policy family."""

import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import generated_commands
from mjlab.managers import ObservationTermCfg, RewardTermCfg

from mjlab_microduck.core import layout as _layout
from mjlab_microduck.mdp.commands.pose import UniformPoseCommandCfg
from mjlab_microduck.mdp.mouth import (
    MOUTH_CMD_RESAMPLE_S,
    MOUTH_FINE_STD,
    MOUTH_FROZEN_ENV,
    MOUTH_ZERO_PROB,
    mouth_tracking,
)


def add_mouth_command(
    cfg: ManagerBasedRlEnvCfg,
    reward_weight: float = 1.0,
    std: float = 0.15,
    fine_std: float | None = MOUTH_FINE_STD,
) -> None:
    """Mouth command + its obs slot (appended LAST to actor and critic) + tracking reward.

    Call right after the env's body_command obs term: the obs layout is
    [..., twist, head_pose, body_pose, mouth] (layout.OBS). Ranges are the full
    mouth travel from step 0 (no curriculum: a plain resume stays valid).
    """
    frozen = os.environ.get(MOUTH_FROZEN_ENV, "") not in ("", "0")
    cfg.commands["mouth"] = UniformPoseCommandCfg(
        resampling_time_range=MOUTH_CMD_RESAMPLE_S,
        ranges=((0.0, 0.0),)
        if frozen
        else ((_layout.MOUTH_CLOSED - _layout.MOUTH_HOME, _layout.MOUTH_OPEN - _layout.MOUTH_HOME),),
        zero_command_prob=1.0 if frozen else MOUTH_ZERO_PROB,
        idle_value=None if frozen else (_layout.MOUTH_CLOSED - _layout.MOUTH_HOME,),
    )
    if frozen:
        print(f"[mdp] {MOUTH_FROZEN_ENV}=1: mouth command pinned at HOME (control experiment)")
    for group in ("actor", "critic"):
        if group in cfg.observations:
            cfg.observations[group].terms["mouth_command"] = ObservationTermCfg(
                func=generated_commands,
                params={"command_name": "mouth"},
            )
    cfg.rewards["mouth_tracking"] = RewardTermCfg(
        func=mouth_tracking,
        weight=reward_weight,
        params={"command_name": "mouth", "std": std, "fine_std": fine_std},
    )
