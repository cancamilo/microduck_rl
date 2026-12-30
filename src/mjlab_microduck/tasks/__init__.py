"""The task list. Importing this package registers every task with mjlab.

Each task is a folder here: `task.py` (how it is built) and `settings.py` (its
numbers). To add a task, add a folder and register it below.
"""

from mjlab_microduck.tools.train_hook import maybe_init_checkpoint, maybe_submit_to_hf_jobs

# `train <task> ... --hf-jobs` submits to HF Jobs and exits here, before any
# of the cfg imports below: this module is what mjlab's plugin loader pulls
# in, and it is the only train path no install order can take from us (see
# tools/train_hook.py). A no-op without the flag.
maybe_submit_to_hf_jobs()
# `--init-checkpoint <path | hf://bundle>`: resume/warm-start from a shared training bundle
# (tools/checkpoints.py, docs/training_checkpoints.md). A no-op without the flag.
maybe_init_checkpoint()

# Importing this applies the mjlab patches every task relies on.
from mjlab_microduck.framework import patches  # noqa: F401
from mjlab_microduck.robot.microduck_constants import (
    MICRODUCK_ALLCOLLISIONS_BACKLASH_ROBOT_CFG,
    MICRODUCK_BACKLASH_ROBOT_CFG,
    MICRODUCK_ROLLERS_BACKLASH_ROBOT_CFG,
    MICRODUCK_WALK_BACKLASH_ROBOT_CFG,
)

from .ball_kick.task import BallKickTask
from .dance.task import DanceTask
from .ground_pick.task import GroundPickTask
from .registry import register, register_backlash
from .roller_crouch.task import RollerCrouchTask
from .roller_slope.task import RollerSlopeTask
from .roller_standup.task import RollerStandUpTask
from .rollers.task import RollersTask
from .roulade.task import RouladeTask
from .sitstand.task import SitStandTask
from .spin.task import SpinTask
from .standup.task import StandUpTask
from .swizzle.task import SwizzleTask
from .velocity.task import VelocityTask
from .velstand.task import VelStandTask

# Walking.
register(VelocityTask())
register(VelocityTask(rough=True))
# Walking + fall recovery + body pose control in one policy.
register(VelStandTask())
register(VelStandTask(rough=True))
# Start on the ground and stand up.
register(StandUpTask())
register(StandUpTask(rough=True))
# Commanded sit <-> stand, gently, head commandable.
register(SitStandTask())
register(SitStandTask(rough=True))
# Crouch, touch the ground with the mouth tip, stand again.
register(GroundPickTask())
# Kick a ball, one task per foot.
register(BallKickTask())
register(BallKickTask(kick_foot="left"))
register(GroundPickTask(rough=True))
# Roller skates (passive-wheel model; the rollers task id is historical).
register(RollersTask())
register(SwizzleTask())
register(RollerCrouchTask())
register(RollerSlopeTask())
register(RollerStandUpTask())
register(SpinTask())
# Forward roll over the head, land back on the feet.
register(RouladeTask())
# Follow the choreography in core/choreography.py to a fixed beat.
register(DanceTask())

# Backlash variants: ±1° serial gear play per servo + encoder-through-backlash
# actuator feedback and joint obs (framework/backlash.py). Each one keeps its base
# task's collision model, so A/B comparisons stay unconfounded. Obs/action dims
# are unchanged.
_WALK = MICRODUCK_WALK_BACKLASH_ROBOT_CFG
_GROUNDCONTACT = MICRODUCK_BACKLASH_ROBOT_CFG
_ALLCOLLISIONS = MICRODUCK_ALLCOLLISIONS_BACKLASH_ROBOT_CFG
_ROLLERS = MICRODUCK_ROLLERS_BACKLASH_ROBOT_CFG

for _task, _robot_cfg in (
    (VelocityTask(), _WALK),
    (VelocityTask(rough=True), _WALK),
    (VelStandTask(), _ALLCOLLISIONS),
    (VelStandTask(rough=True), _ALLCOLLISIONS),
    (StandUpTask(), _GROUNDCONTACT),
    (StandUpTask(rough=True), _GROUNDCONTACT),
    (SitStandTask(), _GROUNDCONTACT),
    (SitStandTask(rough=True), _GROUNDCONTACT),
    (GroundPickTask(), _GROUNDCONTACT),
    (GroundPickTask(rough=True), _GROUNDCONTACT),
    (BallKickTask(), _GROUNDCONTACT),
    (RollersTask(), _ROLLERS),
    (SwizzleTask(), _ROLLERS),
    (RollerCrouchTask(), _ROLLERS),
    (RollerSlopeTask(), _ROLLERS),
):
    register_backlash(_task, _robot_cfg)
