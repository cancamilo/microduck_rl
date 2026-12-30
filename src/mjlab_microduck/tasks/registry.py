"""Register task classes with mjlab."""

from mjlab.entity import EntityCfg
from mjlab.tasks.registry import register_mjlab_task

from mjlab_microduck.framework.task import MicroduckTask
from mjlab_microduck.framework.training import MicroduckOnPolicyRunner
from mjlab_microduck.framework.backlash import make_backlash_variant


def register(task: MicroduckTask) -> None:
    register_mjlab_task(
        task_id=task.task_id,
        env_cfg=task.build(),
        play_env_cfg=task.build(play=True),
        rl_cfg=task.rl_cfg(),
        runner_cls=MicroduckOnPolicyRunner,
    )


def register_backlash(task: MicroduckTask, robot_cfg: EntityCfg) -> None:
    """Register the gear-play twin of a task, e.g. "...-Flat-Backlash-MicroDuck"."""
    register_mjlab_task(
        task_id=task.task_id.replace("-MicroDuck", "-Backlash-MicroDuck"),
        env_cfg=make_backlash_variant(task.build(), robot_cfg),
        play_env_cfg=make_backlash_variant(task.build(play=True), robot_cfg),
        rl_cfg=task.rl_cfg(),
        runner_cls=MicroduckOnPolicyRunner,
    )
