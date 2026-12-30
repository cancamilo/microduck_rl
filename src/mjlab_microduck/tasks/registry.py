"""Register task classes with mjlab."""

from mjlab.tasks.registry import register_mjlab_task

from mjlab_microduck.framework.task import MicroduckTask
from mjlab_microduck.framework.training import MicroduckOnPolicyRunner


def register(task: MicroduckTask) -> None:
    register_mjlab_task(
        task_id=task.task_id,
        env_cfg=task.build(),
        play_env_cfg=task.build(play=True),
        rl_cfg=task.rl_cfg(),
        runner_cls=MicroduckOnPolicyRunner,
    )
