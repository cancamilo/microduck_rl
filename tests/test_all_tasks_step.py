"""Every registered MicroDuck task must build and step (CPU, two envs, one step).

The cfg tests only inspect the config; a term that fails to resolve against the
model (or a function with a missing name) only shows once the env runs.
"""

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import list_tasks, load_env_cfg

import mjlab_microduck.tasks  # noqa: F401  (registers the tasks)

MICRODUCK_TASKS = [t for t in list_tasks() if "MicroDuck" in t]


@pytest.mark.parametrize("task_id", MICRODUCK_TASKS)
def test_task_steps(task_id):
    cfg = load_env_cfg(task_id)
    cfg.scene.num_envs = 2
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        env.step(torch.zeros((2, env.action_manager.total_action_dim)))
    finally:
        env.close()
