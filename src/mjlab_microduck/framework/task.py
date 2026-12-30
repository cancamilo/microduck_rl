"""The shape every task follows.

A task is a class with its numbers in a settings dataclass. `build` assembles the
env cfg in the same order for every task; a task overrides only the steps it
needs. Backlash, rough terrain or the kicking foot are options of a task, not
subclasses.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg


@dataclass(frozen=True)
class TaskSettings:
    """A task's tunable numbers. Subclasses add typed fields with defaults."""


class MicroduckTask(ABC):
    """Builds a task's env and PPO configs.

    Each `add_*` step edits `cfg` in place. The steps run in a fixed order because
    the order of events and rewards changes random numbers and float rounding.
    Rewards come before observations so that the mouth feature, which a task adds
    with its observations, puts its reward after the task's own.
    """

    task_id: str  # mjlab registry id, e.g. "Mjlab-Dance-Flat-MicroDuck"
    settings_cls: type[TaskSettings] = TaskSettings

    def __init__(self, settings: TaskSettings | None = None) -> None:
        self.settings = settings or self.settings_cls()

    def build(self, play: bool = False) -> ManagerBasedRlEnvCfg:
        cfg = self.base_cfg(play)
        self.add_scene(cfg)
        self.add_commands(cfg)
        self.add_rewards(cfg)
        self.add_observations(cfg)
        self.add_events(cfg)
        self.add_terminations(cfg)
        self.add_curriculum(cfg)
        if play:
            self.make_play(cfg)
        return cfg

    @abstractmethod
    def base_cfg(self, play: bool) -> ManagerBasedRlEnvCfg:
        """The starting point: mjlab's template or another task's recipe."""

    @abstractmethod
    def rl_cfg(self) -> RslRlOnPolicyRunnerCfg:
        """The PPO runner config (see framework.training.ppo_runner_cfg)."""

    def add_scene(self, cfg: ManagerBasedRlEnvCfg) -> None:
        """Robot, objects and sensors."""

    def add_commands(self, cfg: ManagerBasedRlEnvCfg) -> None:
        pass

    def add_observations(self, cfg: ManagerBasedRlEnvCfg) -> None:
        pass

    def add_rewards(self, cfg: ManagerBasedRlEnvCfg) -> None:
        pass

    def add_events(self, cfg: ManagerBasedRlEnvCfg) -> None:
        """Resets, pushes and domain randomization."""

    def add_terminations(self, cfg: ManagerBasedRlEnvCfg) -> None:
        pass

    def add_curriculum(self, cfg: ManagerBasedRlEnvCfg) -> None:
        pass

    def make_play(self, cfg: ManagerBasedRlEnvCfg) -> None:
        """Changes for watching a trained policy."""
