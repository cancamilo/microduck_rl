"""Events every task on the BAM actuator needs."""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import EventTermCfg

from mjlab_microduck.mdp.events.domain_randomization import expand_bam_friction_fields
from mjlab_microduck.mdp.events.resets import reset_action_history


def add_bam_friction_fields(cfg: ManagerBasedRlEnvCfg) -> None:
    """Expand dof_frictionloss/dof_damping per world: BAM writes them every step."""
    cfg.events["expand_bam_friction_fields"] = EventTermCfg(func=expand_bam_friction_fields, mode="startup")


def add_action_history_reset(cfg: ManagerBasedRlEnvCfg) -> None:
    """Clear the cached actions used by the action rate / acceleration terms."""
    cfg.events["reset_action_history"] = EventTermCfg(func=reset_action_history, mode="reset")
