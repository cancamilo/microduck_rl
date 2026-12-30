"""Guards against NaN physics reaching the learner."""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import TerminationTermCfg

from mjlab_microduck.mdp.observations.contact import foot_air_time_safe, foot_contact_forces_safe, foot_height_safe
from mjlab_microduck.mdp.terminations.state import robot_state_is_nan


def add_nan_termination(cfg: ManagerBasedRlEnvCfg, sensor_names: tuple[str, ...] | None = None) -> None:
    """Reset envs whose state (and, if given, sensors) went non-finite.

    MuJoCo can produce NaN joint positions on extreme contact impulses; reset
    before it reaches the observation buffer and corrupts the network weights.
    """
    params = {} if sensor_names is None else {"sensor_names": sensor_names}
    cfg.terminations["nan_state"] = TerminationTermCfg(func=robot_state_is_nan, time_out=False, params=params)


def make_critic_sensor_obs_nan_safe(cfg: ManagerBasedRlEnvCfg) -> None:
    """Sanitize the sensor-derived critic observations.

    The one obs path `nan_state` cannot protect: it checks joint and root state,
    but raycast and contact sensors can return non-finite values while the state
    is still clean, and a single NaN kills the run via rsl_rl's check_nan (the
    2026-08-21 Velocity2-Rough-Backlash crash). Critic only, so it costs the
    policy nothing.
    """
    terms = cfg.observations["critic"].terms
    for name, safe in (
        ("foot_contact_forces", foot_contact_forces_safe),
        ("foot_height", foot_height_safe),
        ("foot_air_time", foot_air_time_safe),
    ):
        if name in terms:
            terms[name].func = safe
