"""The observation layout and sensor realism shared by the policy family.

The layout is fixed so the runtime can hot-swap policies (see core/layout.py).
"""

from copy import deepcopy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from mjlab_microduck.mdp.observations.command import zero_command_padding
from mjlab_microduck.mdp.observations.imu import base_ang_vel_imu_misaligned, projected_gravity_imu_misaligned


def use_deployable_observations(cfg: ManagerBasedRlEnvCfg, *, keep_foot_height: bool = False) -> None:
    """Keep only what the robot can measure in the actor obs.

    base_lin_vel moves to the critic (privileged), and the terrain ray scan is
    dropped: the Microduck has no such sensor. `foot_height` needs a per-foot
    height sensor, so only tasks that declare one keep it.
    """
    del cfg.observations["actor"].terms["base_lin_vel"]
    cfg.observations["critic"].terms["base_lin_vel"] = ObservationTermCfg(func=mdp.base_lin_vel, scale=1.0)
    if not keep_foot_height:
        del cfg.observations["critic"].terms["foot_height"]
    del cfg.observations["actor"].terms["height_scan"]
    del cfg.observations["critic"].terms["height_scan"]


def add_actor_sensor_realism(
    cfg: ManagerBasedRlEnvCfg,
    *,
    imu_misalignment_deg: float | None,
    encoder_bias_range: tuple[float, float] | None,
    imu_delay_max_lag: int = 1,
    gravity_term: str = "projected_gravity",
) -> None:
    """Make the actor see its sensors as the real robot reports them.

    IMU delay and noise, joint noise, a 1-step joint velocity lag, the IMU
    mounting error (None = off) and the encoder offset (None = off).
    """
    actor = cfg.observations["actor"].terms
    actor[gravity_term] = deepcopy(actor[gravity_term])
    actor["base_ang_vel"] = deepcopy(actor["base_ang_vel"])

    # IMU delay: max_lag 1 since the 2026-07 audit (was 3 = 60 ms worst case);
    # the real dxl IMU path is fast, a ±20 ms envelope.
    for name in ("base_ang_vel", gravity_term):
        actor[name].delay_min_lag = 0
        actor[name].delay_max_lag = imu_delay_max_lag
        actor[name].delay_update_period = 64

    actor["base_ang_vel"].noise = Unoise(n_min=-0.03, n_max=0.03)  # was 0.2
    actor[gravity_term].noise = Unoise(n_min=-0.01, n_max=0.01)  # was 0.15
    actor["joint_pos"].noise = Unoise(n_min=-0.001, n_max=0.001)  # was 0.05
    actor["joint_vel"].noise = Unoise(n_min=-0.25, n_max=0.25)  # was 2.0

    # IMU mounting error: a per-env constant rotation of the IMU-derived obs. The
    # actor only; the critic keeps the true values.
    if imu_misalignment_deg is not None:
        ang_vel = actor["base_ang_vel"]
        ang_vel.func = base_ang_vel_imu_misaligned
        ang_vel.params = {"max_angle_deg": imu_misalignment_deg}
        if gravity_term == "projected_gravity":
            gravity = actor[gravity_term]
            gravity.func = projected_gravity_imu_misaligned
            gravity.params = {"max_angle_deg": imu_misalignment_deg}

    # The Dynamixel firmware averages present_velocity over the previous position
    # samples, so what the policy reads is ~1 control period old. Also stops it
    # relying on instantaneous qdot feedback.
    actor["joint_vel"] = deepcopy(actor["joint_vel"])
    actor["joint_vel"].delay_min_lag = 1
    actor["joint_vel"].delay_max_lag = 1
    actor["joint_vel"].delay_update_period = 0

    # Leave passive_* joints (backlash, wheels) out of joint_pos/vel. Deepcopy per
    # group: actor and critic share the base template's objects, so the encoder
    # bias flag below would otherwise leak into the critic.
    passive_excluded = SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*",))
    for group in ("actor", "critic"):
        for name in ("joint_pos", "joint_vel"):
            terms = cfg.observations[group].terms
            terms[name] = deepcopy(terms[name])
            terms[name].params["asset_cfg"] = deepcopy(passive_excluded)

    # The base template samples a per-env encoder offset at startup
    # ("encoder_bias"), but joint_pos_rel ignores it unless biased=True.
    if encoder_bias_range is not None:
        cfg.events["encoder_bias"].params["bias_range"] = encoder_bias_range
        cfg.observations["actor"].terms["joint_pos"].params["biased"] = True
        cfg.observations["critic"].terms["joint_pos"].params["biased"] = False
    else:
        cfg.events.pop("encoder_bias", None)


def add_zero_command_slots(cfg: ManagerBasedRlEnvCfg) -> None:
    """Head (4) and body (6) command slots for tasks that do not use them."""
    for group in ("actor", "critic"):
        terms = cfg.observations[group].terms
        terms["head_command"] = ObservationTermCfg(func=zero_command_padding, params={"dim": 4})
        terms["body_command"] = ObservationTermCfg(func=zero_command_padding, params={"dim": 6})
