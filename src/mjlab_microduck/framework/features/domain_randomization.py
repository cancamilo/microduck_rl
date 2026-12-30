"""Sim2real domain randomization, one function per randomized quantity.

Events read the compile-time default at each reset (mjlab 1.3.0 `dr.*` ops), so
nothing accumulates across episodes.
"""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers import CurriculumTermCfg, EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp

from mjlab_microduck.framework.training import NUM_STEPS_PER_ENV
from mjlab_microduck.mdp.curriculums.events import com_range_curriculum
from mjlab_microduck.mdp.events.domain_randomization import randomize_bam_friction, randomize_delayed_actuator_gains

# The head assembly (cable_guide → neck_pitch → yaw_bearing_surface →
# bottom_head_shell → jaw). 2026-12 model names (2026-09 name in brackets):
# cable_guide [neck], yaw_bearing_surface [yaw_roll_motion], bottom_head_shell
# [jaw_soft], jaw (new body: the mouth, was merged into jaw_soft), yaw2roll_2
# [bearing_roll]. NOTE: yaw2roll_2 is NOT a head body — it is the right-hip-yaw
# link (child of trunk_base); it has always been listed here by mistake (as
# bearing_roll) and is kept only to preserve the DR.
HEAD_BODY_NAMES = (
    "cable_guide",
    "neck_pitch",
    "yaw_bearing_surface",
    "bottom_head_shell",
    "jaw",
    "yaw2roll_2",
)


def _com_range_curriculum_term(event_name: str, ranges: tuple[float, ...]) -> CurriculumTermCfg:
    stages = [{"step": i * 500 * NUM_STEPS_PER_ENV, "range": offset} for i, offset in enumerate(ranges)]
    return CurriculumTermCfg(func=com_range_curriculum, params={"event_name": event_name, "range_stages": stages})


def add_com_range_curriculum(cfg: ManagerBasedRlEnvCfg, ranges: tuple[float, ...]) -> None:
    """Widen the trunk CoM offset (m), one stage every 500 iterations."""
    cfg.curriculum["com_range"] = _com_range_curriculum_term("randomize_com", ranges)


def add_head_com_range_curriculum(cfg: ManagerBasedRlEnvCfg) -> None:
    """Widen the head CoM offset to ±10 mm over 1000 iterations.

    Capped there (2026-07 audit): the head is a large lever arm.
    """
    cfg.curriculum["head_com_range"] = _com_range_curriculum_term("randomize_head_com", (0.003, 0.005, 0.01))


def _com_offset_event(body_names: tuple[str, ...], offset: float) -> EventTermCfg:
    return EventTermCfg(
        func=dr.body_ipos,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=body_names),
            "operation": "add",
            "ranges": (-offset, offset),
        },
    )


def add_com_randomization(cfg: ManagerBasedRlEnvCfg, offset: float) -> None:
    """Shift the trunk CoM by up to ±offset (m) per episode."""
    cfg.events["randomize_com"] = _com_offset_event(("trunk_base",), offset)


def add_head_com_randomization(cfg: ManagerBasedRlEnvCfg, offset: float) -> None:
    """Shift every head body's CoM by up to ±offset (m) per episode."""
    cfg.events["randomize_head_com"] = _com_offset_event(HEAD_BODY_NAMES, offset)


def add_mass_inertia_randomization(cfg: ManagerBasedRlEnvCfg, scale_range: tuple[float, float]) -> None:
    """Scale trunk mass AND inertia together, once per env (startup).

    pseudo_inertia scales both by e^(2*alpha) with the CoM unchanged, so it does
    not fight the CoM randomization. Replaces a custom version that was a silent
    no-op under mjlab 1.3.0.
    """
    low, high = scale_range
    cfg.events["randomize_mass_inertia"] = EventTermCfg(
        func=dr.pseudo_inertia,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
            "alpha_range": (math.log(low) / 2.0, math.log(high) / 2.0),
        },
    )


def add_joint_friction_randomization(cfg: ManagerBasedRlEnvCfg, scale_range: tuple[float, float]) -> None:
    """Scale BAM's friction budget (Coulomb + Stribeck + load) per env.

    MuJoCo's dof_frictionloss is zeroed under BAM, so the stock dr op would be a
    no-op; this goes through FrictionDRBamActuator.friction_scale.
    """
    cfg.events["randomize_joint_friction"] = EventTermCfg(
        func=randomize_bam_friction,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "scale_range": scale_range,
        },
    )


def add_armature_randomization(
    cfg: ManagerBasedRlEnvCfg,
    scale_range: tuple[float, float],
    joint_names: tuple[str, ...] = (r".*",),
) -> None:
    """Scale the reflected rotor inertia (affects BAM, which sets dof_armature)."""
    cfg.events["randomize_armature"] = EventTermCfg(
        func=dr.joint_armature,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=joint_names),
            "operation": "scale",
            "ranges": scale_range,
        },
    )


def add_motor_gain_randomization(
    cfg: ManagerBasedRlEnvCfg,
    kp_range: tuple[float, float] | None,
    kd_range: tuple[float, float] | None,
) -> None:
    """Scale the actuator gains; None leaves that gain alone, both None adds nothing."""
    if kp_range is None and kd_range is None:
        return
    cfg.events["randomize_motor_gains"] = EventTermCfg(
        func=randomize_delayed_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "operation": "scale",
            "kp_range": kp_range or (1.0, 1.0),
            "kd_range": kd_range or (1.0, 1.0),
        },
    )


def add_velocity_pushes(
    cfg: ManagerBasedRlEnvCfg,
    interval_s: tuple[float, float],
    velocity_range: tuple[float, float],
) -> None:
    """Kick the base velocity (x and y, m/s) every `interval_s` seconds."""
    cfg.events["push_robot"] = EventTermCfg(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=interval_s,
        params={
            "velocity_range": {"x": velocity_range, "y": velocity_range},
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )


def add_wheel_friction_randomization(cfg: ManagerBasedRlEnvCfg, wheel_joints: str) -> None:
    """Passive wheel bearing drag: starts at 0, ramped by wheel_friction_curriculum."""
    cfg.events["randomize_wheel_friction"] = EventTermCfg(
        func=dr.dof_frictionloss,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=(wheel_joints,)),
            "operation": "abs",
            "ranges": (0.000, 0.000),
        },
    )
