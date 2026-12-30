"""The SitStand reward set: posture-conditioned single-target stack.

Every task term reads the commanded posture and selects its target (SIT
keyframe + sit_z vs HOME + stand_z) per env. Weights mirror the sit env's
proven stack (positive task mass ≈ velocity scale, so the shared sim2real
regularisers act at the same RELATIVE strength — the standup transfer lesson).

NOTE: no head-ground contact penalty here (unlike the sit env). Using the head
as a third support point during transitions is explicitly allowed — the
plank-as-terminal-rest exploit is anti-selected by posture_composite +
posture_stillness instead (both ≈0 at plank tilt/height).
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp

from mjlab_microduck.core import layout
from mjlab_microduck.framework.features.sensors import self_collision_sensor
from mjlab_microduck.mdp.rewards.command_tracking import head_pose_tracking
from mjlab_microduck.mdp.rewards.posture import (
    body_upright_linear,
    trunk_downward_velocity_penalty,
    trunk_upward_velocity_penalty,
    trunk_vertical_accel_penalty,
    upright_while_tall,
)
from mjlab_microduck.mdp.rewards.regularization import joint_torque_rate_l2
from mjlab_microduck.tasks.sitstand.rewards import (
    neck_torque_when_tilted,
    posture_composite,
    posture_height_gaussian,
    posture_height_l1,
    posture_pose_l1,
    posture_pose_match,
    posture_rise_bootstrap,
    posture_stillness,
)
from mjlab_microduck.tasks.sitstand.settings import SitStandSettings

LEG_JOINTS = list(layout.LEGS)  # servo view, layout.py

WALKING_REWARDS = (
    "track_linear_velocity",
    "track_angular_velocity",
    "air_time",
    "foot_clearance",
    "foot_swing_height",
    "foot_slip",
    "pose",
)


def _trunk() -> SceneEntityCfg:
    return SceneEntityCfg("robot", body_names=("trunk_base",))


def add_sitstand_rewards(cfg: ManagerBasedRlEnvCfg, s: SitStandSettings) -> None:
    for name in WALKING_REWARDS:
        cfg.rewards.pop(name, None)

    _add_pose_rewards(cfg, s)
    _add_height_rewards(cfg, s)
    _add_gentleness_rewards(cfg, s)
    _add_upright_rewards(cfg, s)
    _add_goal_rewards(cfg, s)
    _add_regularizers(cfg, s)

    # Drop the base "upright" Gaussian — replaced by the two-layer upright above.
    cfg.rewards.pop("upright", None)

    # head_yaw is commanded over its full ±170°: keep it out of dof_pos_limits, whose soft
    # limit (0.9 × range = 153°) would tax the very commands the range asks for (as velstand).
    cfg.rewards["dof_pos_limits"].params["asset_cfg"] = SceneEntityCfg(
        "robot", joint_names=(r"^(?!passive_|head_yaw$).*",)
    )


def _add_pose_rewards(cfg: ManagerBasedRlEnvCfg, s: SitStandSettings) -> None:
    # Pose target — legs only (head is command-steered). Generous std keeps
    # gradient alive from either end (~1.35 rad knee delta).
    cfg.rewards["posture_pose_legs"] = RewardTermCfg(
        func=posture_pose_match,
        weight=4.0,
        params={
            "command_name": "twist",
            "std": 0.5,
            "joint_indices": LEG_JOINTS,
            "sit_overrides": s.sitting_target_overrides,
            # SS-2: one Gaussian on the MSE (per-joint mean paid standing legs
            # 0.60 of the sit score — the "refuse to sit" basin, see mdp).
            "reduce": "rms",
        },
    )

    # Head pose tracking (commandable head control, like velocity/standup) —
    # active in BOTH postures. Weight kept light so a transient head-assist
    # during a transition only pays a small tracking cost.
    cfg.rewards["head_pose_tracking"] = RewardTermCfg(
        func=head_pose_tracking,
        weight=0.75,
        params={"command_name": "head_pose", "std": 0.5},
    )

    # L1 bootstrap — constant gradient toward the commanded pose.
    cfg.rewards["posture_pose_l1"] = RewardTermCfg(
        func=posture_pose_l1,
        weight=1.0,
        params={
            "command_name": "twist",
            "joint_indices": LEG_JOINTS,
            "sit_overrides": s.sitting_target_overrides,
        },
    )


def _add_height_rewards(cfg: ManagerBasedRlEnvCfg, s: SitStandSettings) -> None:
    # Trunk height — two-layer Gaussian (standup recipe: wide layer for the
    # bootstrap pull across the 55 mm travel, sharp layer so the final cm has
    # real gradient instead of a saturated plateau) + L1 transition driver.
    cfg.rewards["posture_height"] = RewardTermCfg(
        func=posture_height_gaussian,
        weight=1.0,
        params={
            "command_name": "twist",
            "sit_z": s.sit_z,
            "stand_z": s.stand_z,
            "std": 0.04,
        },
    )
    cfg.rewards["posture_height_sharp"] = RewardTermCfg(
        func=posture_height_gaussian,
        weight=1.0,
        params={
            "command_name": "twist",
            "sit_z": s.sit_z,
            "stand_z": s.stand_z,
            "std": 0.015,
        },
    )
    # L1 weight 6.0: between sit's 5.0 and standup's 7.5 — resting in the
    # WRONG posture must be clearly net-negative in both directions (staying
    # seated under a stand command was the standup env's stall mode at low L1).
    cfg.rewards["posture_height_l1"] = RewardTermCfg(
        func=posture_height_l1,
        weight=6.0,
        params={
            "command_name": "twist",
            "sit_z": s.sit_z,
            "stand_z": s.stand_z,
        },
    )

    # Rise bootstrap — pays for upward motion itself when STAND is commanded
    # and the trunk is below 0.125 (just ABOVE the target so the final cm
    # still pays). Destination-only rewards have zero gradient at zero motion;
    # without this the standup env parked seated. Zero under a SIT command.
    cfg.rewards["rise_bootstrap"] = RewardTermCfg(
        func=posture_rise_bootstrap,
        weight=0.75,
        params={
            "command_name": "twist",
            "max_height": 0.125,
            "max_vz": s.max_rise_speed,  # explosive launch can't out-earn a gentle rise
        },
    )


def _add_gentleness_rewards(cfg: ManagerBasedRlEnvCfg, s: SitStandSettings) -> None:
    # ── Gentleness (the point of this env) — three complementary signals ─────
    #  - ``descent_speed``: per-step penalty on downward vz beyond 0.05 m/s.
    #    THE anti-brutality term for the sit: a fast drop pays on every step
    #    of the fall so it can't be amortised. -10 from step 0 (sit lesson:
    #    at -5 a crash-sit was net-positive), tightened to -20 by curriculum.
    #  - ``rise_speed``: the mirror cap for the stand-up (0.08 m/s). Starts at
    #    weight 0 and is introduced at iter 750 by curriculum — the standup
    #    lesson: a motion-tax active while the skill is being DISCOVERED makes
    #    exploratory attempts net-negative and the skill is never found. The
    #    sit-keyframe start is easy (no prone flips), so 750 is late enough.
    #  - ``gentle_motion``: |a_z| shock penalty, both directions, always on.
    #
    # ⚠️ POSITIVE weights, deliberately: these three functions ALREADY return
    # negative values (-clamp(...), -|a_z|), same convention as the *_l1_penalty
    # helpers (used with +1/+6 here). Run 7ev90yd9 (2026-08-12) had them at
    # negative weights — the double negative made them REWARDS for violence
    # (wandb: Episode_Reward/descent_speed +4.6, rise_speed +2.1, gentle_motion
    # +0.57, the three biggest positive terms) and trained a butt-hopping,
    # crash-sitting policy. Same bug class roller_standup found in gentle_rise.
    # After any reward change, check wandb Episode_Reward/<penalty> stays ≤ 0.
    cfg.rewards["descent_speed"] = RewardTermCfg(
        func=trunk_downward_velocity_penalty,
        weight=10.0,
        params={
            "max_down_vel": s.max_descent_speed,
            "asset_cfg": _trunk(),
        },
    )
    cfg.rewards["rise_speed"] = RewardTermCfg(
        func=trunk_upward_velocity_penalty,
        weight=0.0,
        params={
            "max_up_vel": s.max_rise_speed,
            "asset_cfg": _trunk(),
        },
    )
    cfg.rewards["gentle_motion"] = RewardTermCfg(
        func=trunk_vertical_accel_penalty,
        weight=0.05,
        params={"asset_cfg": _trunk()},
    )


def _add_upright_rewards(cfg: ManagerBasedRlEnvCfg, s: SitStandSettings) -> None:
    # Two-layer upright pressure (sit env values — the anti-flop calibration):
    #  - always-on linear floor: holds the trunk vertical at BOTH rests; at 2.5
    #    "lie on your back" trails upright rest by ~4.5/step (sit run-2 fix).
    #  - height-gated booster: blocks the "tip backward while tall" descent
    #    exploit; during the rise it doubles as an arrival-uprightness pull.
    cfg.rewards["upright_linear"] = RewardTermCfg(
        func=body_upright_linear,
        weight=2.5,
        params={"asset_cfg": _trunk()},
    )
    cfg.rewards["upright_while_tall"] = RewardTermCfg(
        func=upright_while_tall,
        weight=1.5,
        params={
            "height_low": s.sit_upright_z,
            "height_high": s.stand_upright_z,
            "asset_cfg": _trunk(),
            # SS-2: × (1 - alpha) — tall pays only while STAND is commanded.
            "command_name": "twist",
        },
    )


def _add_goal_rewards(cfg: ManagerBasedRlEnvCfg, s: SitStandSettings) -> None:
    # Stillness at the commanded posture — "arrive, then rest QUIETLY, UPRIGHT"
    # as an explicit positive peak. The z gate is a band around the commanded
    # height (inactive during transitions); the tilt gate pays nothing for a
    # tilted rest (back/face/side flops earn zero — the sit run-2 exploit).
    cfg.rewards["posture_stillness"] = RewardTermCfg(
        func=posture_stillness,
        weight=2.0,
        params={
            "command_name": "twist",
            "sit_z": s.sit_z,
            "stand_z": s.stand_z,
            "band_full": 0.012,
            "band_zero": 0.03,
            "vel_std": 0.05,
            "tilt_full_deg": 25.0,
            "tilt_zero_deg": 60.0,
        },
    )

    # Multiplicative goal score vs the COMMANDED target — kills partial-sum
    # farming in both postures (plank, flop, lean, park-1cm-short). Broad stds
    # keep gradient visible far from the goal (standup's proven calibration).
    # head_std adds the neck/head-at-command factor: the first sign-fixed run
    # rested with the head DANGLING to the floor (trunk/legs/z all on target →
    # full composite, only the 0.75 tracking term lost, and the hanging head
    # adds passive stability). With the head factor, the goal state itself
    # requires the head up at its commanded pose; transient head assist
    # mid-transition stays free (composite ≈0 there anyway).
    cfg.rewards["posture_composite"] = RewardTermCfg(
        func=posture_composite,
        weight=3.0,
        params={
            "command_name": "twist",
            "sit_overrides": s.sitting_target_overrides,
            "joint_indices": LEG_JOINTS,
            "sit_z": s.sit_z,
            "stand_z": s.stand_z,
            "height_std": 0.03,
            "upright_std": 0.40,  # ≈ 23° effective — plank (~70°+) scores ~0
            "pose_std": 0.40,
            "head_std": 0.40,  # head fully dropped (~1.2 rad) → factor ~0.01
        },
    )


def _add_regularizers(cfg: ManagerBasedRlEnvCfg, s: SitStandSettings) -> None:
    # ── Sim2real regularisers — MATCHED to velocity ─────────────────────────
    # velocity's exact set and absolute weights:
    #   • action_rate_l2: -0.1 at stage 0, ramped -0.1 → -1.0 by iter 1500
    #   • body_ang_vel -0.05, angular_momentum -0.02
    #   • soft_landing dropped; joint_torques_l2 / neck_action_rate_l2 not added
    # Plus joint_torque_rate_l2 (anti-jitter), phased in once the transition
    # motions exist. Both caps + |a_z| already push toward slow-careful motion;
    # per the regularizer-type lesson these smoothness terms damp jitter
    # WITHOUT blocking a slow big motion, so heavier-than-velocity would also
    # be defensible — start at parity, tighten only if the real robot shakes.
    cfg.rewards["action_rate_l2"] = RewardTermCfg(func=mdp.action_rate_l2, weight=-0.1)
    cfg.rewards["joint_torque_rate_l2"] = RewardTermCfg(func=joint_torque_rate_l2, weight=0.0)

    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk_base",)
    cfg.rewards["body_ang_vel"].weight = -0.05  # velocity value
    cfg.rewards["angular_momentum"].weight = -0.02  # velocity value
    cfg.rewards.pop("soft_landing", None)  # velocity removes it

    # Neck strain while leaned BACK in the sit (the overload symptom). Cost
    # function (≥ 0) → negative weight. ≈ -1.1/step at overload torque
    # (0.15 Nm → (0.15/0.1)² = 2.25), zero when upright / standing / rising /
    # leaning forward, so it never taxes sit or rise discovery → on from 0.
    if s.enable_seated_fallback_hardening:
        cfg.rewards["neck_strain_leaned"] = RewardTermCfg(
            func=neck_torque_when_tilted,
            weight=-0.5,
            params={
                "command_name": "twist",
                "tilt_start_deg": 12.0,
                "tilt_full_deg": 25.0,
                "torque_scale": 0.1,
            },
        )

    cfg.rewards["self_collisions"] = RewardTermCfg(
        func=mdp.self_collision_cost,
        weight=-1.0,
        params={"sensor_name": self_collision_sensor().name},
    )
