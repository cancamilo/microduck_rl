"""The StandUp training schedule. Steps are env steps: iteration × 24."""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg

from mjlab_microduck.framework.features.domain_randomization import (
    add_com_range_curriculum,
    add_head_com_range_curriculum,
)
from mjlab_microduck.mdp.curriculums.commands import pose_command_range_curriculum
from mjlab_microduck.mdp.curriculums.events import event_param_curriculum, push_curriculum
from mjlab_microduck.mdp.curriculums.general import reward_weight
from mjlab_microduck.tasks.standup.settings import StandUpSettings


def add_standup_curriculum(cfg: ManagerBasedRlEnvCfg, s: StandUpSettings, rough: bool) -> None:
    if not rough:
        del cfg.curriculum["terrain_levels"]
    del cfg.curriculum["command_vel"]

    _add_spawn_and_command_curricula(cfg)
    _add_robustness_curricula(cfg, s)
    _add_smoothness_curricula(cfg)
    if s.enable_body_control:
        _add_body_control_curricula(cfg, s)
        _add_conflict_relax_curricula(cfg)


def _weight_curriculum(reward_name: str, weight_stages: list[dict]) -> CurriculumTermCfg:
    return CurriculumTermCfg(func=reward_weight, params={"reward_name": reward_name, "weight_stages": weight_stages})


def _add_spawn_and_command_curricula(cfg: ManagerBasedRlEnvCfg) -> None:
    # Init-pose curriculum: ramp the set_ground_state mix from EASY → HARD instead
    # of a flat 25/25/25/25 from step 0. With the flat split the policy optimized
    # the easy majority (hold-stand + sit-rise) and left the hard poses under-
    # trained — front only partially rose and face-up (back) froze into "do
    # nothing". This introduces standing/sitting first, then face-down, then
    # face-up last, and biases toward the hard poses late so they get the most
    # practice. (event_param_curriculum shallow-merges these keys into the live
    # set_ground_state event; the z-ranges / joint overrides are left untouched.)
    cfg.curriculum["ground_state_mix"] = CurriculumTermCfg(
        func=event_param_curriculum,
        params={
            "event_name": "set_ground_state",
            "param_stages": [
                # step,          standing, sitting, face_down(front), face_up(back)
                {"step": 0,          "params": {"standing_prob": 0.40, "sitting_prob": 0.40, "face_down_prob": 0.20, "face_up_prob": 0.00}},
                {"step": 600 * 24,   "params": {"standing_prob": 0.25, "sitting_prob": 0.30, "face_down_prob": 0.35, "face_up_prob": 0.10}},
                {"step": 1500 * 24,  "params": {"standing_prob": 0.20, "sitting_prob": 0.25, "face_down_prob": 0.30, "face_up_prob": 0.25}},
                {"step": 2500 * 24,  "params": {"standing_prob": 0.15, "sitting_prob": 0.20, "face_down_prob": 0.30, "face_up_prob": 0.35}},
            ],
        },
    )

    # Head pose command range curriculum — same per-joint widening as the velocity
    # env (5% → 100% of each joint's reachable delta from HOME over ~2000 iters).
    cfg.curriculum["head_pose_range"] = CurriculumTermCfg(
        func=pose_command_range_curriculum,
        params={
            "command_name": "head_pose",
            "range_stages": [
                {"step": 0,         "ranges": ((-0.05, 0.05),  (-0.05, 0.05),  (-0.07, 0.07),  (-0.015, 0.015))},
                {"step": 500 * 24,  "ranges": ((-0.17, 0.17),  (-0.17, 0.17),  (-0.21, 0.21),  (-0.047, 0.047))},
                {"step": 1000 * 24, "ranges": ((-0.39, 0.39),  (-0.39, 0.39),  (-0.49, 0.49),  (-0.11, 0.11))},
                {"step": 1500 * 24, "ranges": ((-0.72, 0.72),  (-0.72, 0.72),  (-0.91, 0.91),  (-0.20, 0.20))},
                {"step": 2000 * 24, "ranges": ((-1.10, 1.10),  (-1.10, 1.10),  (-1.40, 1.40),  (-0.31, 0.31))},
            ],
        },
    )

    # NOTE: the earlier head_pose_std / head_pose_weight curricula (band-aids for
    # the head-droop) were removed — the droop was a backward-CoM balance crutch,
    # fixed at the source by the STAND2 forward-shifted standing pose. head_pose
    # tracking stays at its baseline (weight 3.0, std 0.5) + head_pose_range.


def _add_robustness_curricula(cfg: ManagerBasedRlEnvCfg, s: StandUpSettings) -> None:
    # CoM-randomization range curricula — match velocity (ramp 0.003 → 0.015 trunk,
    # 0.003 → 0.01 head over the first ~1500 / ~1000 iters). Trunk capped at
    # ±15 mm per velocity's 2026-07 audit: beyond that the randomized CoM can
    # leave the foot support polygon entirely, which trains hyper-reactive
    # correction. (The old 0.02 final stage here exceeded that cap.)
    if s.com_range is not None:
        add_com_range_curriculum(cfg, (0.003, 0.005, 0.01, 0.015))

    if s.head_com_range is not None:
        add_head_com_range_curriculum(cfg)

    if s.push_range is not None:
        cfg.curriculum["push_magnitude"] = CurriculumTermCfg(
            func=push_curriculum,
            params={
                "event_name": "push_robot",
                "push_stages": [
                    {"step": 0,         "velocity_range": {"x": (0.0, 0.0),    "y": (0.0, 0.0)}},
                    {"step": 500 * 24,  "velocity_range": {"x": (-0.08, 0.08), "y": (-0.08, 0.08)}},
                    {"step": 1000 * 24, "velocity_range": {"x": s.push_range, "y": s.push_range}},
                ],
            },
        )


def _add_smoothness_curricula(cfg: ManagerBasedRlEnvCfg) -> None:
    # action_rate curriculum — velocity's exact ramp (-0.1 → -1.0 by iter 1500).
    # Gentler early stages than the old -0.4/-0.8/-1.0-by-500 ramp: the rise
    # skill gets discovered under light smoothing, then damping tightens.
    # (Old note, still relevant: a -1.2 end once blocked back-recovery; -1.0 is
    # the ceiling. With the ÷4 task scale this -1.0 now actually bites.)
    cfg.curriculum["action_rate_weight"] = _weight_curriculum(
        "action_rate_l2",
        [
            {"step": 0,          "weight": -0.1},
            {"step": 500 * 24,   "weight": -0.2},
            {"step": 750 * 24,   "weight": -0.4},
            {"step": 1000 * 24,  "weight": -0.6},
            {"step": 1250 * 24,  "weight": -0.8},
            {"step": 1500 * 24,  "weight": -1.0},
        ],
    )

    # Smoothness-polish curricula — introduce the anti-violence terms only
    # AFTER the recovery skills exist. ground_state_mix finishes ramping the
    # hard poses at iter 2500; from 3000 on, prone resets keep exercising the
    # learned flips while these penalties fine-tune their execution (brake at
    # arrival, less jitter). Two runs proved the same weights active from
    # step 0 prevent the flips from ever being DISCOVERED (attempt-tax on
    # exploration). If recovery degrades after 3000, soften the last stage,
    # do NOT move the introduction earlier.
    cfg.curriculum["arrival_damping_weight"] = _weight_curriculum(
        "arrival_damping",
        [
            {"step": 0,          "weight": 0.0},
            {"step": 3000 * 24,  "weight": -0.025},
            {"step": 4000 * 24,  "weight": -0.05},
        ],
    )
    # head_pose_bias: same introduction timing as arrival_damping (see its
    # comment — timing, not magnitude, is what protects recovery discovery).
    # Dosage: standup runs head_pose_tracking at 0.75 vs velocity's 2.0 (task
    # weights ÷4 rebalance), so the bias lands at 1.5 vs velocity's 3.0. At
    # 1.5 a 15° standing droop costs 0.39/step, 5° costs 0.13/step. If the
    # standing head is still down after a run, raise the last stage — do NOT
    # move the introduction earlier.
    cfg.curriculum["head_pose_bias_weight"] = _weight_curriculum(
        "head_pose_bias",
        [
            {"step": 0,          "weight": 0.0},
            {"step": 3000 * 24,  "weight": 0.5},
            {"step": 4000 * 24,  "weight": 1.5},
        ],
    )
    cfg.curriculum["torque_rate_weight"] = _weight_curriculum(
        "joint_torque_rate_l2",
        [
            {"step": 0,          "weight": 0.0},
            {"step": 3000 * 24,  "weight": -1e-3},
        ],
    )


def _add_body_control_curricula(cfg: ManagerBasedRlEnvCfg, s: StandUpSettings) -> None:
    # Tracking weight ramps in at 2500 — exactly when ground_state_mix reaches
    # its final (hardest) mix, so the recovery-discovery phase trains without
    # any body-command pressure. Final weight 4.0: at full command the fixed-
    # stand terms oppose tracking by ~2/step AFTER the relax stages, and
    # tracking's marginal gain is ~0.65/step per unit weight → 4.0 wins with
    # margin. (Without the relax stages the opposition is ~4.3/step and even
    # the old design's weight 5 loses — the phase-2 lesson.)
    cfg.curriculum["body_pose_tracking_weight"] = _weight_curriculum(
        "body_pose_tracking",
        [
            {"step": 0,          "weight": 0.0},
            {"step": 2500 * 24,  "weight": 1.5},
            {"step": 3000 * 24,  "weight": 3.0},
            {"step": 4000 * 24,  "weight": 4.0},
        ],
    )

    # Command range widening, synced to the weight ramp. x/y/yaw stay at their
    # alive ranges (untracked); only z/roll/pitch widen. z asymmetric — see the
    # body_cmd settings.
    alive_xy = (-s.body_cmd_alive_xy, s.body_cmd_alive_xy)
    alive_ang = (-s.body_cmd_alive_angle, s.body_cmd_alive_angle)
    max_angle = s.body_cmd_max_angle
    cfg.curriculum["body_pose_range"] = CurriculumTermCfg(
        func=pose_command_range_curriculum,
        params={
            "command_name": "body_pose",
            "range_stages": [
                # ranges = (x, y, z, roll, pitch, yaw)
                {"step": 0, "ranges": (
                    alive_xy, alive_xy, (-0.005, 0.005),
                    alive_ang, alive_ang, alive_ang,
                )},
                {"step": 2500 * 24, "ranges": (
                    alive_xy, alive_xy, (-0.010, 0.005),
                    (-math.radians(8), math.radians(8)),
                    (-math.radians(8), math.radians(8)),
                    alive_ang,
                )},
                {"step": 3000 * 24, "ranges": (
                    alive_xy, alive_xy, (-0.018, 0.008),
                    (-math.radians(12), math.radians(12)),
                    (-math.radians(12), math.radians(12)),
                    alive_ang,
                )},
                {"step": 4000 * 24, "ranges": (
                    alive_xy, alive_xy,
                    (-s.body_cmd_max_z_down, s.body_cmd_max_z_up),
                    (-max_angle, max_angle),
                    (-max_angle, max_angle),
                    alive_ang,
                )},
            ],
        },
    )


def _add_conflict_relax_curricula(cfg: ManagerBasedRlEnvCfg) -> None:
    # Conflict relax — the standup phase-2 lesson applied to THIS reward set:
    # the sharp fixed-stand attractors directly out-bid commanded deviations
    # (at Δz=−2cm/15° tilt: height_stand_sharp −0.83, upright_sharp −0.79,
    # standing_composite −1.9 per step). Their bootstrap/polish job is done by
    # 3000; body_pose_tracking at cmd=0 (30% of resamples) takes over the
    # "sharp peak at nominal stand" role with even tighter stds. The broad
    # bootstrap layers (height_stand, upright_linear, height_stand_l1,
    # pose_stand_*) are left untouched — they're what recovery leans on, and
    # their opposition at full command is mild (~0.9/step total). Standing-
    # attractor mass is roughly conserved: 6.25 before → 2.2 + tracking 4.0.
    cfg.curriculum["height_stand_sharp_weight"] = _weight_curriculum(
        "height_stand_sharp",
        [
            {"step": 0,          "weight": 1.0},
            {"step": 3000 * 24,  "weight": 0.5},
            {"step": 4000 * 24,  "weight": 0.2},
        ],
    )
    cfg.curriculum["upright_sharp_weight"] = _weight_curriculum(
        "upright_sharp",
        [
            {"step": 0,          "weight": 1.5},
            {"step": 3000 * 24,  "weight": 1.0},
            {"step": 4000 * 24,  "weight": 0.5},
        ],
    )
    cfg.curriculum["standing_composite_weight"] = _weight_curriculum(
        "standing_composite",
        [
            {"step": 0,          "weight": 3.75},
            {"step": 3000 * 24,  "weight": 2.5},
            {"step": 4000 * 24,  "weight": 1.5},
        ],
    )
