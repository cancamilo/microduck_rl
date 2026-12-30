"""The SitStand training schedule. Steps are env steps: iteration × 24."""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg

from mjlab_microduck.framework.features.domain_randomization import (
    add_com_range_curriculum,
    add_head_com_range_curriculum,
)
from mjlab_microduck.framework.features.pose_commands import HEAD_YAW_CMD_MAX
from mjlab_microduck.mdp.curriculums.commands import pose_command_range_curriculum
from mjlab_microduck.mdp.curriculums.events import event_param_curriculum, push_curriculum
from mjlab_microduck.mdp.curriculums.general import reward_weight
from mjlab_microduck.tasks.sitstand.settings import SitStandSettings


def add_sitstand_curriculum(cfg: ManagerBasedRlEnvCfg, s: SitStandSettings, rough: bool) -> None:
    if not rough:
        del cfg.curriculum["terrain_levels"]
    del cfg.curriculum["command_vel"]

    _add_head_range_curriculum(cfg)
    _add_robustness_curricula(cfg, s)
    _add_gentleness_curricula(cfg)
    if s.enable_seated_fallback_hardening:
        _add_seated_fallback_curricula(cfg)
    # Torque-rate anti-jitter — phased in once both transition motions exist.
    cfg.curriculum["torque_rate_weight"] = _weight_curriculum(
        "joint_torque_rate_l2",
        [
            {"step": 0,          "weight": 0.0},
            {"step": 750 * 24,   "weight": -5e-4},
            {"step": 1250 * 24,  "weight": -1e-3},
        ],
    )


def _weight_curriculum(reward_name: str, weight_stages: list[dict]) -> CurriculumTermCfg:
    return CurriculumTermCfg(func=reward_weight, params={"reward_name": reward_name, "weight_stages": weight_stages})


def _add_head_range_curriculum(cfg: ManagerBasedRlEnvCfg) -> None:
    # Head pose command range curriculum — same per-joint widening as the
    # velocity/standup envs (5% → 100% of each joint's reachable delta).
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
                # 2026-12 (SS-1): head yaw over the joint's full ±170° (HEAD_YAW_CMD_MAX, as
                # velstand), widened in two steps after the deployed policy's 2250 resume point.
                {"step": 2400 * 24, "ranges": ((-1.10, 1.10),  (-1.10, 1.10),  (-2.20, 2.20),  (-0.31, 0.31))},
                {"step": 2700 * 24, "ranges": ((-1.10, 1.10),  (-1.10, 1.10),  (-HEAD_YAW_CMD_MAX, HEAD_YAW_CMD_MAX),  (-0.31, 0.31))},
            ],
        },
    )


def _add_robustness_curricula(cfg: ManagerBasedRlEnvCfg, s: SitStandSettings) -> None:
    # CoM-randomization range curricula — match velocity (trunk capped at ±15 mm,
    # head at ±10 mm, per the 2026-07 audit).
    if s.com_range is not None:
        add_com_range_curriculum(cfg, (0.003, 0.005, 0.01, 0.015))

    if s.head_com_range is not None:
        add_head_com_range_curriculum(cfg)

    # Push curriculum — delayed significantly (sit env lesson): a push
    # mid-transition tips the robot into configurations it can't recover from
    # before the motions have consolidated; early pushes made the sit policy
    # unlearn sitting and converge to "just stand doing nothing".
    if s.push_range is not None:
        cfg.curriculum["push_magnitude"] = CurriculumTermCfg(
            func=push_curriculum,
            params={
                "event_name": "push_robot",
                "push_stages": [
                    {"step": 0,         "velocity_range": {"x": (0.0, 0.0),    "y": (0.0, 0.0)}},
                    {"step": 1000 * 24, "velocity_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05)}},
                    {"step": 1500 * 24, "velocity_range": {"x": (-0.10, 0.10), "y": (-0.10, 0.10)}},
                    {"step": 2000 * 24, "velocity_range": {"x": (-0.20, 0.20), "y": (-0.20, 0.20)}},
                    {"step": 2500 * 24, "velocity_range": {"x": s.push_range, "y": s.push_range}},
                ],
            },
        )


def _add_gentleness_curricula(cfg: ManagerBasedRlEnvCfg) -> None:
    # action_rate curriculum — velocity's exact ramp (-0.1 → -1.0 by iter 1500).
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

    # Descent-speed cap tightening: discover the sit under magnitude 10
    # (crash-sit already net-negative), then tighten to 20. POSITIVE weights —
    # the function is self-negating (see the sign-convention warning at the
    # reward definitions).
    cfg.curriculum["descent_speed_weight"] = _weight_curriculum(
        "descent_speed",
        [
            {"step": 0,          "weight": 10.0},
            {"step": 500 * 24,   "weight": 20.0},
        ],
    )

    # Rise-speed cap — introduced only AFTER the rise motion exists (the
    # standup attempt-tax lesson: any motion-tax during discovery makes
    # exploratory attempts net-negative and the skill is never found).
    # Pushed 750/1250 → 1500/2500: the rise needs a brief dynamic burst to
    # rock over the heels (vz > 0.08 for a few steps), and the first
    # sign-fixed run stalled in a head-down forward fold — a half-finished
    # rise — consistent with the cap taxing the final weight shift while it
    # was still being consolidated. Sit-direction gentleness doesn't depend
    # on this cap (descent_speed covers it), so late is cheap. If the rise
    # degrades when this kicks in, soften the final stage — never earlier.
    cfg.curriculum["rise_speed_weight"] = _weight_curriculum(
        "rise_speed",
        [
            {"step": 0,          "weight": 0.0},
            {"step": 1500 * 24,  "weight": 5.0},
            {"step": 2500 * 24,  "weight": 10.0},
        ],
    )


def _add_seated_fallback_curricula(cfg: ManagerBasedRlEnvCfg) -> None:
    # Seated fall-back hardening ramps — after the sit/rise exist (the
    # sitstand recipe has both by ~1250) and alongside the head range
    # reaching its full width (2000). Tip kicks ramp from "mostly catchable"
    # (≤ 3 rad/s) to "flops onto the back" (4 rad/s) so the policy learns
    # the catch first, then the recovery. If a seated metric steps DOWN at
    # these boundaries, stretch them — never earlier.
    cfg.curriculum["seated_head_jerk_prob"] = CurriculumTermCfg(
        func=event_param_curriculum,
        params={
            "event_name": "seated_head_jerk",
            "param_stages": [
                {"step": 0,         "params": {"prob": 0.0}},
                {"step": 1500 * 24, "params": {"prob": 0.2}},
                {"step": 2000 * 24, "params": {"prob": 0.4}},
            ],
        },
    )
    cfg.curriculum["seated_tip_range"] = CurriculumTermCfg(
        func=event_param_curriculum,
        params={
            "event_name": "seated_tip",
            "param_stages": [
                {"step": 0,         "params": {"ang_vel_range": (0.0, 0.0)}},
                {"step": 1500 * 24, "params": {"ang_vel_range": (1.0, 2.5)}},
                {"step": 2000 * 24, "params": {"ang_vel_range": (1.5, 3.25)}},
                {"step": 2500 * 24, "params": {"ang_vel_range": (2.0, 4.0)}},
            ],
        },
    )
