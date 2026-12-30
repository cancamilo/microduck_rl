"""Tunable numbers of the Swizzle task. Curricula are (iteration, value) stages."""

from dataclasses import dataclass

from mjlab_microduck.framework.task import TaskSettings

Range = tuple[float, float]
# Deltas from HOME: (neck_pitch, head_pitch, head_yaw, head_roll)
HeadRanges = tuple[Range, Range, Range, Range]

SMALL_HEAD_RANGES: HeadRanges = (
    (-0.05, 0.05),    # neck_pitch
    (-0.05, 0.05),    # head_pitch
    (-0.07, 0.07),    # head_yaw
    (-0.015, 0.015),  # head_roll (tighter — small mechanical range)
)


@dataclass(frozen=True)
class SwizzleSettings(TaskSettings):
    # ── Command ───────────────────────────────────────────────────────────────
    lin_vel_x_range: Range = (-0.6, 0.6)  # cmd_x < 0 means GO BACKWARD
    # cmd[2] = heading error clip. Reduced ±1.0 -> ±0.5: bounds the OBSERVED heading
    # error, so the turn-correction rate is gentler (a ±1.0-trained policy turned too
    # violently — had to run --max-angular-vel 0.3 to tame it). It can still reach any
    # heading (the error just saturates at 0.5), so it turns fully but smoothly, and
    # the heading_tracking weight stays 3.0 so it still follows direction well.
    heading_error_range: Range = (-0.5, 0.5)

    # ── Heading curriculum: straight first, then follow a direction ───────────
    heading_hold_stages: tuple[tuple[int, float], ...] = (
        (0, 1.0),     # must match heading_hold's initial weight
        (1000, 1.0),  # hold straight while the swizzle solidifies
        (1750, 0.5),
        (2500, 0.0),
    )
    heading_tracking_stages: tuple[tuple[int, float], ...] = (
        (0, 0.0),
        (1000, 0.0),  # straight-only until here
        (1750, 1.5),
        (2500, 3.0),
    )

    # ── Head pose (Y button) ──────────────────────────────────────────────────
    head_pose_initial_ranges: HeadRanges = SMALL_HEAD_RANGES
    head_pose_resample_s: Range = (2.0, 5.0)
    # head_pose_tracking ramps 0 -> 4.0, staying 0 until ~1500 it. (swizzle solid),
    # so head control is added on top of a stable swizzle.
    head_pose_tracking_stages: tuple[tuple[int, float], ...] = (
        (0, 0.0),     # must match initial weight
        (1500, 0.0),  # head off while swizzle solidifies
        (2250, 2.0),
        (3000, 4.0),
    )
    # Head-command range widens over the SAME window (tiny until 1500, full by 3000),
    # so the commanded head barely moves early and reaches full range once the policy
    # can handle it.
    head_pose_range_stages: tuple[tuple[int, HeadRanges], ...] = (
        (0, SMALL_HEAD_RANGES),
        (1500, SMALL_HEAD_RANGES),
        (2250, ((-0.55, 0.55), (-0.55, 0.55), (-0.70, 0.70), (-0.15, 0.15))),
        (3000, ((-1.10, 1.10), (-1.10, 1.10), (-1.40, 1.40), (-0.31, 0.31))),
    )
