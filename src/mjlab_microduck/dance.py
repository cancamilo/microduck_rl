"""Choreography of the dance: a knee bounce and a head bob on every beat.

Torch-free, so the CPU preview (scripts/dance_preview.py) and a future training
task can share it.
"""

from __future__ import annotations

import math

import numpy as np

from mjlab_microduck import layout

BPM = 90.0
KNEE_BEND = 0.5  # rad added to the knees at the bottom of the beat (~12 mm bounce)
HEAD_NOD = 0.3  # rad added to head_pitch at the bottom of the beat (looks down)


def beat_offsets(knee_bend: float = KNEE_BEND, head_nod: float = HEAD_NOD) -> np.ndarray:
    """Joint offsets from HOME at the bottom of the beat, in layout.JOINT_NAMES order."""
    offsets = {"head_pitch": head_nod}
    # Hip and ankle take half the knee bend each, which keeps the feet flat
    # under the body. The right leg's axes are mirrored.
    for side, sign in (("left", 1.0), ("right", -1.0)):
        offsets[f"{side}_hip_pitch"] = sign * knee_bend / 2
        offsets[f"{side}_knee"] = sign * knee_bend
        offsets[f"{side}_ankle"] = sign * knee_bend / 2
    return np.array([offsets.get(name, 0.0) for name in layout.JOINT_NAMES])


def beat_depth(phase: float) -> float:
    """0 on the beat's start (standing), 1 halfway through (bottom), smooth and looping."""
    return 0.5 - 0.5 * math.cos(2 * math.pi * phase)


def target_pose(phase: float, home: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Joint targets at `phase` (one cycle = one beat)."""
    return home + beat_depth(phase) * offsets
