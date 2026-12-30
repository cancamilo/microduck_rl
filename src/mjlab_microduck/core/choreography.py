"""Choreography of the dance: a knee bounce and head nod on every beat, plus a
side-to-side head tilt that takes two beats.

Torch-free, so the CPU preview (scripts/dance_preview.py) can share it with the
training reward (tasks/dance/rewards.py) and scripts/infer_policy.py.
"""

from __future__ import annotations

import math

import numpy as np

from mjlab_microduck.core import layout

BPM = 90.0
BEATS_PER_CYCLE = 2  # left tilt, then right tilt
KNEE_BEND = 1.0  # rad added to the knees at the bottom of the beat (~28 mm bounce)
HEAD_NOD = 0.5  # rad added to head_pitch at the bottom of the beat (looks down)
HEAD_TILT = 0.3  # rad of head_roll at each side of the tilt

LEG_JOINTS = tuple(f"{side}_{part}" for side in ("left", "right") for part in ("hip_pitch", "knee", "ankle"))
HEAD_JOINTS = ("head_pitch", "head_roll")


def cycle_period(bpm: float = BPM) -> float:
    """Seconds for one full loop of the choreography."""
    return BEATS_PER_CYCLE * 60.0 / bpm


def bounce_offsets(knee_bend: float = KNEE_BEND, head_nod: float = HEAD_NOD) -> np.ndarray:
    """Joint offsets from HOME at the bottom of the beat, in layout.JOINT_NAMES order."""
    offsets = {"head_pitch": head_nod}
    # Hip and ankle take half the knee bend each, which keeps the feet flat
    # under the body. The right leg's axes are mirrored.
    for side, sign in (("left", 1.0), ("right", -1.0)):
        offsets[f"{side}_hip_pitch"] = sign * knee_bend / 2
        offsets[f"{side}_knee"] = sign * knee_bend
        offsets[f"{side}_ankle"] = sign * knee_bend / 2
    return np.array([offsets.get(name, 0.0) for name in layout.JOINT_NAMES])


def tilt_offsets(head_tilt: float = HEAD_TILT) -> np.ndarray:
    """Joint offsets from HOME with the head fully tilted to one side."""
    return np.array([head_tilt if name == "head_roll" else 0.0 for name in layout.JOINT_NAMES])


# `cos` / `sin` are passed in so the training reward can use the torch versions.
def beat_depth(phase, cos=math.cos):
    """0 on each beat (standing), 1 halfway to the next one (bottom)."""
    return 0.5 - 0.5 * cos(2 * math.pi * BEATS_PER_CYCLE * phase)


def tilt_wave(phase, sin=math.sin):
    """+1 at the bottom of the first beat, -1 at the bottom of the second."""
    return sin(2 * math.pi * phase)


def target_pose(phase: float, home: np.ndarray, bounce: np.ndarray, tilt: np.ndarray) -> np.ndarray:
    """Joint targets at `phase` (0 to 1 over one cycle)."""
    return home + beat_depth(phase) * bounce + tilt_wave(phase) * tilt
