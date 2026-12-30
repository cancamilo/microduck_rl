"""One class per policy the rehearsal can run.

Every mode has the same interface: its network (``session``, None when not
loaded), what it puts in the command, what its key does (``trigger``) and what
happens every control step (``tick``). ``duck`` is the PolicyInference.
"""

import math

import numpy as np

from mjlab_microduck.core import choreography as dance
from mjlab_microduck.deploy.constants import (
    BALL_OFFSET_ABS_Y,
    BALL_OFFSET_X,
    BALL_RADIUS,
    BODY_CMD_MAX_ANGLE,
    BODY_CMD_MAX_Z,
)


class Mode:
    name = ""

    def __init__(self, session=None):
        self.session = session

    def twist(self, duck):
        """Slots 0-2 of the 13-D command."""
        return np.zeros(3, dtype=np.float32)

    def legacy_command(self, duck):
        """The 3-D command of legacy policies; None keeps the current one."""
        return None

    def trigger(self, duck):
        pass

    def tick(self, duck, dt: float):
        pass


class WalkMode(Mode):
    name = "walking"

    def twist(self, duck):
        return duck.vel_cmd

    def legacy_command(self, duck):
        return duck.vel_cmd.copy()


class StandMode(Mode):
    name = "standing"

    def legacy_command(self, duck):
        # Normalize body pose cmd to match training's body_pose_cmd_obs
        return np.array([
            duck.body_cmd[0] / BODY_CMD_MAX_Z,
            duck.body_cmd[1] / BODY_CMD_MAX_ANGLE,
            duck.body_cmd[2] / BODY_CMD_MAX_ANGLE,
        ], dtype=np.float32)


class GroundPickMode(Mode):
    """One cycle per key press; the phase is encoded in the twist slot."""

    name = "ground_pick"

    def __init__(self, session, period: float):
        super().__init__(session)
        self.period = period
        self.phase = 0.0
        self.active = False

    def trigger(self, duck):
        """Start one ground pick cycle. Automatically returns to walking when done."""
        if self.session is None:
            print("Ground pick unavailable: no --ground-pick policy loaded")
            return
        if self.active:
            print("Ground pick already in progress")
            return
        if duck.modes["sit"].active:
            print("Cannot ground pick while sitting (press Y to stand up first)")
            return
        if duck.behavior_mode is not None:
            print(f"Cannot ground pick during {duck.behavior_mode}")
            return
        self.active = True
        self.phase = 0.0
        duck.activate(self.name)
        print(f"Ground pick: started (period={self.period:.1f}s)")

    def tick(self, duck, dt: float):
        """Advance the ground pick phase; auto-exit when one full cycle completes."""
        if not self.active:
            return
        new_phase = self.phase + dt / self.period
        if new_phase >= 0.7:
            self._end(duck)
            return
        self.phase = new_phase
        # ground_pick policies use the first 3 slots (twist) as phase encoding.
        # Higher slots (head/body) stay at whatever update_command set them to.
        duck.command[0] = np.cos(2 * np.pi * self.phase)
        duck.command[1] = np.sin(2 * np.pi * self.phase)
        duck.command[2] = 0.0

    def _end(self, duck):
        """Switch back after a ground pick cycle completes."""
        self.active = False
        duck.vel_cmd = np.zeros(3, dtype=np.float32)
        duck.activate_walk_or_stand()
        duck.update_command()
        print(f"Ground pick: done → back to {duck.current_policy}")


class SitMode(Mode):
    """The Y key. Two flavours:

    - --sit (is_sitstand=False): the OLD one-way sit policy. Sits
      unconditionally on a zero twist command; standing back up is done
      by switching back to the standing/walking session.
    - --sitstand (is_sitstand=True): the commanded sit↔stand policy.
      twist[0] is a posture flag (0=stand, 1=sit); the SAME policy sits,
      holds, and stands back up — Y just flips the flag.
    """

    name = "sit"

    def __init__(self, session=None, is_sitstand=False):
        super().__init__(session)
        self.is_sitstand = is_sitstand
        self.active = False

    def twist(self, duck):
        twist = np.zeros(3, dtype=np.float32)
        if self.is_sitstand:
            # Sitstand posture flag: 1 = sit, 0 = stand. NOT zeros — the
            # all-zero twist is the STAND command for this policy, which is
            # why feeding it the old sit-policy zero command did nothing.
            twist[0] = 1.0 if self.active else 0.0
        return twist

    def legacy_command(self, duck):
        # Sit was trained with a near-zero twist command.
        return np.zeros(3, dtype=np.float32)

    def trigger(self, duck):
        """Toggle sitting on/off (Y key).

        Old one-way sit policy (--sit): Y off switches back to the standing/
        walking session, which does the standing back up.
        Sitstand policy (--sitstand): Y just flips the posture flag — the SAME
        policy sits, holds the sit, and stands back up gently (trained response
        to a flag flip is a ~2 s glide). The session stays active after
        standing (it holds the stand); a velocity command switches back to
        walking/standing as usual.
        """
        if self.session is None:
            print("Sit unavailable: no --sit/--sitstand policy loaded")
            return
        if duck.modes["ground_pick"].active:
            print("Cannot sit during ground pick")
            return
        if duck.behavior_mode is not None:
            print(f"Cannot sit during {duck.behavior_mode}")
            return
        self.active = not self.active
        if self.active:
            duck.vel_cmd = np.zeros(3, dtype=np.float32)
            duck.activate(self.name)
            print("Sit: ON" + (" (sitstand flag=1; Y again to stand up)" if self.is_sitstand else ""))
        elif self.is_sitstand:
            # Stay on the sitstand session — it stands up itself (flag → 0).
            # Do NOT swap to the standing policy here: it would take over
            # mid-rise from a seated state it wasn't trained on.
            print("Sit: OFF → sitstand policy standing up (flag=0)")
        else:
            duck.activate("standing" if duck.modes["standing"].session else "walking")
            print(f"Sit: OFF → back to {duck.current_policy}")
        duck.update_command()


class SlopeMode(Mode):
    """Passive descent, zero twist command (Y key when no sit policy is loaded)."""

    name = "slope"

    def __init__(self, session=None):
        super().__init__(session)
        self.active = False

    def legacy_command(self, duck):
        # Passive descent: zero command (like standing coast)
        return np.zeros(3, dtype=np.float32)

    def trigger(self, duck):
        """Toggle slope policy mode on/off."""
        if self.session is None:
            print("Slope unavailable: no --slope policy loaded")
            return
        if duck.behavior_mode is not None:
            print(f"Cannot toggle slope mode during {duck.behavior_mode}")
            return
        self.active = not self.active
        if self.active:
            duck.activate(self.name)
            duck.set_vel_cmd(0.0, 0.0, 0.0)  # passive descent: zero command
            print("Slope mode: ON (passive descent)")
        else:
            duck.vel_cmd = np.zeros(3, dtype=np.float32)
            duck.activate_walk_or_stand()
            duck.update_command()
            print("Slope mode: OFF")


class BehaviorMode(Mode):
    """Episodic behavior (kick_left / kick_right / roulade).

    The behavior policies were trained to run from a standing start with an
    all-zero command and end standing, so triggering is a session swap; a
    timer hands control back to walking/standing afterwards.
    """

    def __init__(self, name: str, session, duration: float):
        super().__init__(session)
        self.name = name
        self.duration = duration

    def prepare(self, duck):
        """Set up the scene just before the behavior starts."""

    def trigger(self, duck):
        name = self.name
        if self.session is None:
            print(f"{name} unavailable: no --{name.replace('_', '-')} policy loaded")
            return
        if duck.behavior_mode is not None:
            print(f"Cannot start {name}: {duck.behavior_mode} already in progress")
            return
        if duck.modes["ground_pick"].active:
            print(f"Cannot start {name} during ground pick")
            return
        if duck.modes["sit"].active:
            print(f"Cannot start {name} while sitting (press Y to stand up first)")
            return
        if duck.modes["slope"].active:
            print(f"Cannot start {name} during slope mode")
            return
        self.prepare(duck)
        duck.behavior_mode = name
        duck.behavior_time_left = self.duration
        duck.vel_cmd = np.zeros(3, dtype=np.float32)
        duck.activate(name)
        duck.update_command()
        print(f"{name}: started (auto-return in {duck.behavior_time_left:.1f}s)")

    def tick(self, duck, dt: float):
        """Advance the behavior timer; hand back to walking/standing when done."""
        duck.behavior_time_left -= dt
        if duck.behavior_time_left <= 0.0:
            self._end(duck)

    def _end(self, duck):
        duck.behavior_mode = None
        duck.vel_cmd = np.zeros(3, dtype=np.float32)
        if duck.modes["walking"].session or duck.modes["standing"].session:
            duck.activate_walk_or_stand()
        else:
            # sitstand-only setup: the sitstand policy holds the stand (flag 0).
            duck.activate("sit")
        duck.update_command()
        print(f"{self.name}: done → back to {duck.current_policy}")


class KickMode(BehaviorMode):
    def prepare(self, duck):
        """Teleport the ball in front of the kicking foot, matching training's
        reset_ball_in_front_of_foot (offset in the robot's yaw frame)."""
        if duck.ball_qpos_adr is None or duck.ball_qvel_adr is None:
            print("No ball in scene (kick will swing at air)")
            return
        adr = duck.trunk_qpos_adr
        x, y = float(duck.data.qpos[adr]), float(duck.data.qpos[adr + 1])
        qw, qx, qy, qz = duck.data.qpos[adr + 3:adr + 7]
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        off_y = -BALL_OFFSET_ABS_Y if self.name == "kick_right" else BALL_OFFSET_ABS_Y
        bx = x + math.cos(yaw) * BALL_OFFSET_X - math.sin(yaw) * off_y
        by = y + math.sin(yaw) * BALL_OFFSET_X + math.cos(yaw) * off_y
        duck.data.qpos[duck.ball_qpos_adr:duck.ball_qpos_adr + 7] = [bx, by, BALL_RADIUS, 1, 0, 0, 0]
        duck.data.qvel[duck.ball_qvel_adr:duck.ball_qvel_adr + 6] = 0.0
        foot = self.name.split("_")[1]
        print(f"Ball placed at ({bx:.3f}, {by:.3f}) in front of the {foot} foot")


class DanceMode(Mode):
    """Dance policy (Mjlab-Dance task): runs alone, its twist slot carries the
    beat clock, which loops for as long as the script runs."""

    name = "dance"

    def __init__(self, session, bpm: float):
        super().__init__(session)
        self.phase = 0.0
        self.period = dance.cycle_period(bpm)

    def tick(self, duck, dt: float):
        """Advance the beat clock and write it into the twist slot."""
        if self.session is None:
            return
        duck.command[0] = np.cos(2 * np.pi * self.phase)
        duck.command[1] = np.sin(2 * np.pi * self.phase)
        duck.command[2] = 0.0
        self.phase = (self.phase + dt / self.period) % 1.0
