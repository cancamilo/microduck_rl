"""What each key does, and the help printed at start.

The arrows, A/E, Z/S and SPACE change meaning with the control layer: velocity
(default), body pose (B) or head (H). Keys are symbolic names: "up"/"down"/
"left"/"right", " ", or a lowercase letter.
"""

import math
from functools import partial

import numpy as np

from mjlab_microduck.deploy.constants import BODY_CMD_MAX_ANGLE, BODY_CMD_MAX_Z


class HeadKeys:
    # key: (head_offset index [neck_pitch, head_pitch, head_yaw, head_roll], direction)
    KEYS = {"up": (1, 1), "down": (1, -1), "right": (2, -1), "left": (2, 1),
            "a": (3, 1), "e": (3, -1), "z": (0, 1), "s": (0, -1)}

    def press(self, duck, key):
        if key == " ":
            duck.head_offset[:] = 0.0
            duck.update_command()
            print("Head offset reset to zero")
        elif key in self.KEYS:
            i, sign = self.KEYS[key]
            duck.head_offset[i] = np.clip(duck.head_offset[i] + sign * duck.head_step, -duck.head_max, duck.head_max)
            duck.update_command()
            print(f"Head offset: neck={duck.head_offset[0]:.2f} pitch={duck.head_offset[1]:.2f} yaw={duck.head_offset[2]:.2f} roll={duck.head_offset[3]:.2f}")


class BodyPoseKeys:
    # key: (body_cmd axis, direction)
    KEYS = {"up": ("z", 1), "down": ("z", -1), "right": ("pitch", -1), "left": ("pitch", 1),
            "a": ("roll", 1), "e": ("roll", -1), "z": ("yaw", 1), "s": ("yaw", -1)}

    def press(self, duck, key):
        if key == " ":
            duck.body_cmd[:] = 0.0
            duck.update_command()
            print("Body pose cmd reset to zero")
        elif key in self.KEYS:
            axis, sign = self.KEYS[key]
            if axis == "yaw" and not duck.new_cmd_obs:
                return  # the legacy 3-D command has no yaw
            step = duck.body_cmd_step_z if axis == "z" else duck.body_cmd_step_angle
            duck.bump_body(axis, sign * step)


class VelocityKeys:
    def __init__(self, roller: bool):
        self.roller = roller

    def press(self, duck, key):
        if key == "up":
            duck.set_vel_cmd(duck.vel_max_x, duck.vel_cmd[1], duck.vel_cmd[2])
        elif key == "down":
            duck.set_vel_cmd(duck.vel_min_x, duck.vel_cmd[1], duck.vel_cmd[2])
        elif key in ("right", "left"):
            self._side(duck, -1 if key == "right" else 1)
        elif key == " ":
            duck.set_vel_cmd(0.0, 0.0, 0.0)
        elif key == "a":
            duck.set_vel_cmd(duck.vel_cmd[0], duck.vel_cmd[1], duck.vel_max_ang)
        elif key == "e":
            duck.set_vel_cmd(duck.vel_cmd[0], duck.vel_cmd[1], -duck.vel_max_ang)

    def _side(self, duck, sign):
        """LEFT (+1) / RIGHT (-1): turn step by step on rollers, else strafe."""
        if self.roller:
            new_ang = np.clip(duck.vel_cmd[2] + sign * duck.vel_step_ang, -duck.vel_max_ang, duck.vel_max_ang)
            duck.set_vel_cmd(duck.vel_cmd[0], duck.vel_cmd[1], new_ang)
        else:
            strafe = duck.vel_max_y if sign > 0 else duck.vel_min_y
            duck.set_vel_cmd(duck.vel_cmd[0], strafe, duck.vel_cmd[2])


class KeyHandler:
    """Applies key presses to the PolicyInference; also holds pause and quit."""

    def __init__(self, duck, *, roller: bool, push, policy_enabled: bool):
        self.duck = duck
        self.policy_enabled = policy_enabled
        self.quit_requested = False
        self.head_keys = HeadKeys()
        self.body_keys = BodyPoseKeys()
        self.velocity_keys = VelocityKeys(roller)
        self.commands = {
            "t": self._toggle_policy,
            "g": partial(duck.trigger, "ground_pick"),
            "k": partial(duck.trigger, "kick_left"),
            "l": partial(duck.trigger, "kick_right"),
            "r": partial(duck.trigger, "roulade"),
            "q": self._quit,
            "y": self._toggle_aux,
            "h": duck.toggle_head_mode,
            "b": duck.toggle_body_pose_mode,
            "p": push,
        }

    def handle(self, key):
        try:
            command = self.commands.get(key)
            if command is not None:
                command()
            else:
                self._layer().press(self.duck, key)
        except Exception as e:
            print(f"Key press error: {e}")

    def _layer(self):
        if self.duck.head_mode:
            return self.head_keys
        if self.duck.body_pose_mode:
            return self.body_keys
        return self.velocity_keys

    def _toggle_policy(self):
        # Toggle policy inference on/off. When OFF the controller stops
        # querying the ONNX policy and the motors hold the last applied
        # target (no fresh ctrl writes).
        self.policy_enabled = not self.policy_enabled
        print(f"Policy inference: {'ON' if self.policy_enabled else 'OFF (paused)'}")

    def _quit(self):
        self.quit_requested = True
        print("Quit requested")

    def _toggle_aux(self):
        # Y toggles whichever aux policy is loaded (--sit or --slope).
        self.duck.trigger("sit" if self.duck.modes["sit"].session is not None else "slope")


def print_controls(*, roller: bool, new_cmd_obs: bool, push_max: float):
    print("\nKeyboard controls (type in THIS terminal — the viewer window no longer captures keys):")
    print("  [ Velocity mode (default) ]")
    print("  UP arrow:         increase lin_vel_x (push/accelerate)")
    print("  DOWN arrow:       decrease lin_vel_x (0=coast, negative=brake)")
    if roller:
        print("  LEFT/RIGHT arrow: turn left/right (ang_vel_z heading error)")
        print("  A / E:            turn left/right (ang_vel_z, incremental)")
    else:
        print("  LEFT/RIGHT arrow: strafe left/right (lin_vel_y)")
        print("  A / E:            turn left/right (ang_vel_z)")
    print("  SPACE:            coast (zero all commands)")
    print("  T:                toggle policy inference on/off (paused = motors hold last target)")
    print("  G:                trigger ground pick (requires --ground-pick)")
    print("  Y:                toggle sit (with --sit/--sitstand) or slope mode (with --slope)")
    print("  K:                kick with LEFT foot (requires --kick-left)")
    print("  L:                kick with RIGHT foot (requires --kick-right)")
    print("  R:                roulade / forward roll (requires --roulade)")
    print(f"  P:                random push (trunk vel = {push_max:.1f} m/s in random direction)")
    print("  Q:                quit")
    print("  [ Body pose mode — press B to toggle ]")
    print(f"  UP/DOWN arrow:    Δz ±10mm  (max ±{BODY_CMD_MAX_Z*1000:.0f}mm)")
    print(f"  LEFT/RIGHT arrow: Δpitch ±10°  (max ±{math.degrees(BODY_CMD_MAX_ANGLE):.0f}°)")
    print(f"  A / E:            Δroll ±10°  (max ±{math.degrees(BODY_CMD_MAX_ANGLE):.0f}°)")
    if new_cmd_obs:
        print(f"  Z / S:            Δyaw ±10°  (new_cmd_obs only, max ±{math.degrees(BODY_CMD_MAX_ANGLE):.0f}°)")
    print("  SPACE:            reset body pose to zero")
    print("  [ Head mode — press H to toggle ]")
    print("  Z / S:            neck_pitch ±step")
    print("  UP/DOWN arrow:    head_pitch ±step")
    print("  LEFT/RIGHT arrow: head_yaw ±step")
    print("  A / E:            head_roll ±step")
    print("  SPACE:            reset head offset to zero")
