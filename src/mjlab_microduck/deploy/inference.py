"""PolicyInference: what the operator commands, which mode runs, and one policy step."""

import math

import mujoco
import numpy as np

from mjlab_microduck.core import choreography as dance
from mjlab_microduck.deploy.constants import (
    BODY_CMD_MAX_ANGLE,
    BODY_CMD_MAX_XY,
    BODY_CMD_MAX_Z,
    DEFAULT_POSE_BY_NAME,
    MOUTH_CLOSED,
    MOUTH_OPEN,
)
from mjlab_microduck.deploy.modes import BehaviorMode
from mjlab_microduck.deploy.observations import build_observation
from mjlab_microduck.deploy.onnx_loading import action_size, load_modes


class PolicyInference:
    def __init__(self, model, data, walking_onnx_path=None, action_scale=1.0, bam_ctrl=None,
                 delay_min_lag=0, delay_max_lag=0,
                 standing_onnx_path=None, switch_threshold=0.05,
                 use_projected_gravity=False, ground_pick_onnx_path=None, ground_pick_period=4.0,
                 sit_onnx_path=None, new_cmd_obs=False, slope_onnx_path=None,
                 sitstand_onnx_path=None,
                 kick_left_onnx_path=None, kick_right_onnx_path=None,
                 roulade_onnx_path=None, mouth_owner=None,
                 kick_duration=3.0, roulade_duration=2.0,
                 dance_onnx_path=None, dance_bpm=dance.BPM):
        self.bam_ctrl = bam_ctrl  # bam.mujoco.MujocoController (None = legacy position actuators)
        self.bam_delay = None  # BamCommandDelay in front of bam_ctrl (set in main)
        self.model = model
        self.data = data
        self.action_scale = action_scale
        self.use_projected_gravity = use_projected_gravity
        self.delay_min_lag = delay_min_lag
        self.delay_max_lag = delay_max_lag
        self.switch_threshold = switch_threshold
        # When True: emit the unified 13D command vector and treat head_offset /
        # body_cmd as policy COMMANDS (no add to ctrl, no joint_pos correction).
        # When False: legacy behaviour (3D command, head_offset added to ctrl[5:9]).
        self.new_cmd_obs = new_cmd_obs

        self.modes = load_modes(
            walking=walking_onnx_path, standing=standing_onnx_path, switch_threshold=switch_threshold,
            ground_pick=ground_pick_onnx_path, ground_pick_period=ground_pick_period,
            sit=sit_onnx_path, sitstand=sitstand_onnx_path, slope=slope_onnx_path,
            kick_left=kick_left_onnx_path, kick_right=kick_right_onnx_path, kick_duration=kick_duration,
            roulade=roulade_onnx_path, roulade_duration=roulade_duration,
            dance=dance_onnx_path, dance_bpm=dance_bpm, new_cmd_obs=new_cmd_obs,
        )
        self.behavior_mode = None       # name of the running behavior, or None
        self.behavior_time_left = 0.0

        # Determine initial active session and policy.
        # "sit" last: sitstand-only starts standing (posture flag 0).
        self.activate(next((n for n in ("dance", "walking", "standing") if self.modes[n].session), "sit"))

        # Get input/output names from active session
        self.input_name = self.ort_session.get_inputs()[0].name
        self.output_name = self.ort_session.get_outputs()[0].name

        self._find_model_ids()
        self._map_joints(mouth_owner)

        # Last action (for observation history)
        self.last_action = np.zeros(self.n_joints, dtype=np.float32)

        self._init_commands()
        self._init_action_delay()

    def _find_model_ids(self):
        model = self.model
        # Get sensor IDs and body IDs
        self.imu_ang_vel_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_ang_vel")
        self.trunk_base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")

        # Trunk freejoint qpos address (needed to place the ball in the robot's
        # yaw frame) and optional ball freejoint (present in scene_ball.xml).
        _trunk_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")
        self.trunk_qpos_adr = int(model.jnt_qposadr[_trunk_jid])
        _ball_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")
        if _ball_jid >= 0:
            self.ball_qpos_adr = int(model.jnt_qposadr[_ball_jid])
            self.ball_qvel_adr = int(model.jnt_dofadr[_ball_jid])
        else:
            self.ball_qpos_adr = None
            self.ball_qvel_adr = None

        print("Sensors found:")
        print(f"  imu_ang_vel: id={self.imu_ang_vel_id}")
        print("Body IDs:")
        print(f"  trunk_base: id={self.trunk_base_id}")

    def _map_joints(self, mouth_owner):
        """Which actuators the policy drives. The policy may drive fewer joints than the model
        actuates: a mouthless policy (61-D obs -> 14 actions) on a model with a
        `mouth` actuator drives the 14 others while the mouth holds
        self.mouth_target. A policy whose action size matches the model
        (64-D -> 15, or 14 on a mouthless model) drives everything."""
        model = self.model
        act_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu)]
        # Kick and roulade networks are not part of this check.
        policy_act_dims = {
            action_size(mode.session) for mode in self.modes.values()
            if mode.session is not None and not isinstance(mode, BehaviorMode)
        }
        if len(policy_act_dims) > 1:
            raise ValueError(f"loaded policies disagree on the action size: {sorted(policy_act_dims)}")
        policy_act_dim = policy_act_dims.pop() if policy_act_dims else model.nu
        self.mouth_actuator = None
        self.mouth_target = 0.0
        if policy_act_dim == model.nu:
            self.policy_actuators = list(range(model.nu))
        elif "mouth" in act_names and policy_act_dim == model.nu - 1:
            self.mouth_actuator = act_names.index("mouth")
            self.policy_actuators = [i for i in range(model.nu) if i != self.mouth_actuator]
            print(f"Mouthless policy ({policy_act_dim} actions) on a model with a mouth: "
                  f"the mouth (actuator {self.mouth_actuator}) holds a fixed target")
        else:
            raise ValueError(f"policy outputs {policy_act_dim} actions, model has {model.nu} actuators {act_names}")
        self.n_joints = len(self.policy_actuators)

        # For robots with passive/interspersed joints (e.g. roller skates), the actuated
        # joints are not contiguous in qpos/qvel. Compute the correct indices from the
        # actuator transmission joint IDs so extraction works for any joint ordering.
        self.joint_qpos_indices = [
            int(model.jnt_qposadr[model.actuator_trnid[i, 0]]) for i in self.policy_actuators
        ]
        self.joint_qvel_indices = [
            int(model.jnt_dofadr[model.actuator_trnid[i, 0]]) for i in self.policy_actuators
        ]

        # Default pose for the policy (flexed legs)
        self.policy_joint_names = [act_names[i] for i in self.policy_actuators]
        self.default_pose = np.array([DEFAULT_POSE_BY_NAME[n] for n in self.policy_joint_names], dtype=np.float32)
        # A 15-joint policy (65-D obs) drives the mouth itself and reads its target from
        # the mouth command slot, appended after the 13-D command block (layout.py).
        self.mouth_in_policy = "mouth" in self.policy_joint_names
        self.mouth_cmd = 0.0
        # Who writes the mouth servo, as the daemon decides it (ONNX metadata `mouth`, see
        # layout.MOUTH_OWNERS): "robot" unless the network declares "policy". Under "robot" the
        # daemon writes the mouth command to the servo and discards action 9, and feeds the target
        # back as the mouth's last action; rehearse that, not a policy-driven beak. `mouth_owner`
        # (--mouth-owner) overrides every network's declaration.
        self.mouth_owner_override = mouth_owner
        self._mouth_owners = {}
        self.mouth_slot = self.policy_joint_names.index("mouth") if self.mouth_in_policy else None
        if self.mouth_in_policy:
            print(f"Mouth owner: {mouth_owner or 'per network ONNX metadata `mouth` (robot when absent)'}")
        print(f"Number of actuators: {self.n_joints}")
        print(f"Default pose: {self.default_pose}")
        print(f"Action scale: {self.action_scale}")

    def _init_commands(self):
        # Velocity command [lin_vel_x, lin_vel_y, ang_vel_z] — controls walking / policy switching
        self.vel_cmd = np.zeros(3, dtype=np.float32)
        # Key-press step sizes and limits (overridden per mode in main())
        self.vel_step_x = 0.05
        self.vel_step_y = 0.05
        self.vel_step_ang = 0.3
        self.vel_max_x = 0.3
        self.vel_min_x = -0.3
        self.vel_max_y = 0.3
        self.vel_min_y = -0.3
        self.vel_max_ang = 1.5
        # Body pose command. In new_cmd_obs mode this is 6D
        #   [x, y, z, roll, pitch, yaw] (m, m, m, rad, rad, rad)
        # In legacy mode only [z, pitch, roll] (first 3 indices reused as
        # [z, pitch, roll] to keep the legacy normalization path working).
        self.body_cmd = np.zeros(6 if self.new_cmd_obs else 3, dtype=np.float32)
        # Obs command vector (3D in legacy mode, 13D when new_cmd_obs=True).
        self.command = np.zeros(13 if self.new_cmd_obs else 3, dtype=np.float32)

        # Body pose mode (like head mode but for standing body pose control)
        self.body_pose_mode = False
        self.body_cmd_step_xy = 0.005             # 5 mm per keypress (4 to max)
        self.body_cmd_step_z = 0.01               # 10 mm per keypress (3 to max)
        self.body_cmd_step_angle = math.radians(10) # 10° per keypress (3 to max)

        # Head control mode. In legacy mode head_offset is added on top of
        # ctrl[5:9]; in new_cmd_obs mode it's a *command* fed to the policy.
        # Final per-joint training caps: neck/head_pitch ±1.1, head_yaw ±1.4,
        # head_roll ±0.31. Slider max = widest joint cap; head_roll naturally
        # gets clipped by the policy since it was never trained beyond 0.31.
        self.head_mode = False
        self.head_offset = np.zeros(4, dtype=np.float32)
        if self.new_cmd_obs:
            self.head_max = 1.4
            self.head_step = 0.1
        else:
            self.head_max = 2.5
            self.head_step = 0.83

    def _init_action_delay(self):
        # Action delay buffer
        self.use_delay = self.delay_max_lag > 0
        if self.use_delay:
            buffer_size = self.delay_max_lag + 1
            self.action_buffer = [np.zeros(self.n_joints, dtype=np.float32) for _ in range(buffer_size)]
            self.buffer_index = 0
            self.current_lag = np.random.randint(self.delay_min_lag, self.delay_max_lag + 1)
            print("\nActuator delay enabled:")
            print(f"  Min lag: {self.delay_min_lag} timesteps")
            print(f"  Max lag: {self.delay_max_lag} timesteps")
            print(f"  Sampled lag: {self.current_lag} timesteps")
            print(f"  Buffer size: {buffer_size}")
        else:
            self.action_buffer = None
            self.current_lag = 0

    # --- which mode runs ---
    def activate(self, name: str):
        """Make `name` the running mode. Its session is None if it was not loaded."""
        self.current_policy = name
        self.ort_session = self.modes[name].session

    def activate_walk_or_stand(self):
        self.activate("walking" if self.modes["walking"].session else "standing")

    def trigger(self, name: str):
        """Key press of a mode: ground_pick, sit, slope, kick_left, kick_right, roulade."""
        self.modes[name].trigger(self)

    def update_ground_pick_phase(self, dt: float):
        self.modes["ground_pick"].tick(self, dt)

    def update_dance(self, dt: float):
        self.modes["dance"].tick(self, dt)

    def update_behavior(self, dt: float):
        if self.behavior_mode is not None:
            self.modes[self.behavior_mode].tick(self, dt)

    @property
    def dance_phase(self) -> float:
        return self.modes["dance"].phase

    def _update_policy_session(self):
        """Switch between walking and standing sessions based on vel_cmd magnitude."""
        if not (self.modes["walking"].session and self.modes["standing"].session):
            return  # Only one policy loaded, no switching
        if self.modes["ground_pick"].active:
            return  # Don't switch during ground pick
        if self.modes["sit"].active:
            return  # Don't switch while sitting
        if self.modes["slope"].active:
            return  # Don't switch during slope mode
        if self.behavior_mode is not None:
            return  # Don't switch during a kick/roulade

        magnitude = float(np.linalg.norm(self.vel_cmd))
        new_policy = "standing" if magnitude <= self.switch_threshold else "walking"
        if new_policy != self.current_policy:
            self.activate(new_policy)
            print(f"Switched to {self.current_policy} policy (vel magnitude: {magnitude:.3f})")
            self.update_command()

    # --- commands ---
    def update_command(self):
        """Update self.command (fed into obs) based on current policy and commands.

        Legacy mode (new_cmd_obs=False): self.command is 3D.
        New mode (new_cmd_obs=True): self.command is 13D:
            [vx, vy, vtheta,                                  ← twist
             neck_pitch, head_pitch, head_yaw, head_roll,     ← head_pose deltas
             body_x, body_y, body_z, body_roll, body_pitch, body_yaw]  ← body_pose
        We keep the existing keyboard mappings: head_offset (4D) drives the head
        slots; body_cmd[0..2] currently mean (Δz, Δpitch, Δroll) and are routed
        into body_pose slots [z, pitch, roll]; x/y/yaw stay 0 (not exposed on
        keyboard yet). ground_pick still owns slots [0..2] for phase encoding.
        """
        mode = self.modes[self.current_policy]
        if self.new_cmd_obs:
            if self.behavior_mode is not None:
                # Kick/roulade were trained with an all-zero 13D command
                # (twist ~0, head/body slots zero-padded) — feeding stale
                # head/body commands would be out-of-distribution.
                self.command = np.zeros(13, dtype=np.float32)
                return
            cmd = np.zeros(13, dtype=np.float32)
            cmd[0:3] = mode.twist(self)
            cmd[3:7]  = self.head_offset
            cmd[7:13] = self.body_cmd  # [x, y, z, roll, pitch, yaw]
            self.command = cmd
            return

        # Legacy 3D command (ground_pick writes its own in tick)
        command = mode.legacy_command(self)
        if command is not None:
            self.command = command

    def set_vel_cmd(self, lin_vel_x=0.0, lin_vel_y=0.0, ang_vel_z=0.0):
        """Set velocity command (used for walking / policy switching)."""
        self.vel_cmd = np.array([lin_vel_x, lin_vel_y, ang_vel_z], dtype=np.float32)
        self._update_policy_session()
        self.update_command()
        print(f"Vel cmd: [{lin_vel_x:.2f}, {lin_vel_y:.2f}, {ang_vel_z:.2f}] [{self.current_policy}]")

    def toggle_head_mode(self):
        """Toggle head control mode on/off."""
        self.head_mode = not self.head_mode
        if self.head_mode:
            print("Head mode: ON")
            print(f"  Z/S: neck_pitch  |  UP/DOWN: head_pitch  |  LEFT/RIGHT: head_yaw  |  A/E: head_roll  |  SPACE: reset  (max ±{self.head_max:.2f} rad)")
        else:
            print("Head mode: OFF")

    def toggle_body_pose_mode(self):
        """Toggle body pose control mode on/off."""
        self.body_pose_mode = not self.body_pose_mode
        if self.body_pose_mode:
            print("Body pose mode: ON")
            print(f"  UP/DOWN: Δz ±{self.body_cmd_step_z*1000:.0f}mm  (max ±{BODY_CMD_MAX_Z*1000:.0f}mm)")
            print(f"  LEFT/RIGHT: Δpitch ±{math.degrees(self.body_cmd_step_angle):.0f}°  (max ±{math.degrees(BODY_CMD_MAX_ANGLE):.0f}°)")
            print(f"  A/E: Δroll ±{math.degrees(self.body_cmd_step_angle):.0f}°  (max ±{math.degrees(BODY_CMD_MAX_ANGLE):.0f}°)")
            if self.new_cmd_obs:
                print(f"  Z/S: Δyaw ±{math.degrees(self.body_cmd_step_angle):.0f}°  (max ±{math.degrees(BODY_CMD_MAX_ANGLE):.0f}°)")
            print("  SPACE: reset body pose to zero")
            self._print_body_cmd()
        else:
            print("Body pose mode: OFF")

    def _print_body_cmd(self):
        if self.new_cmd_obs:
            x, y, z, roll, pitch, yaw = self.body_cmd
            print(
                f"Body cmd: x={x*1000:5.1f}mm  y={y*1000:5.1f}mm  z={z*1000:5.1f}mm  "
                f"roll={math.degrees(roll):5.1f}°  pitch={math.degrees(pitch):5.1f}°  "
                f"yaw={math.degrees(yaw):5.1f}°"
            )
        else:
            print(
                f"Body cmd: z={self.body_cmd[0]*1000:.1f}mm  "
                f"pitch={math.degrees(self.body_cmd[1]):.1f}°  "
                f"roll={math.degrees(self.body_cmd[2]):.1f}°"
            )

    # --- body command bumpers (index differs between legacy 3D and new 6D) ---
    def _body_idx(self, axis: str) -> int:
        """Map an axis name to the body_cmd index, depending on the active mode."""
        if self.new_cmd_obs:
            return {"x": 0, "y": 1, "z": 2, "roll": 3, "pitch": 4, "yaw": 5}[axis]
        return {"z": 0, "pitch": 1, "roll": 2}[axis]

    def bump_body(self, axis: str, delta: float):
        idx = self._body_idx(axis)
        cap = BODY_CMD_MAX_Z if axis == "z" else BODY_CMD_MAX_XY if axis in ("x", "y") else BODY_CMD_MAX_ANGLE
        self.body_cmd[idx] = float(np.clip(self.body_cmd[idx] + delta, -cap, cap))
        self.update_command()
        self._print_body_cmd()

    # --- one policy step ---
    def get_observations(self):
        return build_observation(self)

    def infer(self):
        """Run policy inference and return action."""
        obs = self.get_observations()
        obs_batch = obs.reshape(1, -1)
        action = self.ort_session.run([self.output_name], {self.input_name: obs_batch})[0]
        action = action.squeeze(0).astype(np.float32)
        if self.mouth_in_policy and self.mouth_owner(self.ort_session) == "robot":
            # The daemon's robot-owned mouth: action 9 replaced by the action that puts the mouth
            # at the command, which is both the servo target and the fed-back last action.
            action[self.mouth_slot] = (self.mouth_cmd - self.default_pose[self.mouth_slot]) / self.action_scale
        self.last_action = action.copy()
        return action

    def mouth_owner(self, session) -> str:
        """Who writes the mouth servo while `session` drives, as the daemon reads it."""
        if self.mouth_owner_override:
            return self.mouth_owner_override
        key = id(session)
        if key not in self._mouth_owners:
            declared = session.get_modelmeta().custom_metadata_map.get("mouth", "") or "robot"
            if declared not in ("robot", "policy"):
                raise ValueError(f"ONNX metadata mouth={declared!r}: the daemon refuses it (robot or policy)")
            self._mouth_owners[key] = declared
        return self._mouth_owners[key]

    def apply_action(self, action):
        """Apply action to MuJoCo controls with optional delay."""
        if self.use_delay:
            self.action_buffer[self.buffer_index] = action.copy()
            delayed_index = (self.buffer_index - self.current_lag) % len(self.action_buffer)
            delayed_action = self.action_buffer[delayed_index]
            self.buffer_index = (self.buffer_index + 1) % len(self.action_buffer)
            target_positions = self.default_pose + delayed_action * self.action_scale
        else:
            target_positions = self.default_pose + action * self.action_scale

        # Legacy mode: head_offset is an external perturbation added on top of
        # the policy output. New mode: head_offset is a COMMAND fed into the
        # policy's obs, so the policy itself produces the offset head pose.
        if not self.new_cmd_obs:
            target_positions = target_positions.copy()
            target_positions[5:9] += self.head_offset
        self.set_position_targets(target_positions)

    def set_mouth(self, value: float):
        """Mouth target [rad from HOME]: the command of a mouth-driving policy, or the
        fixed target the mouth holds under a mouthless one."""
        value = float(np.clip(value, MOUTH_CLOSED, MOUTH_OPEN))
        self.mouth_cmd = value
        self.mouth_target = value

    def full_targets(self, policy_targets):
        """Policy-joint targets -> one target per model actuator (the mouth, when
        the policy does not drive it, gets self.mouth_target)."""
        if self.mouth_actuator is None:
            return np.asarray(policy_targets)
        full = np.empty(self.model.nu)
        full[self.policy_actuators] = policy_targets
        full[self.mouth_actuator] = self.mouth_target
        return full

    def set_position_targets(self, target_positions):
        """Send joint position targets to the actuators.

        BAM: the firmware position loop lives in the controller (ctrl is the
        motor TORQUE it writes on update()). Legacy: MuJoCo position actuators.
        """
        target_positions = self.full_targets(target_positions)
        if self.bam_ctrl is not None:
            if self.bam_delay is not None:
                self.bam_delay.command = np.array(target_positions, dtype=float)
            else:
                self.bam_ctrl.q_target[:] = target_positions
        else:
            self.data.ctrl[:] = target_positions
