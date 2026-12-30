"""What gets printed and saved while the rehearsal runs."""

import csv
import math
import pickle
from collections import deque

import numpy as np

from mjlab_microduck.deploy.observations import quat_rotate_inverse


class VelocityAverage:
    """Rolling buffer of trunk velocity over the last 1 s, used to print a
    running average so we can compare commanded vs achieved speed."""

    def __init__(self, control_dt: float, qpos_adr, qvel_adr):
        self.window_steps = max(1, int(round(1.0 / control_dt)))   # ≈ 50 @ 50 Hz
        self.history = deque(maxlen=self.window_steps)
        self.qpos_adr = qpos_adr
        self.qvel_adr = qvel_adr

    def step(self, step_count, data, vel_cmd):
        # Track BODY-frame forward/lateral velocity + yaw rate, print the
        # 1-second moving average once per second vs the commanded values.
        # Body frame so "forward" / "turn" are directly comparable to the
        # command (which is in the robot frame): lets us see if the policy
        # actually achieves commanded forward speed and turn rate.
        quat = data.qpos[self.qpos_adr + 3:self.qpos_adr + 7].astype(np.float32)
        v_world = np.array([
            data.qvel[self.qvel_adr + 0],
            data.qvel[self.qvel_adr + 1],
            data.qvel[self.qvel_adr + 2],
        ], dtype=np.float32)
        v_body = quat_rotate_inverse(quat, v_world)
        yaw_rate = float(data.qvel[self.qvel_adr + 5])  # body-frame wz
        self.history.append((float(v_body[0]), float(v_body[1]), yaw_rate))
        if step_count % self.window_steps == 0 and len(self.history) > 0:
            n = len(self.history)
            avg_fwd = sum(v[0] for v in self.history) / n
            avg_lat = sum(v[1] for v in self.history) / n
            avg_yaw = sum(v[2] for v in self.history) / n
            cmd_x, cmd_y, cmd_yaw = vel_cmd[0], vel_cmd[1], vel_cmd[2]
            trunk_z = float(data.qpos[self.qpos_adr + 2])
            print(
                f"[vel 1s avg] achieved/cmd  fwd={avg_fwd:+.2f}/{cmd_x:+.2f}  "
                f"lat={avg_lat:+.2f}/{cmd_y:+.2f} m/s  "
                f"yaw={avg_yaw:+.2f}/{cmd_yaw:+.2f} rad/s   "
                f"trunk_z={trunk_z*1000:.1f} mm"
            )


def print_debug(step_count, duck, qpos_adr, action, bam_ctrl):
    """--debug: state, observation, action and ctrl."""
    data = duck.data
    obs = duck.get_observations()
    pos = data.qpos[qpos_adr:qpos_adr + 3]
    quat = data.qpos[qpos_adr + 3:qpos_adr + 7]
    com_height = pos[2]

    print(f"\n{'='*70}")
    print(f"Step {step_count} DEBUG:")
    print(f"{'='*70}")
    print(f"Active policy: {duck.current_policy}")
    print("Base state:")
    print(f"  Position: [{pos[0]:7.4f}, {pos[1]:7.4f}, {pos[2]:7.4f}]")
    print(f"  CoM height: {com_height:7.4f}")
    print(f"  Quaternion: [{quat[0]:7.4f}, {quat[1]:7.4f}, {quat[2]:7.4f}, {quat[3]:7.4f}]")
    _print_obs_slices(duck, obs)
    if duck.current_policy == "standing":
        print(f"  Body cmd (raw): z={duck.body_cmd[0]*1000:.1f}mm  pitch={math.degrees(duck.body_cmd[1]):.1f}°  roll={math.degrees(duck.body_cmd[2]):.1f}°")
    print("\nAction output:")
    print(f"  Raw action: {action}")
    print(f"  Action min/max: [{action.min():.4f}, {action.max():.4f}]")
    if duck.use_delay:
        print(f"  Delay: {duck.current_lag} timesteps (buffered)")
    ctrl_kind = "torque [Nm]" if bam_ctrl is not None else "position target"
    print(f"  Applied ctrl ({ctrl_kind}, first 5): {data.ctrl[:5]}")
    print(f"  Applied ctrl ({ctrl_kind}, last 5):  {data.ctrl[-5:]}")


def _print_obs_slices(duck, obs):
    n = duck.n_joints
    print(f"\nObservation (shape {obs.shape}, total {obs.size}):")
    print(f"  Ang vel [0:3]:        {obs[0:3]}")
    print(f"  Proj grav [3:6]:      {obs[3:6]}")
    print(f"  Joint pos [6:{6+n}]:     {obs[6:6+n]}")
    print(f"  Joint vel [{6+n}:{6+2*n}]:    {obs[6+n:6+2*n]}")
    print(f"  Last action [{6+2*n}:{6+3*n}]:  {obs[6+2*n:6+3*n]}")
    cmd_end = 6+3*n+3
    print(f"  Command [{6+3*n}:{cmd_end}]:      {obs[6+3*n:cmd_end]}")


def csv_row(step_count, control_dt, obs, action):
    row = {'step': step_count, 'time': step_count * control_dt}
    for i in range(obs.size):
        row[f'obs_{i}'] = obs[i]
    for i in range(action.size):
        row[f'action_{i}'] = action[i]
    return row


def save_csv(path, rows):
    print(f"\nSaving {len(rows)} steps to: {path}")
    with open(path, 'w', newline='') as csvfile:
        fieldnames = rows[0].keys()
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print("CSV file saved successfully!")
    print(f"  Columns: {len(fieldnames)}")
    print(f"  Rows: {len(rows)}")


def save_recording(path, recorded_observations):
    print(f"\nSaving {len(recorded_observations)} recorded observations to: {path}")
    with open(path, 'wb') as f:
        pickle.dump(recorded_observations, f)
    print(f"Recorded observations saved to {path}")
    print(f"  Observations: {len(recorded_observations)}")
    print(f"  Duration: {recorded_observations[-1]['timestamp']:.2f}s")
