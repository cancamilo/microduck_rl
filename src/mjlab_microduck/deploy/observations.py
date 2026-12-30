"""The policy's input vector, read from the simulator."""

import mujoco
import numpy as np


def quat_rotate_inverse(quat, vec):
    """Rotate a vector by the inverse of a quaternion [w, x, y, z]."""
    w = quat[0]
    xyz = quat[1:4]
    t = np.cross(xyz, vec) * 2
    return vec - w * t + np.cross(xyz, t)


def projected_gravity(data, trunk_id):
    """Get projected gravity in body frame."""
    quat = data.xquat[trunk_id].copy().astype(np.float32)
    world_gravity = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    return quat_rotate_inverse(quat, world_gravity)


def raw_accelerometer(model, data, trunk_id):
    """Get raw accelerometer reading from MuJoCo sensor."""
    sensor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_accel")
    if sensor_id < 0:
        raise ValueError("Sensor 'imu_accel' not found in model")

    sensor_adr = model.sensor_adr[sensor_id]
    accel_raw = data.sensordata[sensor_adr:sensor_adr+3].copy().astype(np.float32)
    accel_negated = -accel_raw
    mag = np.linalg.norm(accel_negated)
    if mag > 0.1:
        return accel_negated / mag
    else:
        return projected_gravity(data, trunk_id)


def base_ang_vel(model, data, sensor_id):
    """Get base angular velocity from IMU gyro sensor."""
    sensor_adr = model.sensor_adr[sensor_id]
    return data.sensordata[sensor_adr:sensor_adr + 3].copy().astype(np.float32)


def build_observation(duck):
    """Collect observations matching policy input.

    Order for velocity/standing task:
    1. base_ang_vel (3D)
    2. raw_accelerometer OR projected_gravity (3D)
    3. joint_pos (14D) - relative to default
    4. joint_vel (14D)
    5. actions (14D) - last action
    6. command (3D) - vel cmd (walking) or normalized body pose cmd (standing)
    Total: 51D
    """
    obs = []

    obs.append(base_ang_vel(duck.model, duck.data, duck.imu_ang_vel_id))

    if duck.use_projected_gravity:
        obs.append(projected_gravity(duck.data, duck.trunk_base_id))
    else:
        obs.append(raw_accelerometer(duck.model, duck.data, duck.trunk_base_id))

    joint_pos = duck.data.qpos[duck.joint_qpos_indices].copy().astype(np.float32)
    obs.append(joint_pos - duck.default_pose)
    obs.append(duck.data.qvel[duck.joint_qvel_indices].copy().astype(np.float32))
    obs.append(duck.last_action)
    obs.append(duck.command)
    if duck.mouth_in_policy:
        obs.append(np.array([duck.mouth_cmd], dtype=np.float32))

    return np.concatenate(obs).astype(np.float32)
