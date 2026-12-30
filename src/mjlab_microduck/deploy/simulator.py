"""The MuJoCo side: load the scene, adjust physics, place and push the duck, step."""

import re

import mujoco
import numpy as np

from mjlab_microduck.deploy.bam_sim import (
    BAM_DELAY_MAX_LAG,
    BAM_DELAY_MIN_LAG,
    BAM_PER_JOINT_MOTORS,
    BAM_VIN_MIN,
    BamCommandDelay,
    load_bam_model,
    load_mujoco_with_bam,
)

PHYSICS_DT = 0.005
DECIMATION = 4
PUSH_MAX = 1.0   # matches the final velstand push_magnitude curriculum cap


def load_simulation(xml_path, args):
    """(model, data, bam_ctrl); bam_ctrl is None with --no-bam."""
    print(f"Loading MuJoCo model from: {xml_path}")
    bam_ctrl = None
    if not args.no_bam:
        # Same actuator the policies are trained against in warp (BAM M6 XL330,
        # voltage control + load-dependent friction budget), driven on CPU by
        # bam.mujoco.MujocoController. Voltage DR collapses to fixed --vin /
        # --vin-drop-gain (training samples them per env).
        bam_model = load_bam_model(args.kp_fw, args.vin, args.current_limit)
        vin_drop_gain = args.vin_drop_gain if args.vin_drop_gain > 0 else None
        model, data, bam_ctrl, _bam_names = load_mujoco_with_bam(
            xml_path, bam_model, PHYSICS_DT, vin_drop_gain, BAM_VIN_MIN,
            per_joint_motors=() if args.plastic_gears else BAM_PER_JOINT_MOTORS)
    else:
        model = mujoco.MjModel.from_xml_path(xml_path)
        model.opt.timestep = PHYSICS_DT
        data = mujoco.MjData(model)
        print("Legacy MuJoCo position actuators (--no-bam): NOT the actuator the policy was trained with")

    # (--no-bam only) XL330 firmware current limit. The motors saturate current
    # at ~1.75 A; since torque = kt * current, this caps the actuator force at
    # +/- kt * I_max. With BAM the limiter is modelled inside the voltage
    # controller instead (see load_bam_model). kt comes from the bam package.
    if args.no_bam and args.current_limit and args.current_limit > 0:
        _limit_current(model, args.current_limit)
    return model, data, bam_ctrl


def _limit_current(model, current_limit):
    from bam.model import load_model
    kt = load_model(motor_name="xl330", model="m6").kt.value
    torque_limit = kt * current_limit
    model.actuator_forcerange[:, 0] = -torque_limit
    model.actuator_forcerange[:, 1] = torque_limit
    model.actuator_forcelimited[:] = 1
    print(f"Current limit: {current_limit:.2f} A -> torque limit "
          f"+/-{torque_limit:.4f} Nm (kt={kt:.4f})")


def override_foot_contact(model, friction, solref):
    """Foot contact override — emulate the real grippy + soft PU sole to check
    whether it reproduces the on-robot forward-fall-at-speed. Training used
    rigid feet at mu~1.0; the real sole is grippier (higher mu) and compliant
    (softer solref). Applied to the foot collision geoms only."""
    if friction is None and solref is None:
        return
    n_feet = 0
    for g in range(model.ngeom):
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g)
        if gname and re.match(r"^(left|right)_foot_collision$", gname):
            if friction is not None:
                model.geom_friction[g, 0] = friction  # tangential mu
            if solref is not None:
                model.geom_solref[g, 0] = solref       # softer contact
                model.geom_solref[g, 1] = 1.0
            n_feet += 1
    print(f"Foot override on {n_feet} geoms: "
          f"mu={friction if friction is not None else 'default'}, "
          f"solref={solref if solref is not None else 'default'}")


def add_wheel_friction(model):
    """Set realistic wheel bearing friction for roller inference (must be done
    programmatically — non-zero frictionloss in the XML breaks training)."""
    for j in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        if name and re.match(r"^passive_.*", name):
            dof_adr = model.jnt_dofadr[j]
            model.dof_frictionloss[dof_adr] = 0.003


def trunk_addresses(model):
    """(qpos, qvel) address of the trunk freejoint."""
    freejoint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")
    return model.jnt_qposadr[freejoint_id], int(model.jnt_dofadr[freejoint_id])


def reset_to_start_pose(duck, bam_ctrl, *, roller: bool, mouth: float, bam_delay: bool):
    """Place the duck in the default pose and start the actuators from there."""
    model, data = duck.model, duck.data
    qpos_adr, _ = trunk_addresses(model)
    data.qpos[qpos_adr + 0] = 0.0
    data.qpos[qpos_adr + 1] = 0.0
    data.qpos[qpos_adr + 2] = 0.1385 if roller else 0.125  # rollers add 13.5mm height
    data.qpos[qpos_adr + 3:qpos_adr + 7] = [1, 0, 0, 0]
    for i, qpos_idx in enumerate(duck.joint_qpos_indices):
        data.qpos[qpos_idx] = duck.default_pose[i]
    duck.set_mouth(mouth)
    _mouth_j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "mouth")
    if _mouth_j >= 0:
        data.qpos[model.jnt_qposadr[_mouth_j]] = duck.mouth_cmd
    if bam_ctrl is not None:
        bam_ctrl.reset(data.qpos)   # clears voltage-drop state, q_target = current qpos
        if bam_delay:
            duck.bam_delay = BamCommandDelay(BAM_DELAY_MIN_LAG, BAM_DELAY_MAX_LAG)
            duck.bam_delay.reset(duck.full_targets(duck.default_pose))
            print(f"BAM command delay: {BAM_DELAY_MIN_LAG}-{BAM_DELAY_MAX_LAG} physics steps "
                  f"({BAM_DELAY_MIN_LAG * 5}-{BAM_DELAY_MAX_LAG * 5} ms), as in training")
    duck.set_position_targets(duck.default_pose)
    mujoco.mj_forward(model, data)


def physics_control_step(model, data, bam_ctrl, bam_delay):
    """The physics steps of one control step."""
    for _ in range(DECIMATION):
        if bam_ctrl is not None:
            if bam_delay is not None:
                bam_delay.apply(bam_ctrl)
            # BAM owns control/torque/friction: update() runs the
            # firmware P-loop + DC-motor equation, writes the torque
            # to data.ctrl and pushes the friction budget onto the
            # dofs so MuJoCo's solver applies it on this step.
            bam_ctrl.update()
        mujoco.mj_step(model, data)


def random_push(data, trunk_qvel_adr):
    """Set the trunk's world-frame xy velocity to a random vector of
    magnitude PUSH_MAX, simulating the push_by_setting_velocity training
    event. Doesn't accumulate — overwrites current linear velocity."""
    import random
    angle = random.uniform(0, 2 * np.pi)
    vx = PUSH_MAX * np.cos(angle)
    vy = PUSH_MAX * np.sin(angle)
    data.qvel[trunk_qvel_adr + 0] = vx
    data.qvel[trunk_qvel_adr + 1] = vy
    print(f"PUSH applied: v=[{vx:.2f}, {vy:.2f}, 0] m/s (angle={np.degrees(angle):.0f}°)")


# Standby (--record) gains: the legacy path sets the position-actuator kp
# to 2.0 (XML kp 0.55 ~ kp_fw 200). Under BAM apply the same ratio to the
# firmware gain so both paths hold with the same relative stiffness.
_XML_KP_NOMINAL = 0.55
_STANDBY_KP = 2.0


def set_standby_gains(model, bam_ctrl, on: bool, *, kp_fw: float, original_kp):
    if bam_ctrl is not None:
        bam_ctrl.model.actuator.kp = kp_fw * (_STANDBY_KP / _XML_KP_NOMINAL if on else 1.0)
        print(f"  BAM kp_fw set to {bam_ctrl.model.actuator.kp:.0f}")
        return
    for i in range(model.nu):
        kp = _STANDBY_KP if on else original_kp[i]
        model.actuator_gainprm[i, 0] = kp
        model.actuator_biasprm[i, 1] = -kp
