"""Play the dance choreography on the simulated duck, with NO learned policy.

By default the duck is posed like a puppet (no gravity or motors), to check how
the moves look. With --physics the joint targets go to the same BAM motor model
(and command delay) as training, and nothing keeps the duck balanced.

    uv run mjpython scripts/dance_preview.py                 # watch the choreography
    uv run mjpython scripts/dance_preview.py --physics       # watch it with real motors
    uv run python scripts/dance_preview.py --headless 10     # --physics without a window, numbers only
"""

import argparse
import math
import time

import mujoco
import mujoco.viewer
import numpy as np

from mjlab_microduck.core import choreography as dance
from mjlab_microduck.core import layout
from mjlab_microduck.deploy.bam_sim import (
    BAM_DELAY_MAX_LAG,
    BAM_DELAY_MIN_LAG,
    BAM_KP_FW,
    BAM_VIN_MIN,
    BamCommandDelay,
    load_bam_model,
    load_mujoco_with_bam,
)

# Full collisions, so a fallen duck lands on the floor instead of sinking into it.
SCENE = "src/mjlab_microduck/robot/microduck/scene_allcollisions.xml"
PHYSICS_DT = 0.005
DECIMATION = 4  # 50 Hz commands, as in training
FALLEN_TILT_DEG = 45.0


def lowest_foot_point(model, data):
    lows = []
    for name in ("left_foot_collision", "right_foot_collision"):
        geom = data.geom(name)
        center, half = np.split(model.geom_aabb[model.geom(name).id], 2)
        corners = center + half * np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        lows.append((corners @ geom.xmat.reshape(3, 3).T + geom.xpos)[:, 2].min())
    return min(lows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bpm", type=float, default=dance.BPM, help="Beats per minute (default: %(default)s)")
    parser.add_argument("--knee-bend", type=float, default=dance.KNEE_BEND, help="Bounce size [rad] (default: %(default)s)")
    parser.add_argument("--head-nod", type=float, default=dance.HEAD_NOD, help="Head bob size [rad] (default: %(default)s)")
    parser.add_argument("--head-tilt", type=float, default=dance.HEAD_TILT, help="Side tilt size [rad] (default: %(default)s)")
    parser.add_argument("--physics", action="store_true", help="Real motors and gravity, no balance control")
    parser.add_argument("--ankle-trim", type=float, default=0.0,
                        help="Constant ankle offset [rad] added to the targets, to shift the balance (physics only)")
    parser.add_argument("--headless", type=float, metavar="SECONDS",
                        help="No window: run the physics this long and report")
    args = parser.parse_args()
    physics = args.physics or args.headless is not None

    model, data, bam, _ = load_mujoco_with_bam(
        SCENE, load_bam_model(BAM_KP_FW, 7.4, None), PHYSICS_DT, 0.1, BAM_VIN_MIN)

    mujoco.mj_resetDataKeyframe(model, data, mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "STAND"))
    joints = [model.joint(name).qposadr[0] for name in layout.JOINT_NAMES]
    home = data.qpos[joints].copy()
    bounce = dance.bounce_offsets(args.knee_bend, args.head_nod)
    tilt_side = dance.tilt_offsets(args.head_tilt)
    mujoco.mj_forward(model, data)
    bam.reset(data.qpos)
    delay = BamCommandDelay(BAM_DELAY_MIN_LAG, BAM_DELAY_MAX_LAG, seed=0)
    delay.reset(home)
    trim = np.zeros(layout.N_JOINTS)
    trim[layout.JOINT_NAMES.index("left_ankle")] = args.ankle_trim
    trim[layout.JOINT_NAMES.index("right_ankle")] = -args.ankle_trim

    period = dance.cycle_period(args.bpm)
    control_dt = DECIMATION * PHYSICS_DT
    step, max_tilt, fell_at = 0, 0.0, None

    def control_step():
        nonlocal step, max_tilt, fell_at
        phase = (step * control_dt / period) % 1.0
        target = dance.target_pose(phase, home, bounce, tilt_side)
        step += 1
        if not physics:
            data.qpos[joints] = target
            mujoco.mj_forward(model, data)
            data.qpos[2] -= lowest_foot_point(model, data)  # keep the feet on the floor
            mujoco.mj_forward(model, data)
            return
        delay.command = target + trim
        for _ in range(DECIMATION):
            delay.apply(bam)
            bam.update()
            mujoco.mj_step(model, data)
        up = data.body("trunk_base").xmat[8]  # z of the trunk's up axis
        tilt = math.degrees(math.acos(np.clip(up, -1.0, 1.0)))
        max_tilt = max(max_tilt, tilt)
        if fell_at is None and tilt > FALLEN_TILT_DEG:
            fell_at = step * control_dt

    def report():
        state = "stayed up" if fell_at is None else f"FELL at {fell_at:.1f}s"
        print(f"t={step * control_dt:5.1f}s  {state} | max tilt {max_tilt:5.1f} deg")

    if args.headless:
        while step * control_dt < args.headless:
            control_step()
        report()
        return

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            start = time.time()
            control_step()
            viewer.sync()
            if physics and step % int(2.0 / control_dt) == 0:
                report()
            time.sleep(max(0.0, control_dt - (time.time() - start)))


if __name__ == "__main__":
    main()
