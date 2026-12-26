from pathlib import Path

import mujoco
import numpy as np

from mjlab_microduck import dance, layout

SCENE = Path(__file__).resolve().parents[1] / "src/mjlab_microduck/robot/microduck/scene_walk.xml"


def test_beat_loops_without_a_jump():
    home, offsets = np.zeros(layout.N_JOINTS), dance.beat_offsets()
    np.testing.assert_allclose(dance.target_pose(0.0, home, offsets), home, atol=1e-9)
    np.testing.assert_allclose(dance.target_pose(1.0, home, offsets), home, atol=1e-9)
    np.testing.assert_allclose(dance.target_pose(0.5, home, offsets), offsets, atol=1e-9)


def test_feet_stay_flat_under_the_body_and_joints_stay_in_range():
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    stand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "STAND")
    joints = [model.joint(name) for name in layout.JOINT_NAMES]
    addresses = [j.qposadr[0] for j in joints]
    home = model.key_qpos[stand][addresses]

    def pose(phase):
        mujoco.mj_resetDataKeyframe(model, data, stand)
        target = dance.target_pose(phase, home, dance.beat_offsets())
        data.qpos[addresses] = target
        mujoco.mj_forward(model, data)
        foot = data.geom("left_foot_collision")
        return target, foot.xpos - data.body("trunk_base").xpos, foot.xmat.copy()

    _, standing_foot, standing_mat = pose(0.0)
    for phase in np.linspace(0.0, 1.0, 9):
        target, foot, mat = pose(phase)
        for joint, value in zip(joints, target):
            assert joint.range[0] <= value <= joint.range[1], (joint.name, value)
        assert abs(foot[0] - standing_foot[0]) < 0.002
        np.testing.assert_allclose(mat, standing_mat, atol=0.01)
