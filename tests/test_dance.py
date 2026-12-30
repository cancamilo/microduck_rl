from pathlib import Path

import mujoco
import numpy as np
import torch

from mjlab_microduck.core import choreography as dance
from mjlab_microduck.core import layout

SCENE = Path(__file__).resolve().parents[1] / "src/mjlab_microduck/robot/microduck/scene_walk.xml"


def test_choreography_loops_and_tilts_left_then_right():
    home, bounce, tilt = np.zeros(layout.N_JOINTS), dance.bounce_offsets(), dance.tilt_offsets()
    roll = layout.JOINT_NAMES.index("head_roll")
    np.testing.assert_allclose(dance.target_pose(0.0, home, bounce, tilt), home, atol=1e-9)
    np.testing.assert_allclose(dance.target_pose(1.0, home, bounce, tilt), home, atol=1e-9)
    np.testing.assert_allclose(dance.target_pose(0.25, home, bounce, tilt), bounce + tilt, atol=1e-9)
    assert dance.target_pose(0.75, home, bounce, tilt)[roll] == -dance.HEAD_TILT


def test_torch_waves_match_the_numpy_ones():
    phase = torch.linspace(0.0, 1.0, 17, dtype=torch.float64)
    np.testing.assert_allclose(dance.beat_depth(phase, torch.cos), [dance.beat_depth(p) for p in phase.tolist()])
    np.testing.assert_allclose(dance.tilt_wave(phase, torch.sin), [dance.tilt_wave(p) for p in phase.tolist()])


def test_feet_stay_flat_under_the_body_and_joints_stay_in_range():
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    stand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "STAND")
    joints = [model.joint(name) for name in layout.JOINT_NAMES]
    addresses = [j.qposadr[0] for j in joints]
    home = model.key_qpos[stand][addresses]

    def pose(phase):
        mujoco.mj_resetDataKeyframe(model, data, stand)
        target = dance.target_pose(phase, home, dance.bounce_offsets(), dance.tilt_offsets())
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
