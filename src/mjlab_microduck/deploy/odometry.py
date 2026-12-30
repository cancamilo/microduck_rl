"""Odometry anchor points (--odom-anchor-points, --odom-compare)

The robot's contact odometry (microduck/odometry/src/lib.rs) tracks the trunk
from the lowest of a set of candidate contact points on the soles, expressed
in each foot's site frame. scripts/odom_anchor_points.py samples those sets
on the sole mesh and writes them to scripts/odom_anchor_sets.json:
  v15      the legacy ±27.0 x ±20.6 mm bbox on the site plane (production)
  alpha4   the flat patch's four corners, on the mesh
  alpha16  a 4x4 grid over the whole footprint, on the mesh
--odom-anchor-points draws them (odometry_overlay.py); --odom-compare runs a
Python replica of the estimator per set on the simulated legs + a perfect IMU
and scores each against MuJoCo's ground-truth trunk pose.
"""

import json
from pathlib import Path

import mujoco
import numpy as np

ODOM_ANCHOR_SETS_JSON = Path(__file__).resolve().parents[3] / "scripts" / "odom_anchor_sets.json"


def load_odom_anchor_sets(names="all"):
    """{name: [left (N,3), right (N,3)]} from the generated JSON, in the order
    the file lists them; `names` is 'all' or a comma-separated subset."""
    with open(ODOM_ANCHOR_SETS_JSON) as f:
        sets = json.load(f)["sets"]
    if names != "all":
        wanted = names.split(",")
        missing = [n for n in wanted if n not in sets]
        if missing:
            raise SystemExit(f"unknown odometry anchor set(s) {missing}; have {list(sets)}")
        sets = {n: sets[n] for n in wanted}
    return {n: [np.asarray(v["left"], dtype=np.float64), np.asarray(v["right"], dtype=np.float64)]
            for n, v in sets.items()}


class FootFrames:
    """Foot-site poses relative to the trunk, and the trunk's world pose — what
    the robot's odometry gets from FK and the IMU, here from the simulator."""

    def __init__(self, model):
        self.trunk = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
        self.sites = []
        for side in ("left", "right"):
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_foot")
            if sid < 0:
                raise RuntimeError(f"scene has no '{side}_foot' site; the odometry needs it")
            self.sites.append(sid)

    def trunk_world(self, data):
        return data.xpos[self.trunk].copy(), data.xmat[self.trunk].reshape(3, 3).copy()

    def feet_in_trunk(self, data):
        p_t, R_t = self.trunk_world(data)
        out = []
        for sid in self.sites:
            out.append((R_t.T @ (data.site_xpos[sid] - p_t), R_t.T @ data.site_xmat[sid].reshape(3, 3)))
        return out

    def feet_world(self, data):
        return [(data.site_xpos[sid].copy(), data.site_xmat[sid].reshape(3, 3).copy()) for sid in self.sites]


class PyOdometry:
    """Line-for-line replica of microduck/odometry/src/lib.rs `Odometry::update`
    for one anchor set: anchor the lowest sole point to the ground, orient the
    trunk by the IMU, move the anchor when another point drops below it and
    holds the claim for SWITCH_CONFIRM_TICKS."""

    SWITCH_MARGIN = -0.010
    SWITCH_CONFIRM_TICKS = 2

    def __init__(self, name, corners):
        self.name = name
        self.corners = corners            # [left (N,3), right (N,3)] in the site frames
        self.anchor_foot = 0
        self.anchor_local = np.zeros(3)
        self.anchor_xy = np.zeros(2)
        self.position = np.zeros(3)
        self.pending = None               # (foot, local, world_xy)
        self.pending_ticks = 0
        self.needs_init = True

    def update(self, feet, R):
        """feet: [(pos, rot)] of the two foot sites in the trunk frame; R: the
        IMU's trunk-in-world rotation (3x3)."""
        if self.needs_init:
            self.anchor_xy = (R @ feet[self.anchor_foot][0])[:2].copy()
            self.needs_init = False
        self._reproject(R, feet)
        cand = self._lowest_corner(R, feet)
        if cand is None:
            self.pending = None
            self.pending_ticks = 0
        else:
            foot, local, world_xy = cand
            if self.pending is not None and self.pending[0] == foot:
                self.pending_ticks += 1
            else:
                self.pending = cand
                self.pending_ticks = 1
            if self.pending_ticks >= self.SWITCH_CONFIRM_TICKS:
                foot, local, world_xy = self.pending
                self.pending = None
                self.anchor_foot = foot
                self.anchor_local = local
                self.anchor_xy = world_xy
                self._reproject(R, feet)
                self.pending_ticks = 0

    def _reproject(self, R, feet):
        pos, rot = feet[self.anchor_foot]
        contact = R @ (rot @ self.anchor_local + pos)
        self.position = np.array([self.anchor_xy[0] - contact[0], self.anchor_xy[1] - contact[1], -contact[2]])

    def _lowest_corner(self, R, feet):
        lowest = -self.SWITCH_MARGIN
        best = None
        for foot, (pos, rot) in enumerate(feet):
            world = self.position + (self.corners[foot] @ rot.T + pos) @ R.T
            i = int(np.argmin(world[:, 2]))
            if world[i, 2] < lowest:
                lowest = world[i, 2]
                best = (foot, self.corners[foot][i].copy(), world[i, :2].copy())
        return best

    def anchor_world(self, feet, R):
        pos, rot = feet[self.anchor_foot]
        return self.position + R @ (rot @ self.anchor_local + pos)


class OdomCompare:
    """Run one PyOdometry per anchor set at the control rate and score each
    against the simulator's trunk pose. The IMU is perfect (true trunk
    rotation), so the sets differ only by their contact geometry."""

    def __init__(self, model, sets):
        self.frames = FootFrames(model)
        self.odoms = [PyOdometry(n, c) for n, c in sets.items()]
        self.start = None
        self.path_len = 0.0
        self.last_gt = None
        self.ticks = 0
        self.max_err = {o.name: 0.0 for o in self.odoms}
        print("\nOdometry comparison: " + ", ".join(f"{o.name} ({len(o.corners[0])} pts/foot)" for o in self.odoms))

    def step(self, data):
        p_t, R_t = self.frames.trunk_world(data)
        feet = self.frames.feet_in_trunk(data)
        if self.start is None:
            self.start = p_t.copy()
            self.last_gt = p_t.copy()
        self.path_len += float(np.linalg.norm((p_t - self.last_gt)[:2]))
        self.last_gt = p_t.copy()
        self.ticks += 1
        for o in self.odoms:
            o.update(feet, R_t)
            self.max_err[o.name] = max(self.max_err[o.name], self._err_xy(o, p_t))

    def _err_xy(self, o, p_t):
        return float(np.linalg.norm(o.position[:2] - (p_t - self.start)[:2]))

    def _line(self, data, final=False):
        p_t, _ = self.frames.trunk_world(data)
        parts = []
        for o in self.odoms:
            exy = self._err_xy(o, p_t) * 1000
            ez = (o.position[2] - p_t[2]) * 1000
            foot = "L" if o.anchor_foot == 0 else "R"
            parts.append(f"{o.name}: xy {exy:5.1f} mm  z {ez:+5.1f} mm  [{foot}]")
        head = f"[odom {self.ticks / 50:.0f}s  path {self.path_len:.2f} m]"
        return head + "  " + "  |  ".join(parts)

    def print_status(self, data):
        print(self._line(data))

    def print_summary(self, data):
        p_t, _ = self.frames.trunk_world(data)
        print("\nOdometry comparison summary (perfect IMU; errors vs MuJoCo trunk pose)")
        print(f"  {self.ticks / 50:.1f} s, ground-truth XY path {self.path_len:.3f} m")
        print(f"  {'set':>8}  {'pts':>3}  {'final xy err':>12}  {'max xy err':>10}  {'xy err / path':>13}  {'final z err':>11}")
        for o in self.odoms:
            exy = self._err_xy(o, p_t)
            ez = o.position[2] - p_t[2]
            rel = f"{100 * exy / self.path_len:.1f} %" if self.path_len > 0.05 else "   n/a"
            print(f"  {o.name:>8}  {len(o.corners[0]):>3}  {exy * 1000:9.1f} mm  {self.max_err[o.name] * 1000:7.1f} mm  {rel:>13}  {ez * 1000:+8.1f} mm")

    def anchors_world(self, data):
        """[(name, world point)] — where each replica believes it stands, drawn
        on the real foot so a wrong anchor shows as a floating sphere."""
        feet = self.frames.feet_world(data)
        out = []
        for o in self.odoms:
            pos, rot = feet[o.anchor_foot]
            out.append((o.name, rot @ o.anchor_local + pos))
        return out
