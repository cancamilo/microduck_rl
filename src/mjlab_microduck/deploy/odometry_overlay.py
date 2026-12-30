"""Draw the odometry anchor points in the viewer (--odom-anchor-points)."""

import mujoco
import numpy as np

from mjlab_microduck.deploy.odometry import FootFrames

ODOM_SET_RGBA = {
    "v15": (0.1, 0.5, 1.0, 1.0),       # blue
    "alpha4": (0.1, 0.9, 0.3, 1.0),    # green
    "alpha16": (1.0, 0.3, 1.0, 1.0),   # magenta
}
_ODOM_FALLBACK_RGBA = (1.0, 0.8, 0.1, 1.0)


class OdomAnchorOverlay:
    """Draw anchor sets into viewer.user_scn every frame: each set's points on
    both feet in the set's colour (4-point sets also as a rectangle), the
    lowest point of each set in red, the foot-site origin in white, and, with
    --odom-compare, each replica's current anchor as a big sphere."""

    ANCHOR_RGBA = (1.0, 0.1, 0.1, 1.0)
    SITE_RGBA = (1.0, 1.0, 1.0, 1.0)

    def __init__(self, model, sets):
        self.frames = FootFrames(model)
        self.sets = sets
        print("\nOdometry anchor points drawn: " + ", ".join(
            f"{n} ({len(c[0])} pts/foot, {self._colour_name(n)})" for n, c in sets.items())
            + "; red = lowest point of a set, white = foot site")

    @staticmethod
    def _colour_name(name):
        return {"v15": "blue", "alpha4": "green", "alpha16": "magenta"}.get(name, "yellow")

    def draw(self, data, scn, compare=None):
        scn.ngeom = 0
        feet = self.frames.feet_world(data)
        for pos, _rot in feet:
            self._sphere(scn, pos, 0.002, self.SITE_RGBA)
        for name, corners in self.sets.items():
            rgba = ODOM_SET_RGBA.get(name, _ODOM_FALLBACK_RGBA)
            world = [corners[f] @ rot.T + pos for f, (pos, rot) in enumerate(feet)]
            lowest = min(((f, i) for f in range(2) for i in range(len(world[f]))), key=lambda fi: world[fi[0]][fi[1], 2])
            for f in range(2):
                if len(world[f]) == 4:
                    self._polygon(scn, world[f], 0.0006, rgba)
                for i, p in enumerate(world[f]):
                    if (f, i) == lowest:
                        self._sphere(scn, p, 0.0035, self.ANCHOR_RGBA)
                    else:
                        self._sphere(scn, p, 0.002, rgba)
        if compare is not None:
            for name, p in compare.anchors_world(data):
                self._sphere(scn, p, 0.006, ODOM_SET_RGBA.get(name, _ODOM_FALLBACK_RGBA))

    @staticmethod
    def _sphere(scn, pos, radius, rgba):
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([radius, 0, 0]),
                            np.asarray(pos, dtype=np.float64), np.eye(3).flatten(),
                            np.array(rgba, dtype=np.float32))
        scn.ngeom += 1

    @staticmethod
    def _polygon(scn, pts, width, rgba):
        n = len(pts)
        for i in range(n):
            if scn.ngeom >= scn.maxgeom:
                return
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                                np.eye(3).flatten(), np.array(rgba, dtype=np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width,
                                 np.asarray(pts[i], dtype=np.float64),
                                 np.asarray(pts[(i + 1) % n], dtype=np.float64))
            scn.ngeom += 1
