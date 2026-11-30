"""Use the RealSense and the ZED for what each is good at (calibration: experiments/dual_camera_calib.py, bowl arm).

* RealSense: 3D in the robot frame from its pixel + depth (depth corrected as calibrated).
* ZED: pixels only. Its pixel calibration is good (~1-2 px), its absolute depth scale is not trusted. A ZED pixel is a
  ray in the robot frame; intersect it with a plane (e.g. the table or a surface the RealSense measured), or
  triangulate it with the same point's RealSense pixel (no depth from either camera).
* ZED NEURAL depth: shape / relative heights only (a few % scale error is ~1-3 mm on a 65 mm bowl).

Frame: the bowl arm's base frame (config/calibration/{realsense,zed}_bowlarm.json).
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CAL = Path(__file__).resolve().parents[2]/'config/calibration'


@dataclass
class CameraCal:
    T_base_camera: np.ndarray
    K: np.ndarray
    depth_a: float = 1.
    depth_b: float = 0.

    @classmethod
    def load(cls, name):
        j = json.loads((CAL/f'{name}_bowlarm.json').read_text())
        dc = j.get('depth_correction') or {}
        return cls(np.array(j['T_base_camera']), np.array(j['intrinsics']), dc.get('a', 1.), dc.get('b', 0.))

    @property
    def center(self):
        return self.T_base_camera[:3, 3]

    def ray(self, uv):
        """Unit ray directions (base frame) through pixels uv (N x 2), from self.center."""
        uv = np.atleast_2d(np.asarray(uv, float))
        d = np.c_[(uv[:, 0]-self.K[0, 2])/self.K[0, 0], (uv[:, 1]-self.K[1, 2])/self.K[1, 1], np.ones(len(uv))]
        d = d @ self.T_base_camera[:3, :3].T
        return d/np.linalg.norm(d, axis=1, keepdims=True)

    def point(self, uv, depth):
        """Pixels + raw depth (m) -> base-frame points, with this camera's depth correction."""
        uv = np.atleast_2d(np.asarray(uv, float))
        z = self.depth_a*np.atleast_1d(np.asarray(depth, float)) + self.depth_b
        C = np.c_[(uv[:, 0]-self.K[0, 2])/self.K[0, 0]*z, (uv[:, 1]-self.K[1, 2])/self.K[1, 1]*z, z]
        return C @ self.T_base_camera[:3, :3].T + self.center

    def project(self, X):
        T_cb = np.linalg.inv(self.T_base_camera)
        C = np.atleast_2d(X) @ T_cb[:3, :3].T + T_cb[:3, 3]
        p = C @ self.K.T
        return p[:, :2]/p[:, 2:], C[:, 2]


def load():
    return CameraCal.load('realsense'), CameraCal.load('zed')


def triangulate(cam_a, uv_a, cam_b, uv_b):
    """Midpoint of the closest approach of the two pixel rays (N points). Returns (points N x 3, gap m N): the gap
    between the rays is a per-point consistency check (large = the pixels are not the same point)."""
    da, db = cam_a.ray(uv_a), cam_b.ray(uv_b)
    oa, ob = cam_a.center, cam_b.center
    w = oa - ob
    a, b, c = 1., np.sum(da*db, 1), 1.
    d, e = da @ w, db @ w
    den = a*c - b*b
    s, t = (b*e - c*d)/den, (a*e - b*d)/den
    pa, pb = oa + s[:, None]*da, ob + t[:, None]*db
    return (pa + pb)/2, np.linalg.norm(pa - pb, axis=1)


def ray_plane(cam, uv, normal, offset):
    """Intersect pixel rays with the plane normal . x + offset = 0 (base frame)."""
    n = np.asarray(normal, float)
    d = cam.ray(uv)
    t = -(n @ cam.center + offset)/(d @ n)
    return cam.center + t[:, None]*d


def fit_plane(P):
    """(normal, offset) of the best plane through points P (N x 3), normal pointing +z."""
    P = np.asarray(P, float)
    c = P.mean(0)
    n = np.linalg.svd(P - c, full_matrices=False)[2][2]
    n = -n if n[2] < 0 else n
    return n, -n @ c



# ---------------------------------------------------------------- metric two-camera depth (checkerboard-defined)
def load_metric():
    """(rs, zed) in the RealSense camera frame, metric: each camera's depth corrected against the 25 mm checkerboard
    and the ZED placed by the board link (config/calibration/two_camera_metric.json). Points from either camera's
    pixel + depth land in the same frame and agree to ~2 mm median over the table/bowls (0.7-1.1 m).
    Use for 3D shape / distances / heights from EITHER camera, e.g. ZED NEURAL depth on the bowl.
    To command the arm, map with to_robot() (FK frame; ~4-7 % scale difference, see the handoff)."""
    j = json.loads((CAL/'two_camera_metric.json').read_text())
    dc = j['depth_correction']
    rs = CameraCal(np.eye(4), np.array(j['intrinsics']['realsense']), dc['realsense']['a'], dc['realsense']['b'])
    zed = CameraCal(np.array(j['T_realsense_zed']), np.array(j['intrinsics']['zed']), dc['zed']['a'], dc['zed']['b'])
    return rs, zed


def to_robot(P_rs):
    """Points in the (metric) RealSense camera frame -> bowl-arm base frame via the arm calibration of the RealSense."""
    T = CameraCal.load('realsense').T_base_camera
    return np.atleast_2d(P_rs) @ T[:3, :3].T + T[:3, 3]
