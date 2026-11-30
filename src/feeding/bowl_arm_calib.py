"""Bowl-arm base calibration against the external RealSense: pose planning (bowl-arm frame), the claw-tip fit
(pixels + depth, optional joint offsets) and the frame composition. No hardware here (scripts/calibrate_bowl_arm.py
does the I/O)."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from . import bowl_arm as BA

DEPTH_WEIGHT = 1/.005          # 1 px of reprojection ~ 5 mm of depth (refit_joint.py, calibrate_dish.py)
OFFSET_JOINTS = (1, 2, 3)      # shoulder_lift, elbow_flex, wrist_flex (pan offset = base yaw; roll barely visible)
IMG_W, IMG_H = 640, 480


def project(T_base_camera, K, pts):
    """Points in the frame T_base_camera maps the camera into -> pixels (N, 2), camera depth (N,)."""
    pc = (np.atleast_2d(pts) - T_base_camera[:3, 3]) @ T_base_camera[:3, :3]
    return pc[:, :2]/pc[:, 2:]*[K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]], pc[:, 2]


def compose(T_base_camera, T_camera_bowlbase):
    """Spoon-arm base <- bowl-arm base."""
    return np.asarray(T_base_camera) @ np.asarray(T_camera_bowlbase)


def base_report(T_sb):
    """Base origin height above the table plane, tilt of its z axis from the table normal, yaw (spoon frame)."""
    import json
    from .paths import CALIBRATION_DIR
    plane = json.loads((CALIBRATION_DIR/'table_plane.json').read_text())
    n, d = np.array(plane['normal']), plane['offset']
    o = T_sb[:3, 3]
    return dict(origin=o.tolist(), height_above_table=float(n @ o + d),
                tilt_vs_table_deg=float(np.degrees(np.arccos(np.clip(T_sb[:3, 2] @ n, -1, 1)))),
                yaw_deg=float(np.degrees(np.arctan2(T_sb[1, 0], T_sb[0, 0]))))


# ---------------------------------------------------------------------------------------------------------- planning
class PoseRig:
    """Bowl-arm kinematics (own frame) with the table and keep-out geoms placed through a base pose (a guess before
    calibrating), the camera pose in the bowl-arm frame for visibility checks."""

    def __init__(self, jm, T_sb, T_base_camera, K, bowl_xy, rim_z, table_z_bowl, bowl_r, spoon_box=None,
                 margin=.03, guess_margin=.03, offsets_deg=None):
        self.jm, self.T_sb, self.K = jm, np.asarray(T_sb, float), np.asarray(K, float)
        # model joint offsets from an earlier fit: the model sees q + offsets; q (motor side) keeps zero offsets
        self.off = np.zeros(5) if offsets_deg is None else np.deg2rad(np.asarray(offsets_deg, float))
        obs = [BA.cylinder_obstacle('keepout_bowl', self.T_sb, bowl_xy, table_z_bowl - .01, rim_z + margin + guess_margin,
                                    bowl_r + margin + guess_margin)]
        if spoon_box is not None:
            lo, hi = spoon_box
            obs.append(BA.box_obstacle('keepout_spoon_arm', self.T_sb, np.asarray(lo) - guess_margin,
                                       np.asarray(hi) + guess_margin))
        self.kin = BA.arm_kinematics(None, obs)          # own-frame level table: the arm sits on the same table
        self.limits = jm.limits(self.kin.joint_limits_rad)
        self.jaw = float(np.clip(jm.jaw_pct_to_rad(0.), *self.limits[5]))
        # camera in the bowl-arm frame
        self.T_arm_camera = np.linalg.inv(self.T_sb) @ np.asarray(T_base_camera, float)
        self.cam = self.T_arm_camera[:3, 3]
        self.table_off = -BA.TABLE_Z_ARM

    def q6(self, q5):
        return np.r_[np.asarray(q5, float)[:5] + self.off, self.jaw]

    def tip(self, q5):
        return BA.tip_position(self.kin, self.q6(q5))

    def clear(self, q5):
        return float(np.min(self.kin.clearances(self.q6(q5))))

    def tip_height(self, q5):
        return float(self.tip(q5)[2] + self.table_off)

    def occluded(self, q5):
        import mujoco
        m, d = self.kin.model, self.kin._data
        self.kin._update(self.q6(q5))
        p = self.tip(q5)
        v = p - self.cam
        dist = np.linalg.norm(v)
        gid = np.array([-1], np.int32)
        hit = mujoco.mj_ray(m, d, np.ascontiguousarray(self.cam), np.ascontiguousarray(v/dist), None, 0, -1, gid)
        if hit >= 0 and hit < dist - .012:
            return True
        # the wrist-camera board (not in the model) hides the claw tip unless the RealSense sits on the gripper's -y
        # side (Nov 23: camera along gripper +z = tip hidden behind the board; along -y = tip in plain view)
        G = self.kin.T_base_gripper(self.q6(q5))
        c = G[:3, :3].T @ (self.cam - G[:3, 3])
        return bool(c[1]/np.linalg.norm(c) > -.6)

    def view(self, q5):
        uv, z = project(self.T_arm_camera, self.K, self.tip(q5))
        return uv[0], float(z[0])


def plan_poses(rig, start, n_poses=14, candidates=3000, min_tip_height=.10, max_tip_height=.30, clearance=.015,
               img_margin=40, seed=0, roll_deg=(-100., 100.), front_only=True):
    """Joint poses with the closed claw tip >= min_tip_height above the table, clear of the table, itself and the
    keep-out geoms, projected inside the image and not hidden by the arm (base pose = rig's guess); spread out
    (farthest-point on tip position + approach direction) and ordered as a joint-space tour from `start`, with a
    clear route between each. Returns (tour list of dicts, stats)."""
    from .scoop import real
    rng = np.random.default_rng(seed)
    lim = rig.limits
    stats = dict(height=0, clearance=0, image=0, occluded=0)
    pool = []
    for _ in range(candidates):
        q = rng.uniform(lim[:5, 0], lim[:5, 1])
        q[4] = np.deg2rad(rng.uniform(*roll_deg))
        h = rig.tip_height(q)
        if front_only and rig.tip(q)[0] < .05:            # never behind / beside the base (people sit there)
            stats['height'] += 1
            continue
        if not min_tip_height <= h <= max_tip_height:
            stats['height'] += 1
            continue
        c = rig.clear(q)
        if c < clearance:
            stats['clearance'] += 1
            continue
        uv, z = rig.view(q)
        if not (img_margin < uv[0] < IMG_W - img_margin and img_margin < uv[1] < IMG_H - img_margin and .25 < z < 1.6):
            stats['image'] += 1
            continue
        if rig.occluded(q):
            stats['occluded'] += 1
            continue
        T = rig.kin.T_base_gripper(rig.q6(q))
        pool.append(dict(q=q, tip=rig.tip(q), approach=T[:3, 0].copy(), clear=c, height=h, uv=uv, z=z))
    feat = lambda s: np.r_[s['tip'], .03*s['approach']]
    chosen, seen = [], [np.r_[rig.tip(start), 0, 0, 0]]
    pool = list(pool)
    n_pool = len(pool)
    while pool and len(chosen) < n_poses:
        i = int(np.argmax([min(np.linalg.norm(feat(s) - f) for f in seen) for s in pool]))
        s = pool.pop(i)
        chosen.append(s)
        seen.append(feat(s))
    tour, cur = [], np.asarray(start, float)[:5]
    while chosen:
        i = int(np.argmin([np.max(np.abs(s['q'] - cur)) for s in chosen]))
        s = chosen.pop(i)
        try:
            s['route'] = real.route(rig.clear, cur, s['q'], lim, clearance)
        except ValueError:
            stats.setdefault('no_route', 0)
            stats['no_route'] += 1
            if pool:
                chosen.append(pool.pop(int(np.argmax([min(np.linalg.norm(feat(x) - feat(y)) for y in tour + chosen or [s])
                                                       for x in pool]))))
            continue
        tour.append(s)
        cur = s['q']
    stats['feasible'] = n_pool
    return tour, stats


# ------------------------------------------------------------------------------------------------------------ fitting
def _unpack(x, n_off):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rotation.from_rotvec(x[:3]).as_matrix(), x[3:6]
    off = np.zeros(5)
    off[list(OFFSET_JOINTS[:n_off])] = x[6:6 + n_off]
    return T, off


def tips_for(kin, Q, offsets_deg=np.zeros(5), tip_offset=BA.TIP_OFFSET):
    """Claw tips (bowl-arm frame) for model joints Q computed with zero offsets, shifted by extra offsets (deg)."""
    out = []
    for q in np.atleast_2d(Q):
        qq = np.array(q, float).copy()
        qq[:5] += np.deg2rad(offsets_deg)
        out.append(BA.tip_position(kin, qq, tip_offset))
    return np.array(out)


def fit_camera_bowlbase(kin, Q, px, dm, K, T0=None, fit_offsets=True, offset_sigma_deg=5., tip_offset=BA.TIP_OFFSET):
    """Fit T_camera_bowlbase (+ shoulder_lift / elbow_flex / wrist_flex offsets, deg, with a Gaussian prior) to claw
    tip clicks `px` (N, 2) and measured depths `dm` (N, NaN = none) at model joints Q (N, 6; zero offsets).
    Returns (T_camera_bowlbase, offsets_deg (5), residual dict)."""
    Q, px, dm = np.asarray(Q, float), np.asarray(px, float), np.asarray(dm, float)
    has = ~np.isnan(dm)
    n_off = len(OFFSET_JOINTS) if fit_offsets else 0

    def resid(x):
        T, off = _unpack(x, n_off)
        P = tips_for(kin, Q, off, tip_offset)
        C = P @ T[:3, :3].T + T[:3, 3]
        uv = C[:, :2]/C[:, 2:]*[K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
        r = [(uv - px).ravel()]
        if has.any():
            r.append(DEPTH_WEIGHT*(C[has, 2] - dm[has]))
        if n_off:
            r.append(3.*x[6:]/offset_sigma_deg)
        return np.concatenate(r)
    P0 = tips_for(kin, Q, np.zeros(5), tip_offset)
    inits = [] if T0 is None else [np.asarray(T0, float)]
    if len(P0) >= 6:
        import cv2
        ok, rv, tv = cv2.solvePnP(P0, px, np.asarray(K, float), None, flags=cv2.SOLVEPNP_SQPNP)
        if ok:
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = cv2.Rodrigues(rv)[0], tv.ravel()
            inits.append(T)
    best = None
    for T in inits:
        x0 = np.r_[Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3], np.zeros(n_off)]
        s = least_squares(resid, x0, loss='soft_l1', f_scale=3.)
        if best is None or s.cost < best.cost:
            best = s
    T, off = _unpack(best.x, n_off)
    P = tips_for(kin, Q, off, tip_offset)
    uv, z = project(np.linalg.inv(T), K, P)
    e = np.linalg.norm(uv - px, axis=1)
    dres = np.where(has, z - np.where(has, dm, 0), np.nan)
    return T, off, dict(pixel_err=e.tolist(), depth_resid_mm=[None if np.isnan(v) else float(v*1e3) for v in dres],
                        median_px=float(np.median(e)), max_px=float(e.max()),
                        median_abs_depth_mm=float(np.nanmedian(np.abs(dres))*1e3) if has.any() else None)


def measured_depth(depth, uv, r=3, min_valid=5, pct=20):
    """Depth at a thin claw tip: a low percentile of the valid readings in a (2r+1)^2 window (the tip is the
    foreground; the median can fall on the background behind it)."""
    u, v = int(round(uv[0])), int(round(uv[1]))
    w = depth[max(v - r, 0):v + r + 1, max(u - r, 0):u + r + 1]
    w = w[np.isfinite(w) & (w > 0)]
    return float(np.percentile(w, pct)) if len(w) >= min_valid else None
