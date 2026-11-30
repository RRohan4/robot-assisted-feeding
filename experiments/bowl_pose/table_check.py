"""Check the table plane's NORMAL three independent ways in the metric RealSense frame (no tuning; a check):
  1. RealSense depth with the board-fitted affine correction (what BowlPose uses)
  2. RealSense raw depth (a pure scale about the camera keeps plane orientation)
  3. the 25 mm checkerboard lying on the table, from PIXELS only (solvePnP) in each camera (ZED via the link)
  python table_check.py SNAP.npz"""
import json, sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path.home()/'feeding'
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'experiments')]
from feeding import two_camera as tc
from feeding.bowl_pose import BowlPose, METRIC_CAL
from zed_checker_depth import find_board

z = np.load(sys.argv[1])
bp = BowlPose(None)
rs, zd = bp.cams['realsense'], bp.cams['zed']
ang = lambda a, b: float(np.degrees(np.arccos(np.clip(abs(a @ b), -1, 1))))
n1, d1 = bp.table_plane(z['realsense_depth'], rs)
raw = tc.CameraCal(np.eye(4), rs.K, 1., 0.)
n2, d2 = bp.table_plane(z['realsense_depth'], raw)
out = dict(depth_corrected=n1, depth_raw=n2)
for name, cam in (('realsense', rs), ('zed', zd)):
    pat, c = find_board(cv2.cvtColor(z[f'{name}_bgr'], cv2.COLOR_BGR2GRAY))
    obj = np.array([[i*.025, j*.025, 0] for j in range(pat[1]) for i in range(pat[0])], np.float32)
    ok, rv, tv = cv2.solvePnP(obj, c.astype(np.float32), cam.K, None, flags=cv2.SOLVEPNP_ITERATIVE)
    nb = cam.T_base_camera[:3, :3] @ cv2.Rodrigues(rv)[0][:, 2]
    out[f'board_{name}'] = nb
print('angles between the table normals (deg):')
ks = list(out)
for i in range(len(ks)):
    for j in range(i + 1, len(ks)):
        print(f'  {ks[i]:16s} vs {ks[j]:16s} {ang(out[ks[i]], out[ks[j]]):5.2f}')
# where do the table points lie (depth range)
d = z['realsense_depth']; H, W = d.shape; v, u = np.mgrid[:H:3, :W:3]; dd = d[::3, ::3]; ok = dd > 0
P = rs.point(np.c_[u[ok], v[ok]], dd[ok]); on = np.abs(P @ n1 + d1) < .005
# the table LOCALLY: a ring 10-25 cm around a point (the bowl / board centre), inside the correction's depth range
def local_plane(cam, depth, centre, n, d, r0=.10, r1=.25):
    H, W = depth.shape; v, u = np.mgrid[:H:2, :W:2]; dd = depth[::2, ::2]; ok = dd > 0
    P = cam.point(np.c_[u[ok], v[ok]], dd[ok])
    for thr in (.01, .005, .003):
        q = P - centre; q = q - np.outer(q @ n, n); rr = np.linalg.norm(q, axis=1)
        sel = (np.abs(P @ n + d) < thr) & (rr > r0) & (rr < r1)
        n, d = tc.fit_plane(P[sel])
        if d < 0: n, d = -n, -d
    return n, d, int(sel.sum()), np.percentile(P[sel][:, 2], [5, 95]).round(3).tolist()
pat, c = find_board(cv2.cvtColor(z['realsense_bgr'], cv2.COLOR_BGR2GRAY))
bc = tc.ray_plane(rs, c.mean(0, keepdims=True), n1, d1)[0]
W = json.loads(Path('/tmp/wheel_arm.json').read_text())
for tag, centre in (('around the board', bc), ('around the bowl', bp.prior_from_arm(W['bowl_tri'], n1, d1))):
    for nm, cam in (('corrected', rs), ('raw', raw)):
        nl, dl, cnt, rng = local_plane(cam, z['realsense_depth'], centre, n1, d1)
        print(f'local plane ({nm} depth, {tag}): {cnt} pts at {rng} m; vs board normal {ang(nl, out["board_realsense"]):.2f} deg, '
              f'vs global corrected {ang(nl, n1):.2f} deg')
print(f'table points used: {on.sum()}, their camera depth {np.percentile(P[on][:, 2], [5, 50, 95]).round(3).tolist()} m '
      f'(the board correction was fitted at ~0.81-0.94 m)')
