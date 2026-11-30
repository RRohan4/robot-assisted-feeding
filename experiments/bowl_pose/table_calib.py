"""Measure the table plane in the metric two-camera frame from a snapshot with the 25 mm checkerboard lying flat on it:
ORIENTATION from the board's pixels (solvePnP in the RealSense and the ZED, averaged; no depth), OFFSET from the
RealSense's corrected depth in a ring 10-25 cm around the board's centre (within its calibrated depth range). The board's
own height (it sits ~3 mm up) is not used. Also reports the depth plane's agreement as a check.
  python table_calib.py SNAP.npz [...] --out config/calibration/table_metric_YYYYMMDD.json"""
import argparse, json, sys, time
from pathlib import Path
import cv2, numpy as np
ROOT = Path.home()/'feeding'
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'experiments')]
from feeding import two_camera as tc
from feeding.bowl_pose import BowlPose
from zed_checker_depth import find_board

ap = argparse.ArgumentParser()
ap.add_argument('npz', nargs='+')
ap.add_argument('--out', required=True)
a = ap.parse_args()
bp = BowlPose(None)
rs = bp.cams['realsense']
ns, ds, checks = [], [], []
for p in a.npz:
    z = np.load(p)
    nn = []
    for name in ('realsense', 'zed'):
        cam = bp.cams[name]
        pat, c = find_board(cv2.cvtColor(z[f'{name}_bgr'], cv2.COLOR_BGR2GRAY))
        obj = np.array([[i*.025, j*.025, 0] for j in range(pat[1]) for i in range(pat[0])], np.float32)
        _, rv, tv = cv2.solvePnP(obj, c.astype(np.float32), cam.K, None)
        n = cam.T_base_camera[:3, :3] @ cv2.Rodrigues(rv)[0][:, 2]
        centre = cam.T_base_camera[:3, :3] @ (cv2.Rodrigues(rv)[0] @ obj.mean(0) + tv.ravel()) + cam.T_base_camera[:3, 3]
        nn.append(n if n @ (rs.center - centre) > 0 else -n)
        if name == 'realsense':
            bc = centre
    n = np.mean(nn, 0); n /= np.linalg.norm(n)
    d0 = z['realsense_depth']; H, W = d0.shape; v, u = np.mgrid[:H:2, :W:2]; dd = d0[::2, ::2]; ok = dd > 0
    P = rs.point(np.c_[u[ok], v[ok]], dd[ok])
    q = P - bc; q = q - np.outer(q @ n, n); rr = np.linalg.norm(q, axis=1)
    ring = (rr > .10) & (rr < .25)
    d = -np.median(P[ring] @ n)
    for _ in range(3):
        d = -np.median(P[ring & (np.abs(P @ n + d) < .005)] @ n)
    nd, _ = tc.fit_plane(P[ring & (np.abs(P @ n + d) < .005)])
    ang = lambda x, y: float(np.degrees(np.arccos(np.clip(abs(x @ y), -1, 1))))
    checks.append(dict(npz=Path(p).name, board_rs_vs_zed_deg=round(ang(*nn), 3), depth_plane_vs_board_deg=round(ang(nd, n), 3),
                       board_height_over_table_mm=round(float(bc @ n + d)*1e3, 1)))
    ns.append(n); ds.append(d)
n = np.mean(ns, 0); n /= np.linalg.norm(n); d = float(np.mean(ds))
out = dict(frame='metric two-camera frame (' + str(bp.calib) + ')', normal=n.tolist(), offset=d,
           method='normal: 25 mm checkerboard flat on the table, solvePnP in both cameras (pixels only); offset: RealSense '
                  'corrected depth, ring 10-25 cm around the board (the board height is not used)',
           checks=checks, spread_deg=round(max(float(np.degrees(np.arccos(np.clip(x @ n, -1, 1)))) for x in ns), 3),
           source=[str(p) for p in a.npz], time=time.strftime('%Y-%m-%d %H:%M'))
Path(a.out).write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
