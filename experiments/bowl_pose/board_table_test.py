"""Flat-bowl test with the table ORIENTATION from the checkerboard (pixels + 25 mm squares, solvePnP, no depth) and the
table OFFSET from the RealSense depth near the bowl (the board's own height is not used: it sits ~3 mm up).
  python board_table_test.py SNAP.npz [more.npz: same board position]"""
import json, sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path.home()/'feeding'
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'experiments')]
from feeding import two_camera as tc
from feeding.bowl_pose import BowlPose, Sam2Prompter
from zed_checker_depth import find_board

bp = BowlPose(Sam2Prompter.load(dtype='float32'))
rs = bp.cams['realsense']
W = json.loads(Path('/tmp/wheel_arm.json').read_text())
for p in sys.argv[1:]:
    z = np.load(p)
    fr = {k: (z[f'{k}_bgr'], z[f'{k}_depth']) for k in ('realsense', 'zed')}
    pat, c = find_board(cv2.cvtColor(z['realsense_bgr'], cv2.COLOR_BGR2GRAY))
    obj = np.array([[i*.025, j*.025, 0] for j in range(pat[1]) for i in range(pat[0])], np.float32)
    _, rv, tv = cv2.solvePnP(obj, c.astype(np.float32), rs.K, None)
    nb = cv2.Rodrigues(rv)[0][:, 2]
    nb = nb if nb @ (-tv.ravel()) > 0 else -nb                  # pointing at the camera (up)
    # offset: RealSense depth points near the bowl, within 5 mm of a plane with the board's normal (median)
    n0, d0 = bp.table_plane(z['realsense_depth'], rs)
    pr = bp.prior_from_arm(W['bowl_tri'], n0, d0)
    H, Wd = z['realsense_depth'].shape; v, u = np.mgrid[:H:2, :Wd:2]; dd = z['realsense_depth'][::2, ::2]; ok = dd > 0
    P = rs.point(np.c_[u[ok], v[ok]], dd[ok])
    q = P - pr; q = q - np.outer(q @ nb, nb); rr = np.linalg.norm(q, axis=1)
    d = -np.median(P[(rr > .10) & (rr < .25)] @ nb)
    for _ in range(3):
        sel = (rr > .10) & (rr < .25) & (np.abs(P @ nb + d) < .005)
        d = -np.median(P[sel] @ nb)
    # the table's local orientation around the bowl vs around the board (corrected depth, ring 10-25 cm)
    def local(centre):
        n_, d_ = nb.copy(), d
        for thr in (.01, .005, .003):
            q = P - centre; q = q - np.outer(q @ n_, n_); rr_ = np.linalg.norm(q, axis=1)
            sel = (np.abs(P @ n_ + d_) < thr) & (rr_ > .10) & (rr_ < .25)
            n_, d_ = tc.fit_plane(P[sel])
            if d_ < 0: n_, d_ = -n_, -d_
        return n_
    bcen = tc.ray_plane(rs, c.mean(0, keepdims=True), nb, d)[0]
    ang = lambda a_, b_: float(np.degrees(np.arccos(np.clip(abs(a_ @ b_), -1, 1))))
    print(f'{Path(p).stem}: local table (depth) around the bowl vs board normal {ang(local(pr), nb):.2f} deg; around the board '
          f'{ang(local(bcen), nb):.2f} deg; bowl-board distance {np.linalg.norm(pr - bcen)*1e3:.0f} mm', flush=True)
    for tag, table, cams in (('board table, both cameras', (nb, d), ('realsense', 'zed')),
                             ('board table, RealSense only', (nb, d), ('realsense',)),
                             ('board table, ZED only', (nb, d), ('zed',)),
                             ('local depth table at the bowl', (local(pr), d), ('realsense', 'zed'))):
        r = bp.estimate({k: fr[k] for k in cams}, prior_arm=W['bowl_tri'], table=table)
        print(f'{Path(p).stem:12s} {tag:32s}: tilt {r["tilt_deg"]:5.2f} deg, low side {r["low_side_az_arm_deg"]}, rim '
              f'{r["height_mm"]:.1f} mm up (ruler 65), lowest {r["lowest_point_mm"]:.1f} mm, cost {r["cost"]:.1f}, '
              f'{r["seconds"]*1e3:.0f} ms', flush=True)
