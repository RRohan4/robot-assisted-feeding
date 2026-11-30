#!/usr/bin/env python3
"""Depth correction for both cameras from a flat surface, using only their pixel calibrations.

A checkerboard flat on the table, seen by the RealSense and the ZED at once (capture from
experiments/board_camera_link.py, e.g. outputs/zed/link_<ts>):
  1. triangulate its corners from the two cameras' pixels (feeding.two_camera, *_bowlarm.json): no depth used.
     The triangulated square size checks the metric scale of the calibrated pair (should be the true square).
  2. fit the board plane through the triangulated corners;
  3. every pixel inside the board (both cameras): the true depth is where its ray meets that plane. Fit
     depth_true = a*depth + b per camera (robust) against the measured depth there;
  4. check on the surrounding table (parallel plane, offset = board thickness, fitted) for a wider depth range.
--write stores each camera's correction in config/calibration/{realsense,zed}_bowlarm.json (backed up).

  .venv/bin/python experiments/plane_depth_cal.py --dir outputs/zed/link_20261127T213113 [--write]
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT/'src')]
from feeding import two_camera as tc  # noqa: E402
from zed_checker_depth import find_board  # noqa: E402

CAL = ROOT/'config/calibration'


def plane_depth(cam, uv, n, off):
    """Depth (camera z) at which each pixel's ray meets the plane n.x + off = 0."""
    P = tc.ray_plane(cam, uv, n, off)
    return cam.project(P)[1], P


def robust_affine(meas, true, f_scale=.003):
    ok = np.isfinite(meas) & np.isfinite(true) & (meas > 0)
    m, t = meas[ok], true[ok]
    sol = least_squares(lambda x: x[0]*m + x[1] - t, [1., 0.], loss='soft_l1', f_scale=f_scale)
    a, b = sol.x
    r = a*m + b - t
    good = np.abs(r) < 5*1.4826*np.median(np.abs(r - np.median(r)))
    sc = least_squares(lambda x: x[0]*m - t, [1.], loss='soft_l1', f_scale=f_scale).x[0]
    return dict(a=float(a), b=float(b), n=int(ok.sum()), residual_std_mm=float(1e3*np.std(r[good])),
                scale_only=float(sc), raw_true_minus_meas_mm_median=float(1e3*np.median(t - m)),
                depth_range_m=[float(m.min()), float(m.max())])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dir', required=True)
    ap.add_argument('--square', type=float, default=.025)
    ap.add_argument('--write', action='store_true')
    a = ap.parse_args()
    out = Path(a.dir)
    rs, zed = tc.load()
    cams = {'realsense': rs, 'zed': zed}
    img = {c: cv2.imread(str(out/f'{c}.png')) for c in cams}
    D = {c: np.load(out/f'{c}_depth.npy') for c in cams}
    det = {c: find_board(cv2.cvtColor(img[c], cv2.COLOR_BGR2GRAY)) for c in cams}
    if any(v is None for v in det.values()):
        raise SystemExit('board not found in both images')
    (cols, rows), uv_r = det['realsense']
    uv_z = det['zed'][1]
    # corner order may be reversed between the views (180-degree ambiguity): keep the ordering whose rays meet
    best = None
    for name, uz in (('same', uv_z), ('reversed', uv_z[::-1])):
        P, gap = tc.triangulate(rs, uv_r, zed, uz)
        if best is None or np.median(gap) < np.median(best[2]):
            best = (name, P, gap, uz)
    order, P, gap, uv_z = best
    G = P.reshape(rows, cols, 3)
    sq = np.r_[np.linalg.norm(np.diff(G, axis=1), axis=2).ravel(), np.linalg.norm(np.diff(G, axis=0), axis=2).ravel()]
    n, off = tc.fit_plane(P)
    flat = P @ n + off
    r = dict(capture=str(out), corner_order=order, corners=int(len(P)),
             ray_gap_mm_median=float(1e3*np.median(gap)),
             triangulated_square_mm=dict(median=float(1e3*np.median(sq)), std=float(1e3*np.std(sq))),
             scale_vs_true_square=float(np.median(sq)/a.square),
             board_plane=dict(normal=n.tolist(), offset=float(off), rms_mm=float(1e3*np.sqrt(np.mean(flat**2))),
                              tilt_from_base_z_deg=float(np.degrees(np.arccos(abs(n[2])))),
                              height_m=float(-off/n[2])))
    # board-interior pixels in each camera
    fits, masks = {}, {}
    for c, cam in cams.items():
        uv = uv_r if c == 'realsense' else uv_z
        hull = cv2.convexHull(uv.astype(np.float32)).astype(np.int32)
        mask = np.zeros(D[c].shape, np.uint8)
        cv2.fillConvexPoly(mask, hull, 1)
        mask = cv2.erode(mask, np.ones((7, 7), np.uint8)).astype(bool) & (D[c] > 0)
        v, u = np.nonzero(mask)
        zt, _ = plane_depth(cam, np.c_[u, v], n, off)
        fits[c] = robust_affine(D[c][v, u].astype(float), zt)
        masks[c] = mask
        # board + surrounding table in ONE fit (wider depth range): table = board plane shifted by the board
        # thickness t (bounded 0-15 mm). Table pixels: within 3 cm of the plane (with the board-only correction)
        # and within 35 cm of the board centre in x/y, so bowls / arm / far junk drop out.
        H, W = D[c].shape
        vv, uu = np.mgrid[0:H:3, 0:W:3]
        sel = (D[c][vv, uu] > 0) & ~mask[vv, uu]
        uvt, dt = np.c_[uu[sel], vv[sel]], D[c][vv, uu][sel].astype(float)
        ctr = P.mean(0)
        Pt = tc.CameraCal(cam.T_base_camera, cam.K, fits[c]['a'], fits[c]['b']).point(uvt, dt)
        near = (np.abs(Pt @ n + off) < .03) & (np.linalg.norm(Pt[:, :2] - ctr[:2], axis=1) < .35)
        vb, ub = np.nonzero(mask)
        uv_all = np.r_[np.c_[ub, vb], uvt[near]]
        d_all = np.r_[D[c][vb, ub].astype(float), dt[near]]
        on_table = np.r_[np.zeros(len(vb), bool), np.ones(near.sum(), bool)]

        def res(x, model):                 # x = (a, b, t); model 'affine' or 'scale' (b = 0)
            b = x[1] if model == 'affine' else 0.
            zt = np.empty(len(d_all))
            zt[~on_table] = plane_depth(cam, uv_all[~on_table], n, off)[0]
            zt[on_table] = plane_depth(cam, uv_all[on_table], n, off + x[2])[0]
            return x[0]*d_all + b - zt
        both = {}
        for model in ('affine', 'scale'):
            s_ = least_squares(res, [fits[c]['scale_only'], 0., .003], args=(model,), loss='soft_l1', f_scale=.003,
                               bounds=([.5, -.3, 0.], [1.5, .3, .015]))
            rr = res(s_.x, model)
            both[model] = dict(a=float(s_.x[0]), b=float(s_.x[1]) if model == 'affine' else 0.,
                               board_thickness_mm=float(1e3*s_.x[2]),
                               residual_mad_mm=float(1e3*1.4826*np.median(np.abs(rr - np.median(rr)))),
                               residual_mad_mm_board=float(1e3*1.4826*np.median(np.abs(rr[~on_table]))),
                               residual_mad_mm_table=float(1e3*1.4826*np.median(np.abs(rr[on_table]))))
        fits[c]['board_and_table'] = dict(pixels_board=int((~on_table).sum()), pixels_table=int(on_table.sum()),
                                          depth_range_m=[float(d_all.min()), float(d_all.max())], **both)
    r['depth'] = fits
    (out/'plane_depth.json').write_text(json.dumps(r, indent=1)+'\n')
    print(json.dumps(r, indent=1), flush=True)
    if a.write:
        stamp = time.strftime('%Y%m%dT%H%M%S')
        for c in cams:
            f = CAL/f'{c}_bowlarm.json'
            shutil.copy(f, f.with_name(f'{f.stem}_backup_{stamp}.json'))
            j = json.loads(f.read_text())
            bt = fits[c]['board_and_table']['affine']
            j['depth_correction'] = dict(a=bt['a'], b=bt['b'], applies='depth_true = a*depth + b',
                                         method='board + table plane, triangulated from pixels only, vs measured depth',
                                         source=str(out), valid_depth_m=fits[c]['board_and_table']['depth_range_m'],
                                         previous=j.get('depth_correction'))
            f.write_text(json.dumps(j, indent=1)+'\n')
            print(f'wrote depth_correction to {f.relative_to(ROOT)}', flush=True)


if __name__ == '__main__':
    main()
