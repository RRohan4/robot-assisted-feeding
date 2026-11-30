#!/usr/bin/env python3
"""ZED depth correction from a checkerboard (no camera motion).

The board's pose comes from its corner pixels + the known square size (solvePnP with the ZED SDK's rectified left
intrinsics), so each corner gets a ruler-true distance that depends only on the ZED's pixel calibration. NEURAL depth
at the same corners (per-pixel median over --frames) is compared with it and an affine correction
depth_true = a*depth + b is fitted (robust). Optional --write puts it into config/calibration/zed_bowlarm.json
(depth_correction) and zed_camera.json if present.

  .venv/bin/python experiments/zed_checker_depth.py                 # capture + fit, report only
  .venv/bin/python experiments/zed_checker_depth.py --write         # also save the correction
  .venv/bin/python experiments/zed_checker_depth.py --dir DIR       # refit a saved capture
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
OUT = ROOT/'outputs/zed'
CAL = ROOT/'config/calibration'


def capture(out, mode, frames):
    from feeding.zed_camera import ZedCamera
    with ZedCamera(backend='sdk', depth_mode=mode, resolution='HD720', fps=15, max_depth=3.) as cam:
        grabs = cam.frames(frames)
        K = cam.intrinsics
    d = np.stack([g[1] for g in grabs]).astype(np.float32)
    d[~(d > 0)] = np.nan
    with np.errstate(all='ignore'):
        med, std = np.nanmedian(d, 0), np.nanstd(d, 0)
    cv2.imwrite(str(out/'left.png'), cv2.cvtColor(grabs[-1][0], cv2.COLOR_RGB2BGR))
    np.save(out/'depth_m.npy', np.nan_to_num(med).astype(np.float32))
    np.save(out/'depth_std_m.npy', np.nan_to_num(std).astype(np.float32))
    (out/'meta.json').write_text(json.dumps(dict(intrinsics=K.tolist(), mode=mode, frames=frames), indent=1))


def find_board(gray):
    """Largest inner-corner grid that the sector-based detector finds."""
    best = None
    for cols in range(12, 2, -1):
        for rows in range(cols, 2, -1):
            if best and cols*rows <= best[0][0]*best[0][1]:
                continue
            for pat in ((cols, rows), (rows, cols)):
                ok, c = cv2.findChessboardCornersSB(gray, pat, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
                if ok:
                    best = (pat, c.reshape(-1, 2))
                    break
    return best


def bilinear(img, uv):
    h, w = img.shape
    u, v = uv[:, 0], uv[:, 1]
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    out = np.full(len(u), np.nan)
    ok = (u0 >= 0) & (v0 >= 0) & (u0 < w-1) & (v0 < h-1)
    for k in np.where(ok)[0]:
        p = img[v0[k]:v0[k]+2, u0[k]:u0[k]+2].astype(float)
        if np.all(p > 0):
            fu, fv = u[k]-u0[k], v[k]-v0[k]
            out[k] = (p[0, 0]*(1-fu)*(1-fv) + p[0, 1]*fu*(1-fv) + p[1, 0]*(1-fu)*fv + p[1, 1]*fu*fv)
    return out


def fit(out, square):
    meta = json.loads((out/'meta.json').read_text())
    K = np.array(meta['intrinsics'])
    img = cv2.imread(str(out/'left.png'))
    D = np.load(out/'depth_m.npy')
    found = find_board(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if found is None:
        raise SystemExit(f'No checkerboard found in {out/"left.png"}')
    (cols, rows), uv = found
    obj = np.array([[i*square, j*square, 0] for j in range(rows) for i in range(cols)], float)
    ok, rv, tv = cv2.solvePnP(obj, uv, K, None, flags=cv2.SOLVEPNP_IPPE)
    rv, tv = cv2.solvePnPRefineLM(obj, uv, K, None, rv, tv)
    R = cv2.Rodrigues(rv)[0]
    C = obj @ R.T + tv.ravel()
    proj = C @ K.T
    reproj = np.linalg.norm(proj[:, :2]/proj[:, 2:] - uv, axis=1)
    z_true = C[:, 2]
    z_neural = bilinear(D, uv)
    m = np.isfinite(z_neural)
    sol = least_squares(lambda x: x[0]*z_neural[m] + x[1] - z_true[m], [1., 0.], loss='soft_l1', f_scale=.003)
    a, b = sol.x
    res = a*z_neural[m] + b - z_true[m]
    # plane fit of the NEURAL points: flatness + the board's distance along its normal (independent of corner noise)
    P = np.c_[(uv[m, 0]-K[0, 2])/K[0, 0]*z_neural[m], (uv[m, 1]-K[1, 2])/K[1, 1]*z_neural[m], z_neural[m]]
    c0 = P.mean(0)
    n = np.linalg.svd(P - c0)[2][2]
    flat = (P - c0) @ n
    r = dict(pattern=[cols, rows], square_m=square, corners=int(len(uv)), corners_with_depth=int(m.sum()),
             pnp_reprojection_px_median=float(np.median(reproj)), board_distance_m=float(np.linalg.norm(tv)),
             true_depth_range_m=[float(z_true.min()), float(z_true.max())],
             ratio_true_over_neural_median=float(np.median(z_true[m]/z_neural[m])),
             diff_true_minus_neural_mm_median=float(1e3*np.median(z_true[m]-z_neural[m])),
             affine=dict(a=float(a), b=float(b), residual_std_mm=float(1e3*np.std(res))),
             neural_plane_rms_mm=float(1e3*np.sqrt(np.mean(flat**2))),
             neural_square_size_mm=float(1e3*np.median(np.linalg.norm(np.diff(P.reshape(-1, 3), axis=0), axis=1)))
             if m.all() else None)
    vis = img.copy()
    cv2.drawChessboardCorners(vis, (cols, rows), uv.reshape(-1, 1, 2).astype(np.float32), True)
    cv2.imwrite(str(out/'corners.jpg'), vis)
    (out/'results.json').write_text(json.dumps(r, indent=1)+'\n')
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--square', type=float, default=.025, help='square size (m)')
    ap.add_argument('--frames', type=int, default=30)
    ap.add_argument('--mode', default='NEURAL')
    ap.add_argument('--dir', help='refit a saved capture')
    ap.add_argument('--write', action='store_true', help='save the affine correction into the ZED calibration files')
    a = ap.parse_args()
    if a.dir:
        out = Path(a.dir)
    else:
        from feeding.zed_camera import use_sdk_env
        use_sdk_env()
        out = OUT/('checker_'+time.strftime('%Y%m%dT%H%M%S'))
        out.mkdir(parents=True)
        capture(out, a.mode, a.frames)
    r = fit(out, a.square)
    print(json.dumps(r, indent=1), f'\n-> {out}', flush=True)
    if a.write:
        for f in (CAL/'zed_bowlarm.json', CAL/'zed_camera.json'):
            if f.exists():
                j = json.loads(f.read_text())
                j['depth_correction'] = dict(a=r['affine']['a'], b=r['affine']['b'], applies='depth_true = a*depth + b',
                                             source=str(out.relative_to(ROOT)), method='checkerboard PnP vs NEURAL')
                f.write_text(json.dumps(j, indent=1)+'\n')
                print(f'wrote depth_correction to {f.relative_to(ROOT)}', flush=True)


if __name__ == '__main__':
    main()
