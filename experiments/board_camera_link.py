#!/usr/bin/env python3
"""Link the ZED to the RealSense with a checkerboard both can see (no camera or arm motion).

Each camera's board pose comes from its corner pixels + the known square size (solvePnP), so
T_realsense_zed = T_rs_board @ inv(T_zed_board) depends only on the two pixel calibrations. The board's 180-degree
corner-order ambiguity is resolved by taking the ordering closest to the current calibration's relative pose. The
same capture checks each camera's depth against the board (ruler-true corner distances).

--write: ZED pose in the robot frame = (RealSense pose from config/calibration/realsense_bowlarm.json) @
T_realsense_zed -> config/calibration/zed_bowlarm.json (backed up), plus the ZED depth correction from the board.

  .venv/bin/python experiments/board_camera_link.py [--write]
  .venv/bin/python experiments/board_camera_link.py --dir outputs/zed/link_<ts> [--write]   # refit a capture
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
from zed_checker_depth import bilinear, find_board  # noqa: E402

CAL = ROOT/'config/calibration'


def capture(out, frames):
    import types
    import dual_camera_calib as d
    a = types.SimpleNamespace(rs_frames=frames, zed_mode='NEURAL', zed_resolution='HD720', zed_frames=frames)
    meta = {}
    for c in d.open_cameras(['realsense', 'zed'], a):
        try:
            bgr, depth = c.capture()
            cv2.imwrite(str(out/f'{c.name}.png'), bgr)
            np.save(out/f'{c.name}_depth.npy', depth)
            meta[c.name] = dict(intrinsics=c.K.tolist(), size=list(c.size))
        finally:
            c.close()
    (out/'meta.json').write_text(json.dumps(meta, indent=1))


def board_pose(img, K, square):
    found = find_board(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if found is None:
        return None
    (cols, rows), uv = found
    obj = np.array([[i*square, j*square, 0] for j in range(rows) for i in range(cols)], float)
    _, rv, tv = cv2.solvePnP(obj, uv, K, None, flags=cv2.SOLVEPNP_IPPE)
    rv, tv = cv2.solvePnPRefineLM(obj, uv, K, None, rv, tv)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = cv2.Rodrigues(rv)[0], tv.ravel()
    p = (obj @ T[:3, :3].T + T[:3, 3]) @ K.T
    err = np.linalg.norm(p[:, :2]/p[:, 2:] - uv, axis=1)
    return dict(T=T, uv=uv, obj=obj, pattern=(cols, rows), reproj_px=float(np.median(err)))


def flipped(b):
    """Same detection with the corner order reversed (the board's 180-degree ambiguity)."""
    cols, rows = b['pattern']
    T = b['T'].copy()
    # reversing the order maps board point (x, y) -> ((cols-1)s - x, (rows-1)s - y): rotate 180 deg about z, shift
    s = np.linalg.norm(b['obj'][1] - b['obj'][0])
    F = np.eye(4)
    F[:3, :3] = np.diag([-1, -1, 1])
    F[:3, 3] = [(cols-1)*s, (rows-1)*s, 0]
    return dict(b, T=T @ F)


def depth_check(name, b, D, K):
    z_true = (b['obj'] @ b['T'][:3, :3].T + b['T'][:3, 3])[:, 2]
    z = bilinear(D, b['uv'])
    m = np.isfinite(z)
    if m.sum() < 6:
        return dict(camera=name, corners_with_depth=int(m.sum()))
    sol = least_squares(lambda x: x[0]*z[m] + x[1] - z_true[m], [1., 0.], loss='soft_l1', f_scale=.003)
    return dict(camera=name, corners_with_depth=int(m.sum()), board_depth_m=[float(z_true.min()), float(z_true.max())],
                true_minus_measured_mm_median=float(1e3*np.median(z_true[m] - z[m])),
                ratio_median=float(np.median(z_true[m]/z[m])),
                affine=dict(a=float(sol.x[0]), b=float(sol.x[1]),
                            residual_std_mm=float(1e3*np.std(sol.x[0]*z[m] + sol.x[1] - z_true[m]))))


def rot_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1)/2, -1, 1))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--square', type=float, default=.025)
    ap.add_argument('--frames', type=int, default=30)
    ap.add_argument('--dir')
    ap.add_argument('--write', action='store_true')
    a = ap.parse_args()
    if a.dir:
        out = Path(a.dir)
    else:
        from feeding.zed_camera import use_sdk_env
        use_sdk_env()
        out = ROOT/'outputs/zed'/('link_'+time.strftime('%Y%m%dT%H%M%S'))
        out.mkdir(parents=True)
        capture(out, a.frames)
    meta = json.loads((out/'meta.json').read_text())
    K = {c: np.array(meta[c]['intrinsics']) for c in meta}
    b = {c: board_pose(cv2.imread(str(out/f'{c}.png')), K[c], a.square) for c in meta}
    for c, x in b.items():
        if x is None:
            raise SystemExit(f'{c}: no checkerboard found ({out/(c + ".png")})')
    rs_cal, zed_cal = (json.loads((CAL/f'{c}_bowlarm.json').read_text()) if (CAL/f'{c}_bowlarm.json').exists() else None
                       for c in ('realsense', 'zed'))
    T_prev = None
    if rs_cal and zed_cal:
        T_prev = np.linalg.inv(np.array(rs_cal['T_base_camera'])) @ np.array(zed_cal['T_base_camera'])
    cands = []
    for zb in (b['zed'], flipped(b['zed'])):
        T_rz = b['realsense']['T'] @ np.linalg.inv(zb['T'])
        score = 0. if T_prev is None else rot_deg(T_prev[:3, :3].T @ T_rz[:3, :3])
        cands.append((score, T_rz))
    cands.sort(key=lambda c: c[0])
    T_rz = cands[0][1]
    r = dict(capture=str(out.relative_to(ROOT)), pattern=list(b['zed']['pattern']),
             reproj_px={c: x['reproj_px'] for c, x in b.items()},
             board_distance_m={c: float(np.linalg.norm(x['T'][:3, 3])) for c, x in b.items()},
             T_realsense_zed=T_rz.tolist(), zed_from_realsense_m=float(np.linalg.norm(T_rz[:3, 3])),
             depth={c: depth_check(c, b[c], np.load(out/f'{c}_depth.npy'), K[c]) for c in b})
    if T_prev is not None:
        r['vs_arm_fit'] = dict(rotation_deg=rot_deg(T_prev[:3, :3].T @ T_rz[:3, :3]),
                               translation_mm=float(1e3*np.linalg.norm(T_prev[:3, 3] - T_rz[:3, 3])),
                               other_ordering_rotation_deg=cands[1][0])
    for c in b:
        vis = cv2.imread(str(out/f'{c}.png'))
        cv2.drawChessboardCorners(vis, b[c]['pattern'], b[c]['uv'].reshape(-1, 1, 2).astype(np.float32), True)
        cv2.imwrite(str(out/f'{c}_corners.jpg'), vis)
    (out/'results.json').write_text(json.dumps(r, indent=1)+'\n')
    print(json.dumps({k: v for k, v in r.items() if k != 'T_realsense_zed'}, indent=1), f'\n-> {out}', flush=True)
    if a.write:
        if rs_cal is None:
            raise SystemExit('No config/calibration/realsense_bowlarm.json to chain from')
        T_bz = np.array(rs_cal['T_base_camera']) @ T_rz
        f = CAL/'zed_bowlarm.json'
        old = json.loads(f.read_text()) if f.exists() else {}
        if f.exists():
            shutil.copy(f, f.with_name(f'zed_bowlarm_backup_{time.strftime("%Y%m%dT%H%M%S")}.json'))
        zd = r['depth']['zed'].get('affine')
        f.write_text(json.dumps(dict(
            frame=rs_cal.get('frame'), T_base_camera=T_bz.tolist(), intrinsics=K['zed'].tolist(),
            depth_correction=dict(a=zd['a'], b=zd['b'], applies='depth_true = a*depth + b', method='checkerboard PnP vs NEURAL')
            if zd else old.get('depth_correction'),
            method='RealSense arm calibration (realsense_bowlarm.json) chained with the checkerboard link T_realsense_zed',
            T_realsense_zed=T_rz.tolist(), link=str(out.relative_to(ROOT)), realsense_source=rs_cal.get('source'),
            bowl_arm_joint_offsets_deg=rs_cal.get('bowl_arm_joint_offsets_deg'),
            previous_arm_fit=old.get('T_base_camera')), indent=1)+'\n')
        print(f'wrote {f.relative_to(ROOT)}', flush=True)


if __name__ == '__main__':
    main()
