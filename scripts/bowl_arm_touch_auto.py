#!/usr/bin/env python3
"""Bowl-arm HEIGHT calibration by automatic table touches (no clicks, no hand-holding).

The camera-click base fit (calibrate_bowl_arm.py) gets the claw right in the image but its height near the bowl can be
several cm off (Nov 24: grips planned 5 mm below the rim top landed ~4 cm deeper). Here the closed claw, pointing
down, descends onto the bare table at a few spots; contact = a jump in the shoulder_lift / elbow_flex load or tracking
error. Each contact says "claw tip on the table plane" (config/calibration/table_plane.json, spoon frame, which the
spoon arm agrees with). A small correction of the bowl-arm base pose (height + tilt about its origin) is fitted so the
touched tips lie on that plane.

  .venv/bin/python scripts/bowl_arm_touch_auto.py --yes                 # touch, fit, print (does not save)
  .venv/bin/python scripts/bowl_arm_touch_auto.py --fit DIR --save      # refit a run and write bowl_arm_base.json
                                                                          (old file kept as *_pretouch_<time>.json)
Spots: --points x,y;x,y;... (spoon frame, m), default 6 spots in front of the bowl arm, >= 13 cm from --bowl-xy.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT/'src', ROOT/'experiments', ROOT/'lerobot'/'src', ROOT/'scripts'):
    sys.path.insert(0, str(p))

from feeding import bowl_arm as BA  # noqa: E402
from feeding.paths import CALIBRATION_DIR  # noqa: E402

OUT = ROOT/'outputs/bowl_touch_auto'
DEFAULT_POINTS = [(.47, -.07), (.53, -.10), (.60, -.06), (.52, .00), (.58, .02), (.45, -.13)]


def table_plane():
    j = json.loads((CALIBRATION_DIR/'table_plane.json').read_text())
    return np.array(j['normal'], float), float(j['offset'])


def table_z(n, d, xy):
    """Height of the table plane n.p + d = 0 at spoon-frame xy."""
    return -(d + n[0]*xy[0] + n[1]*xy[1])/n[2]


def down_pose(T, p_spoon):
    """Target (arm frame) for the claw tip at p_spoon, gripper approach (x) straight down, closing axis (z)
    horizontal across the base -> point direction."""
    p = BA.to_arm(T, p_spoon)[0]
    down = T[:3, :3].T @ [0, 0, -1.]
    radial = np.r_[p[:2], 0.]/np.linalg.norm(p[:2])
    y = np.cross(down, radial)
    y /= np.linalg.norm(y)
    R = np.c_[down, y, np.cross(down, y)]
    return p, R


def touch_one(io, T, tcp, lim, jaw, xy, n, d, hover=.10, below=.02, step=.001, dt=.1, load_jump=180, lag_mm=4.):
    zt = table_z(n, d, xy)
    p_h, R = down_pose(T, np.r_[xy, zt + hover])
    q_now = io.jm.raw_to_q(io.last)
    best = None
    for rz in np.deg2rad(np.arange(0, 360, 30)):           # any roll about the vertical will do for a touch
        c, s = np.cos(rz), np.sin(rz)
        q_h, pe, ae = BA.ik_pose(tcp, q_now[:5], p_h, R @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), lim, jaw,
                                 rot_weight=.3)
        if best is None or (pe < .003 and ae < best[2]):
            best = (q_h, pe, ae)
    q_h, pe, ae = best
    if pe > .003 or ae > 20:
        return dict(xy=list(xy), skipped=f'hover IK off ({pe*1e3:.1f} mm, {ae:.0f} deg)')
    # go up first (current height + 4 cm), then across at hover height
    up = BA.to_arm(T, [0, 0, 1.])[0] - BA.to_arm(T, [0, 0, 0.])[0]
    u, _, _ = BA.straight_line(tcp, q_now, .04*up, lim, jaw)
    io.follow(u, .15, jaw, tracking_tol=.2)
    q1 = io.jm.raw_to_q(io.last)
    io.follow(np.array([q1[:5] + f*(q_h - q1[:5]) for f in np.linspace(0, 1, 30)[1:]]), .2, jaw, tracking_tol=.2)
    time.sleep(.5)
    # descend step by step
    path, pe, ae = BA.straight_line(tcp, np.r_[q_h, jaw], -(hover + below)*up, lim, jaw, step=step)
    if pe > .003:
        return dict(xy=list(xy), skipped=f'descent IK off ({pe*1e3:.1f} mm)')
    # contact = the claw stops going down while the command keeps going: the measured tip height (encoders) lags the
    # commanded one by lag_mm more than it did at the start (gravity sag is a constant lag); loads only as a backup
    zc = lambda q5: float(n @ BA.to_spoon(T, tcp.T_base_gripper(np.r_[q5, jaw])[:3, 3])[0])
    loads, lags, hit = [], [], None
    for k, q in enumerate(path):
        io.command(io.jm.q_to_raw(np.r_[q, jaw]), joints=range(5))
        time.sleep(dt)
        ld = io.load().astype(float)
        qm = io.q()
        lag = (zc(qm[:5]) - zc(q)) * 1e3                    # mm the real tip is above the commanded one
        loads.append(ld[1:3])
        lags.append(lag)
        if k >= 8:
            L0, G0 = np.mean(loads[2:8], 0), float(np.mean(lags[2:8]))
            dl, dg = np.abs(ld[1:3] - L0), lag - G0
            if dg > lag_mm or dl.max() > load_jump:
                hit = dict(step=k, lag_change_mm=round(dg, 1), load_change=dl.tolist())
                break
    io.stop()
    time.sleep(.4)
    qm = io.q()
    tip = BA.to_spoon(T, tcp.T_base_gripper(np.r_[qm[:5], jaw])[:3, 3])[0]
    io.last = io.raw().astype(int)
    back, _, _ = BA.straight_line(tcp, np.r_[qm[:5], jaw], .04*up, lim, jaw)
    io.follow(back, .1, jaw, tracking_tol=.2)
    if hit is None:
        return dict(xy=list(xy), skipped=f'no contact detected down to {below*100:.0f} cm below the model table', q=qm[:5].tolist())
    return dict(xy=list(xy), q=qm[:5].tolist(), tip_model=tip.tolist(), table_z=zt,
                height_above_table_mm=float((n @ tip + d)*1e3), **hit)


def fit_correction(T, tips_arm, n, d):
    """Rotation (about the spoon-frame x, y axes through the base origin) + vertical shift of the base pose putting
    the touched tips (arm frame) on the table plane. Returns (T_corrected, params, residuals before/after mm)."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    o = T[:3, 3]

    def apply(x):
        C = np.eye(4)
        C[:3, :3] = Rotation.from_rotvec([x[0], x[1], 0.]).as_matrix()
        C[:3, 3] = o - C[:3, :3] @ o + [0, 0, x[2]]
        return C @ T

    def res(x):
        Tc = apply(x)
        P = tips_arm @ Tc[:3, :3].T + Tc[:3, 3]
        return P @ n + d
    s = least_squares(res, np.zeros(3))
    return apply(s.x), s.x, res(np.zeros(3))*1e3, res(s.x)*1e3


def do_fit(run, save):
    rec = json.loads((run/'touches.json').read_text())
    T = np.array(rec['T_spoonbase_bowlbase'])
    n, d = table_plane()
    good = [t for t in rec['touches'] if 'tip_model' in t]
    if len(good) < 3:
        raise SystemExit(f'only {len(good)} touches: need >= 3')
    tips_arm = BA.to_arm(T, np.array([t['tip_model'] for t in good]))
    Tc, x, r0, r1 = fit_correction(T, tips_arm, n, d)
    print(f'[fit] {len(good)} touches; tip height above the table before: {np.round(r0, 1).tolist()} mm')
    print(f'[fit] correction: tilt {np.degrees(x[0]):+.2f} / {np.degrees(x[1]):+.2f} deg (spoon x / y), '
          f'height {x[2]*1e3:+.1f} mm; residuals after: {np.round(r1, 1).tolist()} mm')
    o = Tc[:3, 3]
    print(f'[fit] base origin now {np.round(o*1e3, 0).tolist()} mm, {1e3*(n @ o + d):.1f} mm above the table '
          f'(SO-101: ~38), z axis {np.degrees(np.arccos(np.clip(Tc[:3, 2] @ n, -1, 1))):.1f} deg off the table normal')
    if save:
        p = BA.BASE_CAL
        j = json.loads(p.read_text())
        bk = p.with_name(f'bowl_arm_base_pretouch_{time.strftime("%Y%m%dT%H%M%S")}.json')
        bk.write_text(json.dumps(j, indent=1))
        j['T_spoonbase_bowlbase'] = Tc.tolist()
        j['touch_correction'] = dict(run=str(run.relative_to(ROOT)), tilt_x_deg=float(np.degrees(x[0])),
                                     tilt_y_deg=float(np.degrees(x[1])), dz_mm=float(x[2]*1e3),
                                     residual_mm=np.round(r1, 1).tolist())
        p.write_text(json.dumps(j, indent=1))
        print(f'[fit] saved {p.relative_to(ROOT)} (old: {bk.name})')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--yes', action='store_true', help='move the arm')
    ap.add_argument('--fit', metavar='DIR')
    ap.add_argument('--save', action='store_true')
    ap.add_argument('--points', default=None)
    ap.add_argument('--bowl-xy', type=float, nargs=2, default=[.382, .089])
    a = ap.parse_args()
    if a.fit:
        return do_fit(Path(a.fit), a.save)
    if not a.yes:
        raise SystemExit('this moves the bowl arm: add --yes')
    pts = DEFAULT_POINTS if a.points is None else [tuple(map(float, s.split(','))) for s in a.points.split(';')]
    pts = [p for p in pts if np.hypot(p[0] - a.bowl_xy[0], p[1] - a.bowl_xy[1]) >= .13]
    base = BA.load_base()
    T = np.asarray(base['T'], float)
    jm = BA.JointMap(offsets_deg=base['offsets_deg'])
    kin = BA.arm_kinematics(None, table=False)
    tcp = BA.TCPKinematics(kin, BA.TIP_OFFSET)
    lim = jm.limits(kin.joint_limits_rad)
    n, d = table_plane()
    run = OUT/time.strftime('%Y%m%dT%H%M%S')
    run.mkdir(parents=True, exist_ok=True)
    rec = dict(T_spoonbase_bowlbase=T.tolist(), offsets_deg=list(map(float, base['offsets_deg'])), touches=[])
    io = BA.BowlArmIO(jm, write=True).open()
    try:
        io.hold_here() if not io.torque().all() else None
        io.last = io.raw().astype(int)
        print(f'[jaw] closed to {io.jaw_to(0, torque_limit=600, seconds=1.):.1f} %', flush=True)
        jaw = io.jm.raw_to_q(io.last)[5]
        for xy in pts:
            t = touch_one(io, T, tcp, lim, jaw, xy, n, d)
            rec['touches'].append(t)
            (run/'touches.json').write_text(json.dumps(rec, indent=1))
            if 'skipped' in t:
                print(f'[touch] {xy}: skipped ({t["skipped"]})', flush=True)
            else:
                print(f'[touch] {xy}: contact at step {t["step"]}; model says the tip is {t["height_above_table_mm"]:+.1f} '
                      f'mm above the table (tip lag +{t["lag_change_mm"]} mm, load change '
                      f'{np.round(t["load_change"]).tolist()})', flush=True)
    except BaseException as e:
        print(f'[abort] {e!r}: stopped and holding', flush=True)
        io.stop()
    finally:
        io.close()
    print(f'[done] {run.relative_to(ROOT)}')
    if sum('tip_model' in t for t in rec['touches']) >= 3:
        do_fit(run, False)


if __name__ == '__main__':
    main()
