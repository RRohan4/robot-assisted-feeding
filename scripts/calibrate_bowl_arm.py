#!/usr/bin/env python3
"""Calibrate the BOWL arm's base pose against the external RealSense (and so in the spoon-arm base frame).

The bowl arm (serial bowl_arm.SERIAL), jaw closed, drives through ~14 poses in front of the RealSense; each saves colour +
aligned depth + measured joints. You click the closed claw tip in every frame; T_camera_bowlbase is fitted to the
pixels plus the measured depth at each click (soft_l1, 1 px ~ 5 mm; tip offset fixed at [-1.8, 13.5, -15.5] mm in the
gripper frame; shoulder_lift / elbow_flex / wrist_flex offsets fitted with a 5 deg prior unless --no-offsets), and
composed with external_camera.json: T_spoonbase_bowlbase = T_base_camera @ T_camera_bowlbase ->
config/calibration/bowl_arm_base.json.

  .venv/bin/python scripts/calibrate_bowl_arm.py                    # dry run: plan + print; no motor writes
  .venv/bin/python scripts/calibrate_bowl_arm.py --execute --yes    # drive the poses, save frames
  .venv/bin/python scripts/calibrate_bowl_arm.py --label DIR        # click the claw tip in each saved frame
  .venv/bin/python scripts/calibrate_bowl_arm.py --solve DIR        # fit -> config/calibration/bowl_arm_base.json
  .venv/bin/python scripts/calibrate_bowl_arm.py --selftest         # synthetic fit (needs a dry run's plan)
  .venv/bin/python scripts/calibrate_bowl_arm.py --execute --yes --zed   # also save ZED NEURAL frames at each pose;
      then experiments/dual_camera_calib.py --from-bowl-run DIR calibrates both cameras from the run

Before --execute: the bowl arm must NOT be holding the bowl (scripts/bowl_grip_tilt.py --release --execute, or by
hand) and its claw must be at least 8 cm above the table. Poses are planned in the bowl arm's own frame (self + level
table at its base height, claw >= 10 cm above the table); the bowl (cylinder, +3 cm) and the spoon arm (box around its
links, joints read read-only) are kept out through the rough base guess (bowl_arm.guess_base) with 3 cm extra for its
error. q / Esc in the preview window (or Ctrl-C) stops and holds.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from feeding import bowl_arm as BA  # noqa: E402
from feeding import bowl_arm_calib as BC  # noqa: E402
from feeding.paths import CALIBRATION_DIR  # noqa: E402

OUT_ROOT = ROOT/'outputs/calibrate_bowl_arm'
CAMERA = CALIBRATION_DIR/'external_camera.json'


def load_camera():
    cal = json.loads(CAMERA.read_text())
    return np.array(cal['T_base_camera']), np.array(cal['intrinsics']), cal


def bowl_geometry(args):
    rc = json.loads((ROOT/'config/scoop_real.json').read_text())
    prof = json.loads((ROOT/rc['bowl_profile']).read_text())
    plane = json.loads((CALIBRATION_DIR/'table_plane.json').read_text())
    n, d = plane['normal'], plane['offset']
    xy = np.asarray(args.bowl_xy, float)
    tz = float(-(d + n[0]*xy[0] + n[1]*xy[1])/n[2])
    return xy, tz, tz + prof['height_m'], prof['rim_outer_diameter_m']/2


def spoon_box(args):
    """Keep-out box around the spoon arm: from its joints read read-only (if no job is using it), else --spoon-box."""
    if args.spoon_box:
        b = np.asarray(args.spoon_box, float).reshape(3, 2)
        return (b[:, 0], b[:, 1]), 'given'
    if not args.no_read_spoon and os.path.exists(BA.SPOON_PORT) and not BA.robot_jobs_running():
        try:
            q = BA.read_spoon_joints()
            return BA.spoon_arm_box(q), f'spoon arm joints read (deg {np.round(np.degrees(q[:5]), 0).tolist()})'
        except Exception as e:        # busy port etc.
            print(f'[spoon arm] could not read its joints ({e}); using the default box', flush=True)
    return (np.array([-.10, -.20, -.05]), np.array([.30, .40, .40])), 'default (spoon arm folded or at its observe pose)'


def make_rig(args, T_sb=None):
    jm = BA.JointMap()
    T_cam, K, _ = load_camera()
    xy, tz, rim_z, r_out = bowl_geometry(args)
    box, how = spoon_box(args)
    off = None
    if T_sb is None and getattr(args, 'plan_base', None):
        path, _, key = args.plan_base.partition(':')
        d = json.loads(Path(path).read_text())
        T_sb = np.array(d[key]['T_sb'] if key else d['T_spoonbase_bowlbase'], float)
        off = None if key else d.get('model_joint_offsets_deg')
        print(f'[plan] keep-outs placed with the base from {args.plan_base} (model joint offsets {off})', flush=True)
    T_sb = BA.guess_base(jm=jm) if T_sb is None else T_sb
    rig = BC.PoseRig(jm, T_sb, T_cam, K, xy, rim_z, tz, r_out, box, margin=.03, guess_margin=args.guess_margin,
                     offsets_deg=off)
    return rig, dict(bowl_xy=xy.tolist(), table_z=tz, rim_z=rim_z, spoon_box=[box[0].tolist(), box[1].tolist()],
                     spoon_box_from=how)


def default_start(rig):
    """Without the arm: the pose bowl_grip_tilt.py --release leaves (the flat hold, claw raised ~6 cm)."""
    q = rig.jm.lerobot_to_q(BA.GUESS_FLAT_DEG)[:5]
    q[1] -= .25
    return q


def print_plan(rig, tour, stats, start, speed, info):
    print(f"[plan] base guess {np.round(rig.T_sb[:3, 3], 3).tolist()} m, yaw "
          f"{np.degrees(np.arctan2(rig.T_sb[1, 0], rig.T_sb[0, 0])):.0f} deg (spoon frame); bowl keep-out at "
          f"{np.round(info['bowl_xy'], 3).tolist()} up to {(info['rim_z'] + .03)*1e3:.0f} mm (+{rig_guess_margin*1e3:.0f} mm "
          f"for the guess); spoon-arm box {np.round(info['spoon_box'], 2).tolist()} ({info['spoon_box_from']})")
    print(f"[plan] candidates rejected: " + ', '.join(f'{k} {v}' for k, v in stats.items()))
    print(' #  tip in bowl-arm frame (mm)   above table  clear   pixel (u,v)   depth  vias  joints (deg, model)')
    for i, s in enumerate(tour):
        t = s['tip']*1e3
        print(f"{i:2d}  ({t[0]:6.0f},{t[1]:6.0f},{t[2]:6.0f})    {s['height']*1e3:5.0f} mm   {s['clear']*1e3:4.0f}   "
              f"({s['uv'][0]:4.0f},{s['uv'][1]:4.0f})   {s['z']:.2f}   {len(s['route'])-1}   "
              f"{np.round(np.degrees(s['q']), 0).astype(int).tolist()}")
    if tour:
        P = np.array([s['tip'] for s in tour])
        U = np.array([s['uv'] for s in tour])
        pts = [p for s in tour for p in s['route']]
        cur, tot = np.asarray(start)[:5], 0.
        for p in pts:
            tot += 1.875*np.max(np.abs(np.asarray(p) - cur))/speed
            cur = np.asarray(p)
        print(f'Spread: x {np.ptp(P[:, 0])*1e3:.0f} y {np.ptp(P[:, 1])*1e3:.0f} z {np.ptp(P[:, 2])*1e3:.0f} mm; pixels u '
              f'{U[:, 0].min():.0f}-{U[:, 0].max():.0f} v {U[:, 1].min():.0f}-{U[:, 1].max():.0f}; ~{tot:.0f} s of travel at '
              f'{speed} rad/s (+ ~2.5 s per capture)')


rig_guess_margin = .03


# ------------------------------------------------------------------------------------------------------------ execute
class Preview:
    def __init__(self):
        self.on = bool(os.environ.get('DISPLAY'))
        if self.on:
            cv2.namedWindow('Bowl-arm calibration')
            cv2.moveWindow('Bowl-arm calibration', 40, 40)
        self.img = np.zeros((120, 520, 3), np.uint8)

    def text(self, s):
        self.img[:] = 0
        cv2.putText(self.img, s[:60], (10, 40), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
        cv2.putText(self.img, 'q / Esc: STOP AND HOLD', (10, 85), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 255), 2)
        self.tick()

    def tick(self):
        if self.on:
            cv2.imshow('Bowl-arm calibration', self.img)
            if cv2.waitKey(1) & 0xff in (ord('q'), 27):
                raise KeyboardInterrupt('stop key')


def capture(env, tries=6):
    for k in range(tries):
        try:
            return env.get_cam_obs()
        except RuntimeError as e:
            print(f'[camera] {e}; retry {k+1}/{tries}', flush=True)
            time.sleep(3.)
    raise RuntimeError('RealSense unavailable')


def execute(args):
    from feeding.rekep.environment import ReKepSO101Env
    if not args.yes:
        raise SystemExit('--execute moves the bowl arm: add --yes')
    jobs = BA.robot_jobs_running()
    if jobs:
        raise SystemExit('Another robot / camera job is running:\n  ' + '\n  '.join(jobs))
    rig, info = make_rig(args)
    cam_env = ReKepSO101Env(yaml.safe_load((ROOT/'src/feeding/rekep/configs/config.yaml').read_text())['env'],
                            execute=False, hardware=True)          # only for get_cam_obs (the spoon arm is not used)
    T_cam, K, cal = load_camera()
    zed = None
    if args.zed:
        from feeding.zed_camera import ZedCamera
        zed = ZedCamera(backend='sdk', depth_mode=args.zed_mode, resolution='HD720', fps=15, max_depth=3.)
    io = BA.BowlArmIO(rig.jm, write=True).open()
    run = OUT_ROOT/time.strftime('%Y%m%dT%H%M%S')
    record = dict(poses=[])
    if zed is not None:
        record['zed'] = dict(intrinsics=zed.intrinsics.tolist(), size=list(zed.size), mode=zed.depth_mode)
    pv = Preview()
    try:
        q0 = io.q()
        if rig.tip_height(q0[:5]) < .08:
            raise SystemExit(f'The claw is {rig.tip_height(q0[:5])*1e3:.0f} mm above the table: release the bowl and raise '
                             'the arm first (scripts/bowl_grip_tilt.py --release --execute --yes)')
        if not io.torque().all():
            io.hold_here()
        else:
            io.last = io.raw().astype(int)
        jaw_pct = io.jaw_to(0., torque_limit=args.jaw_torque_limit)
        print(f'[jaw] closed: {jaw_pct:.1f} %', flush=True)
        start = io.q()[:5]
        tour, stats = BC.plan_poses(rig, start, args.poses, args.candidates, args.min_height, args.max_height,
                                    seed=args.seed, img_margin=args.img_margin)
        print_plan(rig, tour, stats, start, args.speed, info)
        if len(tour) < 8:
            raise SystemExit(f'Only {len(tour)} poses passed the checks: not moving')
        run.mkdir(parents=True)
        record.update(intrinsics=K.tolist(), T_base_camera_at_capture=T_cam.tolist(), camera_source=cal.get('source'),
                      depth_units='m', T_spoonbase_bowlbase_guess=rig.T_sb.tolist(), jaw_pct=jaw_pct, **info,
                      motor_calibration=rig.jm.cal, joint_note='q_* are model rad with ZERO joint offsets')
        print(f'[run] saving to {run}', flush=True)
        def leg_check(a, b):
            # as real.route: an end already inside a keep-out (e.g. the post-release pose over the padded bowl) is
            # allowed, but the leg may get no deeper than that end
            floor = min(-.002, min(rig.clear(a), rig.clear(b)) - .003)
            return lambda q: None if rig.clear(q[:5]) > floor else 'model collision on the way'

        def go(goal):
            a = io.q()[:5]
            for p in BC_route(rig, a, goal):
                io.follow(np.atleast_2d(p), args.speed, rig.jaw, tracking_tol=args.tracking_tol, check=leg_check(a, p),
                          on_tick=pv.tick)
                a = p

        for i, s in enumerate(tour):
            pv.text(f'pose {i+1}/{len(tour)}')
            go(s['q'])
            time.sleep(args.settle)
            raws = np.median([io.raw() for _ in range(5)], 0)
            q = rig.jm.raw_to_q(raws)
            obs = capture(cam_env)
            cv2.imwrite(str(run/f'color_{i:02d}.png'), cv2.cvtColor(obs['rgb'], cv2.COLOR_RGB2BGR))
            np.save(run/f'depth_{i:02d}.npy', obs['depth'].astype(np.float32))
            if zed is not None:                                     # NEURAL depth, per-pixel median of 10 frames
                for _ in range(3):
                    zed.grab()
                zg = zed.frames(10)
                zd = np.stack([d for _, d in zg]).astype(np.float32)
                zd[~(zd > 0)] = np.nan
                with np.errstate(all='ignore'):
                    zd = np.nan_to_num(np.nanmedian(zd, 0)).astype(np.float32)
                cv2.imwrite(str(run/f'zed_color_{i:02d}.png'), cv2.cvtColor(zg[-1][0], cv2.COLOR_RGB2BGR))
                np.save(run/f'zed_depth_{i:02d}.npy', zd)
            record['poses'].append(dict(index=i, q_planned=s['q'].tolist(), q_measured=q.tolist(), raw=raws.tolist(),
                                        tip_planned_arm=s['tip'].tolist(), uv_guess=list(map(float, s['uv'])),
                                        color=f'color_{i:02d}.png', depth=f'depth_{i:02d}.npy'))
            (run/'poses.json').write_text(json.dumps(record, indent=1) + '\n')
            print(f'pose {i+1}/{len(tour)}: captured (tip {np.linalg.norm(rig.tip(q[:5]) - s["tip"])*1e3:.0f} mm from the '
                  f'plan by FK)', flush=True)
        pv.text('returning to the start pose')
        go(start)
        print(f'[done] {len(record["poses"])} frames in {run}; back at the start pose (holding, jaw closed).\nNext:\n'
              f'  .venv/bin/python scripts/calibrate_bowl_arm.py --label {run.relative_to(ROOT)}\n'
              f'  .venv/bin/python scripts/calibrate_bowl_arm.py --solve {run.relative_to(ROOT)}', flush=True)
    except (KeyboardInterrupt, ValueError, RuntimeError) as e:
        print(f'[abort] {e!r}: stopped and holding', flush=True)
        try:
            io.stop()
        except Exception:
            pass
        if record['poses']:
            (run/'poses.json').write_text(json.dumps(record, indent=1) + '\n')
            print(f'[abort] {len(record["poses"])} frames kept in {run} (label / solve them as usual)', flush=True)
        raise SystemExit(1)
    finally:
        io.close()
        if zed is not None:
            zed.close()
        cv2.destroyAllWindows()


def BC_route(rig, a, b):
    from feeding.scoop import real
    return real.route(rig.clear, a, b, rig.limits, .015)


# ------------------------------------------------------------------------------------------------------------ labelling
def hint_T():
    base = BA.load_base()
    return base['T'], base['offsets_deg'], base['calibrated']


def label(args):
    run = Path(args.label).resolve()
    rec = json.loads((run/'poses.json').read_text())
    T_cam, K, _ = load_camera()
    kin = BA.arm_kinematics(None)
    T_sb, off, calibrated = hint_T()
    T_arm_cam = np.linalg.inv(T_sb) @ T_cam
    poses = rec['poses']
    path = run/'clicks.json'
    clicks = json.loads(path.read_text()) if path.exists() else {}
    z = args.zoom
    win = 'Click the claw tip'
    cv2.namedWindow(win)
    cv2.moveWindow(win, 40, 40)
    click = []
    cv2.setMouseCallback(win, lambda e, x, y, *_: click.append((x/z, y/z)) if e == cv2.EVENT_LBUTTONDOWN else None)
    save = lambda: path.write_text(json.dumps(clicks, indent=1) + '\n')
    i = 0
    while 0 <= i < len(poses):
        p = poses[i]
        img = cv2.imread(str(run/p['color']))
        tip = BC.tips_for(kin, [p['q_measured']], off)[0]
        uv, _ = BC.project(T_arm_cam, K, tip)
        hint = img.copy()
        cv2.circle(hint, tuple(np.round(uv[0]).astype(int)), 6, (0, 200, 255), 1, cv2.LINE_AA)
        base = cv2.addWeighted(img, .6, hint, .4, 0)
        base = cv2.resize(base, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)
        click.clear()
        while True:
            canvas = base.copy()
            prev = clicks.get(str(i))
            if prev:
                cv2.drawMarker(canvas, (int(prev[0]*z), int(prev[1]*z)), (0, 255, 0), cv2.MARKER_CROSS, 24, 1)
            cv2.putText(canvas, f'{i+1}/{len(poses)}  click the CLOSED CLAW TIP | s skip | Backspace back | q quit',
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 255), 2)
            cv2.putText(canvas, f'faint orange circle = {"current calibration" if calibrated else "rough guess (cm off)"}',
                        (10, 48), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 200, 255), 1)
            cv2.imshow(win, canvas)
            key = cv2.waitKey(30) & 0xff
            if click:
                clicks[str(i)] = [round(float(click[-1][0]), 2), round(float(click[-1][1]), 2)]
                save()
                i += 1
                break
            if key == ord('s'):
                clicks[str(i)] = None
                save()
                i += 1
                break
            if key in (8, 127):
                i = max(i - 1, 0)
                clicks.pop(str(i), None)
                save()
                break
            if key in (ord('q'), 27):
                i = -1
                break
    cv2.destroyAllWindows()
    n = sum(v is not None for v in clicks.values())
    print(f'[label] {n} clicks, {sum(v is None for v in clicks.values())} skipped -> {path}', flush=True)


# ------------------------------------------------------------------------------------------------------------ solving
def solve(args):
    runs = [Path(r).resolve() for r in args.solve]          # several capture runs are fitted together
    run = runs[-1]
    recs = [json.loads((r/'poses.json').read_text()) for r in runs]
    rec = recs[0]
    T_cam, K_cur, cal = load_camera()
    K = np.array(rec.get('intrinsics', K_cur))
    kin = BA.arm_kinematics(None)
    idx, Q, px, dm, src = [], [], [], [], []
    for r, rc in zip(runs, recs):
        clicks = json.loads((r/'clicks.json').read_text())
        for p in rc['poses']:
            c = clicks.get(str(p['index']))
            if c is None:
                continue
            d = BC.measured_depth(np.load(r/p['depth']), c, args.depth_window)
            idx.append(len(idx))
            src.append((r, p))
            Q.append(p['q_measured'])
            px.append(c)
            dm.append(np.nan if d is None else d)
    Q, px, dm = map(np.array, (Q, px, dm))
    Q[:, 4] += np.deg2rad(args.roll_offset)            # fixed wrist_roll offset (not fitted: set by looking at the jaw)
    print(f'[solve] {len(Q)} clicked frames, {np.sum(~np.isnan(dm))} with a valid depth at the click', flush=True)
    if len(Q) < 6:
        raise SystemExit('Need at least 6 clicked frames')
    T0 = np.linalg.inv(T_cam) @ np.array(rec.get('T_spoonbase_bowlbase_guess', BA.guess_base()))
    fits = {}
    for name, fo in (('6-DoF base only', False), ('base + joint offsets', True)):
        T_cb, off, res = BC.fit_camera_bowlbase(kin, Q, px, dm, K, T0, fit_offsets=fo)
        fits[name] = (T_cb, off, res)
        print(f"[{name}] pixel error median {res['median_px']:.1f} px, max {res['max_px']:.1f} px; |depth residual| "
              f"median {res['median_abs_depth_mm'] if res['median_abs_depth_mm'] is None else round(res['median_abs_depth_mm'], 1)} mm; "
              f"offsets (lift, elbow, wrist) {np.round(off[1:4], 2).tolist()} deg", flush=True)
    use = '6-DoF base only' if args.no_offsets else 'base + joint offsets'
    T_cb, off, res = fits[use]
    off = np.asarray(off, float).copy()
    off[4] += args.roll_offset
    T_sb = BC.compose(T_cam, T_cb)
    rep = BC.base_report(T_sb)
    guess = np.array(rec.get('T_spoonbase_bowlbase_guess', BA.guess_base()))
    print(' frame   click (u,v)     depth meas  |  px err   depth res')
    for k, i in enumerate(idx):
        dr = res['depth_resid_mm'][k]
        print(f"  {i:2d}   ({px[k][0]:6.1f},{px[k][1]:6.1f})  " + ('    --   ' if np.isnan(dm[k]) else f'{dm[k]:.3f} m ')
              + f"  |  {res['pixel_err'][k]:5.1f}   " + ('  --' if dr is None else f'{dr:+6.1f} mm'))
    print(f"[base] using '{use}': bowl-arm base at {np.round(np.array(rep['origin'])*1e3, 1).tolist()} mm in the spoon "
          f"frame, yaw {rep['yaw_deg']:.1f} deg, {rep['height_above_table']*1e3:.1f} mm above the table plane (the spoon "
          f"arm's base origin is ~38 mm), z axis {rep['tilt_vs_table_deg']:.1f} deg off the table normal; "
          f"{np.linalg.norm(T_sb[:3, 3] - guess[:3, 3])*1e3:.0f} mm from the rough guess", flush=True)
    if abs(rep['height_above_table'] - .038) > .02 or rep['tilt_vs_table_deg'] > 6:
        print('[base] WARNING: the base is not sitting on the table plane as expected: check the clicks (overlays)')
    kin_off = BA.arm_kinematics(None)
    for k, i in enumerate(idx):
        r, p = src[k]
        img = cv2.imread(str(r/p['color']))
        uv, _ = BC.project(np.linalg.inv(T_cb), K, BC.tips_for(kin_off, [p['q_measured']], off)[0])
        cv2.circle(img, tuple(np.round(uv[0]).astype(int)), 5, (255, 255, 0), 1, cv2.LINE_AA)
        cv2.drawMarker(img, tuple(np.round(px[k]).astype(int)), (0, 255, 0), cv2.MARKER_CROSS, 12, 1)
        cv2.imwrite(str(r/f'solve_{p["index"]:02d}.jpg'), img)
    out = dict(T_spoonbase_bowlbase=T_sb.tolist(), T_camera_bowlbase=T_cb.tolist(),
               model_joint_offsets_deg=off.tolist(), tip_offset_gripperframe_m=BA.TIP_OFFSET.tolist(),
               intrinsics=K.tolist(), external_camera=dict(T_base_camera=T_cam.tolist(), source=cal.get('source'),
                                                           method=cal.get('method')),
               reprojection_error_px=res['pixel_err'], depth_resid_mm=res['depth_resid_mm'],
               median_px=res['median_px'], base=rep, fit=use,
               alternatives={k: dict(median_px=v[2]['median_px'], offsets_deg=v[1].tolist(),
                                     T_spoonbase_bowlbase=BC.compose(T_cam, v[0]).tolist()) for k, v in fits.items()},
               motor_calibration=str(BA.MOTOR_CAL.relative_to(ROOT)),
               method='bowl-arm claw tip clicks: pixels + depth joint fit (soft_l1, 1 px ~ 5 mm), tip offset fixed, '
                      'composed with external_camera.json',
               source=[str(r.relative_to(ROOT)) if r.is_relative_to(ROOT) else str(r) for r in runs],
               time=time.strftime('%Y-%m-%d %H:%M:%S'))
    target = Path(args.out)
    if target.resolve() == BA.MOTOR_CAL.resolve():
        raise SystemExit(f'Refusing to overwrite the motor calibration {BA.MOTOR_CAL.name}')
    target.write_text(json.dumps(out, indent=1) + '\n')
    (run/'results.json').write_text(json.dumps(out, indent=1) + '\n')
    print(f'[solve] saved {target} (and {run/"results.json"}; overlays solve_XX.jpg: green click, cyan fit)', flush=True)


# ------------------------------------------------------------------------------------------------------------ selftest
def selftest(args):
    plan = OUT_ROOT/'dry_run_plan.json'
    if not plan.exists():
        raise SystemExit(f'Run the dry run first (it writes {plan})')
    Q = np.array(json.loads(plan.read_text())['q'])
    T_cam, K, _ = load_camera()
    kin = BA.arm_kinematics(None)
    jm = BA.JointMap()
    Q6 = np.c_[Q, np.full(len(Q), jm.jaw_pct_to_rad(0))]
    rng = np.random.default_rng(1)
    T_true_sb = BA.guess_base(jm=jm) @ BA.yaw_T(.02, -.015, .005, 4.)
    T_true = np.linalg.inv(T_cam) @ T_true_sb
    off_true = np.array([0, 3., -4., 2., 0])
    P = BC.tips_for(kin, Q6, off_true)
    uv, z = BC.project(np.linalg.inv(T_true), K, P)
    T0 = np.linalg.inv(T_cam) @ BA.guess_base(jm=jm)
    for npx, nd, drop in ((0., 0., 0.), (1.5, .004, .3), (3., .006, .3)):
        pxn = uv + rng.normal(0, npx, uv.shape)
        dmn = z + rng.normal(0, nd, z.shape)
        dmn[rng.random(len(z)) < drop] = np.nan
        T_fit, off, res = BC.fit_camera_bowlbase(kin, Q6, pxn, dmn, K, T0)
        T_sb = BC.compose(T_cam, T_fit)
        # error of a grip point (the far rim) in the spoon frame
        g = np.r_[BA.GUESS_GRIP_XY, .05]
        e = np.linalg.norm(BA.to_spoon(T_sb, BA.to_arm(T_true_sb, g)) - g)*1e3
        print(f'[selftest] {len(Q)} poses, noise {npx} px / {nd*1e3:.0f} mm, {np.isnan(dmn).sum()} without depth: base within '
              f'{np.linalg.norm(T_sb[:3, 3] - T_true_sb[:3, 3])*1e3:.1f} mm, offsets {np.round(off[1:4], 1).tolist()} '
              f'(true {off_true[1:4].tolist()}), rim grip point error {e:.1f} mm, median {res["median_px"]:.1f} px')


# ------------------------------------------------------------------------------------------------------------ main
def main():
    global rig_guess_margin
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--execute', action='store_true', help='drive the bowl arm through the poses and save the frames')
    ap.add_argument('--yes', action='store_true', help='with --execute: no confirmation')
    ap.add_argument('--label', metavar='DIR')
    ap.add_argument('--solve', metavar='DIR', nargs='+', help='one or more capture runs, fitted together')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--bowl-xy', type=float, nargs=2, default=[.32, -.085], help='bowl centre, spoon base frame (m)')
    ap.add_argument('--spoon-box', type=float, nargs=6, default=None, metavar=('XMIN', 'XMAX', 'YMIN', 'YMAX', 'ZMIN', 'ZMAX'),
                    help='spoon-arm keep-out box (spoon frame); default from its joints, read read-only')
    ap.add_argument('--no-read-spoon', action='store_true', help='do not read the spoon arm joints')
    ap.add_argument('--read-joints', action='store_true', help='dry run: start from the bowl arm joints (read-only)')
    ap.add_argument('--plan-base', metavar='JSON[:KEY]',
                    help='place the bowl / spoon-arm keep-outs with this base (a solve results.json, or KEY in a '
                         'variants file) instead of the rough guess')
    ap.add_argument('--guess-margin', type=float, default=.03, help='extra keep-out for the base guess error (m)')
    ap.add_argument('--poses', type=int, default=14)
    ap.add_argument('--img-margin', type=int, default=90, help='predicted claw pixel at least this far inside the image')
    ap.add_argument('--candidates', type=int, default=3000)
    ap.add_argument('--min-height', type=float, default=.10, help='claw tip above the table (m)')
    ap.add_argument('--max-height', type=float, default=.30)
    ap.add_argument('--speed', type=float, default=.25, help='peak joint speed (rad/s, capped at 0.3)')
    ap.add_argument('--settle', type=float, default=1.)
    ap.add_argument('--tracking-tol', type=float, default=.15,
                    help='stop if a joint lags its command by more than this (rad); the extended poses sag ~6 deg '
                         'under gravity (Nov 21), and the fit uses the measured joints')
    ap.add_argument('--jaw-torque-limit', type=int, default=300)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--zoom', type=int, default=2)
    ap.add_argument('--depth-window', type=int, default=3)
    ap.add_argument('--no-offsets', action='store_true', help='--solve: fit the 6-DoF base only')
    ap.add_argument('--roll-offset', type=float, default=0., help='--solve: fixed wrist_roll model offset (deg), e.g. -90 '
                    'when the jaw comes out a quarter turn off (58FA082244, Nov 27)')
    ap.add_argument('--out', default=str(BA.BASE_CAL))
    ap.add_argument('--zed', action='store_true', help='--execute: also capture ZED NEURAL colour + depth at each pose')
    ap.add_argument('--zed-mode', default='NEURAL')
    a = ap.parse_args()
    if a.execute and a.zed:
        from feeding.zed_camera import use_sdk_env
        use_sdk_env()                  # re-exec under scripts/zed_sdk/zed_env.sh (preload shim + TensorRT libs)
    rig_guess_margin = a.guess_margin
    if a.label:
        return label(a)
    if a.solve:
        return solve(a)
    if a.selftest:
        return selftest(a)
    if a.execute:
        return execute(a)
    # dry run: no motor writes; the start is the post-release pose unless --read-joints
    rig, info = make_rig(a)
    start = default_start(rig)
    how = 'assumed (post-release pose)'
    if a.read_joints and not BA.robot_jobs_running():
        with BA.BowlArmIO(rig.jm) as io:
            start, how = io.q()[:5], 'read from the arm (read-only)'
    print(f'[start] {how}: {np.round(np.degrees(start), 1).tolist()} deg, claw {rig.tip_height(start)*1e3:.0f} mm above '
          f'the table', flush=True)
    t0 = time.time()
    tour, stats = BC.plan_poses(rig, start, a.poses, a.candidates, a.min_height, a.max_height, seed=a.seed, img_margin=a.img_margin)
    print(f'[plan] {time.time()-t0:.0f} s')
    print_plan(rig, tour, stats, start, min(a.speed, .3), info)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT/'dry_run_plan.json').write_text(json.dumps(dict(
        q=[s['q'].tolist() for s in tour], tip_arm=[s['tip'].tolist() for s in tour], uv_guess=[list(map(float, s['uv'])) for s in tour],
        start=list(map(float, start)), T_spoonbase_bowlbase_guess=rig.T_sb.tolist(), **info), indent=1) + '\n')
    print(f'\nDry run: {len(tour)} poses, nothing written to any motor. Plan: {OUT_ROOT/"dry_run_plan.json"}. '
          f'Visibility is predicted with the rough base guess (a few cm / deg off).', flush=True)


if __name__ == '__main__':
    main()
