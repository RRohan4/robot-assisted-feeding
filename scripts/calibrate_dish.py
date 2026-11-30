#!/usr/bin/env python3
"""External-camera (RealSense) calibration on the spoon DISH instead of the claw tip.

The spoon arm, with the printed spoon clamped, drives through ~14 poses with the dish centre over / around the bowl and
the dish tilted to face the camera. Each pose saves colour + aligned depth + measured joints. You then click the centre
of the dish's rim outline in every frame, and T_base_camera is fitted to those pixels plus the measured depth at each
click (pixels + depth, soft_l1, 1 px ~ 5 mm of depth, as refit_joint.py did for the claw tip). The fit is against the
UNCORRECTED arm + spoon model (tip_correction 0, 0), so errors of the spoon model (neck, mount angles) are absorbed.

  .venv/bin/python scripts/calibrate_dish.py                       # dry run: plan + check + print, nothing connected
  .venv/bin/python scripts/calibrate_dish.py --execute             # drive the poses, save frames (spoon already on)
  .venv/bin/python scripts/calibrate_dish.py --label DIR           # click the dish centre in each saved frame
  .venv/bin/python scripts/calibrate_dish.py --solve DIR           # fit -> config/calibration/external_camera_dish.json
  .venv/bin/python scripts/calibrate_dish.py --selftest            # offline checks (projection on a saved frame, synthetic fit)

Model points (spoon frame): the clicked point is the centre of the dish rim plane, (xc, 0, 0); its measured depth is
compared with where the camera ray through that point meets the dish's inner (paraboloid) surface. Never writes
external_camera.json. --execute: q / Esc in the preview window (or Ctrl-C) stops and holds.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from feeding.paths import CALIBRATION_DIR  # noqa: E402
from feeding.rekep.environment import ReKepSO101Env  # noqa: E402
from feeding.scoop import real  # noqa: E402
from feeding.scoop.bowl import Bowl  # noqa: E402
from feeding.scoop.controller import Planner  # noqa: E402
from feeding.scoop.scene import ScoopScene, load_config  # noqa: E402
from feeding.scoop.solver import SpoonIK  # noqa: E402

OUT_ROOT = ROOT/'outputs/calibrate_dish'
CURRENT = CALIBRATION_DIR/'external_camera.json'
NEW = CALIBRATION_DIR/'external_camera_dish.json'
CLAMP_PERCENT = .3          # real.clamp_spoon's jaw command (motor %), used for FK in the dry run
IMG_W, IMG_H = 640, 480
DEPTH_WEIGHT = 1/.005       # residual units: 1 px of reprojection ~ 5 mm of depth (refit_joint.py)


def load_T(path=CURRENT):
    cal = json.loads(Path(path).read_text())
    return np.array(cal['T_base_camera']), np.array(cal['intrinsics']), cal


def project(T, K, pts):
    """Base-frame points -> pixels (N, 2) and camera depth (N,)."""
    pc = (np.atleast_2d(pts) - T[:3, 3]) @ T[:3, :3]
    return pc[:, :2]/pc[:, 2:]*[K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]], pc[:, 2]


# ----------------------------------------------------------------------------------------------------------- geometry
class Rig:
    """Spoon model + IK + bowl clearance, built exactly as scoop_real.py builds them (tip_correction 0, 0)."""

    def __init__(self, args, env, jaw):
        rc = self.rc = json.loads(Path(args.config).read_text())
        cfg = load_config()
        cfg['bowl_profile'] = rc['bowl_profile']
        cfg['spoon'].update(rc['spoon'])
        if rc.get('fingertip_to_dish_center'):
            cfg['spoon']['neck'] = rc['fingertip_to_dish_center'] - cfg['spoon']['length']/2
        bxy = np.asarray(args.bowl_xy, float)
        plane = json.loads((CALIBRATION_DIR/'table_plane.json').read_text())
        n, d = plane['normal'], plane['offset']
        self.table_z = float(-(d + n[0]*bxy[0] + n[1]*bxy[1])/n[2])
        cfg['table_top_z'], cfg['bowl_center_xy'] = self.table_z, bxy.tolist()
        cfg['beans']['settle_seconds'] = .01
        prof = json.loads((ROOT/cfg['bowl_profile']).read_text())
        self.geo = ScoopScene(cfg, seed=0, n_beans=1, cache_dir=ROOT/'outputs/scoop_sim/placement_cache')
        rim_z = self.table_z + prof['height_m'] if args.rim_z is None else args.rim_z
        self.bowl = Bowl(self.geo.bowl.inner_rh, self.geo.bowl.wall, prof['height_m'], np.r_[bxy, rim_z])
        self.geo.bowl = self.bowl
        self.planner = Planner(self.geo)
        self.sp = self.geo.spoon
        self.env, self.limits = env, env.kinematics.joint_limits_rad
        self.jaw = float(np.clip(jaw, *self.limits[-1]))
        self.ik = SpoonIK(self.sp, self.jaw)
        self.ik.bounds = self.limits[:5]
        self.ik.correction = (0., 0.)            # the camera is fitted against the uncorrected arm model
        self.rim_c = np.array([self.sp.xc, 0., 0.])
        self.margin = args.margin
        self.keepout = np.asarray(args.keepout, float).reshape(3, 2) if args.keepout else None

    def set_jaw(self, jaw):
        self.jaw = self.ik.jaw = float(np.clip(jaw, *self.limits[-1]))

    def frame(self, q):
        tip, R = self.ik.fk(np.asarray(q, float)[:5])
        return tip - R @ self.sp.tip, R

    def dish(self, q):
        """Dish rim-plane centre (base frame) and the dish normal (concave side)."""
        org, R = self.frame(q)
        return org + R @ self.rim_c, R[:, 2]

    def ring(self, q, n=48):
        return self.ring_at(*self.frame(q), n)

    def ring_at(self, org, R, n=48):
        t = np.linspace(0, 2*np.pi, n, endpoint=False)
        return org + np.column_stack([self.sp.xc + self.sp.a*np.cos(t), self.sp.b*np.sin(t), 0*t]) @ R.T

    def bowl_clearance(self, q):
        """Lowest spoon/claw point above: the rim top anywhere within rim + wall + 3 cm of the bowl axis, else the table."""
        tip, R = self.ik.fk(np.asarray(q, float)[:5])
        pts = tip + self.planner.under @ R.T
        rho = np.hypot(*(pts[:, :2] - self.bowl.center[:2]).T)
        floor = np.where(rho < self.bowl.rim_radius + self.bowl.wall + .03, self.bowl.center[2], self.table_z)
        c = float(np.min(pts[:, 2] - floor))
        if self.keepout is not None:        # the bowl arm (not in the model): distance outside its box
            lo, hi = self.keepout[:, 0], self.keepout[:, 1]
            out = np.maximum(np.maximum(lo - pts, pts - hi), 0.)
            c = min(c, float(np.min(np.linalg.norm(out, axis=1))))
        return c

    def model_clear(self, q):
        """Table + self-collision distance of the arm model (scoop_real's model_clear)."""
        return float(np.min(self.env.kinematics.clearances(np.r_[np.asarray(q, float)[:5], self.jaw])))

    def occluded(self, q, cam):
        """True if a robot / scene geom other than the spoon blocks the camera's view of the dish centre."""
        import mujoco
        m, dd = self.geo.model, self.geo.data
        self.geo.set_arm(np.asarray(q, float)[:5], self.jaw)
        p, _ = self.dish(q)
        v = p - cam
        dist = np.linalg.norm(v)
        gid = np.array([-1], np.int32)
        hit = mujoco.mj_ray(m, dd, np.ascontiguousarray(cam, float), np.ascontiguousarray(v/dist), None, 1, -1, gid)
        if hit < 0 or hit > dist - .02:
            return False
        return m.geom_bodyid[gid[0]] != self.geo.spoon_body

    def solve_dish(self, target, normal, seeds, bounds=None):
        def cost(q):
            c, nn = self.dish(q)
            e = np.r_[(c - target)/.001, (nn - normal)/.02]
            return e @ e
        best = None
        for q0 in seeds:
            b = self.ik.bounds if bounds is None else bounds
            r = minimize(cost, np.clip(q0, b[:, 0], b[:, 1]), method='SLSQP', bounds=b,
                         options=dict(maxiter=200, ftol=1e-10))
            c, nn = self.dish(r.x)
            pe, ae = np.linalg.norm(c - target), np.degrees(np.arccos(np.clip(nn @ normal, -1, 1)))
            if best is None or pe + ae*1e-3 < best[1] + best[2]*1e-3:
                best = (r.x, pe, ae)
            if pe < .001 and ae < 2:
                break
        return best


def observe_pose(rig, env):
    """scoop_real.py's observe pose: halfway, panned observe_pan to the side away from the camera."""
    q_obs = np.asarray(env.reset_joints[:5], float).copy()
    cam_y = float(np.array(env.T_base_camera)[1, 3])
    for sign in (1., -1.):
        q_obs[0] = np.clip(sign*abs(rig.rc['observe_pan']), rig.limits[0, 0]+.05, rig.limits[0, 1]-.05)
        if rig.ik.fk(q_obs)[0][1]*cam_y < 0:
            break
    return q_obs


def offline_env(execute):
    """The env, with the hardware joint limits from the saved motor calibration (no arm connection)."""
    env = ReKepSO101Env(yaml.safe_load((ROOT/'src/feeding/rekep/configs/config.yaml').read_text())['env'],
                        execute=execute, hardware=True)
    if not execute:
        cal = json.loads((CALIBRATION_DIR/'so100_main.json').read_text())
        names = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll')
        span = np.array([(cal[n]['range_max'] - cal[n]['range_min'])*180/4095 for n in names])
        env.robot.motor_limits = np.c_[-span, span]
        env._limit_to_hardware()
        env.reset_joints = env._pose(env.config['halfway_deg'])
    return env


# ------------------------------------------------------------------------------------------------------------ planning
def plan_poses(rig, T, K, args, start):
    """Dish-centre targets over / around the bowl, normals tilted towards the camera; feasible ones, spread out,
    ordered as a tour from `start` with a clear route between each."""
    rng = np.random.default_rng(args.seed)
    cam = T[:3, 3]
    c0 = rig.bowl.center
    pan = lambda p: np.arctan2(p[1], p[0])
    pool, stats = [], dict(ik=0, facing=0, clearance=0, model=0, image=0, occluded=0)
    last_ok = None
    # stay in the scoop's arm configuration family (elbow -14..54 deg, wrist flex -20..90 deg in the Nov 21 scoops):
    # servo sag depends on the configuration, so the camera is fitted where the arm works
    bounds = rig.ik.bounds.copy()
    bounds[2] = np.clip(np.deg2rad(args.elbow_range), *rig.ik.bounds[2])
    t0 = time.time()
    for k in range(args.candidates):
        p = np.r_[c0[:2] + rng.uniform(-args.spread, args.spread, 2), c0[2] + rng.uniform(*args.heights)]
        v = (cam - p)/np.linalg.norm(cam - p)
        e1 = np.cross(v, [0, 0, 1.])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(v, e1)
        tilt, az = np.deg2rad(rng.uniform(0, args.tilt)), rng.uniform(0, 2*np.pi)
        nrm = np.cos(tilt)*v + np.sin(tilt)*(np.cos(az)*e1 + np.sin(az)*e2)
        seeds = ([last_ok] if last_ok is not None else []) + \
            [np.array([pan(p), a, b, c, r]) for r in (-1.57, -2.4, 1.57) for a, b, c in ((-.3, .3, .8), (-.5, .8, .2), (0., 0., 1.2))]
        q, pe, _ = rig.solve_dish(p, nrm, seeds, bounds)
        if pe > .003:
            stats['ik'] += 1
            continue
        c, nn = rig.dish(q)
        ray = (cam - c)/np.linalg.norm(cam - c)
        facing = float(np.degrees(np.arccos(np.clip(nn @ ray, -1, 1))))
        if facing > args.max_facing:
            stats['facing'] += 1
            continue
        clr, mc = rig.bowl_clearance(q), rig.model_clear(q)
        if clr < rig.margin:
            stats['clearance'] += 1
            continue
        if mc < .01:
            stats['model'] += 1
            continue
        uv, z = project(T, K, c)
        ring_uv, _ = project(T, K, rig.ring(q))
        inside = lambda a, m: np.all((a[:, 0] > m) & (a[:, 0] < IMG_W - m) & (a[:, 1] > m) & (a[:, 1] < IMG_H - m))
        if not (inside(uv, 40) and inside(ring_uv, 10) and .2 < z[0] < 2.):
            stats['image'] += 1
            continue
        if rig.occluded(q, cam):
            stats['occluded'] += 1
            continue
        last_ok = q
        pool.append(dict(q=q, dish=c, normal=nn, facing=facing, clearance=clr, model_clear=mc, uv=uv[0], z=float(z[0])))
    print(f'[plan] {args.candidates} candidates in {time.time()-t0:.0f} s: {len(pool)} feasible; rejected '
          + ', '.join(f'{k} {v}' for k, v in stats.items()), flush=True)
    # farthest-point selection on dish position (+ a little normal, for varied orientations)
    feat = lambda s: np.r_[s['dish'], .05*s['normal']]
    chosen, seen = [], [np.r_[c0[:2], c0[2] + np.mean(args.heights), 0, 0, 0]]
    pool = list(pool)
    while pool and len(chosen) < args.poses:
        i = int(np.argmax([min(np.linalg.norm(feat(s) - f) for f in seen) for s in pool]))
        s = pool.pop(i)
        chosen.append(s)
        seen.append(feat(s))
    # tour in joint space from the start, with a clear route to each
    tour, cur = [], np.asarray(start, float)[:5]
    spare = list(pool)
    while chosen:
        i = int(np.argmin([np.max(np.abs(s['q'] - cur)) for s in chosen]))
        s = chosen.pop(i)
        try:
            s['route'] = real.route(rig.bowl_clearance, cur, s['q'], rig.limits, rig.margin, rig.model_clear)
        except ValueError:
            print(f"[plan] no clear route to the pose at {np.round(s['dish']*1e3).tolist()} mm: dropped", flush=True)
            if spare:      # refill from the remaining pool (farthest from what is kept)
                j = int(np.argmax([min(np.linalg.norm(feat(x) - feat(y)) for y in tour + chosen or [s]) for x in spare]))
                chosen.append(spare.pop(j))
            continue
        tour.append(s)
        cur = s['q']
    return tour


def path_seconds(points, start, speed):
    total, cur = 0., np.asarray(start, float)[:5]
    for p in points:
        total += 1.875*np.max(np.abs(np.asarray(p)[:5] - cur))/speed
        cur = np.asarray(p)[:5]
    return total


def print_plan(rig, tour, T, K, q_obs, back, speed, start):
    rim = rig.bowl.center[2]
    print(f'\nBowl centre ({rig.bowl.center[0]:.3f}, {rig.bowl.center[1]:.3f}), rim z {rim*1e3:.0f} mm, table z '
          f'{rig.table_z*1e3:.0f} mm; spoon/claw margin {rig.margin*1e3:.0f} mm above the rim zone and from the bowl-arm '
          f'box {None if rig.keepout is None else rig.keepout.ravel().tolist()}; jaw {rig.jaw:.3f} rad')
    print(' #   dish centre x,y,z (mm)   above rim  normal-to-cam  pixel (u,v)  depth  in-img  clear  model  vias  joints (deg)')
    for i, s in enumerate(tour):
        d = s['dish']
        print(f"{i:2d}  ({d[0]*1e3:6.1f},{d[1]*1e3:6.1f},{d[2]*1e3:6.1f})   {(d[2]-rim)*1e3:5.0f} mm   {s['facing']:6.1f} deg   "
              f"({s['uv'][0]:5.0f},{s['uv'][1]:5.0f})  {s['z']:.3f}  yes   {s['clearance']*1e3:4.0f}  {s['model_clear']*1e3:4.0f}   "
              f"{len(s['route'])-1}   {np.round(np.degrees(s['q']), 0).astype(int).tolist()}")
    if tour:
        D = np.array([s['dish'] for s in tour])
        F = np.array([s['facing'] for s in tour])
        U = np.array([s['uv'] for s in tour])
        print(f'Spread: x {np.ptp(D[:, 0])*1e3:.0f} mm, y {np.ptp(D[:, 1])*1e3:.0f} mm, height above rim '
              f'{(D[:, 2].min()-rim)*1e3:.0f}-{(D[:, 2].max()-rim)*1e3:.0f} mm, facing {F.min():.0f}-{F.max():.0f} deg, '
              f'pixels u {U[:, 0].min():.0f}-{U[:, 0].max():.0f} v {U[:, 1].min():.0f}-{U[:, 1].max():.0f}, '
              f'depth {min(s["z"] for s in tour):.2f}-{max(s["z"] for s in tour):.2f} m')
        pts = [p for s in tour for p in s['route']] + back
        print(f'Motion: {len(pts)} route points, ~{path_seconds(pts, start, speed):.0f} s of travel at {speed} rad/s '
              f'(+ ~2 s capture per pose); return to the observe pose {np.round(np.degrees(q_obs), 0).tolist()} deg '
              f'via {len(back)-1} extra point(s)')


# ------------------------------------------------------------------------------------------------------------ capture
def capture(env, tries=6):
    for k in range(tries):
        try:
            return env.get_cam_obs()
        except RuntimeError as e:          # RealSense busy (another job) or a frame timeout
            print(f'[camera] {e}; retry {k+1}/{tries}', flush=True)
            env.hold(3.)
    raise RuntimeError('RealSense unavailable')


def execute(args):
    env = offline_env(True)
    rc = json.loads(Path(args.config).read_text())
    speed = rc.get('travel_speed', env.config['travel_speed'])
    run = OUT_ROOT/time.strftime('%Y%m%dT%H%M%S')
    record = dict(poses=[])
    try:
        env.reset(unfold=False)
        if env.at_rest(tolerance_deg=env.config['near_rest_deg']):
            raise SystemExit('The arm is folded at rest: mount the spoon first (scoop_real.py --execute --mount), '
                             'then run this from the observe / halfway pose')
        jaw = real.clamp_spoon(env, torque_limit=rc.get('clamp_torque_limit', 600))
        rig = Rig(args, env, jaw)
        T, K, _ = load_T()
        start = env.get_arm_joint_positions()
        q_obs = observe_pose(rig, env)
        tour = plan_poses(rig, T, K, args, start)
        back = real.route(rig.bowl_clearance, tour[-1]['q'] if tour else start, q_obs, rig.limits, rig.margin,
                          rig.model_clear)
        print_plan(rig, tour, T, K, q_obs, back, speed, start)
        if len(tour) < 8:
            raise SystemExit(f'Only {len(tour)} poses passed the checks: not moving')
        run.mkdir(parents=True)
        record.update(intrinsics=K.tolist(), T_base_camera_at_capture=T.tolist(), depth_units='m',
                      depth_note='env.get_cam_obs: aligned to colour, median of depth_frames, x depth_scale x '
                                 'depth_scale_correction', depth_scale_correction=env.config['camera']['depth_scale_correction'],
                      bowl_center=rig.bowl.center.tolist(), spoon=rig.sp.s, jaw_command=jaw, jaw_model=rig.jaw,
                      tip_correction=[0., 0.], config=str(Path(args.config).resolve()))
        print(f'[run] saving to {run}; q / Esc in the preview window stops and holds', flush=True)
        for i, s in enumerate(tour):
            route = real.route(rig.bowl_clearance, env.get_arm_joint_positions(), s['q'], rig.limits, rig.margin,
                               rig.model_clear)          # from where the arm really is
            for p in route:
                env.execute_path(np.atleast_2d(p), speed, jaw)
            env.hold(args.settle)
            q_meas = env.get_joint_positions()
            obs = capture(env)
            c, nn = rig.dish(q_meas[:5])
            cv2.imwrite(str(run/f'color_{i:02d}.png'), cv2.cvtColor(obs['rgb'], cv2.COLOR_RGB2BGR))
            np.save(run/f'depth_{i:02d}.npy', obs['depth'].astype(np.float32))
            record['poses'].append(dict(index=i, q_planned=s['q'].tolist(), q_measured=q_meas[:5].tolist(),
                                        jaw_measured=float(q_meas[5]), dish_planned=s['dish'].tolist(),
                                        dish_fk=c.tolist(), normal_fk=nn.tolist(), color=f'color_{i:02d}.png',
                                        depth=f'depth_{i:02d}.npy'))
            (run/'poses.json').write_text(json.dumps(record, indent=1) + '\n')
            print(f'pose {i+1}/{len(tour)}: captured, dish (FK, measured joints) {np.round(c*1e3, 1).tolist()} mm, '
                  f'{np.linalg.norm(c - s["dish"])*1e3:.1f} mm from the plan', flush=True)
        for p in real.route(rig.bowl_clearance, env.get_arm_joint_positions(), q_obs, rig.limits, rig.margin,
                            rig.model_clear):
            env.execute_path(np.atleast_2d(p), speed, jaw)
        print(f'[done] {len(record["poses"])} frames in {run}; back at the observe pose (holding).\nNext:\n'
              f'  .venv/bin/python scripts/calibrate_dish.py --label {run.relative_to(ROOT)}\n'
              f'  .venv/bin/python scripts/calibrate_dish.py --solve {run.relative_to(ROOT)}', flush=True)
    except (KeyboardInterrupt, ValueError) as e:
        print(f'[abort] {e!r}: stopped and holding', flush=True)
        env.stop()
        if record['poses']:
            (run/'poses.json').write_text(json.dumps(record, indent=1) + '\n')
            print(f'[abort] {len(record["poses"])} frames kept in {run} (label / solve them as usual)', flush=True)
        raise SystemExit(1)
    finally:
        env.close()


# ------------------------------------------------------------------------------------------------------------ labelling
def offline_rig(args):
    env = offline_env(False)
    return Rig(args, env, env.robot.jaw_to_model(CLAMP_PERCENT)), env


def label(args):
    run = Path(args.label).resolve()
    rec = json.loads((run/'poses.json').read_text())
    rig, _ = offline_rig(args)
    T, K, _ = load_T()
    poses = rec['poses']
    path = run/'clicks.json'
    clicks = json.loads(path.read_text()) if path.exists() else {}
    z = args.zoom
    win = 'Click the dish centre'
    cv2.namedWindow(win)
    cv2.moveWindow(win, 40, 40)
    click = []
    cv2.setMouseCallback(win, lambda e, x, y, *_: click.append((x/z, y/z)) if e == cv2.EVENT_LBUTTONDOWN else None)
    save = lambda: path.write_text(json.dumps(clicks, indent=1) + '\n')
    i = 0
    while 0 <= i < len(poses):
        p = poses[i]
        img = cv2.imread(str(run/p['color']))
        q = np.asarray(p['q_measured'], float)
        rig.set_jaw(p.get('jaw_measured', rig.jaw))
        ring, _ = project(T, K, rig.ring(q, 64))
        cen, _ = project(T, K, rig.dish(q)[0])
        hint = img.copy()
        cv2.polylines(hint, [np.round(ring).astype(np.int32)], True, (0, 200, 255), 1, cv2.LINE_AA)
        cv2.circle(hint, tuple(np.round(cen[0]).astype(int)), 2, (0, 200, 255), -1)
        base = cv2.addWeighted(img, .6, hint, .4, 0)
        base = cv2.resize(base, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)
        click.clear()
        key = None
        while True:
            canvas = base.copy()
            prev = clicks.get(str(i))
            if prev:
                cv2.drawMarker(canvas, (int(prev[0]*z), int(prev[1]*z)), (0, 255, 0), cv2.MARKER_CROSS, 24, 1)
            cv2.putText(canvas, f'{i+1}/{len(poses)}  click CENTRE of the dish rim | s skip | Backspace back/redo | q quit',
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 255), 2)
            cv2.putText(canvas, 'faint orange = current calibration (hint only)', (10, 48), cv2.FONT_HERSHEY_SIMPLEX, .5,
                        (0, 200, 255), 1)
            cv2.imshow(win, canvas)
            key = cv2.waitKey(30) & 0xff
            if click:
                clicks[str(i)] = [round(float(click[-1][0]), 2), round(float(click[-1][1]), 2)]
                save()
                canvas = base.copy()
                cv2.drawMarker(canvas, (int(clicks[str(i)][0]*z), int(clicks[str(i)][1]*z)), (0, 255, 0),
                               cv2.MARKER_CROSS, 24, 2)
                cv2.imshow(win, canvas)
                cv2.waitKey(250)
                i += 1
                break
            if key == ord('s'):
                clicks[str(i)] = None
                save()
                i += 1
                break
            if key in (8, 127):                       # backspace: back to the previous frame, clear its click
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
def measured_depth(depth, uv, r=3, min_valid=8):
    u, v = int(round(uv[0])), int(round(uv[1]))
    w = depth[max(v - r, 0):v + r + 1, max(u - r, 0):u + r + 1]
    w = w[np.isfinite(w) & (w > 0)]
    return float(np.median(w)) if len(w) >= min_valid else None


def hit_depth(T_cb, orgs, Rs, sp):
    """Camera depth of the dish inner surface along the ray through the rim centre, for camera pose T_cb (camera <- base)."""
    cam = -T_cb[:3, :3].T @ T_cb[:3, 3]
    out = []
    for org, R in zip(orgs, Rs):
        cs = R.T @ (cam - org)
        d = np.array([sp.xc, 0., 0.]) - cs
        d /= np.linalg.norm(d)
        k = d[0]**2/sp.a**2 + d[1]**2/sp.b**2
        t = 2*sp.d/(np.sqrt(d[2]**2 + 4*sp.d**2*k) - d[2]) if d[2] < 0 else 0.
        hit = org + R @ (np.array([sp.xc, 0., 0.]) + t*d)
        out.append(T_cb[:3, :3] @ hit + T_cb[:3, 3])
    return np.array(out)[:, 2]


def residual_parts(T, K, P, orgs, Rs, px, dm, sp):
    T_cb = np.linalg.inv(T)
    uv, _ = project(T, K, P)
    z = hit_depth(T_cb, orgs, Rs, sp)
    return uv - px, np.where(np.isnan(dm), np.nan, z - dm), z


def fit(K, P, orgs, Rs, px, dm, sp, T0):
    has = ~np.isnan(dm)

    def unpack(x):
        T_cb = np.eye(4)
        T_cb[:3, :3], T_cb[:3, 3] = Rotation.from_rotvec(x[:3]).as_matrix(), x[3:]
        return T_cb

    def resid(x):
        T_cb = unpack(x)
        C = P @ T_cb[:3, :3].T + T_cb[:3, 3]
        uv = C[:, :2]/C[:, 2:]*[K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
        r = (uv - px).ravel()
        if has.any():
            r = np.r_[r, DEPTH_WEIGHT*(hit_depth(T_cb, orgs[has], Rs[has], sp) - dm[has])]
        return r
    inits = [np.linalg.inv(T0)]
    if len(P) >= 6:
        ok, rv, tv = cv2.solvePnP(P, px, K, None, flags=cv2.SOLVEPNP_SQPNP)
        if ok:
            T_cb = np.eye(4)
            T_cb[:3, :3], T_cb[:3, 3] = cv2.Rodrigues(rv)[0], tv.ravel()
            inits.append(T_cb)
    best = None
    for T_cb in inits:
        x0 = np.r_[Rotation.from_matrix(T_cb[:3, :3]).as_rotvec(), T_cb[:3, 3]]
        s = least_squares(resid, x0, loss='soft_l1', f_scale=3.)
        if best is None or s.cost < best.cost:
            best = s
    return np.linalg.inv(unpack(best.x))


def compare(T_old, T_new, K, point):
    """Where a pixel + depth seen at `point` under the old calibration lands under the new one (base-frame shift)."""
    uv, z = project(T_old, K, point)
    pc = np.r_[(uv[0] - K[:2, 2])/[K[0, 0], K[1, 1]]*z[0], z[0]]
    return T_new[:3, :3] @ pc + T_new[:3, 3] - point


def report(name, T, K, P, orgs, Rs, px, dm, sp, idx):
    e_px, e_d, z = residual_parts(T, K, P, orgs, Rs, px, dm, sp)
    n = np.linalg.norm(e_px, axis=1)
    has = ~np.isnan(dm)
    ratio = z[has]/dm[has]
    print(f'[{name}] pixel error median {np.median(n):.1f} px, max {n.max():.1f} px; depth residual (model - measured) '
          f'median {np.nanmedian(e_d)*1e3:+.1f} mm, |median| {np.nanmedian(np.abs(e_d))*1e3:.1f} mm over {has.sum()} '
          f'points; depth ratio model/measured median {np.median(ratio) if has.any() else np.nan:.3f}', flush=True)
    return dict(pixel_err=n.tolist(), depth_resid_mm=[None if np.isnan(v) else float(v*1e3) for v in e_d],
                median_px=float(np.median(n)), max_px=float(n.max()),
                depth_ratio_median=float(np.median(ratio)) if has.any() else None, frames=idx)


def solve(args):
    run = Path(args.solve).resolve()
    rec = json.loads((run/'poses.json').read_text())
    clicks = json.loads((run/'clicks.json').read_text())
    rig, _ = offline_rig(args)
    T_old, K_cur, cal = load_T()
    K = np.array(rec.get('intrinsics', K_cur))
    idx, P, orgs, Rs, px, dm = [], [], [], [], [], []
    for p in rec['poses']:
        c = clicks.get(str(p['index']))
        if c is None:
            continue
        rig.set_jaw(p.get('jaw_measured', rig.jaw))
        q = np.asarray(p['q_measured'], float)
        org, R = rig.frame(q)
        depth = np.load(run/p['depth'])
        d = measured_depth(depth, c, args.depth_window)
        idx.append(p['index'])
        P.append(org + R @ rig.rim_c)
        orgs.append(org)
        Rs.append(R)
        px.append(c)
        dm.append(np.nan if d is None else d)
    P, orgs, Rs, px, dm = map(np.array, (P, orgs, Rs, px, dm))
    print(f'[solve] {len(P)} clicked frames, {np.sum(~np.isnan(dm))} with a valid depth at the click '
          f'(median of a {2*args.depth_window+1}x{2*args.depth_window+1} window); the rest are pixels only', flush=True)
    if len(P) < 6:
        raise SystemExit('Need at least 6 clicked frames')
    T_new = fit(K, P, orgs, Rs, px, dm, rig.sp, T_old)
    old = report('current external_camera.json', T_old, K, P, orgs, Rs, px, dm, rig.sp, idx)
    new = report('dish fit', T_new, K, P, orgs, Rs, px, dm, rig.sp, idx)
    print(' frame   click (u,v)     depth meas   | current: px err  depth res | dish fit: px err  depth res')
    for k, i in enumerate(idx):
        fmt = lambda v: '   --  ' if v is None else f'{v:+6.1f}mm'
        print(f'  {i:2d}   ({px[k][0]:6.1f},{px[k][1]:6.1f})  '
              + ('    --   ' if np.isnan(dm[k]) else f'{dm[k]:.3f} m ')
              + f'  |  {old["pixel_err"][k]:6.1f} px  {fmt(old["depth_resid_mm"][k])} |  {new["pixel_err"][k]:6.1f} px  '
              f'{fmt(new["depth_resid_mm"][k])}')
    dR = np.degrees(np.linalg.norm(Rotation.from_matrix(T_old[:3, :3].T @ T_new[:3, :3]).as_rotvec()))
    dt = (T_new[:3, 3] - T_old[:3, 3])*1e3
    shift = compare(T_old, T_new, K, rig.bowl.center)
    print(f'[change] camera moved {np.round(dt, 1).tolist()} mm, rotated {dR:.2f} deg; a point seen at the bowl centre '
          f'(rim height) moves {np.round(shift*1e3, 1).tolist()} mm in the base frame with the dish fit', flush=True)
    # overlays: click (green), current prediction (orange), dish fit (cyan)
    for k, i in enumerate(idx):
        p = rec['poses'][i]
        img = cv2.imread(str(run/p['color']))
        for T, col in ((T_old, (0, 160, 255)), (T_new, (255, 255, 0))):
            ring, _ = project(T, K, rig.ring_at(orgs[k], Rs[k], 64))
            cv2.polylines(img, [np.round(ring).astype(np.int32)], True, col, 1, cv2.LINE_AA)
        cv2.drawMarker(img, tuple(np.round(px[k]).astype(int)), (0, 255, 0), cv2.MARKER_CROSS, 12, 1)
        cv2.imwrite(str(run/f'solve_{i:02d}.jpg'), img)
    out = {'T_base_camera': T_new.tolist(), 'tip_offset_gripperframe_m': cal.get('tip_offset_gripperframe_m'),
           'intrinsics': K.tolist(), 'reprojection_error_px': new['pixel_err'],
           'depth_ratio_median': new['depth_ratio_median'],
           'method': 'spoon dish centre: pixels + depth joint fit (soft_l1, 1 px ~ 5 mm), uncorrected arm + spoon model',
           'source': str(run.relative_to(ROOT)) if run.is_relative_to(ROOT) else str(run),
           'spoon': {k: rig.sp.s[k] for k in ('neck', 'length', 'width', 'depth', 'mount_pitch_deg', 'mount_roll_deg',
                                                'mount_offset')},
           'compared_with_current': dict(current=old, dish_fit=new, camera_shift_mm=dt.tolist(), rotation_deg=dR,
                                         bowl_centre_point_shift_mm=(shift*1e3).tolist())}
    target = Path(args.out)
    if target.resolve() == CURRENT.resolve():
        raise SystemExit('Refusing to overwrite external_camera.json')
    target.write_text(json.dumps(out, indent=1) + '\n')
    (run/'results.json').write_text(json.dumps(out, indent=1) + '\n')
    print(f'[solve] saved {target} (and {run/"results.json"}, overlays solve_XX.jpg: green click, orange current, '
          f'cyan dish fit). external_camera.json is unchanged.', flush=True)


# ------------------------------------------------------------------------------------------------------------ self-test
def selftest(args):
    out = OUT_ROOT/'offline'
    out.mkdir(parents=True, exist_ok=True)
    rig, _ = offline_rig(args)
    T, K, _ = load_T()
    # 1) the CAD dish projected with the current calibration on the saved spoon-check frame
    f = Path(args.check_frame)
    if f.exists():
        d = np.load(f)
        q, jaw = d['q'][:5], float(d['q'][5])
        rig.set_jaw(jaw)
        img = cv2.cvtColor(d['rgb'], cv2.COLOR_RGB2BGR)
        ring, _ = project(T, K, rig.ring(q, 64))
        c, nn = rig.dish(q)
        uv, z = project(T, K, c)
        org, R = rig.frame(q)
        zh = hit_depth(np.linalg.inv(T), [org], [R], rig.sp)[0]
        dmeas = measured_depth(d['depth'], uv[0])
        cv2.polylines(img, [np.round(ring).astype(np.int32)], True, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.drawMarker(img, tuple(np.round(uv[0]).astype(int)), (0, 255, 0), cv2.MARKER_CROSS, 10, 1)
        cv2.imwrite(str(out/'spoon_check_dish.png'), img)
        u, v = np.round(uv[0]).astype(int)
        cv2.imwrite(str(out/'spoon_check_dish_zoom.png'),
                    img[max(v-60, 0):v+60, max(u-90, 0):u+90].repeat(4, 0).repeat(4, 1))
        ray = (T[:3, 3] - c)/np.linalg.norm(T[:3, 3] - c)
        print(f'[selftest 1] spoon_check frame: dish centre {np.round(c*1e3, 1).tolist()} mm -> pixel '
              f'{np.round(uv[0], 1).tolist()}, normal-to-camera {np.degrees(np.arccos(nn @ ray)):.0f} deg; model depth '
              f'(dish surface on the ray) {zh:.3f} m, measured {"none" if dmeas is None else f"{dmeas:.3f} m"}; '
              f'saved {out/"spoon_check_dish.png"}', flush=True)
    # 2) synthetic fit: points from the dry-run plan (or random), a known camera, noise, missing depth
    rng = np.random.default_rng(1)
    plan = OUT_ROOT/'dry_run_plan.json'
    if not plan.exists():
        raise SystemExit(f'Run the dry run first (it writes {plan})')
    Q = np.array(json.loads(plan.read_text())['q'])
    orgs, Rs = map(np.array, zip(*[rig.frame(q) for q in Q]))
    P = orgs + np.einsum('nij,j->ni', Rs, rig.rim_c)
    dT = np.eye(4)
    dT[:3, :3] = Rotation.from_rotvec(np.deg2rad([2., -1.5, 1.])).as_matrix()
    dT[:3, 3] = [.02, -.015, .025]
    T_true = T @ dT
    px, _ = project(T_true, K, P)
    dm = hit_depth(np.linalg.inv(T_true), orgs, Rs, rig.sp)
    for noise_px, noise_d, drop in ((0., 0., 0.), (1.5, .003, .4), (3., .005, .4)):
        pxn = px + rng.normal(0, noise_px, px.shape)
        dmn = dm + rng.normal(0, noise_d, dm.shape)
        dmn[rng.random(len(dm)) < drop] = np.nan
        T_fit = fit(K, P, orgs, Rs, pxn, dmn, rig.sp, T)
        e_t = np.linalg.norm(T_fit[:3, 3] - T_true[:3, 3])*1e3
        e_r = np.degrees(np.linalg.norm(Rotation.from_matrix(T_true[:3, :3].T @ T_fit[:3, :3]).as_rotvec()))
        shift = np.linalg.norm(compare(T_true, T_fit, K, rig.bowl.center))*1e3
        print(f'[selftest 2] {len(P)} poses, noise {noise_px} px / {noise_d*1e3:.0f} mm, {np.isnan(dmn).sum()} without '
              f'depth, start 3.2 cm / 2.7 deg off: recovered camera within {e_t:.1f} mm / {e_r:.2f} deg; bowl-centre '
              f'point error {shift:.1f} mm', flush=True)
    # pixels only, for comparison
    T_fit = fit(K, P, orgs, Rs, px + rng.normal(0, 1.5, px.shape), np.full(len(P), np.nan), rig.sp, T)
    print(f'[selftest 2] pixels only (1.5 px): camera within {np.linalg.norm(T_fit[:3, 3]-T_true[:3, 3])*1e3:.1f} mm, '
          f'bowl-centre point error {np.linalg.norm(compare(T_true, T_fit, K, rig.bowl.center))*1e3:.1f} mm', flush=True)
    # 3) the hit-depth formula against brute force
    org, R = orgs[0], Rs[0]
    cam = T[:3, 3]
    d = (P[0] - cam)/np.linalg.norm(P[0] - cam)
    ts = np.linspace(-.03, .03, 60001)
    pts = (P[0] + ts[:, None]*d - org) @ R
    f = pts[:, 2] - rig.sp.surface_z(pts[:, 0], pts[:, 1])
    j = np.where((np.sign(f[:-1]) != np.sign(f[1:])) & (ts[:-1] > 0))[0][0]
    zb = ((P[0] + ts[j]*d - cam) @ T[:3, :3])[2]
    print(f'[selftest 3] dish-surface depth: formula {hit_depth(np.linalg.inv(T), [org], [R], rig.sp)[0]*1e3:.2f} mm, '
          f'brute force {zb*1e3:.2f} mm', flush=True)


# ------------------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--execute', action='store_true', help='drive the arm through the poses and save the frames')
    ap.add_argument('--label', metavar='DIR', help='click the dish centre in the frames of a saved run')
    ap.add_argument('--solve', metavar='DIR', help='fit the camera to the clicks of a saved run')
    ap.add_argument('--selftest', action='store_true', help='offline checks (needs a dry run first for the poses)')
    ap.add_argument('--config', default=str(ROOT/'config/scoop_real.json'))
    ap.add_argument('--bowl-xy', type=float, nargs=2, default=[.36, -.066], help='bowl centre in the base frame (m)')
    ap.add_argument('--rim-z', type=float, default=None, help='rim height (m); default table plane + bowl height')
    ap.add_argument('--poses', type=int, default=14)
    ap.add_argument('--candidates', type=int, default=300)
    ap.add_argument('--spread', type=float, default=.06, help='dish centre within +-this of the bowl centre in x and y (m)')
    ap.add_argument('--heights', type=float, nargs=2, default=[.03, .15], help='dish centre height above the rim (m)')
    ap.add_argument('--tilt', type=float, default=35., help='requested normal up to this far off the camera ray (deg)')
    ap.add_argument('--max-facing', type=float, default=45., help='reject poses whose dish normal is further off (deg)')
    ap.add_argument('--margin', type=float, default=.03, help='spoon/claw above the rim zone / table, poses and routes (m)')
    ap.add_argument('--elbow-range', type=float, nargs=2, default=[-30., 90.],
                    help='elbow_flex range for the poses (deg): the scoop configuration family')
    ap.add_argument('--keepout', type=float, nargs=6, default=[.43, .80, -.06, .35, -.05, .25],
                    metavar=('XMIN', 'XMAX', 'YMIN', 'YMAX', 'ZMIN', 'ZMAX'),
                    help='base-frame box around the bowl arm (not in the model; from the RealSense depth on Nov 21: '
                         'x 0.44-0.70, y -0.05-0.27, z up to 0.22) that the spoon/claw keep --margin from')
    ap.add_argument('--settle', type=float, default=.7)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--zoom', type=int, default=2, help='--label: display scale')
    ap.add_argument('--depth-window', type=int, default=3, help='--solve: half-size of the depth window (px)')
    ap.add_argument('--out', default=str(NEW), help='--solve: where to write the fit')
    ap.add_argument('--check-frame', default=str(ROOT/'outputs/scoop_real/2026-11-21/spoon_check.npz'))
    a = ap.parse_args()
    if a.label:
        return label(a)
    if a.solve:
        return solve(a)
    if a.selftest:
        return selftest(a)
    if a.execute:
        return execute(a)
    # dry run: nothing connected, the arm assumed at the observe pose
    rig, env = offline_rig(a)
    T, K, _ = load_T()
    q_obs = observe_pose(rig, env)
    speed = rig.rc.get('travel_speed', env.config['travel_speed'])
    tour = plan_poses(rig, T, K, a, q_obs)
    back = real.route(rig.bowl_clearance, tour[-1]['q'] if tour else q_obs, q_obs, rig.limits, rig.margin,
                      rig.model_clear)
    print_plan(rig, tour, T, K, q_obs, back, speed, q_obs)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT/'dry_run_plan.json').write_text(json.dumps(dict(
        q=[s['q'].tolist() for s in tour], dish=[s['dish'].tolist() for s in tour],
        bowl_center=rig.bowl.center.tolist(), jaw_model=rig.jaw, args=vars(a)), indent=1) + '\n')
    print(f'\nDry run: {len(tour)} poses, nothing connected or moved (start assumed at the observe pose; --execute '
          f'replans from the measured pose). Plan saved to {OUT_ROOT/"dry_run_plan.json"}', flush=True)


if __name__ == '__main__':
    main()
