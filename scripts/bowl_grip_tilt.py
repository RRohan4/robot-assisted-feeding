#!/usr/bin/env python3
"""Bowl arm: grip the bowl rim and tilt the bowl about its near foot (ReKep bowl_tilt solver), untilt, release.

  .venv/bin/python scripts/bowl_grip_tilt.py                          # dry run: observe-free plan, no motor writes
  .venv/bin/python scripts/bowl_grip_tilt.py --observe                # dry run with the RealSense rim fit
  .venv/bin/python scripts/bowl_grip_tilt.py --execute --yes          # grip (far side) + tilt 15 deg, hold
  .venv/bin/python scripts/bowl_grip_tilt.py --execute --yes --grip-only
  .venv/bin/python scripts/bowl_grip_tilt.py --execute --yes --tilt-only   # already gripped (flat reference saved)
  .venv/bin/python scripts/bowl_grip_tilt.py --untilt --execute --yes # back to flat along the saved path
  .venv/bin/python scripts/bowl_grip_tilt.py --release --execute --yes  # open the jaw, rise 6 cm, hold

Grip + tilt: the bowl is located with the RealSense rim fit (real.locate_bowl, as scoop_real.py; the spoon arm must be
out of the view, at its observe pose) unless --no-observe. Keypoints (rekep.bowl_tilt, with the pivot keypoint) put the
grip on the rim at --grip-az, the low side opposite it. Default "facing": the rim point facing the bowl-arm base. The
5-joint arm can only tilt the bowl about the opposite foot by pitching in its own vertical plane, so that is the side
it can grip; the far side (--grip-az 0, on the line spoon base -> bowl centre) is planned but the ReKep tilt is not
reachable from the bowl arm's Nov 21 position (the tilt axis lies almost in the arm's plane). ReKep solves the grasp
(jaw contact point on the wall, fingers closing across it, the fixed jaw and the gripper body outside the bowl, the
approach pre-tilted 1.5 x the tilt so the wrist stays in range) and the tilt (--tilt-deg; the low-side foot stays on
its spot: a tilt about that foot) with the path between. Motion: route to 7 cm above the grip (clear of the bowl,
the table, the spoon-arm box), open the jaw, straight down (finger tips checked against the wall), clamp
(Torque_Limit 600, goal = closed), save the flat reference (outputs/bowl_tilt/flat.json, the bowl_tilt_from_arm.py
format), follow the ReKep tilt path slowly, hold, print the scoop_real.py flags.
Speeds <= 0.3 rad/s (tilt 0.08 rad/s); any joint > 0.1 rad from its command (tracking) stops and holds.
Needs config/calibration/bowl_arm_base.json (scripts/calibrate_bowl_arm.py) to move; a dry run without it uses the
rough base guess and says so. --release works without it (straight up in the arm's own frame).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from feeding import bowl_arm as BA  # noqa: E402
from feeding.paths import CALIBRATION_DIR  # noqa: E402
from feeding.rekep import bowl_tilt as BT  # noqa: E402
from feeding.scoop import real, tilt  # noqa: E402
from feeding.scoop.bowl import Bowl  # noqa: E402

PLAN = ROOT/'outputs/bowl_tilt/grip_plan.json'
# grasp end-effector (gripper frame): the wall centre when the fixed jaw's inner face is 2 mm outside the wall,
# 8 mm up the fingers from their tips (SO-101 model: fixed-jaw face z ~ -19.5 mm, tips at x ~ 0..3 mm)
WALL_GAP = .002


def tcp_for(wall, gap=WALL_GAP):
    return np.array([-.008, 0., -.0195 + gap + wall/2])


def plan_grip_tilt(args, jm, base, q_start, bowl, tz, prof, box, tries=4):
    """Plan, widening the fixed jaw's gap to the wall until its tips clear the outer wall by >= 1.5 mm on the
    way down (the pre-tilted grasp slants the fingers): --finger-clear."""
    gap = WALL_GAP
    for _ in range(tries):
        p = _plan(args, jm, base, q_start, bowl, tz, prof, box, gap)
        p['gap'] = gap
        if not np.isfinite(p['fingers'][0]) or p['fingers'][0] >= args.finger_clear - .0003 or gap > .01:
            return p
        gap += args.finger_clear - p['fingers'][0] + .0003
    return p


def load_rc():
    return json.loads((ROOT/'config/scoop_real.json').read_text())


def locate(args, rc, prof):
    """Bowl (flat) in the spoon frame: RealSense rim fit, or --bowl-xy with the table plane."""
    plane = json.loads((CALIBRATION_DIR/'table_plane.json').read_text())
    n, d = plane['normal'], plane['offset']
    guess = np.asarray(args.bowl_xy, float)
    tz = float(-(d + n[0]*guess[0] + n[1]*guess[1])/n[2])
    r_in, r_out, h = prof['rim_inner_diameter_m']/2, prof['rim_outer_diameter_m']/2, prof['height_m']
    xy, how = guess, 'given (--bowl-xy), table plane'
    if args.observe:
        from feeding.rekep.environment import ReKepSO101Env
        env = ReKepSO101Env(yaml.safe_load((ROOT/'src/feeding/rekep/configs/config.yaml').read_text())['env'],
                            execute=False, hardware=True)
        obs = env.get_cam_obs()
        pts = real.backproject(obs['depth'], obs['intrinsics'], obs['T_base_camera'])
        fit = real.locate_bowl(pts, r_in, r_out, tz + h, guess, rc)
        print(f"[bowl] rim fit: centre ({fit['center_xy'][0]:.3f}, {fit['center_xy'][1]:.3f}), {fit['n']} points over "
              f"{fit['arc_deg']:.0f} deg, rms {fit['rms']*1e3:.1f} mm -> {'ok' if fit['ok'] else 'REJECTED: ' + fit['why']}")
        if not fit['ok']:
            raise SystemExit('Bowl not located: move the spoon / bowl arms out of the view, or pass --no-observe --bowl-xy')
        xy = fit['center_xy']
        seen = real.table_height(pts, xy, r_out, tz)
        tz = seen if seen is not None else tz
        how = f'RealSense rim fit, table {"seen" if seen is not None else "from the plane"} at {tz*1e3:.1f} mm'
    return Bowl.from_json(ROOT/rc['bowl_profile'], xy, tz), tz, how


def spoon_box(args):
    if not args.no_read_spoon and Path(BA.SPOON_PORT).exists() and not BA.robot_jobs_running():
        try:
            q = BA.read_spoon_joints()
            return BA.spoon_arm_box(q, .03), f'spoon arm joints read: {np.round(np.degrees(q[:5]), 0).tolist()} deg'
        except Exception as e:
            print(f'[spoon arm] joints not read ({e})')
    return (np.array([-.10, -.20, -.05]), np.array([.30, .40, .40])), 'default box (spoon arm at its observe pose)'


def read_q(args, jm, io=None):
    if io is not None:
        return io.q(), 'measured'
    if args.read_joints and not BA.robot_jobs_running():
        with BA.BowlArmIO(jm) as r:
            return r.q(), 'read from the arm (read-only)'
    q = jm.lerobot_to_q(BA.GUESS_FLAT_DEG)
    q[1] -= .25
    return q, 'assumed (the pose --release leaves)'


# ---------------------------------------------------------------------------------------------------------- planning
def _plan(args, jm, base, q_start, bowl, tz, prof, box, gap):
    T_sb = base['T']
    outer = tilt.load_outer(prof)
    xy = bowl.center[:2]
    grip_az = tilt.abs_azimuth(grip_rel(args, T_sb, xy), xy)
    low_az = (grip_az + 180. + 180.) % 360. - 180.
    tcp = tcp_for(bowl.wall, gap)
    obstacles = [BA.box_obstacle('keepout_spoon_arm', T_sb, *box)]
    jaw_hold = float(np.clip(jm.jaw_pct_to_rad(3.), *BA.arm_kinematics(None).joint_limits_rad[5]))
    arm = BT.BowlArm.load(scene=True, obstacles=obstacles, tcp=tcp, jaw=jaw_hold,
                          base_xy_yaw=None if base['calibrated'] else (T_sb[0, 3], T_sb[1, 3],
                                                                         np.degrees(np.arctan2(T_sb[1, 0], T_sb[0, 0]))))
    arm.T = T_sb
    arm.reset_joints = np.asarray(q_start, float)[:5]
    kp = BT.bowl_keypoints(bowl, outer, np.eye(3), bowl.center, low_az, tz, grip_depth=args.grip_depth, pivot=True)
    t0 = time.time()
    r = BT.solve_tilt(arm, kp, args.tilt_deg, bowl.rim_radius + bowl.wall/2, out=ROOT/'outputs/rekep/bowl_grip_tilt',
                      closing_inward='out' if args.jaw_outside else True, pre_tilt=args.pre_tilt, approach=args.approach)
    lim = arm.kinematics.joint_limits_rad
    # approach: the same orientation 7 cm higher, straight down; the jaw open; the bowl a keep-out until then
    jaw_open = float(np.clip(jm.jaw_pct_to_rad(args.open_pct), *lim[5]))
    kin_open = BA.TCPKinematics(BA.arm_kinematics(T_sb, obstacles), tcp)
    kin_open.joint_limits_rad = lim
    q_g = r['q_grasp']
    T_g = kin_open.T_base_gripper(np.r_[q_g, jaw_open])
    up = BA.to_arm(T_sb, [0, 0, 1.])[0] - BA.to_arm(T_sb, [0, 0, 0.])[0]
    q_pre, pe, ae = BA.ik_pose(kin_open, q_g, T_g[:3, 3] + args.pre_height*up, T_g[:3, :3], lim, jaw_open)
    down, de, da = BA.straight_line(kin_open, q_pre, -args.pre_height*up, lim, jaw_open)
    bowl_ob = BA.cylinder_obstacle('keepout_bowl', T_sb, bowl.center[:2], tz - .01, bowl.center[2] + .01,
                                   prof['rim_outer_diameter_m']/2 + .01)
    kin_route = BA.arm_kinematics(T_sb, obstacles + [bowl_ob])
    clear_route = lambda q: float(np.min(kin_route.clearances(np.r_[q[:5], jaw_open])))
    clear_down = lambda q: float(np.min(kin_open.kin.clearances(np.r_[q[:5], jaw_open])))
    try:
        route = real.route(clear_route, q_start[:5], q_pre, lim, .015)
    except ValueError as e:
        route = None
        print(f'[plan] approach route: {e}')
    rep = dict(r=r, q_pre=q_pre, pre_err=(pe, ae), down=down, down_err=(de, da), route=route, jaw_open=jaw_open,
               jaw_hold=jaw_hold, grip_az=grip_az, low_az=low_az, kp=kp, tcp=tcp, arm=arm, lim=lim,
               clear_route=clear_route, clear_down=clear_down, solve_s=time.time() - t0,
               min_down_clear=min(clear_down(q) for q in down), kin_plain=BA.arm_kinematics(None, table=False))
    rep['jaw_outside'] = bool(args.jaw_outside)
    rep['fingers'] = finger_sides(rep, bowl)
    return rep


def grip_rel(args, T_sb, xy):
    """--grip-az as deg from the radial line; 'facing' = towards the bowl-arm base."""
    if str(args.grip_az).lower() == 'facing':
        b = T_sb[:2, 3] - np.asarray(xy)[:2]
        return tilt.rel_azimuth(np.degrees(np.arctan2(b[1], b[0])), xy)
    return float(args.grip_az)


def print_plan(p, bowl, base, how, box_how, xy_rel):
    r = p['r']
    T_sb = base['T']
    print(f"[base] {'CALIBRATED (' + str(base['path'].name) + ')' if base['calibrated'] else 'ROUGH GUESS (not calibrated: dry run only)'}: "
          f"{np.round(T_sb[:3, 3], 3).tolist()} m, yaw {np.degrees(np.arctan2(T_sb[1, 0], T_sb[0, 0])):.0f} deg")
    print(f"[bowl] centre ({bowl.center[0]:.3f}, {bowl.center[1]:.3f}), rim z {bowl.center[2]*1e3:.0f} mm ({how}); "
          f"spoon-arm keep-out: {box_how}")
    gp = p['kp'][0]
    print(f"[grip] rim at {xy_rel:+.0f} deg from the radial line (absolute {p['grip_az']:+.0f} deg): keypoint 0 "
          f"{np.round(gp*1e3, 0).tolist()} mm, {np.linalg.norm(BA.to_arm(T_sb, gp)[0][:2])*1e3:.0f} mm from the bowl-arm "
          f"base; low side / pivot foot at {p['low_az']:+.0f} deg, foot {np.round(p['kp'][10]*1e3, 0).tolist()} mm")
    for name, d in (('grasp', r['grasp']), ('tilt', r['tilt'])):
        print(f"[rekep] {name}: success {d['success']}, sub-goal violations "
              f"{np.round(d.get('subgoal_violation', []), 4).tolist()}, min clearance {d['min_clearance']*1e3:.0f} mm"
              + (f", closing axis . inward {d['closing_inward']:+.2f}" if 'closing_inward' in d else ''))
    print(f"[rekep] path: success {r['path_debug']['success']}, {len(r['path'])} poses, min clearance "
          f"{r['path_debug']['min_clearance']*1e3:.0f} mm; worst path violation "
          f"{max(r['path_debug']['path_violation'] or [0])*1e3:.1f} mm")
    print(f"[rekep] joints (deg): grasp {np.round(np.degrees(r['q_grasp']), 1).tolist()} -> tilt "
          f"{np.round(np.degrees(r['q_tilt']), 1).tolist()}; grip error {r['grip_err']*1e3:.1f} mm; "
          f"solved in {p['solve_s']:.0f} s")
    foot = pivot_track(p)
    print(f"[rekep] result: {tilt.describe_tilt(r['theta_deg'], r['az_deg'], bowl.center[:2])}; foot moves at most "
          f"{foot.max()*1e3:.1f} mm along the path (pivot); {'OK' if r['ok'] else 'NOT SOLVED within tolerance'}")
    print(f"[approach] pre-grasp {np.round(np.degrees(p['q_pre']), 1).tolist()} deg (IK {p['pre_err'][0]*1e3:.1f} mm / "
          f"{p['pre_err'][1]:.1f} deg); straight down {len(p['down'])} steps (worst {p['down_err'][0]*1e3:.1f} mm / "
          f"{p['down_err'][1]:.1f} deg, min clearance {p['min_down_clear']*1e3:.0f} mm, bowl not modelled there); route "
          f"{'none' if p['route'] is None else str(len(p['route'])-1) + ' via point(s)'}; jaw open "
          f"{p['jaw_open']:.2f} rad; below the rim the fixed-jaw tips clear the {'inner' if p.get('jaw_outside') else 'outer'} wall by "
          f"{p['fingers'][0]*1e3:.1f} mm, the moving-jaw tips the {'outer' if p.get('jaw_outside') else 'inner'} wall by {p['fingers'][1]*1e3:.1f} mm (fixed jaw "
          f"{p['gap']*1e3:.1f} mm off the wall at the contact point: the clamp slides the bowl about that much)")


def finger_sides(p, bowl):
    """Along the descent (jaw open): for the finger-tip spheres below the rim top, the fixed-jaw tips' clearance
    outside the outer wall and the moving-jaw tips' clearance inside the inner wall (m; min over the descent; +inf
    if no tip goes below the rim). The flat bowl, the wall from the scanned inner profile + its thickness."""
    kin = p['kin_plain']
    m = kin.model
    fixed = [m.geom(f'fixed_jaw_sph_tip{i}').id for i in (1, 2, 3)]
    moving = [m.geom(f'moving_jaw_sph_tip{i}').id for i in (1, 2, 3)]
    inner = np.asarray(bowl.inner_rh, float)
    order = np.argsort(inner[:, 1])
    out_f, out_m = np.inf, np.inf
    for q in p['down']:
        kin._update(np.r_[q, p['jaw_open']])
        for ids, is_fixed in ((fixed, True), (moving, False)):
            P = BA.to_spoon(p['arm'].T, kin._data.geom_xpos[ids])
            for x in P:
                h = x[2] - bowl.center[2]
                if h > -.003:
                    continue
                r_in = float(np.interp(h, inner[order, 1], inner[order, 0]))
                rho = float(np.hypot(*(x[:2] - bowl.center[:2])))
                outside = is_fixed != p.get('jaw_outside', False)   # which finger belongs outside the wall
                c = rho - (r_in + bowl.wall) - .0008 if outside else r_in - rho - .0008
                if is_fixed:
                    out_f = min(out_f, c)
                else:
                    out_m = min(out_m, c)
    return out_f, out_m


def pivot_track(p):
    """Distance of the low-side foot from its start along the tilt path (the bowl rigid with the jaw contact)."""
    arm, r = p['arm'], p['r']
    kin, jaw = arm.kinematics, arm.jaw
    T0 = kin.T_base_gripper(np.r_[r['q_grasp'], jaw])
    foot = arm.to_arm(p['kp'][7])[0]
    out = []
    for q in np.vstack([r['q_grasp'], r['path']]):
        T = kin.T_base_gripper(np.r_[q, jaw]) @ np.linalg.inv(T0)
        out.append(np.linalg.norm(T[:3, :3] @ foot + T[:3, 3] - foot))
    return np.array(out)


def plan_ok(p):
    r = p['r']
    probs = []
    if not r['ok']:
        probs.append('ReKep solve not within tolerance')
    if (r['grasp'].get('closing_inward', 1) <= 0) != p.get('jaw_outside', False):
        probs.append('the fixed jaw would be inside the bowl' if not p.get('jaw_outside') else
                     'the moving jaw would be inside the bowl (--jaw-outside asked for it outside)')
    if p['route'] is None:
        probs.append('no clear approach route')
    if p['pre_err'][0] > .003 or p['down_err'][0] > .003 or p['down_err'][1] > 3:
        probs.append('approach IK off')
    if p['min_down_clear'] < 0:
        probs.append('collision on the way down')
    if min(p['fingers']) < .0005:
        probs.append('a finger tip would hit the wall on the way down')
    if pivot_track(p).max() > .015:                 # matches bowl_tilt pivot_path_tol (rough calibration)
        probs.append('the foot moves > 15 mm along the path')
    return probs


# ---------------------------------------------------------------------------------------------------------- execution
def save_flat(io, jm, q, extra):
    deg = io.lerobot()
    BA.FLAT_STATE.parent.mkdir(parents=True, exist_ok=True)
    BA.FLAT_STATE.write_text(json.dumps(dict(deg=deg.tolist(), q_model=list(map(float, q)),
                                             time=time.strftime('%Y-%m-%d %H:%M:%S'), **extra), indent=1))
    print(f'[flat] reference saved to {BA.FLAT_STATE.relative_to(ROOT)}', flush=True)


def report_tilt(jm, base, q_now):
    flat = json.loads(BA.FLAT_STATE.read_text())
    kin = BA.arm_kinematics(None)
    q_flat = jm.lerobot_to_q(flat['deg'])
    axis, th = BA.relative_tilt(kin, q_flat, q_now, base['T'][:3, :3])
    _, az = tilt.tilt_of(axis)
    xy = np.asarray(flat.get('bowl_xy', (.32, -.085)))
    rel = tilt.rel_azimuth(az, xy) if th > .5 else tilt.rel_azimuth(flat.get('low_az', 180.), xy)
    print(f'[tilt] {th:.1f} deg from flat (joints), low side {rel:+.0f} deg from the radial line. For scoop_real.py:\n'
          f'  --bowl-tilt-deg {th:.1f} --bowl-tilt-az {rel:.0f}', flush=True)
    return th


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--yes', action='store_true', help='with --execute: no confirmation')
    ap.add_argument('--tilt-deg', type=float, default=15.)
    ap.add_argument('--grip-az', default='facing', help='grip side, deg from the radial line spoon base -> bowl (0 = far '
                    'side), or "facing": the rim point facing the bowl-arm base (a pure pitch for the arm: the only '
                    'side the 5-joint arm can tilt about the opposite foot from, at the Nov 21 base guess)')
    ap.add_argument('--grip-only', action='store_true', help='grip and save the flat reference; no tilt')
    ap.add_argument('--tilt-only', action='store_true', help='already gripped: tilt from the current pose')
    ap.add_argument('--untilt', action='store_true')
    ap.add_argument('--release', action='store_true')
    ap.add_argument('--force', action='store_true', help='--release even if the bowl reads tilted')
    ap.add_argument('--accept-tolerance', action='store_true', help='execute even if the ReKep tilt path is only '
                    'marginally outside its tolerance (grasp solved, no collision problems)')
    ap.add_argument('--accept-violation', type=float, default=.005, help='--tilt-only --accept-tolerance: largest '
                    'ReKep sub-goal violation accepted (m; the direction constraint is a sideways offset over ~2r)')
    ap.add_argument('--observe', action='store_true', help='dry run: locate the bowl with the RealSense')
    ap.add_argument('--no-observe', action='store_true', help='--execute: use --bowl-xy instead of the rim fit')
    ap.add_argument('--bowl-xy', type=float, nargs=2, default=[.32, -.085])
    ap.add_argument('--read-joints', action='store_true', help='dry run: start from the measured joints (read-only)')
    ap.add_argument('--no-read-spoon', action='store_true')
    ap.add_argument('--speed', type=float, default=.25, help='travel peak joint speed (rad/s, capped at 0.3)')
    ap.add_argument('--down-speed', type=float, default=.1)
    ap.add_argument('--tilt-speed', type=float, default=.08)
    ap.add_argument('--open-pct', type=float, default=45.)
    ap.add_argument('--clamp-torque', type=int, default=600)
    ap.add_argument('--pre-height', type=float, default=.07)
    ap.add_argument('--pre-tilt', type=float, default=1.5, help='grasp approach leaned back by this x the tilt angle '
                    '(0 = claw vertical on the rim; 1.5 leaves wrist range but grips at a ~30 deg slant)')
    ap.add_argument('--jaw-outside', action='store_true', help='moving jaw outside the wall (fixed jaw inside): the '
                    'wrist roll half a turn from the default grasp, for roll range')
    ap.add_argument('--approach', choices=('down', 'side'), default='down', help='side: claw horizontal along the rim '
                    '(wrist roll tilts the bowl), e.g. --grip-az 0 --approach side = grip the far side, tilt toward the '
                    'spoon arm from a bowl arm off to the side')
    ap.add_argument('--grip-depth', type=float, default=.02, help='jaw contact point below the rim top (m)')
    ap.add_argument('--min-clamp-pct', type=float, default=2.5, help='jaw below this after clamping = not on the wall: stop')
    ap.add_argument('--finger-clear', type=float, default=.003, help='fixed-jaw tips outside the wall going down (m)')
    ap.add_argument('--lift', type=float, default=.06, help='--release: rise this much (m)')
    a = ap.parse_args()
    if a.execute and not a.yes:
        raise SystemExit('--execute moves the bowl arm: add --yes')
    if a.execute and BA.robot_jobs_running():
        raise SystemExit('Another robot / camera job is running:\n  ' + '\n  '.join(BA.robot_jobs_running()))
    base = BA.load_base()
    jm = BA.JointMap(offsets_deg=base['offsets_deg'])
    io = BA.BowlArmIO(jm, write=True).open() if a.execute else None
    try:
        if io is not None and not io.torque().all():
            io.hold_here()
        elif io is not None:
            io.last = io.raw().astype(int)
        if a.release:
            return release(a, jm, base, io)
        if a.untilt:
            return untilt(a, jm, base, io)
        return grip_tilt(a, jm, base, io)
    except (KeyboardInterrupt, ValueError, RuntimeError) as e:
        print(f'[abort] {e!r}: stopped and holding (jaw command unchanged)', flush=True)
        if io is not None:
            io.stop()
        raise SystemExit(1)
    finally:
        if io is not None:
            io.close()


def release(a, jm, base, io):
    q, how = read_q(a, jm, io)
    kin = BA.arm_kinematics(base['T'] if base['calibrated'] else None)
    lim = jm.limits(kin.joint_limits_rad)
    if BA.FLAT_STATE.exists():
        _, th = BA.relative_tilt(kin, jm.lerobot_to_q(json.loads(BA.FLAT_STATE.read_text())['deg']), q,
                                 base['T'][:3, :3])
        print(f'[release] joints {how}; {th:.1f} deg from the flat reference')
        if th > 2. and not a.force:
            raise SystemExit('The bowl reads tilted: --untilt first (or --force)')
    jaw_open = float(np.clip(jm.jaw_pct_to_rad(a.open_pct), *lim[5]))
    up = base['T'][:3, :3].T @ [0, 0, 1.] if base['calibrated'] else np.array([0, 0, 1.])
    path, pe, ae = BA.straight_line(kin, q, a.lift*up, lim, jaw_open)
    cl = min(float(np.min(kin.clearances(np.r_[p, jaw_open]))) for p in path)
    print(f'[release] open the jaw to {a.open_pct:.0f} %, then straight up {a.lift*1e3:.0f} mm: {len(path)} steps, IK worst '
          f'{pe*1e3:.1f} mm / {ae:.1f} deg, min model clearance {cl*1e3:.0f} mm; end joints '
          f'{np.round(np.degrees(path[-1]), 1).tolist()} deg')
    if pe > .003 or ae > 3:
        raise SystemExit('Straight-up path not reachable')
    if io is None:
        print('Dry run: nothing written to the motors.')
        return
    pct = io.jaw_to(a.open_pct)
    print(f'[release] jaw at {pct:.0f} %', flush=True)
    io.follow(path, a.down_speed, jaw_open, check=lambda q6: None if np.min(kin.clearances(q6)) > -.002 else 'collision')
    print('[release] done: holding, jaw open', flush=True)


def untilt(a, jm, base, io):
    if not PLAN.exists():
        raise SystemExit(f'No saved plan ({PLAN.relative_to(ROOT)}): untilt by hand / teleop')
    plan = json.loads(PLAN.read_text())
    path = np.array(plan['tilt_path'])
    q_g, q_t = np.array(plan['q_grasp']), np.array(plan['q_tilt'])
    q, how = read_q(a, jm, io)
    if io is None and not a.read_joints:
        q, how = np.r_[q_t, plan['jaw_hold']], 'assumed at the end of the tilt'
    d_end, d_start = np.max(np.abs(q[:5] - q_t)), np.max(np.abs(q[:5] - q_g))
    print(f'[untilt] joints {how}: {np.degrees(d_end):.1f} deg from the tilted end, {np.degrees(d_start):.1f} deg from the grip')
    if d_start < np.deg2rad(1.5):
        print('[untilt] already flat')
        return
    if d_end > np.deg2rad(4):
        raise SystemExit('Not at the end of the saved tilt path: untilt by hand / teleop')
    back = np.vstack([path[::-1][1:], q_g])
    print(f'[untilt] reverse the saved ReKep path: {len(back)} poses at {a.tilt_speed} rad/s')
    if io is None:
        print('Dry run: nothing written to the motors.')
        return
    kin = BA.arm_kinematics(base['T'])
    io.follow(back, a.tilt_speed, plan['jaw_hold'],
              check=lambda q6: None if np.min(kin.clearances(q6)) > -.002 else 'collision')
    report_tilt(jm, base, io.q())


def grip_tilt(a, jm, base, io):
    if io is not None and not base['calibrated']:
        raise SystemExit('No config/calibration/bowl_arm_base.json: run scripts/calibrate_bowl_arm.py first')
    rc = load_rc()
    prof = json.loads((ROOT/rc['bowl_profile']).read_text())
    if a.tilt_only:
        return tilt_only(a, jm, base, io)
    if io is not None and not a.no_observe:
        a.observe = True
    bowl, tz, how = locate(a, rc, prof)
    box, box_how = spoon_box(a)
    q, qhow = read_q(a, jm, io)
    print(f'[start] joints {qhow}: {np.round(np.degrees(q[:5]), 1).tolist()} deg')
    p = plan_grip_tilt(a, jm, base, q, bowl, tz, prof, box)
    print_plan(p, bowl, base, how, box_how, grip_rel(a, base['T'], bowl.center[:2]))
    probs = plan_ok(p)
    r = p['r']
    PLAN.parent.mkdir(parents=True, exist_ok=True)
    PLAN.write_text(json.dumps(dict(
        time=time.strftime('%Y-%m-%d %H:%M:%S'), executed=io is not None, base_calibrated=base['calibrated'],
        bowl_center=bowl.center.tolist(), table_z=tz, grip_az_rel=grip_rel(a, base['T'], bowl.center[:2]), grip_az=p['grip_az'], low_az=p['low_az'],
        tilt_deg=a.tilt_deg, q_start=q.tolist(), q_pre=p['q_pre'].tolist(), down=p['down'].tolist(),
        q_grasp=r['q_grasp'].tolist(), q_tilt=r['q_tilt'].tolist(), tilt_path=np.asarray(r['path']).tolist(),
        jaw_open=p['jaw_open'], jaw_hold=p['jaw_hold'], keypoints=p['kp'].tolist(), tcp=p['tcp'].tolist(),
        problems=probs), indent=1) + '\n')
    print(f'[plan] saved {PLAN.relative_to(ROOT)}' + (f'; PROBLEMS: {"; ".join(probs)}' if probs else '; all checks pass'))
    if probs and str(a.grip_az).lower() != 'facing':
        f = grip_rel(argparse.Namespace(grip_az='facing'), base['T'], bowl.center[:2])
        print(f'[plan] hint: the 5-joint arm tilts the bowl about the opposite foot only by pitching in its own plane: '
              f'try --grip-az facing ({f:+.0f} deg here; low side {((f + 360) % 360) - 180:+.0f} deg)')
    if io is None:
        print('Dry run: nothing written to the motors.')
        return
    if probs and a.accept_tolerance and set(probs) <= {'ReKep solve not within tolerance', 'the foot moves > 15 mm along the path'}:
        print('[plan] --accept-tolerance: moving despite: ' + '; '.join(probs) + ' (the real tilt is read off the joints)')
    elif probs:
        raise SystemExit('Not moving: ' + '; '.join(probs))
    sp = min(a.speed, .3)
    io.jaw_to(a.open_pct)
    for pt in p['route']:
        io.follow(np.atleast_2d(pt), sp, p['jaw_open'],
                  check=lambda q6: None if p['clear_route'](q6) > -.002 else 'collision on the approach')
    print('[grip] above the rim; going down', flush=True)
    io.follow(p['down'], a.down_speed, p['jaw_open'],
              check=lambda q6: None if p['clear_down'](q6) > -.002 else 'collision on the way down')
    pct = io.jaw_to(0., torque_limit=a.clamp_torque, seconds=2.)
    print(f'[grip] jaw clamped at {pct:.1f} % (0 = fully closed; ~{bowl.wall*1e3:.0f} mm wall)', flush=True)
    if pct < a.min_clamp_pct:       # a real ~3 mm wall clamp stops at ~3 % (Nov 21); 1.9 % on Nov 23 had slipped on the lip
        raise SystemExit(f'The jaw closed to {pct:.1f} % (< {a.min_clamp_pct} %): it is not on the wall. Holding; --release to retry')
    save_flat(io, jm, io.q(), dict(bowl_xy=bowl.center[:2].tolist(), grip_az=grip_rel(a, base['T'], bowl.center[:2]),
                                   low_az=p['low_az'],
                                   plan=str(PLAN.relative_to(ROOT))))
    if a.grip_only:
        print('[grip] done (holding the flat bowl). Tilt: --tilt-only --execute --yes')
        return
    do_tilt(a, jm, base, io, np.array(r['path']), p['jaw_hold'])


def tilt_only(a, jm, base, io):
    """From the current grip: re-solve the ReKep tilt (stage 2 only) from the measured joints and follow it."""
    if not PLAN.exists() or not BA.FLAT_STATE.exists():
        raise SystemExit('No saved grip plan / flat reference: run the grip first')
    plan = json.loads(PLAN.read_text())
    rc = load_rc()
    prof = json.loads((ROOT/rc['bowl_profile']).read_text())
    bowl = Bowl.from_json(ROOT/rc['bowl_profile'], plan['bowl_center'][:2], plan['table_z'])
    q, how = read_q(a, jm, io)
    if io is None and not a.read_joints:
        q, how = np.r_[plan['q_grasp'], plan['jaw_hold']], 'assumed at the planned grasp'
    box, _ = spoon_box(a)
    tcp = np.array(plan['tcp'])
    arm = BT.BowlArm.load(scene=True, obstacles=[BA.box_obstacle('keepout_spoon_arm', base['T'], *box)], tcp=tcp,
                          jaw=plan['jaw_hold'])
    arm.T = base['T']
    arm.reset_joints = q[:5]
    kp = np.array(plan['keypoints'])
    # keypoints as gripped now: move the planned (flat) keypoints so keypoint 0 is the measured jaw contact point
    T_now = arm.kinematics.T_base_gripper(np.r_[q[:5], plan['jaw_hold']])
    shift = BA.to_spoon(base['T'], T_now[:3, 3])[0] - kp[0]
    print(f'[tilt] joints {how}; the jaw contact is {np.linalg.norm(shift)*1e3:.1f} mm from the planned grip point')
    if np.linalg.norm(shift) > .015:
        raise SystemExit('The gripper is not at the planned grip (> 15 mm): re-grip')
    kp_now = kp.copy()
    kp_now[[0, 1, 2, 3, 4, 5, 7]] += shift
    r = BT.solve_tilt(arm, kp_now, a.tilt_deg, bowl.rim_radius + bowl.wall/2, q_grasp=q[:5],
                      out=ROOT/'outputs/rekep/bowl_grip_tilt')
    p = dict(r=r, arm=arm, kp=kp_now)
    print(f"[rekep] tilt: success {r['tilt']['success']}, path {r['path_debug']['success']} ({len(r['path'])} poses); "
          f"{tilt.describe_tilt(r['theta_deg'], r['az_deg'], bowl.center[:2])}; foot moves <= {pivot_track(p).max()*1e3:.1f} mm")
    plan.update(q_grasp=list(map(float, q[:5])), q_tilt=r['q_tilt'].tolist(), tilt_path=np.asarray(r['path']).tolist(),
                tilt_deg=a.tilt_deg)
    PLAN.write_text(json.dumps(plan, indent=1) + '\n')
    ok = r['tilt']['success'] and r['path_debug']['success'] and pivot_track(p).max() <= .01
    if not ok and a.accept_tolerance and r['path_debug']['success'] and pivot_track(p).max() <= .015 \
            and np.max(np.r_[0., r['tilt'].get('subgoal_violation', [])]) <= a.accept_violation:
        print(f'[tilt] outside the ReKep tolerance but within --accept-tolerance (violations <= '
              f'{a.accept_violation*1e3:.0f} mm, foot <= 15 mm)')
        ok = True
    if not ok:
        raise SystemExit('Tilt not solved within tolerance: not moving')
    if io is None:
        print('Dry run: nothing written to the motors.')
        return
    do_tilt(a, jm, base, io, np.array(r['path']), plan['jaw_hold'])


def do_tilt(a, jm, base, io, path, jaw):
    kin = BA.arm_kinematics(base['T'])
    print(f'[tilt] following the ReKep path ({len(path)} poses) at {a.tilt_speed} rad/s', flush=True)
    io.follow(path, a.tilt_speed, jaw, check=lambda q6: None if np.min(kin.clearances(q6)) > -.002 else 'collision')
    time.sleep(1.)
    report_tilt(jm, base, io.q())
    print('[tilt] holding. Back to flat: --untilt --execute --yes', flush=True)


if __name__ == '__main__':
    main()
