"""Bowl arm: grip the wheel taped to the bowl (claw from above, jaws pinching the wheel's two faces, i.e. closing along
the axle = along the rim), then lift it on an arc about the bowl's opposite foot so the bowl tilts.

  python wheel_grip.py plan                      # dry run: IK + route, no motor writes
  python wheel_grip.py grip --yes                # route above the wheel, open, down, clamp, hold
  python wheel_grip.py lift DEG --yes            # from the clamped pose: arc to DEG of tilt (orientation kept)
  python wheel_grip.py down --yes                # back along the arc to 0 deg (flat)
  python wheel_grip.py release --yes             # open, rise 6 cm
Wheel geometry from the RealSense (wheel_locate): centre, axle direction; --width = wheel width (m).
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__import__('os').environ.get('FEEDING_ROOT', Path.home()/'feeding'))
sys.path[:0] = [str(ROOT/'src')]
from feeding import bowl_arm as BA
from feeding.scoop import real

STATE = Path('/tmp/wheel_state.json')
ap = argparse.ArgumentParser()
ap.add_argument('mode', choices=('plan', 'hover', 'grip', 'lift', 'down', 'release'))
ap.add_argument('deg', nargs='?', type=float, default=10.)
ap.add_argument('--yes', action='store_true')
ap.add_argument('--wheel', type=float, nargs=3, default=[.428, .154, .048], help='wheel centre, spoon frame (m)')
ap.add_argument('--axle', type=float, nargs=2, default=[-.989, .149], help='axle direction, horizontal (spoon xy)')
ap.add_argument('--corr', type=float, nargs=3, default=[0, 0, 0], help='real - model tip offset (m), measured by camera; subtracted from the target')
ap.add_argument('--width', type=float, default=.022)
ap.add_argument('--wheel-r', type=float, default=.024)
ap.add_argument('--above', type=float, default=.008, help='fingertips this far above the wheel centre (m)')
ap.add_argument('--bowl-r', type=float, default=.104, help='wheel centre radius from the bowl axis (m)')
ap.add_argument('--foot-r', type=float, default=.045, help='bowl foot radius (pivot) (m)')
ap.add_argument('--open-pct', type=float, default=60.)
ap.add_argument('--pre', type=float, default=.06)
ap.add_argument('--speed', type=float, default=.2)
ap.add_argument('--lift-speed', type=float, default=.06)
a = ap.parse_args()

base = BA.load_base(); T = np.asarray(base['T'], float)
jm = BA.JointMap(offsets_deg=base['offsets_deg'])
pl = json.loads((ROOT/'config/calibration/table_plane.json').read_text()); n_t, d_t = np.array(pl['normal']), pl['offset']
w = np.asarray(a.wheel, float)
ax = np.r_[a.axle, 0.]; ax /= np.linalg.norm(ax)
u = np.cross([0, 0, 1.], ax); u /= np.linalg.norm(u)              # horizontal, perpendicular to the axle
bowl_xy_guess = None
# u must point from the bowl to the wheel, i.e. towards the bowl-arm base side (the wheel faces the bowl arm)
if u[:2] @ (T[:2, 3] - w[:2]) < 0:
    u = -u
centre = w - a.bowl_r*u; centre[2] = w[2]
tz = float(-(d_t + n_t[0]*w[0] + n_t[1]*w[1])/n_t[2])
foot = np.r_[(w - (a.bowl_r + a.foot_r)*u)[:2], tz]               # pivot: the opposite edge of the foot, on the table


def rot(axis, th):
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(np.asarray(axis)*th).as_matrix()


def wheel_at(deg):
    """Wheel centre after tilting the bowl by deg about the foot (wheel side rising)."""
    s = 1. if np.cross(ax, u)[2] > 0 else -1.                      # sign so that +deg raises the wheel
    R = rot(ax, np.deg2rad(deg)*s)
    p = foot + R @ (w - foot)
    if p[2] < w[2] and deg > 0:
        R = rot(ax, -np.deg2rad(deg)*s); p = foot + R @ (w - foot)
    return p


kin0 = BA.arm_kinematics(T, [BA.cylinder_obstacle('keepout_bowl', T, centre[:2], tz - .01, tz + .065, .085)])
lim = jm.limits(kin0.joint_limits_rad)
jaw_open = float(np.clip(jm.jaw_pct_to_rad(a.open_pct), *lim[5]))
jaw_hold = float(np.clip(jm.jaw_pct_to_rad(0.), *lim[5]))
down_arm = T[:3, :3].T @ [0, 0, -1.]
up_arm = -down_arm


def grasp_target(sign, p_wheel, lean=0.):
    """Gripper frame: x = approach (down, leaned by `lean` rad about the closing axis), z = closing axis (sign),
    TCP between the jaws."""
    z = T[:3, :3].T @ (sign*ax)
    x = rot(z, lean) @ down_arm
    y = np.cross(z, x)
    R = np.c_[x, y, z]
    tcp = np.array([-.008 - .003, 0., -.0195 + .002 + a.width/2])  # 8 mm up the fingers from the tips (tips ~ +3 mm)
    tip_above = a.above
    p = BA.to_arm(T, p_wheel - np.asarray(a.corr) + [0, 0, tip_above + .011])[0]          # TCP is ~11 mm above the fingertips
    return R, tcp, p


def plan(q0):
    best = None
    for sign, lean in [(s_, np.deg2rad(l_)) for l_ in (0, 10, -10, 20, -20, 30, -30, 40, -40) for s_ in (1, -1)]:
        if best is not None and best[2] < .002 and best[3] < 3:
            break
        R, tcp, p = grasp_target(sign, w, lean)
        kin = BA.TCPKinematics(BA.arm_kinematics(T, []), tcp); kin.joint_limits_rad = lim
        for seed in (q0[:5], np.r_[q0[0], -.5, .5, 1.2, q0[4]], np.r_[q0[0], 0, 0, 1.5, 0]):
            q, pe, ae = BA.ik_pose(kin, seed, p, R, lim, jaw_open)
            if best is None or pe + ae*1e-3 < best[2] + best[3]*1e-3:
                best = (sign, q, pe, ae, R, tcp, p, kin, lean)
    sign, q_g, pe, ae, R, tcp, p, kin, lean = best
    print(f'[plan] approach leaned {np.degrees(lean):+.0f} deg about the closing axis')
    q_pre, pe2, ae2 = BA.ik_pose(kin, q_g, p + a.pre*up_arm, R, lim, jaw_open)
    down, de, da = BA.straight_line(kin, q_pre, -a.pre*up_arm, lim, jaw_open)
    kin_r = BA.arm_kinematics(T, [BA.cylinder_obstacle('keepout_bowl', T, centre[:2], tz - .01, tz + .075, .095),
                                  BA.cylinder_obstacle('keepout_wheel', T, w[:2], w[2] - a.wheel_r, w[2] + a.wheel_r + .005, .03)])
    clear = lambda q: float(np.min(kin_r.clearances(np.r_[q[:5], jaw_open])))
    clear_t = lambda q: float(np.min(BA.arm_kinematics(T, []).clearances(np.r_[q[:5], jaw_open])))
    kin_tip = BA.TCPKinematics(BA.arm_kinematics(T, []), np.zeros(3)); kin_tip.joint_limits_rad = lim
    rise, re_, ra_ = BA.straight_line(kin_tip, q0[:5], .05*up_arm, lim, q0[5])
    if clear(q0) > 0 or re_ > .003:
        rise = rise[:0]
    q_up = rise[-1] if len(rise) else q0[:5]
    print(f'[plan] clearance now {clear(q0)*1e3:.0f} mm, after a 5 cm rise {clear(q_up)*1e3:.0f} mm (IK {re_*1e3:.1f} mm / {ra_:.1f} deg), '
          f'at pre-grasp {clear(q_pre)*1e3:.0f} mm')
    try:
        route = list(rise) + list(real.route(clear, q_up, q_pre, lim, .015))
    except ValueError as e:
        route = None; print('[plan] route:', e)
    print(f'[plan] wheel {np.round(w, 3).tolist()}, axle {np.round(ax[:2], 2).tolist()}, bowl centre ~{np.round(centre[:2], 3).tolist()}, '
          f'pivot foot {np.round(foot, 3).tolist()}; closing sign {sign:+d}')
    print(f'[plan] grasp IK {pe*1e3:.1f} mm / {ae:.1f} deg, q {np.round(np.degrees(q_g), 1).tolist()}; pre {pe2*1e3:.1f} mm / '
          f'{ae2:.1f} deg; down worst {de*1e3:.1f} mm / {da:.1f} deg, min table clearance {min(clear_t(q) for q in down)*1e3:.0f} mm; '
          f'route {"none" if route is None else len(route)}')
    return dict(sign=sign, q_g=q_g, q_pre=q_pre, down=down, route=route, R=R, tcp=tcp, kin=kin,
                ok=route is not None and pe < .004 and ae < 4 and pe2 < .004 and de < .004 and da < 4)


def arc(q_from, deg_from, deg_to, kin, R, jaw, step=1.):
    """Joint path moving the TCP with the wheel centre along the tilt arc, orientation kept."""
    off = BA.to_arm(T, kin.T_base_gripper(np.r_[q_from, jaw])[:3, 3][None]*0 + 0)[0]  # unused
    T0 = kin.T_base_gripper(np.r_[q_from, jaw])
    d0 = BA.to_spoon(T, T0[:3, 3])[0] - wheel_at(deg_from)          # TCP offset from the wheel centre, kept
    q, path, pe, ae = np.asarray(q_from, float), [], 0., 0.
    for dg in np.linspace(deg_from, deg_to, int(abs(deg_to - deg_from)/step) + 2)[1:]:
        p = BA.to_arm(T, wheel_at(dg) + d0)[0]
        q, e, r_ = BA.ik_pose(kin, q, p, T0[:3, :3], lim, jaw)
        path.append(q); pe, ae = max(pe, e), max(ae, r_)
    return np.array(path), pe, ae


io = None
if a.mode == 'plan':
    with BA.BowlArmIO(jm) as r:
        q0 = r.q()
    print('[arm] joints (deg)', np.round(np.degrees(q0[:5]), 1).tolist(), 'jaw', round(float(jm.q_to_lerobot(q0)[5]), 1), '%')
    p = plan(q0)
    for dg in (10, 20, 30):
        path, pe, ae = arc(p['q_g'], 0, dg, p['kin'], p['R'], jaw_hold)
        print(f'[plan] lift arc to {dg} deg: wheel -> {np.round(wheel_at(dg), 3).tolist()}, IK worst {pe*1e3:.1f} mm / {ae:.1f} deg, '
              f'end q {np.round(np.degrees(path[-1]), 1).tolist()}')
    print('[plan]', 'OK' if p['ok'] else 'NOT OK')
    sys.exit()

if not a.yes:
    sys.exit('add --yes to move')
io = BA.BowlArmIO(jm, write=True).open()
try:
    io.hold_here() if not io.torque().all() else None
    io.last = io.raw().astype(int)
    q0 = io.q()
    if a.mode in ('grip', 'hover'):
        p = plan(q0)
        if not p['ok']:
            raise SystemExit('plan not OK: not moving')
        io.follow(np.array(p['route']), a.speed, q0[5])
        print('[grip] above the wheel; opening to', round(io.jaw_to(a.open_pct, seconds=.8), 1), '%', flush=True)
        if a.mode == 'hover':
            raise SystemExit(0)
        io.follow(p['down'], .08, jaw_open, tracking_tol=.12)
        print('[grip] down; clamping', flush=True)
        pct = io.jaw_to(0, torque_limit=600, seconds=1.2)
        print(f'[grip] jaw at {pct:.1f} % after clamping ({"something between the jaws" if pct > 5 else "NOTHING GRIPPED?"})', flush=True)
        q = io.q()
        STATE.write_text(json.dumps(dict(q_grip=q.tolist(), deg=0., sign=p['sign'], R=p['R'].tolist(), tcp=p['tcp'].tolist(),
                                         wheel=w.tolist(), axle=ax.tolist(), u=u.tolist())))
    elif a.mode in ('lift', 'down'):
        st = json.loads(STATE.read_text())
        kin = BA.TCPKinematics(BA.arm_kinematics(T, []), np.array(st['tcp'])); kin.joint_limits_rad = lim
        jaw = io.q()[5]
        target = a.deg if a.mode == 'lift' else 0.
        path, pe, ae = arc(io.q()[:5], st['deg'], target, kin, None, jaw)
        print(f'[{a.mode}] arc {st["deg"]:.0f} -> {target:.0f} deg: IK worst {pe*1e3:.1f} mm / {ae:.1f} deg', flush=True)
        if pe > .005 or ae > 5:
            raise SystemExit('arc IK off: not moving')
        lag = []
        def tick():
            lag.append(np.degrees(np.abs(io.q()[:5] - io.jm.raw_to_q(io.last)[:5])).max())
        io.follow(path, a.lift_speed, jaw, tracking_tol=.12, on_tick=tick)
        st['deg'] = target; STATE.write_text(json.dumps(st))
        print(f'[{a.mode}] done; max joint lag {max(lag or [0]):.1f} deg; loads {io.load().tolist()}', flush=True)
    elif a.mode == 'release':
        print('[release] jaw', round(io.jaw_to(a.open_pct, torque_limit=600, seconds=.8), 1), '%', flush=True)
        kin = BA.TCPKinematics(BA.arm_kinematics(T, []), np.zeros(3)); kin.joint_limits_rad = lim
        q = io.q()
        up, pe, ae = BA.straight_line(kin, q[:5], .06*up_arm, lim, q[5])
        io.follow(up, .1, q[5], tracking_tol=.15)
        STATE.unlink(missing_ok=True)
        print('[release] up 6 cm, holding', flush=True)
except BaseException as e:
    print(f'[abort] {e!r}: stopped, holding', flush=True)
    io.stop()
finally:
    io.close()
