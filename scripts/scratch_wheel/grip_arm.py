"""Bowl arm, in its OWN base frame (two-camera calibration, config/calibration/*_bowlarm.json): grip the top of the
taped wheel with the jaws closing along the rim tangent, then tilt the bowl on an arc about its far foot.
Geometry from wheel_find.py (/tmp/wheel_arm.json, triangulated RealSense + ZED).

  python grip_arm.py plan                      # IK + route, no motor writes
  python grip_arm.py hover --yes [--hover H]   # claw (pointing down, grasp orientation) H m above the tyre top, jaw open
  python grip_arm.py grip --yes                # hover, down, clamp, hold
  python grip_arm.py lift DEG --yes            # arc to DEG of tilt; `down` back to 0; `release` opens + rises
"""
import argparse, json, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT = Path(__import__('os').environ.get('FEEDING_ROOT', Path.home()/'feeding'))
sys.path[:0] = [str(ROOT/'src')]
from feeding import bowl_arm as BA
from feeding.scoop import real
from scipy.spatial.transform import Rotation

STATE = Path('/tmp/grip_arm_state.json')
ap = argparse.ArgumentParser()
ap.add_argument('mode', choices=('show', 'settle', 'raise', 'shake', 'plan', 'hover', 'grip', 'lift', 'down', 'release', 'rtilt', 'ctilt', 'stilt', 'place'))
ap.add_argument('--rekep-plan', default=None, help='hover/grip/rtilt: execute this ReKep plan (rekep_tilt_plan.py --out) '
                'instead of the hand-made plan; rtilt follows its path_tilt<--stage>')
ap.add_argument('--ctilt-max', type=float, default=45., help='ctilt: the commanded tilt (with sag correction) never exceeds this (deg)')
ap.add_argument('--ctilt-iters', type=int, default=16, help='ctilt: measure / re-solve / move rounds')
ap.add_argument('--ctilt-step', type=float, default=5., help='ctilt: largest tilt change per round (deg)')
ap.add_argument('--ctilt-tol', type=float, default=1., help='ctilt: stop within this many deg of the target')
ap.add_argument('--ctilt-margin', type=float, default=1., help='ctilt: joint-limit reserve (deg). Each round is solved '
                'with the plan\'s joint margin (geom joint_margin_deg); only when that sub-goal is out of reach (sag '
                'correction) may the goal come this close to a limit')
ap.add_argument('--cam-gate', action=argparse.BooleanOptionalAction, default=True, help='stilt: after every step the cameras '
                '(perception server /bowl) must show the bowl tilting with the claw, else stop')
ap.add_argument('--cam-lag', type=float, default=8., help='(unused; see --cam-frac)')
ap.add_argument('--cam-frac', type=float, default=.4, help='stilt: from 20 deg of claw tilt on, stop when the camera tilt is below this fraction of it (the camera estimate reads ~0.6 of the claw tilt at 45 deg, Nov 28; the gate only asks: is the bowl coming up at all)')
ap.add_argument('--loose-roll', type=int, default=0, help='stilt: wrist-roll torque limit (0-1000, e.g. 80) while the bowl is held tilted: the roll gives way so the bowl rests its far foot on the table and the table carries it, the wrist only follows (Rohan, Nov 28). 0 = stiff. Restored at release')
ap.add_argument('--droop-comp', action='store_true', help='stilt: after each step push the joint goals by the measured '
                'shortfall (servo droop under load; clipped to 4 deg per joint). A servo-level correction, NOT ReKep')
ap.add_argument('--stage', type=int, default=1, help='rtilt: 1 = tilt to theta1, 2 = theta1 -> theta2')
ap.add_argument('deg', nargs='?', type=float, default=10.)
ap.add_argument('--arm-pi', type=int, nargs=2, metavar=('P', 'I'), help='servo P and I gains on pan/lift/elbow/flex, set right after the bus opens (wrist roll and jaw untouched). Stock is P16 I0; P32 I1 cut the shoulder sag 3.6 -> 0.3 deg in outputs/hardware_tracking (Rohan Nov 30: stiffer orange arm, integral term). RAM only: back to stock at power-off')
ap.add_argument('--then', type=float, nargs='*', default=[], help='stilt: further claw-tilt targets in the same process after deg (e.g. stilt 45 --then 12): no second bus open / start-up / droop re-measure; the camera gate checks the first leg only')
ap.add_argument('--yes', action='store_true')
ap.add_argument('--wheel-json', default='/tmp/wheel_arm.json')
ap.add_argument('--rs-scale', type=float, default=.94, help='RealSense depth scale vs triangulation (table plane only)')
ap.add_argument('--depth', type=float, default=.006, help='finger ends this far below the tyre top (m)')
ap.add_argument('--hover', type=float, default=.025, help='hover: finger ends this far above the tyre top (m)')
ap.add_argument('--wheel-r', type=float, default=.024)
ap.add_argument('--foot-r', type=float, default=.045, help='bowl foot radius (pivot) (m)')
ap.add_argument('--open-pct', type=float, default=60.)
ap.add_argument('--shift', type=float, nargs=3, default=[0, 0, 0], help='extra target shift, arm frame (m)')
ap.add_argument('--check-deg', type=float, default=15., help='plan: tilt arc that must be reachable')
ap.add_argument('--arc-rot-weight', type=float, default=1., help='orientation weight in the arc IK (lower = let the claw turn)')
ap.add_argument('--keep-orientation', action=argparse.BooleanOptionalAction, default=True, help='arc: turn the claw with the bowl (default: claw keeps its orientation, the wheel pivots in the pinch about the tangent)')
ap.add_argument('--extend', type=float, default=0., help='widen the calibrated motor ranges of pan/lift/elbow/wrist flex by this many deg each side (Rohan: the calibration was conservative)')
ap.add_argument('--max-rot', type=float, default=8., help='grasp orientation error allowed (deg)')
ap.add_argument('--close-along', choices=('axle', 'tangent'), default='axle', help='axle = one finger on each wheel face (Rohan, Nov 27)')
ap.add_argument('--width', type=float, default=.022, help='wheel width along the axle (m)')
ap.add_argument('--lean', type=float, default=10., help='fix the approach lean (deg) instead of searching')
ap.add_argument('--sign', type=int, choices=(1, -1), default=1, help='fix the closing sign')
ap.add_argument('--show-tag', default='axle1')
ap.add_argument('--roll-from-tangent', action=argparse.BooleanOptionalAction, default=True, help='axle grasp = rim grasp + 90 deg wrist roll')
ap.add_argument('--use-fit', action=argparse.BooleanOptionalAction, default=True, help='wheel centre + axle from axle_fit.py (silhouettes)')
ap.add_argument('--centered', action=argparse.BooleanOptionalAction, default=True, help='wheel in the middle of the open jaws, not next to the fixed jaw')
ap.add_argument('--shift-closing', type=float, default=0., help='move the grasp along the closing axis (m, + = towards the moving jaw)')
ap.add_argument('--slack-roll', action='store_true', help='stilt: wrist-roll torque OFF while the pinch moves: the bowl, resting its far foot on the table, turns the wrist itself; locked where it is at the end of the move (Rohan, Nov 28)')
ap.add_argument('--grip-torque', type=int, default=1000, help='jaw torque limit when clamping (0-1000)')
ap.add_argument('--raise-speed', type=float, default=.08)
ap.add_argument('--up-mm', type=float, default=60., help='release: rise this far after opening (mm; stops short of the joint range ends)')
ap.add_argument('--up-speed', type=float, default=.1, help='release: rise peak joint speed (rad/s)')
ap.add_argument('--locate', action='store_true', help='ask the perception server for the wheel first')
ap.add_argument('--snap', action=argparse.BooleanOptionalAction, default=True, help='photos from the perception server after moving')
ap.add_argument('--arc-max-rot', type=float, default=15., help='lift: how far the claw may lag the bowl rotation (deg)')
ap.add_argument('--shake-hz', type=float, default=2.)
ap.add_argument('--shake-s', type=float, default=2.)
ap.add_argument('--dump-plan', help='plan: write grasp / tilted joint poses + checks to this JSON')
ap.add_argument('--slip-pct', type=float, default=5., help='stop if the jaw closes this much past where it clamped')
ap.add_argument('--hold-p', type=int, default=96, help='gripper P gain while holding the wheel (0 = no hold stage)')
ap.add_argument('--hold-delta', type=int, default=50, help='hold target this many counts past the contact point (max snap travel)')
ap.add_argument('--hold-current', type=int, default=500, help='gripper Protection_Current during the hold (LeRobot: 250)')
ap.add_argument('--hold-protect', type=int, default=60, help='gripper Protective/Overload torque %% during the hold (LeRobot: 20/25)')
ap.add_argument('--jaw-max-temp', type=int, default=55, help='relax the hold if the gripper gets hotter (C)')
ap.add_argument('--speed', type=float, default=.2)
ap.add_argument('--down-speed', type=float, default=.06, help='grip: descent peak joint speed (rad/s) down to the last --down-slow-mm')
ap.add_argument('--down-slow-mm', type=float, default=15., help='grip: the last this-many mm of the descent (TCP to the grasp point) at .06 rad/s')
ap.add_argument('--lift-speed', type=float, default=.06)
ap.add_argument('--place-xy', type=float, nargs=2, default=[.394, -.026], help='place: bowl rim centre target, SPOON-arm frame (m); default = good run 141234')
ap.add_argument('--place-tilt', type=float, default=None, help='place: bowl tilt vs the table at the target (deg, camera metric); default = keep the measured tilt')
ap.add_argument('--place-pan', type=float, default=0., help='place: first turn the pan by this much (deg, + = clockwise from above), a plain joint move, NOT ReKep (Rohan, Nov 30: "just literally pan 30 degrees"); the camera rounds then bring the bowl to --place-xy')
ap.add_argument('--place-pan-ref', type=float, default=52.9, help='place: --place-pan is measured from this pan (model deg; the pan of the earlier demo placements, run 10 22:5x): the target is ref + place-pan, and a pan already there or past it does not move (Rohan, Nov 30: "30 degrees from before, not literally add 30")')
ap.add_argument('--place-path-tol', type=float, default=.003, help='place: path constraint tolerance (m); Rohan Nov 30: 5 mm to drag the bowl farther')
ap.add_argument('--place-az', type=float, default=0., help='place: low-side turn vs the measured low side (deg)')
ap.add_argument('--place-max', type=float, default=.04, help='place: largest move per round (m)')
ap.add_argument('--place-tol', type=float, default=.006, help='place: done when the camera centre is this close (m)')
ap.add_argument('--place-rounds', type=int, default=2, help='place: measure / solve / move rounds')
ap.add_argument('--dry-run', action='store_true', help='place: solve from the camera pose, do not move')
ap.add_argument('--place-strip', action='store_true', help='place: put the BEAN STRIP on the spoon\'s drag line (radial from the spoon '
                'arm base: the trace drags radially) instead of the bowl centre on --place-xy (Rohan Nov 30); /strip on the server')
ap.add_argument('--strip-move-max', type=float, default=.08, help='place-strip: farthest the bowl target may go from --place-xy (m)')
ap.add_argument('--strip-min-ratio', type=float, default=1.5, help='place-strip: a strip only if this elongated (else: --place-xy)')
a = ap.parse_args()

SERVER = 'http://127.0.0.1:8765'


def server(path):
    import urllib.request
    with urllib.request.urlopen(SERVER + path, timeout=60) as r:
        return json.loads(r.read())


if a.locate:
    import time as _t; _t0 = _t.time()
    try:
        res = server('/wheel')
    except Exception as e:
        sys.exit(f'[locate] perception server: {e}')
    if 'error' in res:
        sys.exit(f'[locate] {res["error"]}')
    print(f'[locate] wheel {np.round(res["centre_fit"], 3).tolist()} ({res["wheel_height_mm"]:.0f} mm up), disc IoU {res["axle_iou"]:.2f}, '
          f'bowl {"found" if res["bowl_found"] else "GUESSED"}; {_t.time() - _t0:.1f} s', flush=True)
W = json.loads(Path(a.wheel_json).read_text())
n = np.array(W['table_normal']); rs_c = np.array(json.loads((BA.CALIBRATION_DIR/'realsense_bowlarm.json').read_text())['T_base_camera'])[:3, 3]
d = -n @ rs_c*(1 - a.rs_scale) + a.rs_scale*W['table_offset']        # RealSense table points scaled about the camera
up = n
top = np.array(W['top_tri']) + a.shift
cen = np.array(W['centre_fit' if a.use_fit else 'centre_tri']) + a.shift
if a.use_fit:
    top = cen + (top - np.array(W['centre_tri']))
bowl = np.array(W['bowl_tri']) + a.shift
hor = lambda v: (v - (v @ up)*up)
u = hor(cen - bowl); bowl_r = np.linalg.norm(u); u /= bowl_r                  # radial, bowl -> wheel
if a.use_fit:
    u = hor(np.array(W['axle_fit'])); u /= np.linalg.norm(u); u = u if u @ hor(cen - bowl) > 0 else -u
tan = np.cross(up, u)                                                     # rim tangent = closing axis = tilt axis
bowl_axis = cen - bowl_r*u                                                # point on the bowl axis at wheel height
foot = bowl_axis - a.foot_r*u; foot = foot - (foot @ up + d)*up         # far foot edge, on the table
h = lambda p: float(p @ up + d)
_hd = hor(cen); _hd /= np.linalg.norm(_hd)
print(f'[geom] wheel faces {np.degrees(np.arctan2(np.cross(-_hd, u) @ up, -_hd @ u)):+.0f} deg from the arm base direction (0 = straight at the arm)')
print(f'[geom] table {np.round(n, 3).tolist()} / {d:+.4f}; wheel centre {np.round(cen, 3).tolist()} ({h(cen)*1e3:.0f} mm up), '
      f'top {h(top)*1e3:.0f} mm up; bowl radius to wheel {bowl_r*1e3:.0f} mm; tangent {np.round(tan, 2).tolist()}')

BA.table_in_arm = lambda T: SimpleNamespace(normal=n, offset=d)
I4 = np.eye(4)
PITCH = np.cross(up, _hd); PITCH /= np.linalg.norm(PITCH)          # the arm's own pitch axis at the wheel


def cyl(name, c, z0, z1, r):
    """Cylinder along `up` (table normal), from z0 to z1 above the table."""
    p = c - (c @ up + d)*up + (z0 + z1)/2*up
    quat = Rotation.align_vectors([up], [[0, 0, 1.]])[0].as_quat()
    return dict(name=name, type='cylinder', size=[r, (z1 - z0)/2], pos=p, quat=np.r_[quat[3], quat[:3]])


kin_bare = BA.arm_kinematics(I4, [])
jm = BA.JointMap(offsets_deg=np.array(json.loads((BA.CALIBRATION_DIR/'realsense_bowlarm.json').read_text())['bowl_arm_joint_offsets_deg']))
ext = a.extend*4096/360
jm.lo[:4] = np.maximum(jm.lo[:4] - ext, 0); jm.hi[:4] = np.minimum(jm.hi[:4] + ext, 4095)
lim = jm.limits(kin_bare.joint_limits_rad)
jaw_open = float(np.clip(jm.jaw_pct_to_rad(a.open_pct), *lim[5]))
jaw_hold = float(np.clip(jm.jaw_pct_to_rad(0.), *lim[5]))
FINGER_END = np.array([.005, 0., -.0195])               # fixed finger end (gripper frame)
TCP_UP = .010                                          # TCP this far up the fingers from their ends


def grasp(sign, lean, target_end):
    """Gripper frame: x = approach (down, leaned about the closing axis), z = closing axis = sign*tangent. TCP sits
    TCP_UP up the fingers, half the tyre chord (at a.depth) from the fixed jaw face."""
    chord = a.width if a.close_along == 'axle' else 2*np.sqrt(max(a.wheel_r**2 - (a.wheel_r - a.depth)**2, 0))
    z = sign*(u if a.close_along == 'axle' else tan)
    x = Rotation.from_rotvec(z*lean).as_matrix() @ (-up)
    R = np.c_[x, np.cross(z, x), z]
    if a.close_along == 'axle':        # tilt the whole claw about the rim tangent (the arm's own pitch axis)
        R = Rotation.from_rotvec(PITCH*lean).as_matrix() @ R
    tcp = FINGER_END + [-TCP_UP, 0, .002 + chord/2]
    p = target_end + TCP_UP*up                         # TCP above the finger-end target
    return R, tcp, p, chord


def solve(q0, target_end):
    """Every (lean, sign): grasp IK, hover IK and the tilt arc to a.check_deg; best = all three OK with the largest
    joint-limit margin, else the smallest combined error."""
    cands = []
    for lean in np.deg2rad([a.lean] if a.lean is not None else np.arange(-40, 41, 10)):
        for sign in [a.sign] if a.sign else (1, -1):
            R, tcp, p, chord = grasp(sign, lean, target_end)
            kin = BA.TCPKinematics(BA.arm_kinematics(I4, []), tcp); kin.joint_limits_rad = lim
            g = None
            for seed in (q0[:5], np.r_[q0[0], -.5, .5, 1.2, q0[4]], np.r_[q0[0], 0, 0, 1.5, 0], np.r_[q0[0], 0, .5, 1.2, 1.5],
                         np.r_[q0[0], 0, .5, 1.2, -1.5]):
                q, pe, ae = BA.ik_pose(kin, seed, p, R, lim, jaw_open)
                if g is None or pe + ae*1e-3 < g[1] + g[2]*1e-3:
                    g = (q, pe, ae)
            q, pe, ae = g
            qh, pe2, ae2 = BA.ik_pose(kin, q, p + (a.depth + a.hover)*up, R, lim, jaw_open)
            path, pe3, ae3 = arc(q, 0, a.check_deg, kin, jaw_hold, step=2.)
            Qa = np.vstack([q[None, :5], path[:, :5]])
            m = np.degrees(min((Qa - lim[:5, 0]).min(), (lim[:5, 1] - Qa).min()))
            err = max(pe/.003, ae/a.max_rot, pe2/.003, ae2/(a.max_rot + 2), pe3/.005, ae3/5)
            cands.append((err, -m, q, pe, ae, R, tcp, kin, sign, lean, chord, pe2, ae2, pe3, ae3))
            print(f'  lean {np.degrees(lean):+3.0f} sign {sign:+d}: grasp {pe*1e3:4.1f} mm/{ae:4.1f} deg, hover {pe2*1e3:4.1f}/{ae2:4.1f}, '
                  f'arc {a.check_deg:.0f} deg {pe3*1e3:4.1f}/{ae3:4.1f}, margin {m:3.0f} deg')
    ok = [c for c in cands if c[0] <= 1]
    best = min(ok, key=lambda c: c[1]) if ok else min(cands, key=lambda c: c[0])
    return best[2:11]


def plan(q0, hover_only=False):
    end_g = top - a.depth*up
    if a.close_along == 'axle' and a.roll_from_tangent:
        # Rohan: take the reachable rim-closing grasp and just roll the wrist 90 deg so the jaws close along the axle
        a.close_along = 'tangent'
        q_t, pe, ae, R_t, tcp_t, kin, sign, lean, chord = solve(q0, end_g)
        a.close_along = 'axle'
        chord = a.width
        tcp = FINGER_END + [-TCP_UP, 0, .002 + chord/2]
        if a.centered:                                   # midway between the fixed jaw face and the open moving jaw
            q_z = np.r_[0, 0, 0, 0, 0, jaw_open]; kin_bare._update(q_z); Tg = kin_bare.T_base_gripper(q_z)
            mz = np.mean([(Tg[:3, :3].T @ (kin_bare._data.geom_xpos[kin_bare.model.geom(f'moving_jaw_sph_tip{i}').id] - Tg[:3, 3]))[2] for i in (1, 2, 3)])
            tcp[2] = (FINGER_END[2] + mz - .004)/2
            print(f'[plan] centred: moving jaw tips at z {mz*1e3:.0f} mm, TCP at z {tcp[2]*1e3:.0f} mm (fixed face {FINGER_END[2]*1e3:.0f})')
        best = None
        for dr in (np.pi/2, -np.pi/2):
            q_r = q_t.copy(); q_r[4] += dr
            if not lim[4, 0] <= q_r[4] <= lim[4, 1]:
                continue
            kin = BA.TCPKinematics(BA.arm_kinematics(I4, []), tcp); kin.joint_limits_rad = lim
            R = kin.T_base_gripper(np.r_[q_r, jaw_open])[:3, :3]
            end_g = top - a.depth*up + a.shift_closing*R[:, 2]     # + = gripper towards its moving jaw
            q_g, pe, ae = BA.ik_pose(kin, q_r, end_g + TCP_UP*up, R, lim, jaw_open)
            print(f'[plan] rim grasp q {np.round(np.degrees(q_t), 1).tolist()} -> roll {np.degrees(dr):+.0f}: '
                  f'IK {pe*1e3:.1f} mm / {ae:.1f} deg, closing axis vs axle {np.degrees(np.arccos(min(1, abs(R[:, 2] @ u)))):.0f} deg')
            if best is None or pe + ae*1e-3 < best[1] + best[2]*1e-3:
                best = (q_g, pe, ae, R, kin, int(np.sign(dr)))
        q_g, pe, ae, R, kin, sign = best
    else:
        q_g, pe, ae, R, tcp, kin, sign, lean, chord = solve(q0, end_g)
    q_h, pe2, ae2 = BA.ik_pose(kin, q_g, end_g + (a.depth + a.hover)*up + TCP_UP*up, R, lim, jaw_open)
    down, de, da = BA.straight_line(kin, q_h, -(a.depth + a.hover)*up, lim, jaw_open)
    kin_r = BA.arm_kinematics(I4, [cyl('bowl', bowl_axis, -.01, h(top) - .01, bowl_r - .01),
                                   cyl('wheel', cen, h(cen) - a.wheel_r, h(top) + .008, .03)])
    clear = lambda q: float(np.min(kin_r.clearances(np.r_[q[:5], jaw_open])))
    kin_tip = BA.TCPKinematics(BA.arm_kinematics(I4, []), np.zeros(3)); kin_tip.joint_limits_rad = lim
    rise, re_, _ = BA.straight_line(kin_tip, q0[:5], .05*up, lim, q0[5])
    q_up = rise[-1] if re_ < .003 else q0[:5]
    rise = rise if re_ < .003 else rise[:0]
    try:
        route = list(rise) + list(real.route(clear, q_up, q_h, lim, .015))
    except ValueError as e:
        route = None; print('[plan] route:', e)
    kin_bare._update(np.r_[q_h, jaw_open])
    mv = np.array([kin_bare._data.geom_xpos[kin_bare.model.geom(f'moving_jaw_sph_tip{i}').id] for i in (1, 2, 3)]).mean(0)
    fx = np.array([kin_bare._data.geom_xpos[kin_bare.model.geom(f'fixed_jaw_sph_tip{i}').id] for i in (1, 2, 3)]).mean(0)
    print(f'[plan] closing sign {sign:+d}; chord {chord*1e3:.0f} mm, jaw gap at '
          f'{a.open_pct:.0f}%: {np.linalg.norm(mv - fx)*1e3:.0f} mm (tip centres)')
    print(f'[plan] grasp IK {pe*1e3:.1f} mm / {ae:.1f} deg q {np.round(np.degrees(q_g), 1).tolist()}; hover {pe2*1e3:.1f} mm / '
          f'{ae2:.1f} deg; down worst {de*1e3:.1f} mm / {da:.1f} deg; clearance now {clear(q0)*1e3:.0f} mm, '
          f'at hover {clear(q_h)*1e3:.0f} mm; route {"none" if route is None else len(route)}')
    Ra = kin.T_base_gripper(np.r_[q_g, jaw_open])[:3, :3]
    ev = np.degrees(Rotation.from_matrix(R.T @ Ra).as_rotvec())       # target-frame axes: x approach, y, z closing
    print(f'[plan] grasp orientation error about (approach, side, closing axis): {np.round(ev, 1).tolist()} deg; '
          f'closing axis vs wheel axle {np.degrees(np.arccos(min(1, abs(Ra[:, 2] @ u)))):.1f} deg')
    margin = np.degrees(np.min(np.r_[q_g[:5] - lim[:5, 0], lim[:5, 1] - q_g[:5]]))
    print(f'[plan] grasp joint-limit margin {margin:.0f} deg; limits used (deg) {np.round(np.degrees(lim[:5]), 0).tolist()}')
    ok = route is not None and pe < .003 and ae < a.max_rot and pe2 < .003 and ae2 < a.max_rot + 2 and de < .004 and da < 4
    return dict(q_g=q_g, q_h=q_h, down=down, route=route, R=R, tcp=tcp, kin=kin, sign=sign, ok=ok)


def tilt_R(deg):
    """Rotation of the bowl about the tangent axis by deg, signed so that +deg raises the wheel side."""
    R1 = Rotation.from_rotvec(tan*np.deg2rad(1)).as_matrix()
    s = 1. if h(foot + R1 @ (cen - foot)) > h(cen) else -1.
    return Rotation.from_rotvec(tan*np.deg2rad(deg)*s).as_matrix()


def wheel_at(deg):
    return foot + tilt_R(deg) @ (cen - foot)


def arc(q_from, deg_from, deg_to, kin, jaw, step=1.):
    T0 = kin.T_base_gripper(np.r_[q_from, jaw])
    d0 = T0[:3, 3] - wheel_at(deg_from)
    q, path, pe, ae = np.asarray(q_from, float), [], 0., 0.
    for dg in np.linspace(deg_from, deg_to, int(abs(deg_to - deg_from)/step) + 2)[1:]:
        Rt = tilt_R(dg - deg_from)
        Rg = Rt @ T0[:3, :3] if a.keep_orientation else T0[:3, :3]
        q, e, r_ = BA.ik_pose(kin, q, wheel_at(dg) + Rt @ d0, Rg, lim, jaw, rot_weight=a.arc_rot_weight)
        path.append(q); pe, ae = max(pe, e), max(ae, r_)
    return np.array(path), pe, ae


if a.mode == 'show':                                    # planned fingers (open, at the grasp) on a look.py capture
    import cv2
    from feeding import two_camera as tc
    with BA.BowlArmIO(jm) as r:
        q0 = r.q()
    p = plan(q0)
    z = np.load(ROOT/f'outputs/cfg_probe/{a.show_tag}.npz')
    for name, cam in zip(('realsense', 'zed'), tc.load()):
        img = z[f'{name}_bgr'].copy()
        for q, jaw, k in ((p['q_h'], jaw_open, .5), (p['q_g'], jaw_open, 1.)):
            kin_bare._update(np.r_[q, jaw])
            for j, col in (('fixed', (0, 255, 0)), ('moving', (255, 0, 255))):
                P = np.array([kin_bare._data.geom_xpos[kin_bare.model.geom(f'{j}_jaw_box{i}').id] for i in ((3, 4, 5, 6) if j == 'fixed' else (2, 3))]
                             + [kin_bare._data.geom_xpos[kin_bare.model.geom(f'{j}_jaw_sph_tip{i}').id] for i in (1, 2, 3)])
                for uv in cam.project(P)[0]:
                    cv2.circle(img, tuple(int(x) for x in uv), 3, tuple(int(c*k) for c in col), -1)
        c = cam.project(cen)[0][0].astype(int); hh = 60 if name == 'realsense' else 80
        cv2.imwrite(str(ROOT/f'outputs/cfg_probe/show_{name}.jpg'),
                    cv2.resize(img[c[1]-hh:c[1]+hh, c[0]-hh:c[0]+hh], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC))
    sys.exit()

if a.mode == 'plan':
    with BA.BowlArmIO(jm) as r:
        q0 = r.q()
    print('[arm] joints (deg)', np.round(np.degrees(q0[:5]), 1).tolist(), 'jaw', round(float(jm.q_to_lerobot(q0)[5]), 1), '%')
    p = plan(q0)
    for dg in (10, 20, 30):
        path, pe, ae = arc(p['q_g'], 0, dg, p['kin'], jaw_hold)
        print(f'[plan] tilt arc to {dg} deg (wheel -> {h(wheel_at(dg))*1e3:.0f} mm up): IK worst {pe*1e3:.1f} mm / {ae:.1f} deg')
    print('[plan]', 'OK' if p['ok'] else 'NOT OK')
    if a.dump_plan:
        path, pe, ae = arc(p['q_g'], 0, a.check_deg, p['kin'], jaw_hold)
        Qa = np.vstack([p['q_g'][None], path])
        margin = float(np.degrees(min((Qa - lim[:5, 0]).min(), (lim[:5, 1] - Qa).min())))
        Path(a.dump_plan).write_text(json.dumps(dict(ok=bool(p['ok']), q_grasp=np.r_[p['q_g'], jaw_hold].tolist(),
            q_tilted=np.r_[path[-1], jaw_hold].tolist(), arc_pos_err_mm=pe*1e3, arc_rot_err_deg=ae, margin_deg=margin,
            arc_ok=bool(pe < .005 and ae < a.arc_max_rot))))
    sys.exit()

if not a.yes:
    sys.exit('add --yes to move')
io = BA.BowlArmIO(jm, write=True).open()
try:
    if a.arm_pi:                                         # stiffer arm: servo P + integral on the 4 big joints
        for i_ in jm.ids[:4]:
            io._write(21, i_, a.arm_pi[0], 1); io._write(23, i_, a.arm_pi[1], 1)
        got = [(io._read(21, i_, 1), io._read(23, i_, 1)) for i_ in jm.ids[:4]]
        if any(g != tuple(a.arm_pi) for g in got):
            raise SystemExit(f'[arm] gains did not take: {got} (P, I per joint)')
        print(f'[arm] gains P{a.arm_pi[0]} I{a.arm_pi[1]} on pan/lift/elbow/flex', flush=True)
    io.hold_here() if not io.torque().all() else None
    raw = io.raw()                                       # pull any joint resting just past its range back inside
    import time
    for j in range(6):
        if raw[j] < jm.lo[j] + 2 or raw[j] > jm.hi[j] - 2:
            io._write(BA.GOAL, jm.ids[j], int(np.clip(raw[j], jm.lo[j] + 12, jm.hi[j] - 12)))
            print(f'[arm] {BA.JOINT_NAMES[j]} at raw {raw[j]:.0f}, nudged inside its range', flush=True)
    for _k in range(45):                                  # wait until every joint really is inside its range
        raw = io.raw()
        if np.all((raw >= jm.lo + 1) & (raw <= jm.hi - 1)):
            break
        if _k == 15 and a.mode in ('grip', 'settle'):                 # a folded arm's elbow hangs ~25 counts short of a goal 12 counts
            for j in range(5):                            # inside (P-only servo against gravity): ask for 80 counts inside.
                if raw[j] < jm.lo[j] + 1 or raw[j] > jm.hi[j] - 1:   # Only before a grab: nothing is held, 7 deg of one joint is harmless
                    io._write(BA.GOAL, jm.ids[j], int(np.clip(raw[j], jm.lo[j] + 80, jm.hi[j] - 80)))
                    print(f'[arm] {BA.JOINT_NAMES[j]} still at raw {raw[j]:.0f}: asking for 80 counts inside its range', flush=True)
        time.sleep(.1)
    else:
        if a.mode != 'release':      # a loaded tilt pose can rest just past a limit; letting go must still work
            raise SystemExit(f'joints still outside their range after nudging: raw {raw.astype(int).tolist()}')
        print(f'[arm] still outside the range (raw {raw.astype(int).tolist()}): releasing anyway', flush=True)
    if a.mode == 'settle':                                # range nudge only, before planning (run_side_full.sh step 3)
        print(f'[arm] settled inside the range: raw {io.raw().astype(int).tolist()}', flush=True)
        sys.exit()
    io.last = io.raw().astype(int)
    q0 = io.q()
    gid = int(jm.ids[5])
    jaw_pct = lambda: (io._read(56, gid) - jm.lo[5])/(jm.hi[5] - jm.lo[5])*100
    st0 = json.loads(STATE.read_text()) if STATE.exists() else {}
    jaw_ref = st0.get('jaw_pct') if a.mode in ('lift', 'down', 'raise', 'shake', 'rtilt', 'ctilt', 'stilt', 'place') else None
    if jaw_ref is None and a.mode in ('lift', 'down', 'raise', 'shake', 'rtilt', 'ctilt', 'stilt', 'place'):
        jaw_ref = jaw_pct()

    class Slip(Exception):
        pass

    P_REG = 21                                     # Feetech P_Coefficient

    def restore_p():
        """Gripper P gain back to what it was before the hold (from the grip state), jaw held where it is."""
        st_ = json.loads(STATE.read_text()) if STATE.exists() else {}
        if st_.get('jaw_p_orig') is not None or st_.get('jaw_prot_orig'):
            io._write(BA.GOAL, gid, io._read(56, gid))
            if st_.get('jaw_p_orig') is not None:
                io._write(P_REG, gid, int(st_['jaw_p_orig']), 1)
            for reg, v in (st_.get('jaw_prot_orig') or {}).items():
                io._write(int(reg), gid, int(v), 2 if int(reg) == 28 else 1)
            st_['jaw_p_orig'] = None; st_['jaw_prot_orig'] = None; STATE.write_text(json.dumps(st_))
            print('[grip] jaw gain and overload limits restored', flush=True)

    hot = []

    def slip_check(_q=None):                       # the jaw closing further = the wheel is sliding out (Rohan, Nov 27)
        t_ = io._read(63, gid, 1)                       # strong hold: never cook the gripper servo
        if a.jaw_max_temp < t_ < 100:                   # two readings in a row over the limit (one bad read tripped it)
            hot.append(t_)
        else:
            hot.clear()
        if len(hot) >= 2:
            restore_p()
            raise Slip(f'gripper above {a.jaw_max_temp} C ({hot[-2]}, {hot[-1]}): hold relaxed')
        j = jaw_pct()
        if j < jaw_ref - a.slip_pct:
            raise Slip(f'jaw closed to {j:.1f} % (clamped at {jaw_ref:.1f} %): the wheel is slipping out')
        return None
    if a.mode in ('grip', 'hover') and a.rekep_plan:
        R_ = json.loads(Path(a.rekep_plan).read_text())
        if not R_.get('ok'):
            raise SystemExit('ReKep plan not OK: not moving')
        off = np.degrees(np.abs(np.asarray(R_['q_start']) - q0[:5])).max()
        off_h = np.degrees(np.abs(np.asarray(R_['q_hover']) - q0[:5])).max()
        if off > 3 and off_h > 3:
            raise SystemExit(f'arm is {off:.1f} deg from the ReKep plan start and {off_h:.1f} deg from its hover: re-plan')
        route = np.array([R_['q_hover']]) if off_h <= 3 else np.vstack([R_['route_to_hover'], [R_['q_hover']]])
        p = dict(ok=True, route=route, down=np.array(R_['path_down']), tcp=np.array(R_['tcp']))
        print(f'[rekep] executing {a.rekep_plan} (program {R_.get("program_dir")})', flush=True)
    elif a.mode in ('grip', 'hover'):
        p = plan(q0)
    if a.mode in ('grip', 'hover'):
        if not p['ok']:
            raise SystemExit('plan not OK: not moving')
        io.follow(np.array(p['route']), a.speed, q0[5])
        print('[hover] above the tyre top; jaw ->', round(io.jaw_to(a.open_pct, seconds=.8), 1), '%', flush=True)
        STATE.write_text(json.dumps(dict(deg=0., tcp=p['tcp'].tolist(), stage='hover')))
        if a.mode == 'grip':
            t_dn = time.monotonic()
            down = np.atleast_2d(np.asarray(p['down'], float))[:, :5]
            if a.down_speed > .06:          # fast through free air, the last down_slow_mm at the old .06 onto the tyre
                kin_ = BA.TCPKinematics(BA.arm_kinematics(I4, []), p['tcp'])
                tip_ = lambda q: kin_.T_base_gripper(np.r_[q, jaw_open])[:3, 3]
                dist = np.array([np.linalg.norm(tip_(q) - tip_(down[-1])) for q in down])
                k = int(np.argmax(dist < a.down_slow_mm/1e3))          # first pose inside the slow zone
                if k > 0:
                    io.follow(down[:k], a.down_speed, jaw_open, tracking_tol=.12)
                    print(f'[grip] fast down at {a.down_speed:.2f} rad/s to {dist[k - 1]*1e3:.0f} mm from the grasp: '
                          f'{time.monotonic() - t_dn:.1f} s', flush=True)
                down = down[k:]
            io.follow(down, .06, jaw_open, tracking_tol=.12)
            print(f'[grip] down; clamping (descent {time.monotonic() - t_dn:.1f} s)', flush=True)
            pct = io.jaw_to(0, torque_limit=a.grip_torque, seconds=1.5)
            print(f'[grip] jaw at {pct:.1f} % after clamping ({"something between the jaws" if pct > 5 else "NOTHING GRIPPED?"})', flush=True)
            p0, prot0 = None, None
            if pct > 5 and a.hold_p > 0:
                # Squeeze harder without a snap: target only hold_delta counts past the contact point, with a higher
                # P gain for this hold. If the wheel slips out the jaw travels at most hold_delta counts. P (register
                # 21) is written with the EEPROM locked, so it is RAM only: a power cycle restores it.
                c = io._read(56, gid); p0 = io._read(P_REG, gid, 1); load0 = io._read(60, gid)
                # LeRobot's gripper overload protection drops the output to Protective_Torque (20 %) after
                # Protection_Time (2 s) of load: that, not the gain, capped every grip at load 200. Raise it for the
                # hold (RAM only, EEPROM locked), restored with the gain.
                prot0 = {28: io._read(28, gid), 34: io._read(34, gid, 1), 36: io._read(36, gid, 1)}
                io._write(28, gid, a.hold_current); io._write(34, gid, a.hold_protect, 1); io._write(36, gid, a.hold_protect, 1)
                io._write(P_REG, gid, a.hold_p, 1)
                tgt = int(max(c - a.hold_delta, jm.lo[5]))
                io._write(BA.GOAL, gid, tgt); io.last[5] = tgt
                time.sleep(.6)
                print(f'[grip] hold: P {p0} -> {a.hold_p}, target {c - tgt} counts past contact; jaw load '
                      f'{load0 & 1023} -> {io._read(60, gid) & 1023} (of 1000), jaw {jaw_pct():.1f} %', flush=True)
            STATE.write_text(json.dumps(dict(deg=0., tcp=p['tcp'].tolist(), stage='grip', jaw_pct=float(jaw_pct()),
                                             jaw_p_orig=p0, jaw_prot_orig=prot0 if p0 is not None else None)))
    elif a.mode == 'ctilt':                               # CLOSED-LOOP ReKep tilt to a.deg (Rohan, Nov 28)
        # As the breadstick pickup / ReKep's tracked stages: measure (the bowl's tilt from the measured joints, forward
        # kinematics of the grasped keypoints), re-solve the stage-2 program warm (SLSQP; dual annealing when that
        # fails) for the commanded tilt, move, repeat. The commanded tilt integrates the error, so arm sag (the
        # measured joints fall short of the goals under the bowl's weight) is driven out instead of played back.
        from feeding.rekep import wheel_tilt as WT
        R_ = json.loads(Path(a.rekep_plan).read_text())
        G_ = dict(dict(shift=[.0035, -.0146, .001], shift_closing=-.010, depth=.006, open_pct=60., rs_scale=.94, foot_r=.045),
                  **R_.get('geom', {}))                  # the planner's geometry (its defaults when the plan predates 'geom')
        g_ = WT.wheel_geometry(json.loads(Path(R_['wheel_json']).read_text()), G_['shift'], G_['rs_scale'], G_['foot_r'])
        m_plan = float(G_.get('joint_margin_deg', 0.))   # plans before Nov 28 evening: no margin
        A_ = WT.make_arm(g_, jm, G_['depth'], G_['shift_closing'], G_['open_pct'], joint_margin_deg=m_plan)
        A_r = (WT.make_arm(g_, jm, G_['depth'], G_['shift_closing'], G_['open_pct'], joint_margin_deg=a.ctilt_margin)
               if a.ctilt_margin < m_plan else None)    # the reserve, for goals the plan's margin cannot reach
        qg_ = np.asarray(R_['q_grasp'], float)
        target = float(a.deg)
        th0 = WT.measured_tilt(g_, A_, qg_, io.q()[:5])[0]
        prev, corr = th0, 0.                             # prev: the tilt the last goal was solved for
        for it in range(a.ctilt_iters):
            th, drift, tw = WT.measured_tilt(g_, A_, qg_, io.q()[:5])
            ramp_done = abs(prev - (target + corr)) < 1e-6
            print(f'[ctilt] iter {it}: measured {th:.1f} deg (target {target:.1f}, last goal solved for {prev:.1f}, sag '
                  f'correction {corr:+.1f}); pinch point off its circle about the foot {drift*1e3:.0f} mm, twist {tw:.1f} deg',
                  flush=True)
            if ramp_done and abs(target - th) <= a.ctilt_tol:
                break
            if ramp_done:                                # at the goal but short / past it: push the goal by the error
                corr = float(np.clip(corr + (target - th), -10., 10.))
            goal = float(np.clip(target + corr, 0., a.ctilt_max))
            nxt = prev + float(np.clip(goal - prev, -a.ctilt_step, a.ctilt_step))   # ramp in <= ctilt_step deg steps
            q_from = jm.raw_to_q(np.array([io._read(42, i) for i in jm.ids], float))[:5]   # the last GOAL
            q_s, dense, d_, dp_ = WT.tilt_step(g_, A_, qg_, nxt, q_from)
            if not (d_['success'] and dp_['success']) and A_r is not None:
                q_s, dense, d_, dp_ = WT.tilt_step(g_, A_r, qg_, nxt, q_from)
                print(f'[ctilt] {nxt:.1f} deg out of reach with the plan\'s {m_plan:g} deg joint margin; with the '
                      f'{a.ctilt_margin:g} deg reserve: {"OK" if d_["success"] and dp_["success"] else "still not"}', flush=True)
            if not (d_['success'] and dp_['success']):
                print(f'[ctilt] {nxt:.1f} deg: sub-goal {"OK" if d_["success"] else "not met"}, path '
                      f'{"OK" if dp_["success"] else "not clear"}: stopping here', flush=True)
                break
            m_ = WT.margins_deg(dense, A_.lim)
            print(f'[ctilt] goal {nxt:.1f} deg: {len(dense)} poses, joint margin (deg) {np.round(m_, 0).tolist()}', flush=True)
            io.follow(dense, a.lift_speed, io.q()[5], tracking_tol=.12, check=slip_check)
            slip_check()
            prev = nxt
            time.sleep(.4)                               # let the arm settle under the load before measuring
        th, drift, tw = WT.measured_tilt(g_, A_, qg_, io.q()[:5])
        st = json.loads(STATE.read_text()); st['deg'] = th; STATE.write_text(json.dumps(st))
        print(f'[ctilt] done: measured {th:.1f} deg (target {target:.1f}); jaw {jaw_pct():.1f} %', flush=True)
    elif a.mode == 'stilt':                               # SIDE grip: closed-loop RISE IN PLACE (Rohan, Nov 28)
        # wheel_side program, stage 2, re-solved every round from the last goal (as ctilt): the pinch point goes
        # straight up, the claw turns with the bowl about the hinge axis, the bowl's far foot slides in over the table.
        # Gate: after every round the CAMERAS (perception server /bowl, table-plane tilt) must show the bowl tilting
        # with the claw; the joints alone have lied (the claw moved without the bowl, Nov 28).
        from feeding.rekep import wheel_side as WS, wheel_tilt as WT
        R_ = json.loads(Path(a.rekep_plan).read_text())
        G_ = R_['geom']
        g_ = WT.wheel_geometry(R_['wheel'], G_['shift'], G_['rs_scale'], G_['foot_r'])
        A_ = WS.make_arm(g_, jm, G_['tip_past'], G_['open_pct'], G_['joint_margin_deg'], G_['rim_above'], obstacles=G_.get('obstacles', False))
        kp0, qg_ = np.array(R_['keypoints']), np.asarray(R_['q_grasp'], float)
        bs = lambda q: WS.bowl_state(g_, kp0, WS.carried(A_, kp0, qg_, np.asarray(q)[:5]))
        goal_q = lambda: jm.raw_to_q(np.array([io._read(42, i) for i in jm.ids], float))[:5]   # the last GOAL

        def cam_tilt():
            try:
                r_ = server('/bowl?track=1')
                return float(r_['tilt_deg']) if 'tilt_deg' in r_ else None
            except Exception as e:
                print(f'[stilt] camera tilt failed: {e!r}', flush=True)
                return None
        target = float(a.deg)
        cam0 = cam_tilt() if a.cam_gate else None
        st_ = json.loads(STATE.read_text())
        cam_ref = st_.get('cam_flat')                    # the camera reading with the bowl flat (first stilt after a grip)
        if cam_ref is None and cam0 is not None:
            cam_ref = cam0; st_['cam_flat'] = cam0; STATE.write_text(json.dumps(st_))
        if a.cam_gate and cam_ref is None:
            raise SystemExit('camera tilt not available (perception server /bowl): not tilting. --no-cam-gate to tilt blind')
        prev = bs(goal_q())['tilt']
        comp = comp_in = np.array(st_.get('comp', [0.]*5), float)   # comp_in: what the current goal already carries
        prev = bs(goal_q() - comp_in)['tilt']
        rid = int(jm.ids[4])
        if a.loose_roll > 0:
            if st_.get('roll_tl_orig') is None:
                st_['roll_tl_orig'] = int(io._read(BA.TORQUE_LIMIT, rid)); STATE.write_text(json.dumps(st_))
            io._write(BA.TORQUE_LIMIT, rid, int(a.loose_roll))
            print(f'[stilt] wrist roll loose: torque limit {st_["roll_tl_orig"]} -> {a.loose_roll}', flush=True)
        def roll_slack(on):
            if on:
                io._write(BA.TORQUE_ENABLE, rid, 0, 1)
            else:                                        # lock where the bowl left it (goal first: a goal write turns torque on)
                io._write(BA.GOAL, rid, io._read(BA.PRESENT, rid)); io._write(BA.TORQUE_ENABLE, rid, 1, 1)
        if a.slack_roll:
            print(f'[stilt] wrist roll SLACK (torque off) while the pinch moves; roll now {np.degrees(io.q()[4]):.1f} deg', flush=True)
        q_plan = np.array(st_['q_plan'], float) if st_.get('q_plan') else None    # the last PLANNED pose (no compensation)
        if q_plan is not None:
            prev = bs(q_plan)['tilt']
        if a.droop_comp:                                 # start from the sag there is right now
            comp = np.clip(goal_q() - io.q()[:5], -np.deg2rad(6.), np.deg2rad(6.))   # goal - measured: the steady shortfall under this load
            print(f'[stilt] joints short of goal now {np.round(np.degrees(comp), 1).tolist()} deg: compensating', flush=True)
        for leg, target in enumerate([float(a.deg)] + list(a.then)):   # --then: more targets in the same process (Nov 30)
            gate = a.cam_gate and leg == 0             # the camera gate checks the rise; later legs come back down
            if leg:
                if globals().get('GATED'):     # the rise was stopped by the camera gate: no second leg
                    break
                try:
                    server(f'/snap?tag=stilt_leg{leg}_from_{prev:02.0f}')
                except Exception as e:
                    print(f'[stilt] snap skipped: {e}', flush=True)
            print(f'[stilt] start: claw tilt {prev:.1f} deg (goal joints), target {target:.1f}; camera flat reference '
                  f'{"none" if cam_ref is None else f"{cam_ref:.1f} deg"}', flush=True)
            for it in range(a.ctilt_iters + int(abs(target - prev)/a.ctilt_step)):
                if abs(target - prev) < 1e-6:
                    break
                nxt = prev + float(np.clip(target - prev, -a.ctilt_step, a.ctilt_step))
                q_from = q_plan if q_plan is not None else goal_q() - comp_in
                if a.loose_roll > 0 or a.slack_roll:
                    comp = comp.copy(); comp[4] = 0.
                shift = np.zeros(5)
                if a.loose_roll > 0:                         # the roll command starts where the roll is and moves as planned
                    shift[4] = io.q()[4] - q_from[4]
                q_s, dense, d_, dp_ = WS.tilt_step(g_, A_, kp0, qg_, nxt, q_from)
                if not (d_['success'] and dp_['success']) and abs(nxt - prev) > 5:        # a smaller step
                    nxt = prev + float(np.clip(target - prev, -5., 5.))
                    q_s, dense, d_, dp_ = WS.tilt_step(g_, A_, kp0, qg_, nxt, q_from)
                if not (d_['success'] and dp_['success']):
                    print(f'[stilt] {nxt:.1f} deg: sub-goal {"OK" if d_["success"] else "not met"}, path '
                          f'{"OK" if dp_["success"] else "not clear"}: stopping here', flush=True)
                    break
                m_ = WT.margins_deg(dense, A_.lim)
                ramp = np.linspace(q_from + comp_in, q_from + comp, 8)[1:] if np.abs((comp - comp_in)[:4]).max() > 1e-4 else np.zeros((0, 5))
                cmd = np.vstack([ramp, dense + comp]) + shift
                cmd[:, 4] = np.clip(cmd[:, 4], A_.lim[4, 0] + .005, A_.lim[4, 1] - .005)
                if a.slack_roll:
                    roll_slack(True)
                    try:
                        io.follow(cmd, a.lift_speed, io.q()[5], tracking_tol=.12 if a.lift_speed <= .3 else .3, check=slip_check, joints=range(4), max_speed=max(.3, a.lift_speed))
                        time.sleep(.5)                       # let the bowl settle the wrist
                    finally:
                        roll_slack(False)
                else:
                    io.follow(cmd, a.lift_speed, io.q()[5], tracking_tol=.3 if a.lift_speed > .3 else .25 if a.loose_roll > 0 else .12, check=slip_check, max_speed=max(.3, a.lift_speed), track=range(4) if a.loose_roll > 0 else None)
                comp_in, q_plan = comp, q_s
                slip_check()
                time.sleep(.4)                               # settle under the load before measuring
                q_m = io.q()[:5]
                s_g, s_m = bs(q_s), bs(q_m)
                droop = np.degrees(q_s + comp - q_m)
                if a.loose_roll > 0 or a.slack_roll:
                    droop[4] = 0.
                if a.slack_roll:
                    print(f'[stilt] slack wrist roll: bowl turned it to {np.degrees(q_m[4]):.1f} deg (plan {np.degrees(q_s[4]):.1f})', flush=True)
                c_t = cam_tilt() if gate else None
                c_rel = None if c_t is None else c_t - cam_ref
                print(f'[stilt] {nxt:.1f} deg: claw (measured joints) tilt {s_m["tilt"]:.1f}, pinch up {s_m["rise"]*1e3:.0f} mm (goal '
                      f'{s_g["rise"]*1e3:.0f}), {s_m["off_line"]*1e3:.0f} mm off its line, model foot {s_m["foot_h"]*1e3:+.0f} mm vs the '
                      f'table, slid {s_m["foot_slide"]*1e3:.0f} mm; joints short of goal {np.round(droop, 1).tolist()} deg; margin '
                      f'{m_.min():.0f} deg; jaw {jaw_pct():.1f} %; CAMERA tilt '
                      f'{"n/a" if c_rel is None else f"{c_rel:.1f} deg"}', flush=True)
                if a.snap:
                    try:
                        qz = io.q(); qz[:5] -= np.deg2rad(jm.offsets)
                        server(f'/snap?tag=stilt_{nxt:02.0f}&q=' + ','.join(f'{x:.5f}' for x in qz))
                    except Exception as e:
                        print(f'[stilt] snap skipped: {e}', flush=True)
                prev = nxt
                st_ = json.loads(STATE.read_text()); st_.update(deg=s_m['tilt'], cam_deg=c_rel, comp=comp_in.tolist(), q_plan=q_s.tolist()); STATE.write_text(json.dumps(st_))
                if gate and (c_rel is None or (s_m['tilt'] >= 20 and c_rel < a.cam_frac*s_m['tilt'])):
                    print(f'[stilt] CAMERA GATE: the bowl reads {"nothing" if c_rel is None else f"{c_rel:.1f} deg"} with the claw at '
                          f'{s_m["tilt"]:.1f} deg: the bowl is not following. Stopping, holding', flush=True)
                    GATED = True
                    break
                if a.droop_comp:
                    comp = np.clip(np.deg2rad(droop), -np.deg2rad(6.), np.deg2rad(6.))   # not cumulative: the shortfall follows the goal
            print(f'[stilt] done: claw tilt {bs(io.q()[:5])["tilt"]:.1f} deg (target {target:.1f}); jaw {jaw_pct():.1f} %', flush=True)
    elif a.mode == 'place':                               # SIDE grip: move the held bowl over the table (Nov 30)
        # ReKep wheel_place program (stage 3): camera rim centre to the target xy, bowl axis to the target tilt/low side;
        # path: wheel grasped, the scanned body's lowest point on the table, lean in a band. Bowl pose from the
        # TWO CAMERAS only (never the bowl-arm joints: the wheel spins in the jaws). Measure, move, measure again.
        from feeding.rekep import wheel_side as WS, wheel_tilt as WT, wheel_place as WP
        R_ = json.loads(Path(a.rekep_plan).read_text())
        G_ = R_['geom']
        g_ = WT.wheel_geometry(R_['wheel'], G_['shift'], G_['rs_scale'], G_['foot_r'])
        A_ = WS.make_arm(g_, jm, G_['tip_past'], G_['open_pct'], G_['joint_margin_deg'], G_['rim_above'], obstacles=G_.get('obstacles', False))
        S_ = BA.load_base()['T']
        st_ = json.loads(STATE.read_text())
        comp_in = np.array(st_.get('comp', [0.]*5), float)
        goal_q = lambda: jm.raw_to_q(np.array([io._read(42, i) for i in jm.ids], float))[:5]
        q_plan = np.array(st_['q_plan'], float) if st_.get('q_plan') else goal_q() - comp_in
        rid = int(jm.ids[4])
        if a.loose_roll > 0:                              # same loose roll as the stilt before it (restored at release)
            if st_.get('roll_tl_orig') is None:
                st_['roll_tl_orig'] = int(io._read(BA.TORQUE_LIMIT, rid)); STATE.write_text(json.dumps(st_))
            io._write(BA.TORQUE_LIMIT, rid, int(a.loose_roll))
        tgt = np.array(a.place_xy, float)

        def measure():
            server('/bowl?reset=1')
            p_ = server('/bowl?track=1')
            if 'rim_centre_arm' not in p_:
                raise SystemExit(f'[place] no camera bowl pose: {str(p_)[:200]}')
            c_s = S_[:3, :3] @ np.asarray(p_['rim_centre_arm']) + S_[:3, 3]
            n_, nt_ = np.asarray(p_['axis'], float), np.asarray(p_['table'][0], float)
            tilt_ = float(np.degrees(np.arccos(abs(n_ @ nt_)/np.linalg.norm(n_)/np.linalg.norm(nt_))))
            return p_, c_s, tilt_
        c0_ = np.array(a.place_xy, float)

        def strip_target(c_s, rnd):
            """Bowl-centre target (spoon frame) that puts the bean strip on a radial line from the spoon base (the drag
            line) with the bowl as near --place-xy as that allows; the strip's offset in the bowl is measured now and
            kept (the place keeps the tilt). None: no elongated strip."""
            pt_ = json.loads(STATE.read_text()).get('pool_cam_deg')
            sj = server(f'/strip?tag=place{rnd}' + (f'&pool_tilt={pt_}' if pt_ else ''))
            m_, p_ = sj.get('measured'), sj['predicted']
            print(f'[strip] predicted (pool tilt {p_["tilt_deg"]} deg): dir {p_["dir"][:2]}, elongation {p_["ratio"]}; measured: '
                  + ('none (' + sj.get('why', '') + ')' if m_ is None else f'dir {m_["dir"][:2]}, elongation {m_["ratio"]}, '
                     f'{m_["vs_predicted_deg"]} deg / {m_["vs_predicted_mm"]} mm from the prediction'), flush=True)
            use = m_ if m_ is not None and m_['ratio'] >= a.strip_min_ratio else None
            if use is None:
                print(f'[strip] no elongated strip measured (min {a.strip_min_ratio}): bowl to --place-xy', flush=True)
                return None
            S = S_[:3, :3] @ np.asarray(use['centre']) + S_[:3, 3]
            t = (S_[:3, :3] @ np.asarray(use['dir']))[:2]; t /= np.linalg.norm(t); t *= np.sign(t @ S[:2]) or 1.
            r_ = float(t @ (c0_ - c_s[:2] + S[:2]))                # strip centre on the line through the base along t,
            new = c_s[:2] + r_*t - S[:2]                            # bowl as close to place-xy as that allows
            d_ = new - c0_
            if np.linalg.norm(d_) > a.strip_move_max:
                new = c0_ + d_*a.strip_move_max/np.linalg.norm(d_)
            ang = lambda P: float(np.degrees(np.arccos(np.clip(abs(t @ P/np.linalg.norm(P)), -1, 1))))
            print(f'[strip] strip centre ({S[0]*1e3:.0f}, {S[1]*1e3:.0f}) mm, {ang(S[:2]):.0f} deg off the radial drag; bowl '
                  f'target ({new[0]*1e3:.0f}, {new[1]*1e3:.0f}) mm ({np.linalg.norm(new - c0_)*1e3:.0f} mm from place-xy) -> '
                  f'{ang(S[:2] + new - c_s[:2]):.0f} deg off', flush=True)
            return new
        if a.place_pan:
            # NOT ReKep (flagged): one plain pan move, every other joint held at its plan value
            q1_ = q_plan.copy(); q1_[0] = np.deg2rad(a.place_pan_ref + a.place_pan)
            if (q1_[0] - q_plan[0])*np.sign(a.place_pan) <= np.deg2rad(1.):
                print(f'[place] pan already at {np.degrees(q_plan[0]):.1f} deg, at or past the target '
                      f'{a.place_pan_ref + a.place_pan:.1f} ({a.place_pan:+.0f} from {a.place_pan_ref:.1f}): no turn', flush=True)
                q1_ = None
        if a.place_pan and q1_ is not None:
            if not A_.lim[0, 0] + .01 <= q1_[0] <= A_.lim[0, 1] - .01:    # run 11: started at 78 deg -> 108 > 102.8
                q1_[0] = np.clip(q1_[0], A_.lim[0, 0] + .01, A_.lim[0, 1] - .01)
                print(f'[place] pan turn {a.place_pan:+.0f} deg would leave the pan range '
                      f'{np.round(np.degrees(A_.lim[0]), 1).tolist()} deg: turning only to {np.degrees(q1_[0]):.1f} '
                      f'({np.degrees(q1_[0] - q_plan[0]):+.1f} deg)', flush=True)
            cmd = np.linspace(q_plan, q1_, max(2, int(abs(np.degrees(q1_[0] - q_plan[0]))) + 1)) + comp_in
            if a.loose_roll > 0:
                cmd[:, 4] += io.q()[4] - cmd[0, 4]
            cmd[:, 4] = np.clip(cmd[:, 4], A_.lim[4, 0] + .005, A_.lim[4, 1] - .005)
            print(f'[place] NOT ReKep: plain pan turn {np.degrees(q1_[0] - q_plan[0]):+.1f} deg ({np.degrees(q_plan[0]):.1f} -> '
                  f'{np.degrees(q1_[0]):.1f}), other joints held', flush=True)
            io.follow(cmd, a.lift_speed, io.q()[5], tracking_tol=.25 if a.loose_roll > 0 else .12, check=slip_check,
                      max_speed=max(.3, a.lift_speed), track=range(4) if a.loose_roll > 0 else None)
            slip_check(); time.sleep(.4)
            q_plan = q1_
            st_ = json.loads(STATE.read_text()); st_.update(q_plan=q_plan.tolist()); STATE.write_text(json.dumps(st_))
            print(f'[place] pan turned; jaw {jaw_pct():.1f} %', flush=True)
        for rnd in range(a.place_rounds + 1):
            pose_, c_s, tilt_m = measure()
            if a.place_strip:
                try:
                    tgt = strip_target(c_s, rnd)
                except Exception as e:
                    print(f'[strip] failed ({e!r}): bowl to --place-xy', flush=True); tgt = None
                tgt = c0_ if tgt is None else tgt
            err = tgt - c_s[:2]
            print(f'[place] round {rnd}: CAMERA bowl centre ({c_s[0]*1e3:.0f}, {c_s[1]*1e3:.0f}) mm (spoon frame), tilt '
                  f'{tilt_m:.1f} deg (estimator {pose_.get("tilt_deg", float("nan")):.1f}); target ({tgt[0]*1e3:.0f}, '
                  f'{tgt[1]*1e3:.0f}); off by {np.linalg.norm(err)*1e3:.0f} mm', flush=True)
            if (np.linalg.norm(err) <= a.place_tol and not (rnd == 0 and a.place_az)) or rnd == a.place_rounds:   # a low-side turn always moves once
                break
            step_xy = c_s[:2] + err*min(1., a.place_max/np.linalg.norm(err))
            tilt_goal = tilt_m if a.place_tilt is None else a.place_tilt
            t0_ = time.time()
            res = WP.solve(A_, q_plan, pose_, step_xy, tilt_goal, a.place_az if rnd == 0 else 0., path_tol=a.place_path_tol)
            for _k in range(2 if a.place_strip else 0):            # strip target out of reach: a shorter step that way
                if res['ok']:
                    break
                step_xy = c_s[:2] + (step_xy - c_s[:2])/2
                print(f'[strip] ReKep place not OK: halving the step to ({step_xy[0]*1e3:.0f}, {step_xy[1]*1e3:.0f})', flush=True)
                res = WP.solve(A_, q_plan, pose_, step_xy, tilt_goal, 0., path_tol=a.place_path_tol)
            if a.place_strip and not res['ok']:
                print('[strip] no placement toward the strip target: staying here (the trace turns the drag)', flush=True)
                break
            m_ = WT.margins_deg(res['path'], A_.lim)
            print(f'[place] ReKep solve {time.time()-t0_:.1f} s: {"OK" if res["ok"] else "NOT OK"}; to ({step_xy[0]*1e3:.0f}, '
                  f'{step_xy[1]*1e3:.0f}) tilt {tilt_goal:.1f}; pos err {res["position_error_m"]*1e3:.1f} mm, path cost '
                  f'{res["path_constraint_max_m"]*1e3:.1f} mm, clearance {res["clearance_m"]*1e3:.0f} mm, margin {m_.min():.1f} deg, '
                  f'joints move {np.round(np.degrees(res["q"] - q_plan), 1).tolist()} deg', flush=True)
            if not res['ok'] and rnd > 0 and np.linalg.norm(err) <= .015:
                # Nov 30 (run 2 of the demos): a 7 mm touch-up after a good first move failed on path cost 3.7 mm and
                # stopped the run; the bowl is already placed, so keep it where it is and go on
                print(f'[place] touch-up not OK; already within {np.linalg.norm(err)*1e3:.0f} mm: keeping this placement', flush=True)
                break
            if not res['ok']:
                raise SystemExit('[place] ReKep placement not OK: not moving, holding')
            if a.dry_run:
                print('[place] dry run: not moving', flush=True)
                break
            cmd = np.asarray(res['path']) + comp_in
            if a.slack_roll:
                cmd[:, 4] = io.q()[4]
                io._write(BA.TORQUE_ENABLE, rid, 0, 1)
                try:
                    io.follow(cmd, a.lift_speed, io.q()[5], tracking_tol=.12 if a.lift_speed <= .3 else .3, check=slip_check, joints=range(4), max_speed=max(.3, a.lift_speed))
                    time.sleep(.5)
                finally:                                  # lock the roll where the bowl left it (goal first)
                    io._write(BA.GOAL, rid, io._read(BA.PRESENT, rid)); io._write(BA.TORQUE_ENABLE, rid, 1, 1)
            else:
                if a.loose_roll > 0:                     # loose roll (still at its stilt torque limit): start where it is
                    cmd[:, 4] += io.q()[4] - cmd[0, 4]
                cmd[:, 4] = np.clip(cmd[:, 4], A_.lim[4, 0] + .005, A_.lim[4, 1] - .005)
                io.follow(cmd, a.lift_speed, io.q()[5], tracking_tol=.25 if a.loose_roll > 0 else .12, check=slip_check,
                          max_speed=max(.3, a.lift_speed), track=range(4) if a.loose_roll > 0 else None)
            slip_check()
            time.sleep(.4)
            q_plan = np.asarray(res['q'], float)
            st_ = json.loads(STATE.read_text()); st_.update(q_plan=q_plan.tolist(), placed=True); STATE.write_text(json.dumps(st_))
            print(f'[place] moved; jaw {jaw_pct():.1f} %', flush=True)
        if a.snap:
            try:
                qz = io.q(); qz[:5] -= np.deg2rad(jm.offsets)
                server('/snap?tag=placed&q=' + ','.join(f'{x:.5f}' for x in qz))
            except Exception as e:
                print(f'[place] snap skipped: {e}', flush=True)
        print(f'[place] done: camera centre off target by {np.linalg.norm(tgt - c_s[:2])*1e3:.0f} mm, tilt {tilt_m:.1f} deg; jaw {jaw_pct():.1f} %', flush=True)
    elif a.mode == 'rtilt':                               # ReKep tilt path (wheel_tilt program, stage --stage)
        R_ = json.loads(Path(a.rekep_plan).read_text())
        path = np.array(R_[f'path_tilt{a.stage}'])
        start = np.asarray(R_['q_grasp'] if a.stage == 1 else R_['q_tilt1'])
        qg = jm.raw_to_q(np.array([io._read(42, i) for i in jm.ids], float))[:5]   # the last GOAL (the arm sags)
        off = np.degrees(np.abs(start - qg)).max()
        if off > 4:
            raise SystemExit(f'arm goal {off:.1f} deg from the ReKep stage start: not moving')
        print(f'[rtilt] ReKep stage {a.stage}: {len(path)} poses to {R_["theta%d" % a.stage]:.0f} deg', flush=True)
        io.follow(path, a.lift_speed, io.q()[5], tracking_tol=.12, check=slip_check)
        slip_check()
        print(f'[rtilt] done; jaw {jaw_pct():.1f} %; loads {io.load().tolist()}', flush=True)
    elif a.mode in ('lift', 'down'):
        st = json.loads(STATE.read_text())
        kin = BA.TCPKinematics(BA.arm_kinematics(I4, []), np.array(st['tcp'])); kin.joint_limits_rad = lim
        jaw = io.q()[5]
        target = a.deg if a.mode == 'lift' else 0.
        path, pe, ae = arc(io.q()[:5], st['deg'], target, kin, jaw)
        print(f'[{a.mode}] arc {st["deg"]:.0f} -> {target:.0f} deg: IK worst {pe*1e3:.1f} mm / {ae:.1f} deg', flush=True)
        if pe > .005 or ae > a.arc_max_rot:
            raise SystemExit('arc IK off: not moving')
        io.follow(path, a.lift_speed, jaw, tracking_tol=.12, check=slip_check)
        slip_check()
        st['deg'] = target; STATE.write_text(json.dumps(st))
        print(f'[{a.mode}] done; loads {io.load().tolist()}', flush=True)
    elif a.mode == 'raise':                              # straight up by deg (here: mm), orientation kept
        kin = BA.TCPKinematics(BA.arm_kinematics(I4, []), np.zeros(3)); kin.joint_limits_rad = lim
        q = io.q(); qg = jm.raw_to_q(np.array([io._read(42, i) for i in jm.ids], float))   # build on the last GOAL:
        q = np.r_[qg[:5], q[5]]                                  # the bowl's weight sags the arm below it
        T0 = kin.T_base_gripper(q); path, pe, ae, qq = [], 0., 0., q[:5].copy()
        for f in np.linspace(0, 1, int(abs(a.deg)/4) + 2)[1:]:       # position first; the claw may turn (rot_weight .15)
            qq, e, r_ = BA.ik_pose(kin, qq, T0[:3, 3] + f*a.deg/1e3*up, T0[:3, :3], lim, q[5], rot_weight=.15)
            path.append(qq); pe, ae = max(pe, e), max(ae, r_)
        path = np.array(path)
        print(f'[raise] {a.deg:.0f} mm: IK worst {pe*1e3:.1f} mm / claw turned up to {ae:.1f} deg', flush=True)
        if pe > .003 or ae > 25:
            raise SystemExit('raise IK off: not moving')
        io.follow(path, a.raise_speed, q[5], tracking_tol=.12, check=slip_check)
        slip_check()
        qn = io.q(); print(f'[raise] done; jaw {float(jm.q_to_lerobot(qn)[5]):.1f} %; claw tip {float(BA.tip_position(kin_bare, qn) @ up + d)*1e3:.0f} mm above the table '
              f'(goal {float(BA.tip_position(kin_bare, np.r_[path[-1], qn[5]]) @ up + d)*1e3:.0f}); loads {io.load().tolist()}', flush=True)
    elif a.mode == 'shake':                              # tiny bowl-yaw wobble: shoulder pan +-deg around its GOAL
        import time as _tm
        base = np.array([io._read(42, i) for i in jm.ids], int)
        amp = a.deg*4096/360; f, dur = a.shake_hz, a.shake_s
        t0 = _tm.monotonic()
        while (t := _tm.monotonic() - t0) < dur:
            raw = base.copy(); raw[0] = int(round(base[0] + amp*np.sin(2*np.pi*f*t)*min(1, t/.3, (dur - t)/.3)))
            io.command(raw, joints=[0]); slip_check(); _tm.sleep(1/60)
        io.command(base, joints=[0])
        print(f'[shake] pan +-{a.deg:.2f} deg at {f:.1f} Hz for {dur:.1f} s; jaw {float(jm.q_to_lerobot(io.q())[5]):.1f} %', flush=True)
    elif a.mode == 'release':
        restore_p()
        if st0.get('roll_tl_orig') is not None:          # a loose wrist roll (stilt --loose-roll) back to stiff
            io._write(BA.GOAL, int(jm.ids[4]), io._read(56, int(jm.ids[4])))
            io._write(BA.TORQUE_LIMIT, int(jm.ids[4]), int(st0['roll_tl_orig']))
            print(f'[release] wrist roll torque limit back to {st0["roll_tl_orig"]}', flush=True)
        print('[release] jaw', round(io.jaw_to(a.open_pct, torque_limit=600, seconds=.8), 1), '%', flush=True)
        kin = BA.TCPKinematics(BA.arm_kinematics(I4, []), np.zeros(3)); kin.joint_limits_rad = lim
        q = io.q()
        # one rise (was: up 6 cm here, then a separate `raise 60` process: two starts, two settles, ~35 s). Empty claw,
        # so faster; position first, the claw may turn (as raise). Stops short of any joint's range end (the old raise
        # left the elbow at raw 3095 > max 2971 and the next run's settle refused torque, Nov 30)
        T0, qq, path, n_ = kin.T_base_gripper(q), q[:5].copy(), [], int(a.up_mm/4) + 1
        for f in np.linspace(0, 1, n_ + 1)[1:]:
            qq, e_, r_ = BA.ik_pose(kin, qq, T0[:3, 3] + f*a.up_mm/1e3*up, T0[:3, :3], lim, q[5], rot_weight=.15)
            raw_ = jm.mid[:5] + jm.q_to_lerobot(np.r_[qq, q[5]])[:5]*4095/360     # q_to_raw without its range raise
            if e_ > .003 or r_ > 25 or np.any(raw_ > jm.hi[:5] - 20) or np.any(raw_ < jm.lo[:5] + 20):
                break
            path.append(qq)
        if path:
            io.follow(np.array(path), a.up_speed, q[5], tracking_tol=.15)
        STATE.unlink(missing_ok=True)
        print(f'[release] up {len(path)/n_*a.up_mm:.0f} mm of {a.up_mm:.0f} at {a.up_speed:.2f} rad/s, holding', flush=True)
except BaseException as e:
    ok_exit = isinstance(e, SystemExit) and e.code in (0, None)        # e.g. hover mode finishing normally
    if not ok_exit:
        print(f'[abort] {e!r}: stopped, holding', flush=True)
        io.stop()
        ABORTED = True
    if type(e).__name__ == 'Slip':
        try:
            restore_p()
        except Exception as e2:
            print(f'[slip] could not restore the jaw gain: {e2!r}', flush=True)
        print('[slip] GRIP LOST: release, re-locate and re-grip', flush=True)
        SLIPPED = True
finally:
    if a.snap and a.mode != 'plan':
        try:
            qz = io.q(); qz[:5] -= np.deg2rad(jm.offsets)
            server(f'/snap?tag=live_{a.mode}&q=' + ','.join(f'{x:.5f}' for x in qz))
            print(f'[snap] outputs/cfg_probe/live_{a.mode}_{{realsense,zed}}_crop.jpg', flush=True)
        except Exception as e:
            print(f'[snap] skipped: {e}', flush=True)
    io.close()

if globals().get('SLIPPED'):
    sys.exit(3)
if globals().get('GATED'):
    sys.exit(4)
if globals().get('ABORTED'):
    sys.exit(1)
