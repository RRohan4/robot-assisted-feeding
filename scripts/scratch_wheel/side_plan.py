"""ReKep plan for the bowl arm's SIDE grip + rise in place (src/feeding/rekep/wheel_side.py):
hover (backed out along the hinge axis) -> level approach -> grasp (one finger on each wheel face, pinch on the
wheel's centre line, raised over the rim) -> pinch point straight up with the wrist rolling, to --theta.
PLANNING ONLY: reads the joints (read-only BowlArmIO), never writes to the motors.

  python side_plan.py [--locate] [--theta 45] [--raise-mm 12] [--q DEG x5] --out /tmp/side_plan.json

The JSON carries the keys grip_arm.py --rekep-plan reads for hover / grip (q_start, q_hover, route_to_hover,
path_down = the level approach, tcp) plus the tilt chain (thetas, q_tilts, tilt_paths) for grip_arm.py stilt."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__import__('os').environ.get('FEEDING_ROOT', Path.home()/'feeding'))
sys.path[:0] = [str(ROOT/'src')]
from feeding import bowl_arm as BA
from feeding.rekep import wheel_side as WS, wheel_tilt as WT

ap = argparse.ArgumentParser()
ap.add_argument('--wheel-json', default='/tmp/wheel_arm.json')
ap.add_argument('--locate', action='store_true', help='refresh the wheel from the perception server first (read-only)')
ap.add_argument('--q', type=float, nargs=5, help='start joints (model deg) instead of reading the arm')
ap.add_argument('--theta', type=float, default=45.)
ap.add_argument('--step', type=float, default=5., help='tilt chain step (deg)')
ap.add_argument('--raise-mm', type=float, default=5., help='pinch this far above the LOCATED wheel centre, +-4 mm (mm). The located centre reads ~7 mm above the hub and the rim (the cameras see only the wheel above the rim)')
ap.add_argument('--tip-past-mm', type=float, default=10., help='fingertips reach this far past the wheel centre line (mm)')
ap.add_argument('--back-mm', type=float, default=65., help='hover: backed out this far along the hinge axis (mm)')
ap.add_argument('--rim-above-mm', type=float, default=-7., help='bowl rim top relative to the LOCATED wheel centre (mm), read off the camera overlay (experiments/side_grip/overlay.py --rim-above-mm ...)')
ap.add_argument('--open-pct', type=float, default=60.)
ap.add_argument('--sign', type=int, choices=(1, -1), help='+1: fixed jaw over the bowl (wrist camera on top), -1: moving jaw over the bowl; default: try both')
ap.add_argument('--grasp-roll', type=float, default=None, help='wrist roll at the grasp (model deg) instead of the planned one, e.g. -87.5: the jaws as square to the wheel as the roll range allows (Rohan, Nov 28; the planner keeps --joint-margin from the limit)')
ap.add_argument('--roll-at-hover', action=argparse.BooleanOptionalAction, default=True, help='with --grasp-roll: put that roll on the hover and the whole descent (turned during the fast route to the hover), not as a roll-only last step at the tyre (Rohan, Nov 30: that slow roll at the bottom cost ~9 s)')
ap.add_argument('--pinch-height-mm', type=float, default=75., help='with --model-up-mm: the REAL height of the pinch over the table (rim 65 + ~10), for the foot keypoint')
ap.add_argument('--model-up-mm', type=float, default=0., help='the arm model reads this much HIGHER than the cameras at the wheel (measured on camera at the hover, Nov 28: ~19-26 mm): the wheel and bowl are raised by it in the plan (the table stays: the arm base sits on it)')
ap.add_argument('--obstacles', action=argparse.BooleanOptionalAction, default=False, help='model the bowl (cylinder to its rim) and the wheel as keep-outs. Off by default: their position is only known to ~5 mm, the camera check at the hover decides')
ap.add_argument('--level-tol', type=float, default=15., help='fingers within this many deg of level at the grasp')
ap.add_argument('--approach-tol', type=float, default=18., help='fingers within this many deg of the hinge axis')
ap.add_argument('--close-tol', type=float, default=12., help='jaw closing direction within this many deg of the wheel axle (a free bowl turns to square up as the jaws close)')
ap.add_argument('--joint-margin', type=float, default=5.)
ap.add_argument('--shift', type=float, nargs=3, default=[0., 0., 0.], help='wheel target shift, arm frame (m). 0: the side pose '
                'needs none (the model claw at the measured joints sits on the real claw in both cameras, Nov 28 side_grip)')
ap.add_argument('--rs-scale', type=float, default=.94)
ap.add_argument('--foot-r', type=float, default=.045)
ap.add_argument('--out', default='/tmp/side_plan.json')
a = ap.parse_args()
t0 = time.time()

if a.locate:
    import urllib.request
    with urllib.request.urlopen('http://127.0.0.1:8765/wheel', timeout=60) as r:
        res = json.loads(r.read())
    if 'error' in res:
        sys.exit(f'[locate] {res["error"]}')
    print(f'[locate] wheel {np.round(res["centre_fit"], 3).tolist()}, disc IoU {res["axle_iou"]:.2f}, '
          f'bowl {"found" if res["bowl_found"] else "GUESSED"}; {time.time() - t0:.1f} s', flush=True)
W = json.loads(Path(a.wheel_json).read_text())
if a.model_up_mm:
    _n, _s = np.array(W['table_normal']), a.model_up_mm/1e3
    for _k in ('centre_tri', 'centre_fit', 'top_tri', 'top', 'bowl_tri'):
        W[_k] = (np.array(W[_k]) + _s*_n).tolist()
g = WT.wheel_geometry(W, a.shift, a.rs_scale, a.foot_r)
print(f'[geom] wheel centre {np.round(g.cen, 3).tolist()} ({g.h(g.cen)*1e3:.0f} mm up), axle {np.round(g.u, 2).tolist()}, wheel faces '
      f'{WT.facing_deg(g):+.0f} deg from the arm base direction, hinge axis (approach) {np.round(WS.approach_dir(g), 2).tolist()}')
jm = BA.JointMap(offsets_deg=np.array(json.loads((BA.CALIBRATION_DIR/'realsense_bowlarm.json').read_text())['bowl_arm_joint_offsets_deg']))
if a.q is not None:
    q0 = np.r_[np.deg2rad(a.q), jm.jaw_pct_to_rad(60.)]
else:
    with BA.BowlArmIO(jm) as r:                     # read-only (write=False)
        q0 = r.q()
print('[arm] joints (deg)', np.round(np.degrees(q0[:5]), 1).tolist())
geom = dict(shift=list(a.shift), rs_scale=a.rs_scale, foot_r=a.foot_r, tip_past=a.tip_past_mm/1e3, open_pct=a.open_pct,
            joint_margin_deg=a.joint_margin, rim_above=a.rim_above_mm/1e3, raise_=a.raise_mm/1e3, side=True, obstacles=a.obstacles)
A = WS.make_arm(g, jm, geom['tip_past'], a.open_pct, a.joint_margin, geom['rim_above'], obstacles=a.obstacles)
from feeding.rekep.utils import get_config
cfg = get_config()
if a.close_tol > 12.:       # the solver's own grasp-axis check (closing axis vs the hinge axis, config 0.3 = 17 deg) follows --close-tol
    cfg['subgoal_solver'] = dict(cfg['subgoal_solver'], grasp_axis_tolerance=max(cfg['subgoal_solver']['grasp_axis_tolerance'], float(np.sin(np.deg2rad(a.close_tol)))))
    print(f"[side] --close-tol {a.close_tol:.0f}: grasp-axis tolerance {cfg['subgoal_solver']['grasp_axis_tolerance']:.2f} (config 0.30)")
c = WS.plan(g, A, q0, a.theta, geom['raise_'], a.back_mm/1e3, a.step, config=cfg, opts=dict(level_tol_deg=a.level_tol, approach_tol_deg=a.approach_tol, close_tol_deg=a.close_tol), signs=(a.sign,) if a.sign else (1, -1), out=ROOT/'outputs/rekep/wheel_side'/time.strftime('%Y%m%d_%H%M%S'))

# route from the current joints to the hover: joint-space search for a clear path (as rekep_tilt_plan.py; NOT ReKep)
from feeding.scoop import real
clear = lambda q: float(np.min(A.kin.clearances(np.r_[q[:5], A.jaw_open])))
try:
    route = list(real.route(clear, q0[:5], c['q_hover'], A.lim, .015))
except ValueError as e:
    route = None
    print('[route]', e)
print(f'[route] {"none" if route is None else len(route)} points; clearance now {clear(q0)*1e3:.0f} mm, at hover {clear(c["q_hover"])*1e3:.0f} mm')
ok = bool(c['ok'] and route is not None)
st = c['steps']
print(f'[side] grasp q (deg) {np.degrees(c["q_grasp"]).round(1).tolist()}, hover q {np.degrees(c["q_hover"]).round(1).tolist()}; '
      f'{c["inner_jaw"]} jaw over the bowl; reached {c["reached"]:.0f} of {a.theta:.0f} deg')
print(f'[side] {"OK" if ok else "NOT OK"}; total {time.time() - t0:.1f} s')
L = lambda x: np.asarray(x, float)[..., :5].tolist()
good = [s for s in st if s['ok']]
q_g, kp, path_in = np.asarray(c['q_grasp'], float).copy(), c['keypoints'].copy(), list(L(c['path_in']))
q_h = np.asarray(c['q_hover'], float).copy()
if a.grasp_roll is not None and a.roll_at_hover:
    # the roll is turned on the way to the hover (fast route, free air); the descent keeps it. The roll axis is ~the
    # claw axis, so the TCP moves only by its small offset from it: reported, and the plan refused past 4 mm
    r_ = np.deg2rad(a.grasp_roll)
    tcp_ = lambda q: A.kin.T_base_gripper(np.r_[np.asarray(q, float)[:5], A.jaw_open])[:3, 3]
    old = [q_h] + [np.asarray(q, float) for q in path_in]
    new = [np.r_[q[:4], r_] for q in old]
    shift = max(np.linalg.norm(tcp_(n_) - tcp_(o_)) for n_, o_ in zip(new, old))
    cl = min(clear(q) for q in new)
    try:
        route_h = list(real.route(clear, q0[:5], new[0], A.lim, .015))
    except ValueError:
        route_h = None
    use = route_h is not None and shift < .004 and cl > .01
    print(f'[side] roll {a.grasp_roll:.1f} deg at the hover (planned {np.degrees(c["q_hover"][4]):.1f}): TCP shifted <= {shift*1e3:.1f} mm '
          f'off the planned approach, clearance >= {cl*1e3:.0f} mm, route {"none" if route_h is None else len(route_h)} points -> '
          f'{"used" if use else "NOT used: the roll at the bottom instead (as before Nov 30)"}')
    if use:
        q_g[4] = r_; q_h = new[0]; path_in = [L(q) for q in new[1:]] + [L(q_g)]; route = route_h
    else:
        q_g[4] = r_
        path_in.append(L(q_g))
elif a.grasp_roll is not None:
    q_g[4] = np.deg2rad(a.grasp_roll)
    path_in.append(L(q_g))
Tg = A.kin.T_base_gripper(np.r_[q_g, A.jaw_open])
kp = WS.keypoints(g, Tg, k0=Tg[:3, 3])
if a.model_up_mm:                                   # the foot is on the REAL table, pinch_height below the real pinch
    kp[2] = kp[6] = g.foot + (g.h(Tg[:3, 3]) - a.pinch_height_mm/1e3)*g.up
Path(a.out).write_text(json.dumps(dict(
    ok=ok, side=True, wheel_json=a.wheel_json, wheel=W, geom=geom, q_start=L(q0), q_hover=L(q_h), q_grasp=L(q_g),
    path_down=path_in, route_to_hover=None if route is None else L(np.array(route)), sign=c['sign'],
    inner_jaw=c['inner_jaw'], theta=a.theta, reached=c['reached'], thetas=[s['theta'] for s in good],
    q_tilts=[L(s['q']) for s in good], tilt_paths=[L(s['path']) for s in good],
    states=[dict(s['state'], **{'worst_' + k: v for k, v in s['worst'].items()}, clearance=s['clearance'],
                 margin_deg=float(s['margin_deg'].min())) for s in good],
    jaw_open=A.jaw_open, jaw_hold=A.jaw_hold, tcp=A.tcp.tolist(), keypoints=kp.tolist(), model_up_mm=a.model_up_mm,
    checks=dict(grasp=dict(success=bool(c['grasp']['success']), pos_err=c['pos_err'], raise_=c['raise_'], approach_off_deg=c['approach_off_deg'],
                           pitch_deg=c['pitch_deg'], axle_err_deg=c['axle_err_deg'], clearance=c['grasp']['min_clearance'],
                           margin_deg=c['margin_deg'].tolist()),
                approach=dict(hover_err=c['hover_err'], hover_turn_deg=c['hover_turn_deg'], dev=c['approach_dev'],
                              clearance=c['approach_clearance'], margin_deg=c['margin_in_deg'].tolist())),
    seconds=c['seconds'], program_dir=c['program_dir']), indent=1))
print('[out]', a.out)
