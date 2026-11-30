"""ReKep plan for the bowl arm's wheel tilt (src/feeding/rekep/wheel_tilt.py): hover -> grasp -> tilt 30 -> tilt 15.
PLANNING ONLY: reads the joints (read-only BowlArmIO), never writes to the motors.

  python rekep_tilt_plan.py [--locate] [--wheel-json /tmp/wheel_arm.json] [--q DEG DEG DEG DEG DEG] --out plan.json

The JSON holds q_hover, q_grasp, path_down, path_tilt30, path_tilt15 (and route_to_hover: rise + clear route from the
current joints), 5 joints each, model rad: the convention grip_arm.py streams with io.follow."""
import argparse, json, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT = Path(__import__('os').environ.get('FEEDING_ROOT', Path.home()/'feeding'))
sys.path[:0] = [str(ROOT/'src')]
from feeding import bowl_arm as BA
from feeding.rekep import wheel_tilt as WT

ap = argparse.ArgumentParser()
ap.add_argument('--wheel-json', default='/tmp/wheel_arm.json')
ap.add_argument('--locate', action='store_true', help='refresh the wheel from the perception server first (read-only)')
ap.add_argument('--q', type=float, nargs=5, help='start joints (model deg) instead of reading the arm')
ap.add_argument('--rs-scale', type=float, default=.94)
ap.add_argument('--shift', type=float, nargs=3, default=[.0035, -.0146, .001], help='wheel target shift, arm frame (m)')
ap.add_argument('--shift-closing', type=float, default=-.010, help='as grip_arm.py (m, + = towards the moving jaw)')
ap.add_argument('--depth', type=float, default=.006, help='finger ends this far below the tyre top (m)')
ap.add_argument('--hover', type=float, default=.025, help='hover: finger ends this far above the tyre top (m)')
ap.add_argument('--foot-r', type=float, default=.045)
ap.add_argument('--open-pct', type=float, default=60.)
ap.add_argument('--theta1', type=float, default=30.)
ap.add_argument('--theta2', type=float, default=15.)
ap.add_argument('--sign', type=int, choices=(1, -1), help='force the closing axis along +/- the axle')
ap.add_argument('--grasp-weight', type=float, default=None, help='override the subgoal solver grasp weight')
ap.add_argument('--line-tol', type=float, default=0., help='slack (m) for keypoint 1 at its target: 10 cm lever, 5 mm ~ 3 deg of pinch-line twist')
ap.add_argument('--pos-tol', type=float, default=0., help='slack (m) for keypoint 0 at its target')
ap.add_argument('--radius-tol', type=float, default=.003, help='path: foot-distance band (m)')
ap.add_argument('--plane-tol', type=float, default=.003, help='path: hinge-plane band (m)')
ap.add_argument('--auto-tilt', action='store_true', help='plan the largest reachable tilt when theta1 is out of reach')
ap.add_argument('--joint-margin', type=float, default=5., help='every planned pose keeps this many deg from the calibrated '
                'joint limits (the servos clamp at the limits: a tilt planned there comes out short and can leave a joint past it)')
ap.add_argument('--chain-step', type=float, default=5., help='a tilt stage whose one-shot path leaves the arc is re-planned as '
                'sub-goals this many deg apart (0: off)')
ap.add_argument('--grasp-seed', type=float, nargs=5, help='model deg: solve the grasp warm from this branch (experiments/high_tilt_grasp '
                'RESULTS.md: the high-tilt grasp, e.g. 59.1 17.5 -26.0 68.6 -73.1 at place_guide facing ~86)')
ap.add_argument('--side-grasp', action='store_true', help='grip the wheel from the side: horizontal approach preferred, a claw '
                'pointing down punished (--side-weight), approach along the claw axis instead of straight down')
ap.add_argument('--side-weight', type=float, default=50.)
ap.add_argument('--out', default='/tmp/rekep_tilt_plan.json')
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
g = WT.wheel_geometry(W, a.shift, a.rs_scale, a.foot_r)
print(f'[geom] wheel centre {np.round(g.cen, 3).tolist()} ({g.h(g.cen)*1e3:.0f} mm up), top {g.h(g.top)*1e3:.0f} mm up, '
      f'axle {np.round(g.u, 2).tolist()}, wheel faces {WT.facing_deg(g):+.0f} deg from the arm base direction, foot {np.round(g.foot, 3).tolist()}, bowl radius {g.bowl_r*1e3:.0f} mm')

jm = BA.JointMap(offsets_deg=np.array(json.loads((BA.CALIBRATION_DIR/'realsense_bowlarm.json').read_text())['bowl_arm_joint_offsets_deg']))
if a.q is not None:
    q0 = np.r_[np.deg2rad(a.q), jm.jaw_pct_to_rad(60.)]
else:
    with BA.BowlArmIO(jm) as r:                     # read-only (write=False)
        q0 = r.q()
print('[arm] joints (deg)', np.round(np.degrees(q0[:5]), 1).tolist())
A = WT.make_arm(g, jm, a.depth, a.shift_closing, a.open_pct, joint_margin_deg=a.joint_margin)
cfg = WT.get_config()
if a.grasp_weight is not None:
    cfg['subgoal_solver']['weights']['grasp'] = a.grasp_weight
r = WT.solve(g, A, q0, a.depth, a.theta1, a.theta2, a.hover, a.sign, cfg, auto_tilt=a.auto_tilt, chain_step_deg=a.chain_step or None, opts=dict(line_tol=a.line_tol, pos_tol=a.pos_tol, radius_tol=a.radius_tol, plane_tol=a.plane_tol), grasp_seed=None if a.grasp_seed is None else np.deg2rad(a.grasp_seed), side_grasp=a.side_grasp, side_weight=a.side_weight,
             out=ROOT/'outputs/rekep/wheel_tilt'/time.strftime('%Y%m%d_%H%M%S'))
lim = A.lim

# route from the current joints to the hover (grip_arm.py: 5 cm straight rise, then a clear joint-space route)
from feeding.scoop import real
from scipy.spatial.transform import Rotation


def cyl(name, c, z0, z1, rad):
    p = c - (c @ g.up + g.d)*g.up + (z0 + z1)/2*g.up
    quat = Rotation.align_vectors([g.up], [[0, 0, 1.]])[0].as_quat()
    return dict(name=name, type='cylinder', size=[rad, (z1 - z0)/2], pos=p, quat=np.r_[quat[3], quat[:3]])


BA.table_in_arm = lambda T: SimpleNamespace(normal=g.up, offset=g.d)
kin_r = BA.arm_kinematics(np.eye(4), [cyl('bowl', g.bowl_axis, -.01, g.h(g.top) - .01, g.bowl_r - .01),
                                      cyl('wheel', g.cen, g.h(g.cen) - .024, g.h(g.top) + .008, .03)])
clear = lambda q: float(np.min(kin_r.clearances(np.r_[q[:5], A.jaw_open])))
# joint space only (no IK rise first, Rohan Nov 28): real.route searches joint configurations for a clear path
try:
    route = list(real.route(clear, q0[:5], r['q_hover'], lim, .015))
except ValueError as e:
    route = None
    print('[route]', e)
print(f'[route] {"none" if route is None else len(route)} points; clearance now {clear(q0)*1e3:.0f} mm, at hover '
      f'{clear(r["q_hover"])*1e3:.0f} mm')

# the hand-made grasp, for comparison: grip_arm.py plan (read-only) prints it
st = r['stages']
print(f'[rekep] grasp q (deg) {np.round(np.degrees(r["q_grasp"]), 1).tolist()}, hover q {np.round(np.degrees(r["q_hover"]), 1).tolist()}')
for n in ('tilt1', 'tilt2'):
    print(f'[rekep] {n} q (deg) {np.round(np.degrees(r["q_" + n]), 1).tolist()}, claw tip {st[n]["claw_tip_h"]*1e3:.0f} mm above the table')
print(f'[rekep] margins (deg, per joint, worst over each stage; planned with >= {a.joint_margin:g}): grasp {np.round(st["grasp"]["margin_deg"], 0).tolist()}, '
      f'hover+down {np.round(st["hover"]["margin_deg"], 0).tolist()}, tilt1 {np.round(st["tilt1"]["margin_deg"], 0).tolist()}, '
      f'tilt2 {np.round(st["tilt2"]["margin_deg"], 0).tolist()}')
ok = r['ok'] and route is not None
print(f'[rekep] {"OK" if ok else "NOT OK"}; solve {r["seconds"]:.1f} s, total {time.time() - t0:.1f} s')
L = lambda x: np.asarray(x, float)[..., :5].tolist()
lab = {'tilt1': f'tilt{r["theta1"]:.0f}', 'tilt2': f'tilt{r["theta2"]:.0f}'}
Path(a.out).write_text(json.dumps(dict(
    ok=bool(ok), wheel_json=a.wheel_json, geom=dict(shift=list(a.shift), shift_closing=a.shift_closing, depth=a.depth, open_pct=a.open_pct, rs_scale=a.rs_scale, foot_r=a.foot_r, joint_margin_deg=a.joint_margin), q_start=L(q0), q_hover=L(r['q_hover']), q_grasp=L(r['q_grasp']),
    path_down=L(r['path_down']), route_to_hover=None if route is None else L(np.array(route)),
    **{f'q_{lab[n]}': L(r['q_' + n]) for n in ('tilt1', 'tilt2')},
    **{f'path_{lab[n]}': L(r['path_' + n]) for n in ('tilt1', 'tilt2')},
    theta1=r['theta1'], theta2=r['theta2'], max_tilt=r['max_tilt'], q_tilt1=L(r['q_tilt1']), q_tilt2=L(r['q_tilt2']),
    path_tilt1=L(r['path_tilt1']), path_tilt2=L(r['path_tilt2']),
    jaw_open=A.jaw_open, jaw_hold=A.jaw_hold, tcp=A.tcp.tolist(), keypoints=r['keypoints'].tolist(),
    checks={n: dict(success=bool(st[n].get('success_all', st[n]['success'])),
                    margin_deg=np.asarray(st[n]['margin_deg']).tolist(),
                    **{k: float(st[n][k]) for k in ('theta_achieved', 'foot_drift', 'foot_drift_path_max', 'twist_deg',
                                                    'k0_err', 'k1_err', 'claw_tip_h', 'solve_time', 'axle_err_deg',
                                                    'pos_err', 'approach_from_down_deg') if k in st[n]})
            for n in ('grasp', 'hover', 'tilt1', 'tilt2')},
    seconds=r['seconds'], program_dir=r['program_dir']), indent=1))
print('[out]', a.out)
