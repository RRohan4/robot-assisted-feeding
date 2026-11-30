"""How high can the bowl arm tilt the bowl with the wheel-pinch ReKep program, and from which grasp orientation?
PLANNING / KINEMATICS ONLY (forward kinematics in joint space, SubgoalSolver = dual annealing then SLSQP): no serial port.

One job = (wheel facing AZ deg, bowl shift DX DY m, grasp approach PHI deg, closing sign S):
  - synthetic wheel JSON: the live one (/tmp/wheel_arm.json) rotated about the table normal through the bowl so the
    wheel faces AZ deg from the arm base direction (0 = axle points at the arm base), bowl moved DX DY
  - grasp (stage 1): jaws closing along the axle (sign S), preferred approach = straight down rotated by PHI about
    the axle (0 = from above, +-90 = from the side, fingers horizontal along the hinge axis)
  - tilt ladder (stage 2 sub-goal + its path constraints, the program's own constraints) 2.5 -> 85 deg in 2.5 deg
    rungs, each warm-started from the previous rung (the wheel turns freely in the jaws about the pinch line, i.e.
    the wrist rolls as it raises). Reach = the last rung of the CONTIGUOUS run of successes with joint jumps < 20 deg.
  - flags: the arm's links (not the fingers) inside the tilted bowl volume.
  python sweep.py AZ DX DY PHI S [--margin 3] > row.json"""
import argparse, contextlib, io, json, sys, time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
ROOT = Path.home()/'feeding'
sys.path[:0] = [str(ROOT/'src')]
from feeding import bowl_arm as BA
from feeding.rekep import wheel_tilt as WT
from feeding.rekep.constraint_generation import ConstraintGenerator
from feeding.rekep.subgoal_solver import SubgoalSolver
from feeding.rekep.utils import get_config, load_functions_from_txt, transform_keypoints

ap = argparse.ArgumentParser()
ap.add_argument('az', type=float); ap.add_argument('dx', type=float); ap.add_argument('dy', type=float)
ap.add_argument('phi', type=float); ap.add_argument('sign', type=int)
ap.add_argument('--margin', type=float, default=3.)
ap.add_argument('--src', default='/tmp/wheel_arm.json')
ap.add_argument('--q', type=float, nargs=5, default=[66.0, -24.7, -10.4, 59.3, 113.9])
ap.add_argument('--top', type=float, default=85.)
ap.add_argument('--save-q', action='store_true')
a = ap.parse_args()


def synth(W, az, dx, dy):
    n = np.array(W['table_normal']); hor = lambda v: v - (v @ n)*n
    b = np.array(W['bowl_tri']); c = np.array(W['centre_fit'])
    b2 = b + hor(np.array([dx, dy, 0.]))
    u = hor(c - b); u /= np.linalg.norm(u)
    to_arm = hor(-b2); to_arm /= np.linalg.norm(to_arm)
    want = Rotation.from_rotvec(n*np.deg2rad(az)).as_matrix() @ to_arm
    R = Rotation.from_rotvec(n*np.arctan2(np.cross(u, want) @ n, u @ want)).as_matrix()
    W2 = dict(W, bowl_tri=b2.tolist())
    for k in ('centre_tri', 'centre_fit', 'top_tri', 'top'):
        W2[k] = (R @ (np.array(W[k]) - b) + b2).tolist()
    for k in ('axle_fit', 'axle'):
        W2[k] = (R @ np.array(W[k])).tolist()
    return W2


G = dict(shift=[.0035, -.0146, .001], shift_closing=-.010, depth=.006, open_pct=60., rs_scale=.94, foot_r=.045)
W = synth(json.loads(Path(a.src).read_text()), a.az, a.dx, a.dy)
g = WT.wheel_geometry(W, G['shift'], G['rs_scale'], G['foot_r'])
jm = BA.JointMap(offsets_deg=np.array(json.loads((BA.CALIBRATION_DIR/'realsense_bowlarm.json').read_text())['bowl_arm_joint_offsets_deg']))
A = WT.make_arm(g, jm, G['depth'], G['shift_closing'], G['open_pct'], joint_margin_deg=a.margin)
config = get_config()
sub = SubgoalSolver(config['subgoal_solver'], A.arm)
t0 = time.time()
row = dict(az=a.az, dx=a.dx, dy=a.dy, phi=a.phi, sign=a.sign, margin=a.margin, facing=WT.facing_deg(g),
           bowl=np.round(g.bowl, 3).tolist(), bowl_dist=float(np.linalg.norm(g.bowl[:2])))

# ---- stage 1: grasp with the preferred approach rotated about the axle by phi
o = dict(WT.DEFAULTS, theta1=30., theta2=15.)
txt = WT.program_text(**o)
out = Path(f'/tmp/high_tilt_grasp/prog_{a.az:+.0f}_{a.dx:+.2f}_{a.dy:+.2f}_{a.phi:+.0f}_{a.sign:+d}')
out.mkdir(parents=True, exist_ok=True)
with contextlib.redirect_stdout(io.StringIO()):
    ConstraintGenerator._parse_and_save_constraints(txt, out)
held = dict(v=False)
f1 = {k: load_functions_from_txt((out/f'stage1_{k}_constraints.txt').read_text(), lambda i: 0. if held['v'] else 1.)
      for k in ('subgoal', 'path')}
kp = WT.wheel_keypoints(g, G['depth'])
down = -g.up
x_pref = Rotation.from_rotvec(g.u*np.deg2rad(a.phi)).as_matrix() @ down
A.arm.grasp_down, A.arm.grasp_close = x_pref, a.sign*g.u
q0 = np.deg2rad(a.q)
with contextlib.redirect_stdout(io.StringIO()):
    q_g, d1 = sub.solve(q0, A.jaw_open, kp, np.zeros(len(kp), bool), f1['subgoal'], f1['path'], True, g.tan, from_scratch=True)
A.arm.grasp_down = A.arm.grasp_close = None
Tg = A.kin.T_base_gripper(np.r_[q_g, A.jaw_open])
axle_err = float(np.degrees(np.arccos(np.clip(abs(Tg[:3, 2] @ g.u), -1, 1))))
appr = Tg[:3, 0]
# achieved approach angle about the axle (0 = down, + = toward +tan)
ap_t = appr - (appr @ g.u)*g.u
phi_got = float(np.degrees(np.arctan2(np.cross(down, ap_t) @ g.u, down @ ap_t)))
row['grasp'] = dict(ok=bool(d1['success']), pos_err_mm=float(np.linalg.norm(Tg[:3, 3] - kp[0])*1e3), axle_err_deg=axle_err,
                    phi_got=phi_got, clearance_mm=float(d1['min_clearance']*1e3),
                    margin_deg=WT.margins_deg(q_g, A.lim).round(1).tolist(), q=np.degrees(q_g).round(1).tolist())
grasp_ok = bool(d1['success'] and axle_err < 10 and np.linalg.norm(Tg[:3, 3] - kp[0]) < .004)

# ---- tilt ladder (stage 2 program per rung), keypoints re-tracked on the actual pinch line
z = Tg[:3, 2]*np.sign(Tg[:3, 2] @ g.u)
k0 = Tg[:3, 3].copy()
bowl_top_r = g.bowl_r - .012      # rim radius (wheel centre sits ~12 mm outside the rim)
H = .063


def links_in_bowl(q, th):
    """Arm link polyline points (excluding the fingers) inside the tilted bowl volume (a cylinder rim_r x H about the
    bowl axis, tilted about the foot hinge by th)."""
    P = BA.bowl_arm_points(A.kin_bare, np.r_[q, A.jaw_hold], np.eye(4))[:-3]
    seg = np.vstack([np.linspace(P[i], P[i+1], 12) for i in range(len(P) - 1)])
    R = WT.tilt_R(g, th)
    loc = (seg - g.foot) @ R            # R^T (p - foot): into the untilted bowl frame
    loc = loc + g.foot
    rel = loc - g.bowl_axis
    hgt = rel @ g.up - (g.bowl_axis @ g.up + g.d)   # height above the table
    hgt = loc @ g.up + g.d
    rad = np.linalg.norm(rel - (rel @ g.up)[:, None]*g.up, axis=1)
    return int(np.sum((rad < bowl_top_r - .005) & (hgt > .005) & (hgt < H - .002)))


rungs, q_prev, reach, alive, nfail = [], q_g.copy(), 0., grasp_ok, 0
thetas = np.arange(2.5, a.top + .1, 2.5)
for th in thetas:
    t = WT.program_text(**dict(o, theta1=th))
    fn = load_functions_from_txt(t.split('### stage 2 sub-goal constraints')[1].split('### stage 2 path')[0], lambda i: 0.)
    fp = load_functions_from_txt(t.split('### stage 2 path constraints')[1].split('### stage 3')[0], lambda i: 0.)
    kpt = WT.retrack(g, k0, z, th, 15.)
    with contextlib.redirect_stdout(io.StringIO()):
        q2, d = sub.solve(q_g, A.jaw_hold, kpt, WT.MOVABLE, fn, fp, False, None, initial_guess=q_prev)
        if not d['success']:
            q3, d3 = sub.solve(q_g, A.jaw_hold, kpt, WT.MOVABLE, fn, fp, False, None, from_scratch=True)
            if d3['success']:
                q2, d = q3, d3
    jump = float(np.degrees(np.abs(q2 - q_prev)).max())
    T = A.kin.T_base_gripper(np.r_[q2, A.jaw_hold])
    m = transform_keypoints(T @ np.linalg.inv(Tg), kpt, WT.MOVABLE)
    tilt, drift, twist = WT.bowl_state(g, m[0], m[1], kpt[0], kpt[1])
    inb = links_in_bowl(q2, th)
    ok = bool(d['success'] and jump < 20 and abs(tilt - th) < 2 and drift < .004)
    r = dict(th=float(th), ok=ok, solver_ok=bool(d['success']), tilt=round(tilt, 1), drift_mm=round(drift*1e3, 1),
             jump=round(jump, 1), min_margin=round(float(WT.margins_deg(q2, A.lim).min()), 1),
             jaw_turn=round(WT.jaw_turn_deg(g, Tg, T, th), 1), links_in_bowl=inb,
             clear_mm=round(float(d.get('min_clearance', 0))*1e3, 1))
    if a.save_q:
        r['q'] = np.degrees(q2).round(2).tolist()
    rungs.append(r)
    nfail = 0 if d['success'] else nfail + 1
    if nfail >= 3 or not grasp_ok:
        break
    if alive and ok and inb == 0:
        reach, q_prev = float(th), q2
    elif alive:
        alive = False
        q_prev = q2 if d['success'] else q_prev
    else:
        q_prev = q2 if d['success'] else q_prev
row.update(grasp_ok=grasp_ok, reach=reach, rungs=rungs, seconds=round(time.time() - t0, 1))
print(json.dumps(row))
