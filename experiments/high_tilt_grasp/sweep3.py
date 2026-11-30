"""sweep3: like sweep2, but EXACT after the grasp (what grip_arm ctilt / wheel_tilt.tilt_step does). PLANNING ONLY.
Grasps: tilt-0 sub-goal with the pinch line within --line-tol of the axle (the real grasp accepts <10 deg), from
random seeds, deduplicated. Then PER GRASP: keypoints re-tracked on the ACTUAL pinch line, tilt rungs with the exact
stage-2 program (line_tol 0), seeds = the previous rung's nodes + 3 random, longest chain with joint jumps < --jump.
(sweep2 kept the line slack at every rung, which let the axle twist ~6 deg in the jaws per rung: too optimistic.)
Original sweep2 notes:

The wheel turns freely in the jaws about the pinch line, so what the tilt program constrains is the pinch point (k0)
and the pinch line (k0 -> k1, along the axle): 5 numbers for a 5-joint arm, i.e. a few discrete arm configurations
per tilt. The grasp orientation (approach angle) is whatever the chosen branch has at tilt 0.

Per placement (wheel facing AZ, bowl shift DX DY) and closing sign S:
  for each tilt rung th = 0, 2.5, ... TOP: the stage-2 sub-goal program of wheel_tilt (pinch point and line at their
  places rotated th about the foot hinge, plus the stage's path constraints), solved by SubgoalSolver's SLSQP from
  N random seeds + every solution of the previous rung (continuation); solutions deduplicated
  -> graph: rung-to-rung edges when no joint moves more than JUMP deg -> the longest chain from tilt 0 = max tilt,
  with its grasp (tilt-0) configuration. Arm links (not fingers) inside the tilted bowl volume disqualify a node.
Weights init_pose and reset_reg are zeroed so the seeds are not pulled toward one pose.
  python sweep2.py AZ DX DY [--seeds 10] [--top 85] > row.json"""
import argparse, contextlib, copy, io, json, sys, time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
ROOT = Path.home()/'feeding'
sys.path[:0] = [str(ROOT/'src')]
from feeding import bowl_arm as BA
from feeding.rekep import wheel_tilt as WT
from feeding.rekep.subgoal_solver import SubgoalSolver
from feeding.rekep.utils import get_config, load_functions_from_txt, transform_keypoints

ap = argparse.ArgumentParser()
ap.add_argument('az', type=float); ap.add_argument('dx', type=float); ap.add_argument('dy', type=float)
ap.add_argument('--margin', type=float, default=3.)
ap.add_argument('--seeds', type=int, default=10)
ap.add_argument('--top', type=float, default=85.)
ap.add_argument('--step', type=float, default=2.5)
ap.add_argument('--jump', type=float, default=45.)
ap.add_argument('--src', default='/tmp/wheel_arm.json')
ap.add_argument('--line-tol', type=float, default=.017, help='m at keypoint 1 (10 cm along the line): ~6 deg of pinch-line slack, as the real grasp re-tracks the line it got')
ap.add_argument('--roll-lim', type=float, nargs=2, default=None, help='what-if: wrist roll range (model deg) instead of the calibrated one')
ap.add_argument('--save-chain', action='store_true', help='include every chain configuration in the row')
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
if a.roll_lim:
    A.lim[4] = np.deg2rad(a.roll_lim)
    A.plan_lim[4] = A.lim[4] + np.deg2rad(a.margin)*np.array([1., -1.])
    A.kin.joint_limits_rad[4] = A.plan_lim[4]
cfg = copy.deepcopy(get_config()['subgoal_solver'])
cfg['weights'].update(init_pose=0., reset_reg=0.)
sub = SubgoalSolver(cfg, A.arm)
rng = np.random.default_rng(0)
lo, hi = A.plan_lim[:5, 0], A.plan_lim[:5, 1]
t0 = time.time()
k_ideal = WT.wheel_keypoints(g, G['depth'])
bowl_top_r = g.bowl_r - .012
H = .063
q_ref = A.lim[:5].mean(1)
T_ref = A.kin.T_base_gripper(np.r_[q_ref, A.jaw_hold])


def links_in_bowl(q, th):
    P = BA.bowl_arm_points(A.kin_bare, np.r_[q, A.jaw_hold], np.eye(4))[:-3]
    seg = np.vstack([np.linspace(P[i], P[i+1], 12) for i in range(len(P) - 1)])
    loc = (seg - g.foot) @ WT.tilt_R(g, th) + g.foot
    rel = loc - g.bowl_axis
    hgt = loc @ g.up + g.d
    rad = np.linalg.norm(rel - (rel @ g.up)[:, None]*g.up, axis=1)
    return int(np.sum((rad < bowl_top_r - .005) & (hgt > .005) & (hgt < H - .002)))


def node_info(q, th, sgn, Tg=None):
    T = A.kin.T_base_gripper(np.r_[q, A.jaw_hold])
    x = T[:3, 0]
    u_t = WT.tilt_R(g, th) @ g.u
    xt = x - (x @ u_t)*u_t
    down = WT.tilt_R(g, th) @ -g.up          # 'down' carried with the bowl
    phi = float(np.degrees(np.arctan2(np.cross(down, xt) @ u_t, down @ xt)))
    return dict(phi_bowl=round(phi, 1),                       # approach about the pinch line, rel. to bowl-down
                approach_from_down=round(float(np.degrees(np.arccos(np.clip(x @ -g.up, -1, 1)))), 1))



out = dict(az=a.az, dx=a.dx, dy=a.dy, facing=WT.facing_deg(g), bowl=np.round(g.bowl, 3).tolist(),
           bowl_dist=float(np.linalg.norm(g.bowl[:2])), margin=a.margin, signs={})
thetas = np.arange(a.step, a.top + 1e-6, a.step)
progs = {}
def prog(th, line_tol):
    key = (round(th, 3), line_tol)
    if key not in progs:
        t = WT.program_text(**dict(WT.DEFAULTS, theta1=max(th, 1e-3), line_tol=line_tol))
        progs[key] = (load_functions_from_txt(t.split('### stage 2 sub-goal constraints')[1].split('### stage 2 path')[0], lambda i: 0.),
                      load_functions_from_txt(t.split('### stage 2 path constraints')[1].split('### stage 3')[0], lambda i: 0.))
    return progs[key]
J = np.deg2rad(a.jump)
for sgn in (1, -1):
    # ---- grasps
    z_r = T_ref[:3, 2]*sgn
    fn, fp = prog(0., a.line_tol)
    kp = WT.retrack(g, k_ideal[0], g.u, 0., 15.)
    kp[0] = T_ref[:3, 3]; kp[1] = T_ref[:3, 3] - WT.LINE*z_r
    grasps = []
    for s in [lo + (hi - lo)*rng.random(5) for _ in range(2*a.seeds)]:
        with contextlib.redirect_stdout(io.StringIO()):
            q, d = sub.solve(q_ref, A.jaw_hold, kp, WT.MOVABLE, fn, fp, False, None, initial_guess=s)
        if d['success'] and not links_in_bowl(q, 0.) and not any(np.abs(q - p).max() < np.deg2rad(8) for p in grasps):
            grasps.append(q)
    res = []
    for q_g in grasps:
        Tg = A.kin.T_base_gripper(np.r_[q_g, A.jaw_hold])
        z = Tg[:3, 2]*np.sign(Tg[:3, 2] @ g.u)
        axle_err = float(np.degrees(np.arccos(np.clip(z @ g.u, -1, 1))))
        nodes, reach, chain_end = [q_g], 0., [q_g]
        hist = {0.: [q_g]}
        back = {}
        for th in thetas:
            fn, fp = prog(th, 0.)
            kpt = WT.retrack(g, Tg[:3, 3], z, th, 15.)
            seeds = list(nodes) + [lo + (hi - lo)*rng.random(5) for _ in range(3)]
            new = []
            for s in seeds:
                with contextlib.redirect_stdout(io.StringIO()):
                    q, d = sub.solve(q_g, A.jaw_hold, kpt, WT.MOVABLE, fn, fp, False, None, initial_guess=s)
                if not d['success'] or links_in_bowl(q, th):
                    continue
                par = [p for p in nodes if np.abs(q - p).max() < J]
                if not par or any(np.abs(q - p).max() < np.deg2rad(3) for p in new):
                    continue
                new.append(q); back[(round(th, 2), len(new) - 1)] = par[0]
            if not new:
                break
            nodes, reach = new, float(th)
        Tf = A.kin.T_base_gripper(np.r_[nodes[0], A.jaw_hold]) if reach > 0 else Tg
        res.append(dict(max_tilt=reach, axle_err_deg=round(axle_err, 1),
                        approach_from_down=round(float(np.degrees(np.arccos(np.clip(Tg[:3, 0] @ -g.up, -1, 1)))), 1),
                        q=np.degrees(q_g).round(1).tolist(), q_end=np.degrees(nodes[0]).round(1).tolist(),
                        grasp_min_margin=round(float(WT.margins_deg(q_g, A.lim).min()), 1),
                        roll_travel=round(float(np.degrees(nodes[0][4] - q_g[4])), 1),
                        jaw_turn_end=round(WT.jaw_turn_deg(g, Tg, Tf, reach), 1)))
    res.sort(key=lambda r: -r['max_tilt'])
    out['signs'][str(sgn)] = dict(n_grasps=len(grasps), grasps=res, max_tilt=res[0]['max_tilt'] if res else None)
out['max_tilt'] = max((r['max_tilt'] or 0) for r in out['signs'].values())
out['seconds'] = round(time.time() - t0, 1)
print(json.dumps(out))
