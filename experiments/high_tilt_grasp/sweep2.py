"""Highest reachable bowl tilt per bowl placement, over ALL arm configurations (branches). PLANNING ONLY, no serial port.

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
ap.add_argument('--jump', type=float, default=15.)
ap.add_argument('--src', default='/tmp/wheel_arm.json')
ap.add_argument('--line-tol', type=float, default=.010, help='m at keypoint 1 (10 cm along the line): ~6 deg of pinch-line slack, as the real grasp re-tracks the line it got')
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
thetas = np.arange(0., a.top + 1e-6, a.step)
for sgn in (1, -1):
    z_r = T_ref[:3, 2]*sgn
    kp_ref = None
    rungs, rej = [], []          # per rung: list of (q, info)
    prev = []
    for th in thetas:
        t = WT.program_text(**dict(WT.DEFAULTS, theta1=max(th, 1e-3), line_tol=a.line_tol))
        fn = load_functions_from_txt(t.split('### stage 2 sub-goal constraints')[1].split('### stage 2 path')[0], lambda i: 0.)
        fp = load_functions_from_txt(t.split('### stage 2 path constraints')[1].split('### stage 3')[0], lambda i: 0.)
        kp = WT.retrack(g, k_ideal[0], g.u, th, 15.)
        # movable keypoints 0, 1 = the gripper's OWN pinch line (TCP, TCP - 10 cm * sgn*z) whatever the reference
        kp[0] = T_ref[:3, 3]; kp[1] = T_ref[:3, 3] - WT.LINE*z_r
        seeds = [q for q, _ in prev] + [lo + (hi - lo)*rng.random(5) for _ in range(a.seeds)]
        sols, nrej = [], dict(solver=0, in_bowl=0)
        for s in seeds:
            with contextlib.redirect_stdout(io.StringIO()):
                q, d = sub.solve(q_ref, A.jaw_hold, kp, WT.MOVABLE, fn, fp, False, None, initial_guess=s)
            if not d['success']:
                nrej['solver'] += 1
                continue
            if any(np.abs(q - p).max() < np.deg2rad(3) for p, _ in sols):
                continue
            if links_in_bowl(q, th):
                nrej['in_bowl'] += 1
                continue
            sols.append((q, dict(node_info(q, th, sgn), min_margin=round(float(WT.margins_deg(q, A.lim).min()), 1),
                                 clear_mm=round(float(d['min_clearance'])*1e3, 1))))
        rungs.append(sols)
        rej.append(nrej)
        prev = sols
    # longest chain from rung 0 (DP): best[i][j] = (reach index, back pointer)
    J = np.deg2rad(a.jump)
    reach = [[0 if i == 0 else -1 for _ in r] for i, r in enumerate(rungs)]
    back = [[None for _ in r] for r in rungs]
    for i in range(1, len(rungs)):
        for j, (q, _) in enumerate(rungs[i]):
            for k, (p, _) in enumerate(rungs[i - 1]):
                if reach[i - 1][k] >= 0 and np.abs(q - p).max() < J:
                    reach[i][j] = i; back[i][j] = k
                    break
    best_i, best_j = -1, None
    for i in range(len(rungs)):
        for j in range(len(rungs[i])):
            if reach[i][j] >= 0 and i > best_i:
                best_i, best_j = i, j
    res = dict(n_solutions=[len(r) for r in rungs], rejected=rej[:4], max_tilt=float(thetas[best_i]) if best_i >= 0 else None)
    if best_i >= 0:
        chain, i, j = [], best_i, best_j
        while j is not None:
            chain.append((i, j)); j = back[i][j]; i -= 1
        chain = chain[::-1]
        C = [dict(th=float(thetas[i]), q=np.degrees(rungs[i][j][0]).round(1).tolist(), **rungs[i][j][1]) for i, j in chain]
        res['grasp'] = C[0]
        res['checkpoints'] = [c for c in C if c['th'] in (0., 15., 30., 45., 60., 75.) or c is C[-1]]
        res['chain_min_margin'] = min(c['min_margin'] for c in C)
        res['chain_max_jump_deg'] = float(max((np.abs(np.array(C[k]['q']) - np.array(C[k-1]['q'])).max() for k in range(1, len(C))), default=0))
        res['wrist_roll_travel_deg'] = float(C[-1]['q'][4] - C[0]['q'][4])
        if a.save_chain:
            res['chain'] = C
        # how many distinct grasp (tilt-0) configurations exist, and each one's own longest chain
        per_grasp = {}
        for j0 in range(len(rungs[0])):
            ok = {j0}
            last = 0
            for i in range(1, len(rungs)):
                nxt = {j for j, (q, _) in enumerate(rungs[i]) if any(np.abs(q - rungs[i-1][k][0]).max() < J for k in ok)}
                if not nxt:
                    break
                ok, last = nxt, i
            per_grasp[j0] = dict(max_tilt=float(thetas[last]), q=np.degrees(rungs[0][j0][0]).round(1).tolist(), **rungs[0][j0][1])
        res['grasps'] = sorted(per_grasp.values(), key=lambda r: -r['max_tilt'])
    out['signs'][str(sgn)] = res
out['max_tilt'] = max((r['max_tilt'] or 0) for r in out['signs'].values())
out['seconds'] = round(time.time() - t0, 1)
print(json.dumps(out))
