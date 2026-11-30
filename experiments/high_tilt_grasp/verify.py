"""Verify a high-tilt grasp from sweep2 with the EXACT pipeline the robot runs (planning only, no serial port):
  grasp = stage-1 sub-goal (pinch point, closing axis along the axle; approach preference = the chain's), SLSQP warm
          from the chain's grasp joints; real acceptance (axle error < 10 deg)
  hover + vertical descent = wheel_tilt.solve's ReKep hover/descent (sub-goal + PathSolver, no IK)
  tilt  = wheel_tilt.tilt_step (the closed-loop ctilt step: stage-2 program, line_tol 0, keypoints re-tracked on the
          ACTUAL pinch line; sub-goal SLSQP warm from the last goal, then PathSolver) in STEP-deg increments to TO
  python verify.py AZ DX DY SIGN Q1 Q2 Q3 Q4 Q5 [--to 85 --step 5] > verify.json"""
import argparse, contextlib, io, json, sys, time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
ROOT = Path.home()/'feeding'
sys.path[:0] = [str(ROOT/'src'), str(Path(__file__).resolve().parent)]
from feeding import bowl_arm as BA
from feeding.rekep import wheel_tilt as WT
from feeding.rekep.constraint_generation import ConstraintGenerator
from feeding.rekep.path_solver import PathSolver
from feeding.rekep.subgoal_solver import SubgoalSolver
from feeding.rekep.utils import get_config, load_functions_from_txt

ap = argparse.ArgumentParser()
ap.add_argument('az', type=float); ap.add_argument('dx', type=float); ap.add_argument('dy', type=float)
ap.add_argument('sign', type=int); ap.add_argument('q', type=float, nargs=5)
ap.add_argument('--margin', type=float, default=3.)
ap.add_argument('--to', type=float, default=85.)
ap.add_argument('--step', type=float, default=5.)
ap.add_argument('--src', default='/tmp/wheel_arm.json')
ap.add_argument('--as-is', action='store_true', help='use --src unchanged (the live bowl); az dx dy ignored')
ap.add_argument('--out', default=None, help='write a plan JSON (grip_arm --rekep-plan style keys + the tilt chain)')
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
W = json.loads(Path(a.src).read_text()) if a.as_is else synth(json.loads(Path(a.src).read_text()), a.az, a.dx, a.dy)
g = WT.wheel_geometry(W, G['shift'], G['rs_scale'], G['foot_r'])
jm = BA.JointMap(offsets_deg=np.array(json.loads((BA.CALIBRATION_DIR/'realsense_bowlarm.json').read_text())['bowl_arm_joint_offsets_deg']))
A = WT.make_arm(g, jm, G['depth'], G['shift_closing'], G['open_pct'], joint_margin_deg=a.margin)
config = get_config()
sub = SubgoalSolver(config['subgoal_solver'], A.arm)
pc = dict(config['path_solver'], minimizer_options=config['path_solver']['tracked_minimizer_options'],
          interpolate_step_rad=config['path_solver']['tracked_interpolate_step_rad'])
psol = PathSolver(pc, A.arm)
t0 = time.time()
rep = dict(az=a.az, dx=a.dx, dy=a.dy, sign=a.sign, facing=WT.facing_deg(g), bowl=np.round(g.bowl, 4).tolist())

# ---- grasp (stage 1 of the program)
txt = WT.program_text(**WT.DEFAULTS)
out = Path(f'/tmp/high_tilt_grasp/verify_{a.az:+.0f}_{a.dx:+.2f}_{a.dy:+.2f}_{a.sign:+d}')
out.mkdir(parents=True, exist_ok=True)
with contextlib.redirect_stdout(io.StringIO()):
    ConstraintGenerator._parse_and_save_constraints(txt, out)
f1 = {k: load_functions_from_txt((out/f'stage1_{k}_constraints.txt').read_text(), lambda i: 1.) for k in ('subgoal', 'path')}
kp = WT.wheel_keypoints(g, G['depth'])
q_seed = np.deg2rad(a.q)
T_seed = A.kin.T_base_gripper(np.r_[q_seed, A.jaw_open])
A.arm.grasp_down, A.arm.grasp_close = T_seed[:3, 0], a.sign*g.u
with contextlib.redirect_stdout(io.StringIO()):
    q_g, d1 = sub.solve(q_seed, A.jaw_open, kp, np.zeros(len(kp), bool), f1['subgoal'], f1['path'], True, g.tan,
                        initial_guess=q_seed)
A.arm.grasp_down = A.arm.grasp_close = None
Tg = A.kin.T_base_gripper(np.r_[q_g, A.jaw_open])
axle_err = float(np.degrees(np.arccos(np.clip(Tg[:3, 2] @ (a.sign*g.u), -1, 1))))
grasp_ok = bool(d1['success'] and axle_err < 10)
rep['grasp'] = dict(ok=grasp_ok, solver_ok=bool(d1['success']), axle_err_deg=round(axle_err, 1),
                    pos_err_mm=round(float(np.linalg.norm(Tg[:3, 3] - kp[0]))*1e3, 2),
                    approach_from_down=round(float(np.degrees(np.arccos(np.clip(Tg[:3, 0] @ -g.up, -1, 1)))), 1),
                    q=np.degrees(q_g).round(1).tolist(), margin=WT.margins_deg(q_g, A.lim).round(1).tolist())

# ---- hover + vertical descent (as wheel_tilt.solve)
p_g = Tg[:3, 3].copy(); p_h = p_g + (G['depth'] + .025)*g.up
hover_goal = [lambda ee, k: float(np.linalg.norm(ee - p_h)) - .002]
line = [lambda ee, k: float(np.linalg.norm(np.cross(ee - p_g, g.up))) - .003]
with contextlib.redirect_stdout(io.StringIO()):
    q_h, dh = sub.solve(q_g, A.jaw_open, kp, np.zeros(len(kp), bool), hover_goal, [], False, None, initial_guess=q_g)
    down, dd = psol.solve(q_h, q_g, A.jaw_open, kp, np.zeros(len(kp), bool), line, from_scratch=False)
Th = A.kin.T_base_gripper(np.r_[q_h, A.jaw_open])
dev = max(float(np.linalg.norm(np.cross(A.kin.T_base_gripper(np.r_[q, A.jaw_open])[:3, 3] - p_g, g.up))) for q in down)
rep['hover'] = dict(ok=bool(dh['success'] and dd['success'] and np.linalg.norm(Th[:3, 3] - p_h) < .003 and dev < .004),
                    pos_err_mm=round(float(np.linalg.norm(Th[:3, 3] - p_h))*1e3, 1), descent_dev_mm=round(dev*1e3, 1),
                    q=np.degrees(q_h).round(1).tolist())

# ---- tilt in closed-loop steps (no measurement noise: the measured joints = the last goal)
steps, q_from, reached = [], q_g.copy(), 0.
paths = []
if grasp_ok:
    for th in np.arange(a.step, a.to + 1e-6, a.step):
        with contextlib.redirect_stdout(io.StringIO()):
            q_s, dense, d, dp = WT.tilt_step(g, A, q_g, float(th), q_from, config=config)
        tilt, drift, twist = WT.measured_tilt(g, A, q_g, q_s)
        dense = np.asarray(dense)
        T = A.kin.T_base_gripper(np.r_[q_s, A.jaw_hold])
        dmax = max(WT.measured_tilt(g, A, q_g, q)[1] for q in dense[::3])
        ok = bool(d['success'] and abs(tilt - th) < 1.5 and drift < .004 and dmax < .006
                  )
        steps.append(dict(th=float(th), ok=ok, subgoal_ok=bool(d['success']), path_ok=bool(dp['success']),
                          tilt=round(tilt, 1), drift_mm=round(drift*1e3, 1), path_drift_max_mm=round(dmax*1e3, 1),
                          twist=round(twist, 1), jaw_turn=round(WT.jaw_turn_deg(g, Tg, T, th), 1),
                          joint_move_deg=round(float(np.degrees(np.abs(q_s - q_from)).max()), 1),
                          min_margin=round(float(WT.margins_deg(np.vstack([q_s, dense]), A.lim).min()), 1),
                          pinch_height_mm=round(g.h(T[:3, 3])*1e3), q=np.degrees(q_s).round(1).tolist()))
        if not ok:
            break
        reached, q_from = float(th), q_s
        paths.append(dense.tolist())
rep.update(reached=reached, steps=steps, seconds=round(time.time() - t0, 1))
if a.out:
    Path(a.out).write_text(json.dumps(dict(rep, q_grasp=q_g.tolist(), q_hover=q_h.tolist(), path_down=np.asarray(down).tolist(),
                                           tilt_paths=paths, keypoints=WT.retrack(g, Tg[:3, 3], Tg[:3, 2]*np.sign(Tg[:3, 2] @ g.u)).tolist(),
                                           wheel=W, geom=G, jaw_open=A.jaw_open, jaw_hold=A.jaw_hold, tcp=A.tcp.tolist())))
print(json.dumps(rep))
