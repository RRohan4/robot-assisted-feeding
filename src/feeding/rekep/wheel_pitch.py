"""ReKep task for the BOWL arm: SIDE grip of the wheel (as wheel_side.py), then tilt the bowl with its low side in a
CHOSEN direction by pivoting it on that side's foot. Rohan, Nov 29: pitch the wrist (the joint next to the wrist roll)
instead of rolling, so the beans pool in a line running radially out from the spoon-arm base, and one outward drag of
the spoon runs along the whole pool. wheel_side.py (roll about the hinge axis, low side opposite the wheel) is left as
it was.

Why the wrist flex does it: in the side grip the claw comes in level along the rim tangent at the wheel, so the
wrist-flex axis lies along the wheel's axle, which points at the bowl centre. Turning about it tilts the bowl about a
line through the bowl, so the low side is a quarter turn round the rim from the wheel (along the tangent), not
opposite it. For a low side along direction d, the wheel has to sit where the rim tangent is along d, a quarter turn
from d; which of the two places, and which way the wrist turns, is what the placement search (placement()) decides.

The program does not name a joint: it states the bowl's pose (tilt angle, low-side direction, no roll about that
direction, the low foot stays where it is on the table) and the unchanged SubgoalSolver / PathSolver pick the joints
(joint-space optimisation, forward kinematics only, no IK). tilt_chain reports how much of the motion was the wrist
flex.

Keypoints (bowl arm's base frame):
  0  pinch point (the TCP where it grasped)                                                  [bowl: moves once grasped]
  1  rim-top centre (the bowl's axis, top)                                                   [bowl]
  2  the low-side foot: the bowl's bottom edge in direction d                                [bowl]
  3  the bowl's axis on the table (bottom centre)                                            [bowl]
  4  keypoint 3 + 5 cm along h = up x d (the hinge direction)                                [bowl]
  5  FIXED: keypoint 2 where it starts (the foot the bowl pivots on)
  6  FIXED: keypoint 5 + 10 cm along the table normal (5 -> 6 names "up")
  7  FIXED: keypoint 8 + 10 cm along d (8 -> 7 names the low-side direction)
  8  FIXED: keypoint 3 where it starts
  9  finger keypoint: 5 cm back from the TCP along the fingers                               [gripper: always moves]
  10 jaw keypoint: 5 cm from the TCP along the closing axis                                  [gripper: always moves]
"""
import json
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import wheel_side as WS
from . import wheel_tilt as WT
from .constraint_generation import ConstraintGenerator
from .utils import get_config, interpolate_path, load_functions_from_txt, transform_keypoints

PROGRAM = '''\
# The task "with the wheel already pinched from the side, tilt the bowl {theta:.0f} deg with its low side along 8 -> 7,
# pivoting on that side's foot" has 1 stage (the grasp is wheel_side.py's stage 1):
# 2. the bowl's axis (3 -> 1) leans {theta:.0f} deg toward the low side (8 -> 7), with no roll about that direction
#    and no turn on the table (the hinge 3 -> 4 keeps its direction), while the low foot (2) stays where it was on the table (5)
num_stages = 2

### stage 1 sub-goal constraints
# wheel_side.py stage 1 (side grasp of the wheel)

### stage 1 path constraints
# none for a grasping stage

### stage 2 sub-goal constraints
def stage2_subgoal_constraint1(end_effector, keypoints):
    """Tilt {theta:.1f} deg toward the low side: the axis (3 -> 1, {axis_len:.3f} m) leans {lean:.5f} m along 8 -> 7."""
    d = (keypoints[7] - keypoints[8])/np.linalg.norm(keypoints[7] - keypoints[8])
    return abs((keypoints[1] - keypoints[3]) @ d - {lean:.5f}) - {tilt_band:.5f}

def stage2_subgoal_constraint2(end_effector, keypoints):
    """No roll, no turn on the table: the hinge (3 -> 4) still points along up x (8 -> 7), level and square to the low side."""
    up = (keypoints[6] - keypoints[5])/np.linalg.norm(keypoints[6] - keypoints[5])
    d = (keypoints[7] - keypoints[8])/np.linalg.norm(keypoints[7] - keypoints[8])
    return np.linalg.norm(keypoints[4] - keypoints[3] - {h_arm}*np.cross(up, d)) - {roll_tol}

def stage2_subgoal_constraint3(end_effector, keypoints):
    """The low side exactly along 8 -> 7: the axis (3 -> 1) leans no more than {side_lean:.4f} m sideways (along the hinge).
    Scaled x{side_gain:.0f} so the solvers' 3 mm acceptance does not let it go: a small roll turns the low side a lot at small tilts."""
    up = (keypoints[6] - keypoints[5])/np.linalg.norm(keypoints[6] - keypoints[5])
    d = (keypoints[7] - keypoints[8])/np.linalg.norm(keypoints[7] - keypoints[8])
    return {side_gain:.1f}*(abs((keypoints[1] - keypoints[3]) @ np.cross(up, d)) - {side_lean:.5f})

### stage 2 path constraints
def stage2_path_constraint1(end_effector, keypoints):
    """Keep the wheel grasped."""
    return get_grasping_cost_by_keypoint_idx(0)

def stage2_path_constraint2(end_effector, keypoints):
    """Pivot on the low foot: it stays where it was on the table (5), neither lifted, pushed in nor slid."""
    return np.linalg.norm(keypoints[2] - keypoints[5]) - {foot_tol}

def stage2_path_constraint3(end_effector, keypoints):
    """No roll or turn on the way: the hinge (3 -> 4) keeps pointing along up x (8 -> 7)."""
    up = (keypoints[6] - keypoints[5])/np.linalg.norm(keypoints[6] - keypoints[5])
    d = (keypoints[7] - keypoints[8])/np.linalg.norm(keypoints[7] - keypoints[8])
    return np.linalg.norm(keypoints[4] - keypoints[3] - {h_arm}*np.cross(up, d)) - {roll_tol}

grasp_keypoints = [0, -1]
release_keypoints = [-1, -1]
'''

DEFAULTS = dict(theta=30., tilt_tol_deg=.5, roll_tol=.004, foot_tol=.005, dir_tol_deg=4., side_gain=6.)
# roll / turn 4 + 3 mm over 5 cm = 8 deg, foot 5 + 3 mm: the bowl is free on the table and the wheel turns in the pads; no
# tighter than the real errors (Rohan). The table is the perception server's plane (g.up, g.d).
H_ARM, AXIS_H = .05, .065                 # hinge-point lever; bowl height (rim top over the table, ruler 65 mm)
FOOT_R = .045                             # bowl foot ring radius (wheel_tilt.wheel_geometry default)
MOV = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1], bool)
JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll')


def program_text(**opts):
    o = dict(DEFAULTS, **opts)
    r = np.deg2rad(o['theta'])
    band = max(AXIS_H*(np.sin(r + np.deg2rad(o['tilt_tol_deg'])) - np.sin(r)) - .003, -.0029)
    side = max(AXIS_H*np.sin(r)*np.tan(np.deg2rad(o['dir_tol_deg'])), .0005)    # sideways lean allowed: dir_tol_deg of the lean
    return PROGRAM.format(lean=AXIS_H*np.sin(r), axis_len=AXIS_H, tilt_band=band, h_arm=H_ARM, side_lean=side, **o)


def _fns(text):
    sub = text.split('### stage 2 sub-goal constraints')[1].split('### stage 2 path')[0]
    path = text.split('### stage 2 path constraints')[1].split('grasp_keypoints')[0]
    return load_functions_from_txt(sub, lambda i: 0.), load_functions_from_txt(path, lambda i: 0.)


def low_dir(g, d):
    """d (any 3-vector, bowl-arm frame) made horizontal on the table plane and unit."""
    d = np.asarray(d, float)
    d = d - (d @ g.up)*g.up
    return d/np.linalg.norm(d)


def keypoints(g, d, T_grasp):
    """The 11 keypoints with the low side along d (unit, horizontal), the bowl as located, the TCP pose T_grasp."""
    d = low_dir(g, d)
    h = np.cross(g.up, d)
    bot = g.bowl_axis - g.h(g.bowl_axis)*g.up                # the bowl's axis on the table
    foot = bot + FOOT_R*d
    T = np.asarray(T_grasp)
    return np.array([T[:3, 3], bot + AXIS_H*g.up, foot, bot, bot + H_ARM*h, foot, foot + .10*g.up, bot + .10*d, bot,
                     T[:3, 3] - WS.ARM*T[:3, 0], T[:3, 3] + WS.ARM*T[:3, 2]])


def carried(A, kp0, q_grasp, q, jaw=None):
    jaw = A.jaw_hold if jaw is None else jaw
    T = A.kin.T_base_gripper(np.r_[np.asarray(q, float)[:5], jaw])
    Tg = A.kin.T_base_gripper(np.r_[np.asarray(q_grasp, float)[:5], jaw])
    return transform_keypoints(T @ np.linalg.inv(Tg), kp0, MOV)


def bowl_state(g, kp0, kp):
    """tilt deg (axis vs the table normal), lean direction error deg (axis lean vs d), roll deg (hinge point vs level),
    foot moved mm (low foot vs where it started), pinch rise mm."""
    a = kp[1] - kp[3]
    d = (kp0[7] - kp0[8])/.10
    lean = a - (a @ g.up)*g.up
    tilt = float(np.degrees(np.arccos(np.clip(a @ g.up/np.linalg.norm(a), -1, 1))))
    derr = float(np.degrees(np.arctan2(np.cross(d, lean) @ g.up, lean @ d))) if np.linalg.norm(lean) > 1e-4 else 0.
    return dict(tilt=tilt, dir_err=derr, roll=float(np.degrees(np.arcsin(np.clip((kp[4] - kp[3]) @ g.up/H_ARM, -1, 1)))),
                foot_mm=float(np.linalg.norm(kp[2] - kp0[5])*1e3), rise_mm=float((kp[0] - kp0[0]) @ g.up*1e3))


def tilt_step(g, A, kp0, q_grasp, theta_cmd, q_from, config=None, opts=None):
    """One closed-loop step (re-solved from the measured joints q_from on the robot): sub-goal for tilt theta_cmd
    (SLSQP warm from q_from, dual annealing from scratch when that fails), then the path q_from -> sub-goal."""
    config = config or get_config()
    sub, psol = WS._solvers(A, config)
    fs, fp = _fns(program_text(**dict(opts or {}, theta=theta_cmd)))
    q_grasp, q_from = np.asarray(q_grasp, float)[:5], np.asarray(q_from, float)[:5]
    q_s, dd = sub.solve(q_grasp, A.jaw_hold, kp0, MOV, fs, fp, False, None, initial_guess=q_from)
    if not dd['success']:
        q2, d2 = sub.solve(q_grasp, A.jaw_hold, kp0, MOV, fs, fp, False, None, from_scratch=True)
        if d2['success'] or d2['total_cost'] < dd['total_cost']:
            q_s, dd = q2, d2
    dense, dp = psol.solve(q_from, q_s, A.jaw_hold, carried(A, kp0, q_grasp, q_from), MOV, fp, from_scratch=False)
    dense = interpolate_path(np.vstack([q_from, dense]), config['path_solver']['interpolate_step_rad'])
    return q_s, dense, dd, dp


def tilt_chain(g, A, kp0, q_grasp, thetas, config=None, opts=None, verbose=print):
    """Run the tilt through the angles `thetas` in order (e.g. up to the pool angle in 5 deg steps, then down to the
    scoop angle), each step from the last goal. Returns (steps, ok)."""
    steps, q_from, ok = [], np.asarray(q_grasp, float)[:5], True
    for th in thetas:
        q_s, dense, dd, dp = tilt_step(g, A, kp0, q_grasp, float(th), q_from, config, opts)
        s = bowl_state(g, kp0, carried(A, kp0, q_grasp, q_s))
        st = [bowl_state(g, kp0, carried(A, kp0, q_grasp, q)) for q in dense]
        clr = min(float(np.min(A.kin.clearances(np.r_[q, A.jaw_hold]))) for q in dense)
        mv = np.degrees(q_s - q_from)
        good = bool(dd['success'] and dp['success'] and abs(s['tilt'] - th) < 1.5 and clr >= 0)
        steps.append(dict(theta=float(th), ok=good, q=q_s, path=dense, state=s, clearance=clr,
                          worst_foot_mm=max(x['foot_mm'] for x in st), worst_roll=max(abs(x['roll']) for x in st),
                          move_deg=mv, margin_deg=WT.margins_deg(np.vstack([q_s, dense]), A.lim)))
        verbose(f'[pitch] tilt {th:4.1f}: {"OK " if good else "FAIL"} tilt {s["tilt"]:.1f}, low side {s["dir_err"]:+.1f} deg off, '
                f'roll {s["roll"]:+.1f}, foot moved {s["foot_mm"]:.1f} mm (path worst {steps[-1]["worst_foot_mm"]:.1f}), pinch '
                f'{s["rise_mm"]:+.0f} mm; joints moved {np.round(mv, 1).tolist()} deg; clearance {clr*1e3:.0f} mm, margin '
                f'{steps[-1]["margin_deg"].min():.1f} deg')
        if not good:
            ok = False
            break
        q_from = q_s
    return steps, ok


def wrist_share(steps, q_grasp):
    """How much of the tilt was the wrist flex: |wrist flex change| / sum |joint changes| from the grasp to the top."""
    if not steps:
        return 0., np.zeros(5)
    top = max(steps, key=lambda s: s['theta'])
    dq = np.abs(np.degrees(top['q'] - np.asarray(q_grasp, float)[:5]))
    return float(dq[3]/max(dq.sum(), 1e-9)), dq


def plan(g, A, q_now, d, pool=45., scoop=15., step=5., raise_=.005, back=.065, config=None, opts=None, side_opts=None,
         out=None, verbose=print, signs=(1, -1)):
    """wheel_side's hover -> approach -> grasp, then the pitch tilt up to `pool` deg in `step` steps and back down to
    `scoop`, low side along d (bowl-arm frame). Tries both closing signs; returns the best candidate dict."""
    t0 = time.time()
    config = config or get_config()
    out = Path(out) if out else Path(tempfile.mkdtemp(prefix='wheel_pitch_'))
    out.mkdir(parents=True, exist_ok=True)
    text = program_text(**dict(opts or {}, theta=pool))
    (out/'output_raw.txt').write_text(text)
    ConstraintGenerator._parse_and_save_constraints(text, out)
    thetas = list(np.arange(step, pool + 1e-6, step)) + ([scoop] if scoop < pool else [])
    best = None
    for c in WS.solve_grasp(g, A, q_now, raise_, back, config, side_opts, signs=signs, verbose=verbose):
        kp0 = keypoints(g, d, c['T_grasp'])
        steps, ok = tilt_chain(g, A, kp0, c['q_grasp'], thetas, config, opts, verbose)
        reached = max([s['theta'] for s in steps if s['ok']], default=0.)
        share, dq = wrist_share([s for s in steps if s['ok']], c['q_grasp'])
        c.update(keypoints_pitch=kp0, steps=steps, tilt_ok=ok, reached=reached, wrist_share=share, joint_change_deg=dq,
                 ok_all=bool(c['ok'] and ok))
        key = (not c['ok_all'], not c['ok'], -reached)
        if best is None or key < best[0]:
            best = (key, c)
        if c['ok_all']:
            break
    c = best[1]
    c.update(pool=pool, scoop=scoop, d=low_dir(g, d), program_dir=str(out), seconds=time.time() - t0)
    return c


# ------------------------------------------------------------------------------------------------ placement
def spoon_to_arm():
    """4x4 bowl-arm base <- spoon-arm base (inverse of bowl_arm_base.json's T_spoonbase_bowlbase)."""
    from .. import bowl_arm as BA
    return np.linalg.inv(BA.load_base()['T'])


def placed(g0, bowl_xy_spoon, wheel_bearing_deg, T_arm_spoon=None):
    """The wheel geometry g0 (as located today, bowl-arm frame) moved rigidly on the table so that the bowl's axis is
    at bowl_xy_spoon (spoon-arm frame, m) and the wheel sits at wheel_bearing_deg round the rim (spoon-arm frame,
    0 = on the far side, + = counter-clockwise seen from above, i.e. 90 = on the left seen from the spoon arm)."""
    from scipy.spatial.transform import Rotation
    T = spoon_to_arm() if T_arm_spoon is None else T_arm_spoon
    up = g0.up
    on_table = lambda p: p - (p @ up + g0.d)*up
    hor = lambda v: (v - (v @ up)*up)/np.linalg.norm(v - (v @ up)*up)
    xy = np.asarray(bowl_xy_spoon, float)
    b_new = on_table((T @ np.r_[xy, 0., 1.])[:3])
    rad = (T[:3, :3] @ np.r_[xy/np.linalg.norm(xy), 0.])       # spoon-frame radial at the bowl, in the arm frame
    rad = hor(rad)
    w = np.deg2rad(wheel_bearing_deg)
    left = np.cross(up, rad)
    u_new = np.cos(w)*rad + np.sin(w)*left                       # bowl centre -> wheel, horizontal
    b_old = on_table(g0.bowl_axis)
    ang = np.arctan2(np.cross(g0.u, u_new) @ up, g0.u @ u_new)
    R = Rotation.from_rotvec(up*ang).as_matrix()
    mv = lambda p: b_new + R @ (np.asarray(p, float) - b_old)
    g = SimpleNamespace(**vars(g0))
    for k in ('top', 'cen', 'bowl', 'bowl_axis', 'foot'):
        setattr(g, k, mv(getattr(g0, k)))
    g.u = R @ g0.u
    g.tan = np.cross(up, g.u)
    g.h = g0.h
    return g


def target_dir(bowl_xy_spoon, az_rel_deg, T_arm_spoon=None):
    """The low-side direction az_rel_deg from the radial line at the bowl (the few-bean sim's convention: 0 = far
    side, + = left seen from the spoon arm), as a bowl-arm-frame vector."""
    T = spoon_to_arm() if T_arm_spoon is None else T_arm_spoon
    xy = np.asarray(bowl_xy_spoon, float)
    b = np.arctan2(xy[1], xy[0]) + np.deg2rad(az_rel_deg)
    return T[:3, :3] @ np.array([np.cos(b), np.sin(b), 0.])


def load_g0(wheel_json, model_up_mm=0., rs_scale=.94):
    W = json.loads(Path(wheel_json).read_text())
    if model_up_mm:
        n = np.array(W['table_normal'])
        for k in ('centre_tri', 'centre_fit', 'top_tri', 'top', 'bowl_tri'):
            W[k] = (np.array(W[k]) + model_up_mm/1e3*n).tolist()
    return WT.wheel_geometry(W, (0, 0, 0), rs_scale, FOOT_R)
