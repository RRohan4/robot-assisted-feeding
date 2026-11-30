"""ReKep task for the BOWL arm: pinch the wheel glued to the bowl rim (jaws closing along the wheel's axle, one finger
on each wheel face, high on the tyre) and tilt the bowl about its far foot: to theta1 (30 deg), then back to theta2
(15 deg). Planning only: nothing here opens a serial port.

Same contract as bowl_tilt.py / constraint_generation.py: a ReKep program text (per-stage sub-goal and path constraint
functions of (end_effector, keypoints), cost <= 0 = satisfied) parsed with ConstraintGenerator._parse_and_save_constraints
/ utils.load_functions_from_txt and solved with the unchanged SubgoalSolver and PathSolver. Everything is in the
bowl arm's OWN base frame (two-camera calibration; the wheel geometry from the perception server's /wheel,
/tmp/wheel_arm.json), with the geometry conventions of scripts/scratch_wheel/grip_arm.py.

Keypoints:
  0  pinch point: on the tyre's mid-plane, depth/2 below the tyre top (the middle of the finger-pad contact)   [grasped]
  1  keypoint 0 + 10 cm along the axle (inward, toward the bowl centre). 0 and 1 span the pinch line: the wheel can turn in the pinch only
     about that line, so points ON it move rigidly with the gripper; nothing else does                          [grasped]
  2  FIXED: the pivot foot, the bowl's foot edge on the table on the side opposite the wheel
  3, 4  FIXED: keypoints 0 and 1 rotated by theta1 about the hinge (2 -> 7), wheel side up
  5, 6  FIXED: the same for theta2
  7  FIXED: keypoint 2 + 5 cm along the hinge axis (horizontal, perpendicular to the axle), so the program can name
     the axis
Stages: 1 grasp (end-effector = TCP between the finger pads at keypoint 0; grasp cost: approach down, closing axis =
gripper z along the axle), 2 tilt to theta1, 3 tilt to theta2. Tilt path constraints: grasp held; keypoints 0 and 1
keep their distance to the foot (2) and their offset along the hinge axis, i.e. the pinch line only rotates about
the hinge through the foot (the foot neither slides nor lifts, no sideways drag).
"""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from .constraint_generation import ConstraintGenerator
from .path_solver import PathSolver
from .subgoal_solver import SubgoalSolver
from .utils import get_config, interpolate_path, load_functions_from_txt, transform_keypoints

PROGRAM = '''\
# The task "pinch the wheel on the bowl rim and tilt the bowl to {theta1:.0f} deg, then back to {theta2:.0f} deg"
# has 3 stages:
# 1. grasp the wheel at its pinch point (keypoint 0), jaws closing along the axle (0 -> 1)
# 2. tilt: the pinch line (0, 1) goes to its place rotated by {theta1:.0f} deg about the hinge through the foot (3, 4),
#    rotating about the foot (2) all the way
# 3. lower to {theta2:.0f} deg (5, 6), the same way
num_stages = 3

### stage 1 sub-goal constraints
def stage1_subgoal_constraint1(end_effector, keypoints):
    """Align the end-effector with the pinch point (keypoint 0)."""
    return np.linalg.norm(end_effector - keypoints[0])

### stage 1 path constraints
# none for a grasping stage

### stage 2 sub-goal constraints
def stage2_subgoal_constraint1(end_effector, keypoints):
    """The pinch point (0) at its {theta1:.0f} deg place (3)."""
    return np.linalg.norm(keypoints[0] - keypoints[3]) - {pos_tol}

def stage2_subgoal_constraint2(end_effector, keypoints):
    """The pinch line follows the tilted axle: keypoint 1 at its {theta1:.0f} deg place (4)."""
    return np.linalg.norm(keypoints[1] - keypoints[4]) - {line_tol}

### stage 2 path constraints
def stage2_path_constraint1(end_effector, keypoints):
    """Keep the wheel grasped."""
    return get_grasping_cost_by_keypoint_idx(0)

def stage2_path_constraint2(end_effector, keypoints):
    """Rotation about the foot: the pinch point (0) keeps its distance to the foot (2) (the foot neither slides nor lifts)."""
    return abs(np.linalg.norm(keypoints[0] - keypoints[2]) - np.linalg.norm(keypoints[3] - keypoints[2])) - {radius_tol}

def stage2_path_constraint3(end_effector, keypoints):
    """... and so does keypoint 1 (the axle does not swing)."""
    return abs(np.linalg.norm(keypoints[1] - keypoints[2]) - np.linalg.norm(keypoints[4] - keypoints[2])) - {k1_radius_tol}

def stage2_path_constraint4(end_effector, keypoints):
    """No sideways drag: the pinch point stays in its hinge plane (offset along the hinge axis 2 -> 7 kept)."""
    a = (keypoints[7] - keypoints[2])/np.linalg.norm(keypoints[7] - keypoints[2])
    return abs((keypoints[0] - keypoints[3]) @ a) - {plane_tol}

def stage2_path_constraint5(end_effector, keypoints):
    """... and so does keypoint 1."""
    a = (keypoints[7] - keypoints[2])/np.linalg.norm(keypoints[7] - keypoints[2])
    return abs((keypoints[1] - keypoints[4]) @ a) - {k1_plane_tol}

### stage 3 sub-goal constraints
def stage3_subgoal_constraint1(end_effector, keypoints):
    """The pinch point (0) at its {theta2:.0f} deg place (5)."""
    return np.linalg.norm(keypoints[0] - keypoints[5]) - {pos_tol}

def stage3_subgoal_constraint2(end_effector, keypoints):
    """Keypoint 1 at its {theta2:.0f} deg place (6)."""
    return np.linalg.norm(keypoints[1] - keypoints[6]) - {line_tol}

### stage 3 path constraints
def stage3_path_constraint1(end_effector, keypoints):
    """Keep the wheel grasped."""
    return get_grasping_cost_by_keypoint_idx(0)

def stage3_path_constraint2(end_effector, keypoints):
    """Rotation about the foot (2): keypoint 0's distance kept."""
    return abs(np.linalg.norm(keypoints[0] - keypoints[2]) - np.linalg.norm(keypoints[5] - keypoints[2])) - {radius_tol}

def stage3_path_constraint3(end_effector, keypoints):
    """... and keypoint 1's."""
    return abs(np.linalg.norm(keypoints[1] - keypoints[2]) - np.linalg.norm(keypoints[6] - keypoints[2])) - {k1_radius_tol}

def stage3_path_constraint4(end_effector, keypoints):
    """Keypoint 0 in its hinge plane."""
    a = (keypoints[7] - keypoints[2])/np.linalg.norm(keypoints[7] - keypoints[2])
    return abs((keypoints[0] - keypoints[5]) @ a) - {plane_tol}

def stage3_path_constraint5(end_effector, keypoints):
    """Keypoint 1 in its hinge plane."""
    a = (keypoints[7] - keypoints[2])/np.linalg.norm(keypoints[7] - keypoints[2])
    return abs((keypoints[1] - keypoints[6]) @ a) - {k1_plane_tol}

grasp_keypoints = [0, -1, -1]
release_keypoints = [-1, -1, -1]
'''

DEFAULTS = dict(theta1=30., theta2=15., pos_tol=.0, line_tol=.0, radius_tol=.003, plane_tol=.003)
MOVABLE = np.array([1, 1, 0, 0, 0, 0, 0, 0], bool)
LINE = .10      # keypoint 1: 10 cm along the axle from keypoint 0, inward (any point on the pinch line is rigid with
                # the gripper; 3 cm left the axle direction loose: 6 mm of radius slack = 20 deg = ~5 cm at the foot)
FINGER_END = np.array([.005, 0., -.0195])     # fixed finger end, gripper frame (grip_arm.py)


def program_text(**opts):
    o = dict(DEFAULTS, **opts)
    # keypoint 1's path bands widen by line_tol (the pinch line may twist that much in the jaws)
    return PROGRAM.format(k1_radius_tol=o['radius_tol'] + o['line_tol'], k1_plane_tol=o['plane_tol'] + o['line_tol'], **o)


# ------------------------------------------------------------------------------------------------ wheel geometry
def wheel_geometry(W, shift=(0, 0, 0), rs_scale=.94, foot_r=.045, use_fit=True):
    """grip_arm.py's wheel geometry from a perception JSON (bowl-arm frame): table (up, d: height = up.x + d), tyre
    top, wheel centre, bowl, axle u (horizontal, bowl -> wheel), hinge axis tan = up x u, pivot foot."""
    from .. import bowl_arm as BA
    shift = np.asarray(shift, float)
    n = np.array(W['table_normal'], float)
    rs_c = np.array(json.loads((BA.CALIBRATION_DIR/'realsense_bowlarm.json').read_text())['T_base_camera'])[:3, 3]
    d = -n @ rs_c*(1 - rs_scale) + rs_scale*W['table_offset']        # RealSense table points scaled about the camera
    up = n
    top = np.array(W['top_tri'], float) + shift
    cen = np.array(W['centre_fit' if use_fit else 'centre_tri'], float) + shift
    if use_fit:
        top = cen + (top - np.array(W['centre_tri'], float))
    bowl = np.array(W['bowl_tri'], float) + shift
    hor = lambda v: v - (v @ up)*up
    u = hor(cen - bowl)
    bowl_r = float(np.linalg.norm(u))
    u /= bowl_r
    if use_fit:
        u = hor(np.array(W['axle_fit'], float))
        u /= np.linalg.norm(u)
        u = u if u @ hor(cen - bowl) > 0 else -u
    tan = np.cross(up, u)
    bowl_axis = cen - bowl_r*u
    foot = bowl_axis - foot_r*u
    foot = foot - (foot @ up + d)*up
    return SimpleNamespace(up=up, d=float(d), top=top, cen=cen, bowl=bowl, u=u, tan=tan, bowl_r=bowl_r,
                           bowl_axis=bowl_axis, foot=foot, h=lambda p: float(np.asarray(p) @ up + d))


def tilt_R(g, deg):
    """Rotation about the hinge axis (g.tan) by deg, signed so that +deg raises the wheel side (grip_arm.tilt_R)."""
    R1 = Rotation.from_rotvec(g.tan*np.deg2rad(1)).as_matrix()
    s = 1. if g.h(g.foot + R1 @ (g.cen - g.foot)) > g.h(g.cen) else -1.
    return Rotation.from_rotvec(g.tan*np.deg2rad(deg)*s).as_matrix()


def wheel_keypoints(g, depth=.006, theta1=30., theta2=15.):
    return retrack(g, g.top - depth/2*g.up, g.u, theta1, theta2)


def retrack(g, k0, axle, theta1=30., theta2=15.):
    """The 8 keypoints for the pinch point k0 and pinch-line direction `axle` (outward, bowl -> wheel)."""
    k0 = np.asarray(k0, float)
    k1 = k0 - LINE*np.asarray(axle, float)
    rot = lambda p, th: g.foot + tilt_R(g, th) @ (p - g.foot)
    return np.array([k0, k1, g.foot, rot(k0, theta1), rot(k1, theta1), rot(k0, theta2), rot(k1, theta2),
                     g.foot + .05*g.tan])


# ------------------------------------------------------------------------------------------------ arm
def jaw_tips_z(kin_bare, jaw):
    """Moving-jaw fingertip z in the gripper frame at jaw angle `jaw` (grip_arm's 'centred' TCP)."""
    q = np.r_[0, 0, 0, 0, 0, jaw]
    kin_bare._update(q)
    Tg = kin_bare.T_base_gripper(q)
    return float(np.mean([(Tg[:3, :3].T @ (kin_bare._data.geom_xpos[kin_bare.model.geom(f'moving_jaw_sph_tip{i}').id]
                                           - Tg[:3, 3]))[2] for i in (1, 2, 3)]))


def make_arm(g, jm, depth=.006, shift_closing=0., open_pct=60., obstacles=(), joint_margin_deg=0.):
    """The bowl arm for the solvers (bowl_tilt.BowlArm): SO-101 model with the wheel JSON's table, the calibrated
    joint ranges (the servos clamp goals there), and as end-effector the pinch TCP: midway between the fixed jaw face
    and the open moving jaw (grip_arm 'centred'), depth/2 up the fingers from their ends, minus the --shift-closing
    correction the real grips needed (the tyre sits shift_closing along -z from grip_arm's model TCP).
    joint_margin_deg: the solvers' joint bounds are the calibrated ranges shrunk by this much at both ends (arm
    joints only), so every sub-goal and path pose keeps that margin (A.lim stays the calibrated range, for reports)."""
    from .. import bowl_arm as BA
    from .bowl_tilt import BowlArm
    tab = SimpleNamespace(normal=g.up, offset=g.d)
    orig = BA.table_in_arm
    BA.table_in_arm = lambda T: tab
    try:
        kin = BA.arm_kinematics(np.eye(4), obstacles)
        kin_bare = BA.arm_kinematics(np.eye(4), [])
    finally:
        BA.table_in_arm = orig
    lim = jm.limits(kin.joint_limits_rad)
    plan_lim = lim.copy()
    plan_lim[:5] += np.deg2rad(joint_margin_deg)*np.array([1., -1.])
    kin.joint_limits_rad = plan_lim
    jaw_open = float(np.clip(jm.jaw_pct_to_rad(open_pct), *lim[5]))
    jaw_hold = float(np.clip(jm.jaw_pct_to_rad(0.), *lim[5]))
    zc = (FINGER_END[2] + jaw_tips_z(kin_bare, jaw_open) - .004)/2
    tcp = np.array([FINGER_END[0] - depth/2, 0., zc - shift_closing])
    tk = BA.TCPKinematics(kin, tcp)
    arm = BowlArm(np.eye(4), reset_joints=lim[:5].mean(1), calibrated=True, jaw=jaw_open, kinematics=tk)
    return SimpleNamespace(arm=arm, lim=lim, plan_lim=plan_lim, joint_margin_deg=float(joint_margin_deg),
                           jaw_open=jaw_open, jaw_hold=jaw_hold, tcp=tcp, kin=tk, kin_bare=kin_bare)


def margins_deg(Q, lim):
    """Per-joint smallest distance (deg) to the joint limits over the joint configurations Q (N, 5)."""
    Q = np.atleast_2d(Q)[:, :5]
    return np.degrees(np.minimum(Q - lim[:5, 0], lim[:5, 1] - Q).min(0))


def hinge_sign(g):
    R1 = Rotation.from_rotvec(g.tan*np.deg2rad(1)).as_matrix()
    return 1. if g.h(g.foot + R1 @ (g.cen - g.foot)) > g.h(g.cen) else -1.


def bowl_state(g, k0, k1, k_ref0, k_ref1):
    """The bowl as the pinch point (k0, was k_ref0) carries it about its foot: tilt deg (about the hinge, + = wheel
    up), foot drift (m: how far k0 is off the circle about the foot, in distance and out of the hinge plane: the foot
    must slide or lift that much) and twist deg (the pinch line (k0, k1) vs the axle turned by that tilt: how far the
    wheel would have to turn in the jaws about an axis other than the pinch line)."""
    a = hinge_sign(g)*g.tan
    r0, r1 = k_ref0 - g.foot, k0 - g.foot
    p0, p1 = r0 - (r0 @ a)*a, r1 - (r1 @ a)*a
    tilt = float(np.degrees(np.arctan2(np.cross(p0, p1) @ a, p0 @ p1)))
    drift = float(np.hypot(np.linalg.norm(r1) - np.linalg.norm(r0), (r1 - r0) @ a))
    want = Rotation.from_rotvec(a*np.deg2rad(tilt)).as_matrix() @ (k_ref1 - k_ref0)
    have = k1 - k0
    twist = float(np.degrees(np.arccos(np.clip(want @ have/np.linalg.norm(want)/np.linalg.norm(have), -1, 1))))
    return tilt, drift, twist


def jaw_turn_deg(g, Tg, T, tilt_deg):
    """How far the wheel has turned IN THE JAWS (deg, about the pinch line = gripper z) at gripper pose T, when the
    bowl is tilted tilt_deg about its foot from the grasp pose Tg: the approach (gripper x) vs the grasp approach carried
    rigidly with the bowl. 0 = the hand moved exactly with the bowl. The program allows any turn (points on the pinch
    line are all it constrains); the real pinch resists it with friction."""
    R = Rotation.from_rotvec(hinge_sign(g)*g.tan*np.deg2rad(tilt_deg)).as_matrix()
    z = T[:3, 2]
    want, have = R @ Tg[:3, 0], T[:3, 0]
    want, have = want - (want @ z)*z, have - (have @ z)*z
    return float(np.degrees(np.arctan2(np.cross(want, have) @ z, want @ have)))


# ------------------------------------------------------------------------------------------------ solve
def solve(g, A, q_now, depth=.006, theta1=30., theta2=15., hover=.025, close_sign=None, config=None, opts=None,
          out=None, verbose=print, auto_tilt=False, chain_step_deg=None, grasp_seed=None, side_grasp=False,
          side_weight=50.):
    """side_grasp (Rohan, Nov 28): grip the wheel FROM THE SIDE. The grasp cost prefers a horizontal approach (gripper
    x along the hinge axis, coming from the arm's side) and punishes a claw pointing down by side_weight *
    max(0, approach . down)^2; the hover backs out along the approach instead of straight up, and the approach path
    keeps the end-effector on the approach line (not the vertical line).
    grasp_seed: joints (5, model rad) of a known-good grasp branch (experiments/high_tilt_grasp: the branch that
    can roll the wrist through a high tilt). The grasp sub-goal is then solved by SLSQP warm from it, with its own
    approach as the preferred approach, instead of dual annealing from q_now with the arm-plane approach.
    hover -> grasp -> tilt theta1 -> tilt theta2 for the arm A (make_arm) from joints q_now (5+). Returns a dict
    with the joint poses / paths (5 joints, model rad), per-stage debug and checks. close_sign: +1/-1 forces the
    closing axis (gripper z, fixed -> moving jaw) along +/- the axle; None tries both and keeps the better.
    After the grasp, max_tilt() finds the largest reachable tilt; auto_tilt=True then lowers theta1 to it (and theta2
    to at most theta1 - 5) instead of planning an unreachable tilt.
    chain_step_deg: when a tilt stage's one-shot path (PathSolver, straight-line start) leaves the arc, re-plan the
    stage as a chain of the same program at intermediate tilts <= chain_step_deg apart (tilt_step, as ctilt runs it
    on the robot) and keep that when it is better."""
    import time
    from .. import bowl_arm as BA
    t_all = time.time()
    config = config or get_config()
    o = dict(DEFAULTS, theta1=theta1, theta2=theta2, **(opts or {}))
    program = program_text(**o)
    out = Path(out) if out else Path(tempfile.mkdtemp(prefix='wheel_tilt_'))
    out.mkdir(parents=True, exist_ok=True)
    (out/'output_raw.txt').write_text(program)
    meta = ConstraintGenerator._parse_and_save_constraints(program, out)
    holder = SimpleNamespace(held=False)
    grasp_cost = lambda i: 0. if holder.held else 1.
    fns = {s: {k: load_functions_from_txt((out/f'stage{s}_{k}_constraints.txt').read_text(), grasp_cost)
               for k in ('subgoal', 'path')} for s in range(1, meta['num_stages'] + 1)}
    kp = wheel_keypoints(g, depth, theta1, theta2)
    arm, lim, kin = A.arm, A.lim, A.kin
    sub = SubgoalSolver(config['subgoal_solver'], arm)
    # PathSolver with the config's own 'tracked' (fast re-solve) settings: SLSQP from the straight joint line, samples
    # every 0.05 rad. The dense path is piecewise linear between control points, so densifying it to 0.02 rad below
    # is exact (and the constraints are re-checked on it). The full settings took ~70 s per stage.
    pc = dict(config['path_solver'], minimizer_options=config['path_solver']['tracked_minimizer_options'],
              interpolate_step_rad=config['path_solver']['tracked_interpolate_step_rad'])
    psol = PathSolver(pc, arm)
    q_now = np.asarray(q_now, float)[:5]
    res = dict(keypoints=kp, program_dir=str(out), meta=meta, stages={})

    # stage 1: grasp. Grasp cost (SubgoalSolver): approach (gripper x) down the table normal, closing axis (gripper
    # z) perpendicular to the hinge axis (grasp_axis) and along +/- the axle (env.grasp_close).
    # 'From above' as the 5-joint arm can do it: the approach (gripper x) lies in the arm's vertical plane (base z,
    # base -> wheel), and with the jaws closing along the axle it must also be perpendicular to the axle, which leaves
    # one direction. Preferring plain -up instead made the solver trade 10-15 deg of closing-axis error for it.
    hd = np.r_[kp[0][:2], 0.]/np.linalg.norm(kp[0][:2])
    x_pref = (g.u @ hd)*np.r_[0, 0, 1.] - (g.u[2])*hd
    x_pref = x_pref/np.linalg.norm(x_pref)*(-1. if x_pref @ g.up > 0 else 1.)
    if side_grasp:
        hc = g.cen - (g.cen @ g.up)*g.up
        t_side = g.tan if g.tan @ hc > 0 else -g.tan     # pointing away from the arm base: hand on the arm side
        x_pref = t_side
        arm.grasp_avoid, arm.grasp_avoid_weight = -g.up, side_weight
    arm.grasp_down = x_pref
    res['approach_pref_from_down_deg'] = float(np.degrees(np.arccos(np.clip(x_pref @ -g.up, -1, 1))))
    best = None
    if grasp_seed is not None:
        grasp_seed = np.asarray(grasp_seed, float)[:5]
        arm.grasp_down = kin.T_base_gripper(np.r_[grasp_seed, A.jaw_open])[:3, 0]
        res['approach_pref_from_down_deg'] = float(np.degrees(np.arccos(np.clip(arm.grasp_down @ -g.up, -1, 1))))
    for sgn in ([close_sign] if close_sign else (1, -1)):
        arm.grasp_close = sgn*g.u
        if grasp_seed is not None:
            q, dbg = sub.solve(grasp_seed, A.jaw_open, kp, np.zeros(len(kp), bool), fns[1]['subgoal'], fns[1]['path'],
                               True, g.tan, initial_guess=grasp_seed)
        else:
            q, dbg = sub.solve(q_now, A.jaw_open, kp, np.zeros(len(kp), bool), fns[1]['subgoal'], fns[1]['path'], True,
                               g.tan, from_scratch=True)
        T = kin.T_base_gripper(np.r_[q, A.jaw_open])
        dbg.update(close_sign=sgn, axle_err_deg=float(np.degrees(np.arccos(np.clip(T[:3, 2] @ (sgn*g.u), -1, 1)))),
                   approach_from_down_deg=float(np.degrees(np.arccos(np.clip(T[:3, 0] @ -g.up, -1, 1)))),
                   pos_err=float(np.linalg.norm(T[:3, 3] - kp[0])), margin_deg=margins_deg(q, lim))
        verbose(f'[rekep] grasp sign {sgn:+d} (preferred approach {res["approach_pref_from_down_deg"]:.0f} deg from down): {"OK" if dbg["success"] else "FAIL"} pos {dbg["pos_err"]*1e3:.1f} mm, '
                f'closing axis vs axle {dbg["axle_err_deg"]:.1f} deg, approach {dbg["approach_from_down_deg"]:.0f} deg '
                f'from down, clearance {dbg["min_clearance"]*1e3:.0f} mm, margin {dbg["margin_deg"].min():.1f} deg, '
                f'{dbg["solve_time"]:.2f} s')
        key = (not dbg['success'], dbg['axle_err_deg'] > 10, -dbg['margin_deg'].min())
        if best is None or key < best[0]:
            best = (key, q, dbg)
    _, q_g, d1 = best
    arm.grasp_down = arm.grasp_close = arm.grasp_avoid = None
    res['stages']['grasp'] = d1
    Tg = kin.T_base_gripper(np.r_[q_g, A.jaw_open])
    # Re-track the grasped keypoints (as ReKep re-detects keypoints after each stage): the pinch line is the ACTUAL
    # closing axis through the TCP, which may sit a few degrees off the fitted axle (joint limits); keypoint 1 and the
    # tilt targets (3-6) are rebuilt on it.
    z = Tg[:3, 2]*np.sign(Tg[:3, 2] @ g.u)
    kp_track = lambda th1, th2: retrack(g, Tg[:3, 3], z, th1, th2)
    kp = kp_track(theta1, theta2)
    res['keypoints'] = kp

    # hover + descent, ReKep style (joint-space optimisation with forward kinematics only; no IK). Hover: a sub-goal
    # solve warm-started at the grasp joints, end-effector `depth + hover` straight up from the grasp point (the
    # init-pose cost keeps the claw orientation of the grasp). Descent: PathSolver hover -> grasp in joint space with a
    # path constraint keeping the end-effector within 3 mm of the vertical line through the grasp point. (Rohan,
    # Nov 28: the IK straight line slid into another arm configuration the tilt path does not start from.)
    # side grasp: back out along the claw's own approach axis (the fingers slide in level, not down onto the tyre);
    # when that hover is out of reach or not clear, tip the backout upward (still in the wheel's plane, so the open
    # jaws pass the tyre faces): first that hover/approach pair that solves and keeps clear is used
    dirs = ([-Tg[:3, 0]] + [(-np.cos(b)*Tg[:3, 0] + np.sin(b)*g.up) for b in np.deg2rad([30, 45, 60])]
            if side_grasp else [g.up])
    p_g = Tg[:3, 3].copy()
    for bo in dirs:
        bo = bo/np.linalg.norm(bo)
        ax_in = -bo                                        # direction the claw moves while approaching
        p_h = p_g + (depth + hover + (.02 if side_grasp else 0.))*bo
        hover_goal = [lambda ee, k, p_h=p_h: float(np.linalg.norm(ee - p_h)) - .002]
        line = [lambda ee, k, ax_in=ax_in: float(np.linalg.norm(np.cross(ee - p_g, ax_in))) - .003]
        q_h, dh = sub.solve(q_g, A.jaw_open, kp, np.zeros(len(kp), bool), hover_goal, [], False, None, initial_guess=q_g)
        Th = kin.T_base_gripper(np.r_[q_h, A.jaw_open])
        pe_h = float(np.linalg.norm(Th[:3, 3] - p_h))
        ae_h = float(np.degrees(np.arccos(np.clip((np.trace(Tg[:3, :3].T @ Th[:3, :3]) - 1)/2, -1, 1))))
        down, dd = psol.solve(q_h, q_g, A.jaw_open, kp, np.zeros(len(kp), bool), line, from_scratch=False)
        down = np.asarray(down)
        dev = [float(np.linalg.norm(np.cross(kin.T_base_gripper(np.r_[q, A.jaw_open])[:3, 3] - p_g, ax_in))) for q in down]
        rot = [float(np.degrees(np.arccos(np.clip((np.trace(Tg[:3, :3].T @ kin.T_base_gripper(np.r_[q, A.jaw_open])[:3, :3]) - 1)/2,
                                                   -1, 1)))) for q in down]
        if dh['success'] and dd['success'] and pe_h < .003 and ae_h < 10 and max(dev) < .004 and max(rot) < 6:
            break
    res['approach_dir'] = (-bo).tolist()
    res['approach_from_down_deg_path'] = float(np.degrees(np.arccos(np.clip(-bo @ -g.up, -1, 1))))
    de, da = max(dev), max(rot)
    verbose(f'[rekep] hover (sub-goal solve) {pe_h*1e3:.1f} mm from target, claw {ae_h:.1f} deg from the grasp; descent '
            f'(path solve, {len(down)} poses) {de*1e3:.1f} mm off the vertical line, claw turns <= {da:.1f} deg, ends '
            f'{np.degrees(np.abs(down[-1] - q_g)).max():.1f} deg from the grasp joints; {dh["solve_time"] + dd["solve_time"]:.2f} s')
    res['stages']['hover'] = dict(pos_err=pe_h, rot_err_deg=ae_h, down_pos_err=de, down_rot_err_deg=da,
                                  success=bool(dh['success'] and dd['success'] and pe_h < .003 and ae_h < 10 and de < .004 and da < 6),
                                  margin_deg=margins_deg(np.vstack([q_h, down]), lim))

    t_m = time.time()
    (th_max, _), mlog = max_tilt(g, A, q_g, depth, thetas=np.arange(2.5, max(45., theta1) + .1, 2.5), config=config, opts=o, keypoints_fn=kp_track)
    res['max_tilt'] = th_max
    verbose(f'[rekep] largest reachable tilt from this grasp: {th_max:.1f} deg ({time.time() - t_m:.2f} s; failed '
            f'rungs {[m[0] for m in mlog if not m[2]]})')
    if auto_tilt and th_max < theta1:
        if th_max < 5:
            verbose('[rekep] no usable tilt from this grasp')
        else:
            theta1, theta2 = th_max, min(theta2, th_max - 5)
            verbose(f'[rekep] auto-tilt: planning {theta1:.1f} -> {theta2:.1f} deg')
            program = program_text(**dict(o, theta1=theta1, theta2=theta2))
            (out/'output_raw.txt').write_text(program)
            meta = ConstraintGenerator._parse_and_save_constraints(program, out)
            fns = {s: {k: load_functions_from_txt((out/f'stage{s}_{k}_constraints.txt').read_text(), grasp_cost)
                       for k in ('subgoal', 'path')} for s in range(1, meta['num_stages'] + 1)}
            kp = kp_track(theta1, theta2)
            res['keypoints'] = kp
    res.update(theta1=theta1, theta2=theta2)

    # stages 2, 3: tilt. Keypoints 0, 1 move with the gripper from the grasp on (movable mask).
    holder.held = True
    q_prev, kp_cur, T_ref = q_g, kp.copy(), Tg
    for s, name, th in ((2, 'tilt1', theta1), (3, 'tilt2', theta2)):
        q_s, dbg = sub.solve(q_prev, A.jaw_hold, kp_cur, MOVABLE, fns[s]['subgoal'], fns[s]['path'], False, None)
        if not dbg['success']:
            q2, dbg2 = sub.solve(q_prev, A.jaw_hold, kp_cur, MOVABLE, fns[s]['subgoal'], fns[s]['path'], False, None,
                                 from_scratch=True)
            if dbg2['success'] or dbg2['total_cost'] < dbg['total_cost']:
                dbg2['solve_time'] += dbg['solve_time']
                q_s, dbg = q2, dbg2
        dense, dp = psol.solve(q_prev, q_s, A.jaw_hold, kp_cur, MOVABLE, fns[s]['path'], from_scratch=False)
        dense = interpolate_path(np.vstack([q_prev, dense]), config['path_solver']['interpolate_step_rad'])
        T_s = kin.T_base_gripper(np.r_[q_prev, A.jaw_hold])

        def check(dense):
            viol = [float(f(kin.T_base_gripper(np.r_[q, A.jaw_hold])[:3, 3], transform_keypoints(
                kin.T_base_gripper(np.r_[q, A.jaw_hold]) @ np.linalg.inv(T_s), kp_cur, MOVABLE))) for q in dense[:-1]
                for f in fns[s]['path']]
            clr = min(float(np.min(kin.clearances(np.r_[q, A.jaw_hold]))) for q in dense)
            return viol, clr, bool(clr >= 0 and all(v <= config['path_solver']['constraint_tolerance'] for v in viol))
        viol, clr, p_ok = check(dense)
        dp['chained'] = False
        th_from = 0. if s == 2 else theta1
        if chain_step_deg and not (p_ok and dbg['success']):
            # the same stage as a chain of sub-goals on the arc, <= chain_step_deg apart (tilt_step: the stage-2
            # program for each intermediate tilt, sub-goal warm from the last, path between them)
            n = max(1, int(np.ceil(abs(th - th_from)/chain_step_deg)))
            q_c, parts, t_c, d_c, ok_c = q_prev, [q_prev[None]], 0., None, True
            for th_i in np.linspace(th_from, th, n + 1)[1:]:
                q_c, dn, d_c, dp_c = tilt_step(g, A, q_g, th_i, q_c, config, o)
                t_c += d_c['solve_time'] + dp_c['solve_time']
                parts.append(dn[1:])
                ok_c &= bool(d_c['success'])
            dense_c = np.vstack(parts)
            viol_c, clr_c, p_ok_c = check(dense_c)
            vmax = lambda v: max(v) if v else 0.
            verbose(f'[rekep] {name}: one-shot path {"OK" if p_ok else "FAIL"} (worst {vmax(viol)*1e3:.1f} mm), sub-goal '
                    f'{"OK" if dbg["success"] else "FAIL"}; chained in {n} steps: path {"OK" if p_ok_c else "FAIL"} '
                    f'(worst {vmax(viol_c)*1e3:.1f} mm), last sub-goal {"OK" if ok_c else "FAIL"}, {t_c:.2f} s')
            if (p_ok_c and ok_c) or (not (p_ok and dbg['success']) and vmax(viol_c) < vmax(viol)):
                d_c['solve_time'] = dbg['solve_time'] + t_c
                d_c['success'] = ok_c
                q_s, dense, dbg, viol, clr, p_ok = q_c, dense_c, d_c, viol_c, clr_c, p_ok_c
                dp = dict(dp, chained=True, chain_steps=n)
        dp.update(path_violation=viol, num_poses=len(dense), min_clearance=clr, success=p_ok)
        T1 = kin.T_base_gripper(np.r_[q_s, A.jaw_hold])
        moved = transform_keypoints(T1 @ np.linalg.inv(kin.T_base_gripper(np.r_[q_prev, A.jaw_hold])), kp_cur, MOVABLE)
        tilt, foot_d, off_deg = bowl_state(g, moved[0], moved[1], kp[0], kp[1])     # off_deg: pinch-line twist
        # the same along the dense path
        T_prev = kin.T_base_gripper(np.r_[q_prev, A.jaw_hold])
        worst_foot, tilts, turns = 0., [], []
        Tg_h = kin.T_base_gripper(np.r_[q_g, A.jaw_hold])
        for q in dense:
            T_q = kin.T_base_gripper(np.r_[q, A.jaw_hold])
            m = transform_keypoints(T_q @ np.linalg.inv(T_prev), kp_cur, MOVABLE)
            t_, f_, _ = bowl_state(g, m[0], m[1], kp[0], kp[1])
            worst_foot = max(worst_foot, f_)
            tilts.append(t_)
            turns.append(jaw_turn_deg(g, Tg_h, T_q, t_))
        travel = float(np.degrees(np.abs(np.diff(dense, axis=0)).sum(0)).max()) if len(dense) > 1 else 0.
        dbg.update(theta_target=th, theta_achieved=tilt, foot_drift=foot_d,
                   foot_drift_path_max=worst_foot, twist_deg=off_deg, jaw_turn_deg=turns[-1] if turns else 0.,
                   jaw_turn_path_max=float(np.max(np.abs(turns))) if turns else 0., joint_travel_deg=travel,
                   k0_err=float(np.linalg.norm(moved[0] - kp[2*s - 1])), k1_err=float(np.linalg.norm(moved[1] - kp[2*s])),
                   margin_deg=margins_deg(np.vstack([q_s, dense]), lim), path=dp,
                   tilt_monotonic=bool(np.all(np.diff(np.r_[tilts]) * np.sign(tilts[-1] - tilts[0]) > -.3)) if tilts else True,
                   claw_tip_h=g.h(BA.tip_position(A.kin_bare, np.r_[q_s, A.jaw_hold])))
        dbg['success_all'] = bool(dbg['success'] and dp['success'])
        res['stages'][name] = dbg
        res[f'q_{name}'], res[f'path_{name}'] = q_s, dense
        pv = np.array(dp['path_violation']) if dp['path_violation'] else np.zeros(1)
        verbose(f'[rekep] {name} {th:.0f} deg: sub-goal {"OK" if dbg["success"] else "FAIL"} '
                f'({dbg["solve_time"]:.2f} s, {"annealing" if dbg["from_scratch"] else "SLSQP warm"}), path '
                f'{"OK" if dp["success"] else "FAIL"} ({dp["solve_time"]:.2f} s, {dp["num_poses"]} poses); '
                f'violations sub-goal {np.round(np.array(dbg["subgoal_violation"])*1e3, 1).tolist()} mm, path worst '
                f'{pv.max()*1e3:.1f} mm; achieved {tilt:.1f} deg, pinch twist {off_deg:.1f} deg, k0 err '
                f'{dbg["k0_err"]*1e3:.1f} mm, k1 err {dbg["k1_err"]*1e3:.1f} mm, foot slide/lift '
                f'{dbg["foot_drift"]*1e3:.1f} mm (path max {worst_foot*1e3:.1f}); wheel turned in the jaws '
                f'{dbg["jaw_turn_deg"]:+.0f} deg (path max {dbg["jaw_turn_path_max"]:.0f}), joint travel {travel:.0f} deg; margin '
                f'{np.round(dbg["margin_deg"], 0).tolist()} deg')
        q_prev, kp_cur = q_s, moved
    res.update(q_hover=q_h, q_grasp=q_g, path_down=down, tcp=A.tcp, seconds=time.time() - t_all,
               ok=bool(d1['success'] and d1['axle_err_deg'] < 10 and res['stages']['hover']['success']
                       and all(res['stages'][n]['success_all'] for n in ('tilt1', 'tilt2'))))
    return res


def max_tilt(g, A, q_grasp, depth=.006, thetas=np.arange(2.5, 45.1, 2.5), config=None, opts=None, keypoints_fn=None):
    """The largest tilt whose stage-2 sub-goal the SubgoalSolver meets from the grasp q_grasp (warm-started up the
    ladder of `thetas`). Returns (theta, q) of the last success (0, q_grasp when none) and the per-theta violations."""
    config = config or get_config()
    sub = SubgoalSolver(config['subgoal_solver'], A.arm)
    best, q, log = (0., np.asarray(q_grasp, float)), np.asarray(q_grasp, float), []
    for th in thetas:
        txt = program_text(**dict(opts or {}, theta1=th))
        fn = load_functions_from_txt(txt.split('### stage 2 sub-goal constraints')[1].split('### stage 2 path')[0],
                                     lambda i: 0.)
        fp = load_functions_from_txt(txt.split('### stage 2 path constraints')[1].split('### stage 3')[0], lambda i: 0.)
        kp = keypoints_fn(th, DEFAULTS['theta2']) if keypoints_fn else wheel_keypoints(g, depth, th, DEFAULTS['theta2'])
        # keypoints as at the grasp, so the solver's current pose is the grasp; warm start from the last rung
        q2, d = sub.solve(np.asarray(q_grasp, float), A.jaw_hold, kp, MOVABLE, fn, fp, False, None, initial_guess=q)
        log.append((float(th), [round(v*1e3, 1) for v in d['subgoal_violation']], bool(d['success'])))
        if d['success']:            # keep climbing past a failed rung (warm starts can stall), from the last success
            best, q = (float(th), q2), q2
    return best, log


def facing_deg(g):
    """grip_arm.py's '[geom] wheel faces X deg from the arm base direction' (0 = the axle points at the arm base)."""
    hd = g.cen - (g.cen @ g.up)*g.up
    hd /= np.linalg.norm(hd)
    return float(np.degrees(np.arctan2(np.cross(-hd, g.u) @ g.up, -hd @ g.u)))


# ------------------------------------------------------------------------------------------------ closed loop
def grasp_frame(g, A, q_grasp):
    """Pinch point and pinch-line direction (outward, along the axle) at the grasp joints (forward kinematics)."""
    Tg = A.kin.T_base_gripper(np.r_[np.asarray(q_grasp, float)[:5], A.jaw_open])
    z = Tg[:3, 2]*np.sign(Tg[:3, 2] @ g.u)
    return Tg, Tg[:3, 3].copy(), z


def measured_tilt(g, A, q_grasp, q_meas):
    """The bowl's state from the MEASURED arm joints (forward kinematics only): the grasped keypoints (pinch point and
    pinch line) carried from the grasp to q_meas. Returns (tilt deg, foot drift m, twist deg) as bowl_state; foot
    drift = how far the pinch point is off its circle about the foot (the bowl slid or lifted when it grows)."""
    Tg, k0, z = grasp_frame(g, A, q_grasp)
    kp = retrack(g, k0, z)
    T = A.kin.T_base_gripper(np.r_[np.asarray(q_meas, float)[:5], A.jaw_hold])
    m = transform_keypoints(T @ np.linalg.inv(Tg), kp, MOVABLE)
    return bowl_state(g, m[0], m[1], kp[0], kp[1])


def tilt_step(g, A, q_grasp, theta_cmd, q_from, config=None, opts=None):
    """One closed-loop step (ReKep's re-planning, as the tracked stages / the breadstick pickup): the stage-2 program
    for tilt theta_cmd with the keypoints as grasped; sub-goal SLSQP warm-started from q_from (dual annealing from
    scratch when that fails), then the path q_from -> sub-goal with the stage's path constraints (keypoints carried to
    q_from). Returns (q_subgoal, dense path from q_from, subgoal debug, path debug)."""
    config = config or get_config()
    sub = SubgoalSolver(config['subgoal_solver'], A.arm)
    pc = dict(config['path_solver'], minimizer_options=config['path_solver']['tracked_minimizer_options'],
              interpolate_step_rad=config['path_solver']['tracked_interpolate_step_rad'])
    psol = PathSolver(pc, A.arm)
    txt = program_text(**dict(opts or {}, theta1=theta_cmd))
    fn = load_functions_from_txt(txt.split('### stage 2 sub-goal constraints')[1].split('### stage 2 path')[0], lambda i: 0.)
    fp = load_functions_from_txt(txt.split('### stage 2 path constraints')[1].split('### stage 3')[0], lambda i: 0.)
    Tg, k0, z = grasp_frame(g, A, q_grasp)
    kp = retrack(g, k0, z, theta_cmd, DEFAULTS['theta2'])
    q_grasp, q_from = np.asarray(q_grasp, float)[:5], np.asarray(q_from, float)[:5]
    q_s, d = sub.solve(q_grasp, A.jaw_hold, kp, MOVABLE, fn, fp, False, None, initial_guess=q_from)
    if not d['success']:
        q2, d2 = sub.solve(q_grasp, A.jaw_hold, kp, MOVABLE, fn, fp, False, None, from_scratch=True)
        if d2['success'] or d2['total_cost'] < d['total_cost']:
            q_s, d = q2, d2
    T_from = A.kin.T_base_gripper(np.r_[q_from, A.jaw_hold])
    kp_from = transform_keypoints(T_from @ np.linalg.inv(Tg), kp, MOVABLE)
    dense, dp = psol.solve(q_from, q_s, A.jaw_hold, kp_from, MOVABLE, fp, from_scratch=False)
    dense = interpolate_path(np.vstack([q_from, dense]), config['path_solver']['interpolate_step_rad'])
    return q_s, dense, d, dp
