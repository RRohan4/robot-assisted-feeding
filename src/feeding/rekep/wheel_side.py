"""ReKep task for the BOWL arm, SIDE grip (Rohan, Nov 28): pinch the wheel glued to the bowl rim from the side and raise
it IN PLACE, rolling the wrist with the bowl, so the bowl tilts while its far foot slides in over the table.

  grasp   the claw comes in level along the bowl's hinge axis (the rim tangent at the wheel), one finger on each wheel
          face, the pinch on the wheel's centre line, raised a little above the wheel centre so the inner finger passes
          over the bowl rim
  tilt    the pinch point rises straight up; the claw turns with the bowl about the hinge axis (the wrist-roll axis is
          parallel to it), and the bowl's far foot stays on the table, so it slides toward the wheel

Same contract as wheel_tilt.py: a ReKep program text (per-stage sub-goal and path constraint functions of
(end_effector, keypoints), cost <= 0 = satisfied) parsed with ConstraintGenerator._parse_and_save_constraints /
utils.load_functions_from_txt and solved with the UNCHANGED SubgoalSolver and PathSolver: joint-space optimisation with
forward kinematics only, no IK. Planning only: nothing here opens a serial port. Bowl arm's own base frame, wheel
geometry from wheel_tilt.wheel_geometry (perception server /wheel).

Keypoints:
  0  pinch point: the wheel centre raised `raise_` along the table normal                     [bowl: moves once grasped]
  1  keypoint 0 + 10 cm along the axle, inward (toward the bowl centre): 0 -> 1 is the pinch line     [bowl]
  2  the bowl's far foot on the table (the foot edge opposite the wheel)                      [bowl]
  3  keypoint 0 + 5 cm along the hinge axis, on the arm's side                                [bowl]
  4  FIXED: the pinch point where it is grasped (foot of the vertical line it rises on)
  5  FIXED: keypoint 4 + 10 cm along the table normal (4 -> 5 names "up")
  6  FIXED: the far foot where it starts (table height)
  7  FIXED: keypoint 4 + 5 cm along the hinge axis, on the arm's side (4 -> 7 names the hinge axis)
  8  finger keypoint: 5 cm back from the pinch TCP along the fingers                          [gripper: always moves]
  9  jaw keypoint: 5 cm from the pinch TCP along the closing axis                             [gripper: always moves]
The bowl is one rigid body in the pinch, so its keypoints (0-3) move with the gripper from the grasp on (ReKep's
movable mask). 8 and 9 let the program state the claw's orientation (ReKep constraints see only points).
"""
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import wheel_tilt as WT
from .constraint_generation import ConstraintGenerator
from .path_solver import PathSolver
from .subgoal_solver import SubgoalSolver
from .utils import get_config, interpolate_path, load_functions_from_txt, transform_keypoints

PROGRAM = '''\
# The task "grip the wheel on the bowl rim from the side and raise it in place until the bowl is tilted {theta:.0f} deg"
# has 2 stages:
# 1. grasp the wheel at its pinch point (keypoint 0) from the side: fingers level along the hinge axis (4 -> 7), jaws
#    closing along the axle (0 -> 1)
# 2. raise the pinch point straight up (line 4 -> 5) while the bowl turns about the hinge axis to {theta:.0f} deg and
#    its far foot (2) stays on the table (6): the foot slides in toward the wheel
num_stages = 2

### stage 1 sub-goal constraints
def stage1_subgoal_constraint1(end_effector, keypoints):
    """The pinch TCP on the wheel's vertical centre line (through keypoint 4, along 4 -> 5)."""
    up = (keypoints[5] - keypoints[4])/np.linalg.norm(keypoints[5] - keypoints[4])
    return np.linalg.norm(np.cross(end_effector - keypoints[4], up))

def stage1_subgoal_constraint5(end_effector, keypoints):
    """... at the pinch height (keypoint 0) give or take {raise_band_mm:.0f} mm: as low on the wheel as the claw clears the bowl rim."""
    up = (keypoints[5] - keypoints[4])/np.linalg.norm(keypoints[5] - keypoints[4])
    return abs((end_effector - keypoints[0]) @ up) - {raise_band:.5f}

def stage1_subgoal_constraint2(end_effector, keypoints):
    """Side approach: the finger keypoint (8) lies on the hinge axis on the arm's side (at keypoint 7), within {approach_tol_deg:.0f} deg."""
    return np.linalg.norm(keypoints[8] - keypoints[7]) - {approach_chord:.5f}

def stage1_subgoal_constraint3(end_effector, keypoints):
    """Fingers level: the finger keypoint (8) at the pinch point's height, within {level_tol_deg:.0f} deg."""
    up = (keypoints[5] - keypoints[4])/np.linalg.norm(keypoints[5] - keypoints[4])
    return abs((keypoints[8] - end_effector) @ up) - {level_band:.5f}

def stage1_subgoal_constraint4(end_effector, keypoints):
    """Jaws close along the axle: the jaw keypoint (9) on the pinch line (0 -> 1), within {close_tol_deg:.0f} deg."""
    u = (keypoints[1] - keypoints[0])/np.linalg.norm(keypoints[1] - keypoints[0])
    return np.linalg.norm(np.cross(keypoints[9] - end_effector, u)) - {close_band:.5f}

### stage 1 path constraints
# none for a grasping stage

### stage 2 sub-goal constraints
def stage2_subgoal_constraint1(end_effector, keypoints):
    """Tilt {theta:.1f} deg: the pinch line (1 -> 0) rises {rise:.5f} m over its 10 cm."""
    up = (keypoints[5] - keypoints[4])/np.linalg.norm(keypoints[5] - keypoints[4])
    return abs((keypoints[0] - keypoints[1]) @ up - {rise:.5f}) - {tilt_band:.5f}

### stage 2 path constraints
def stage2_path_constraint1(end_effector, keypoints):
    """Keep the wheel grasped."""
    return get_grasping_cost_by_keypoint_idx(0)

def stage2_path_constraint2(end_effector, keypoints):
    """Rise in place: the pinch point (0) stays on the vertical line through where it was grasped (4 -> 5)."""
    up = (keypoints[5] - keypoints[4])/np.linalg.norm(keypoints[5] - keypoints[4])
    return np.linalg.norm(np.cross(keypoints[0] - keypoints[4], up)) - {line_tol}

def stage2_path_constraint3(end_effector, keypoints):
    """The bowl's far foot (2) stays on the table (the height of 6): it slides, it is neither lifted nor pushed down."""
    up = (keypoints[5] - keypoints[4])/np.linalg.norm(keypoints[5] - keypoints[4])
    return abs((keypoints[2] - keypoints[6]) @ up) - {foot_tol}

def stage2_path_constraint4(end_effector, keypoints):
    """No sideways roll: the bowl's hinge line (0 -> 3) stays level."""
    up = (keypoints[5] - keypoints[4])/np.linalg.norm(keypoints[5] - keypoints[4])
    return abs((keypoints[3] - keypoints[0]) @ up) - {roll_tol}

def stage2_path_constraint5(end_effector, keypoints):
    """No swing: the pinch line (0 -> 1) stays square to the hinge axis (4 -> 7)."""
    a = (keypoints[7] - keypoints[4])/np.linalg.norm(keypoints[7] - keypoints[4])
    return abs((keypoints[1] - keypoints[0]) @ a) - {swing_tol}

grasp_keypoints = [0, -1]
release_keypoints = [-1, -1]
'''

DEFAULTS = dict(theta=45., approach_tol_deg=18., level_tol_deg=15., close_tol_deg=12., tilt_tol_deg=.5, raise_band_mm=5., line_tol=.0,
                foot_tol=.0, roll_tol=.003, swing_tol=.010)
# the solvers already accept a constraint at <= constraint_tolerance (3 mm): line / foot / roll bands of 3 mm
# roll 3 + 3 mm over 5 cm = 7 deg, swing 3 + 10 mm over 10 cm = 7.5 deg: the bowl is free on the table and the wheel
# turns in the pads, a few degrees of either is harmless (Rohan: do not be more precise than the real errors)
LINE, ARM = .10, .05
MOV_GRASP = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1], bool)      # stage 1: only the gripper's own keypoints move
MOV_HELD = np.array([1, 1, 1, 1, 0, 0, 0, 0, 1, 1], bool)       # stage 2: the bowl moves with the gripper
WHEEL_R, WHEEL_W = .024, .022


def program_text(**opts):
    o = dict(DEFAULTS, **opts)
    r = np.deg2rad
    return PROGRAM.format(approach_chord=2*ARM*np.sin(r(o['approach_tol_deg'])/2), level_band=ARM*np.sin(r(o['level_tol_deg'])),
                          close_band=ARM*np.sin(r(o['close_tol_deg'])), rise=LINE*np.sin(r(o['theta'])),
                          raise_band=o['raise_band_mm']/1e3 - .003,
                          tilt_band=max(LINE*(np.sin(r(o['theta'] + o['tilt_tol_deg'])) - np.sin(r(o['theta']))) - .003, -.0029),
                          **o)


def approach_dir(g):
    """The hinge axis pointing AWAY from the arm base: the direction the claw moves in (gripper x at the grasp)."""
    hc = g.cen - (g.cen @ g.up)*g.up
    return g.tan if g.tan @ hc > 0 else -g.tan


def keypoints(g, T_gripper, raise_=.005, k0=None):
    """The 10 keypoints: the bowl's from the wheel geometry g, the gripper's (8, 9) at the gripper/TCP pose T_gripper.
    raise_: the pinch point's height above the located wheel centre; k0: the pinch point itself (re-tracked at the
    grasped TCP, as ReKep re-detects keypoints after a stage)."""
    ap = approach_dir(g)
    k0 = g.cen + raise_*g.up if k0 is None else np.asarray(k0, float)
    T = np.asarray(T_gripper)
    return np.array([k0, k0 - LINE*g.u, g.foot, k0 - ARM*ap, k0, k0 + .10*g.up, g.foot, k0 - ARM*ap,
                     T[:3, 3] - ARM*T[:3, 0], T[:3, 3] + ARM*T[:3, 2]])


# ------------------------------------------------------------------------------------------------ arm
def make_arm(g, jm, tip_past=.018, open_pct=60., joint_margin_deg=5., rim_above=-.007, rim_r=.083, glue=.003,
             obstacles=True):
    """wheel_tilt.make_arm with the SIDE pinch TCP: `tip_past` back from the fixed finger's end along the fingers (the
    fingertips reach that far past the wheel's centre line), midway between the fixed jaw face and the open moving jaw.
    obstacles: the bowl as a solid cylinder up to its rim (rim_above over the wheel centre; rim_r outer radius, its
    edge `glue` inside the wheel's inner face) and the wheel itself. Only the finger pads may touch the wheel: the
    wheel is checked against the rest of the claw (palm, jaw hinge blocks, wrist)."""
    import mujoco
    from scipy.spatial.transform import Rotation
    obs = []
    if obstacles:
        quat = lambda z: np.roll(Rotation.align_vectors([z], [[0, 0, 1.]])[0].as_quat(), 1)
        rim_h = g.h(g.cen) + rim_above
        axis = g.cen - (WHEEL_W/2 + glue + rim_r)*g.u
        base = axis - g.h(axis)*g.up
        obs = [dict(name='bowl', type='cylinder', size=[rim_r, rim_h/2], pos=base + rim_h/2*g.up, quat=quat(g.up)),
               dict(name='wheel', type='cylinder', size=[WHEEL_R, WHEEL_W/2], pos=g.cen, quat=quat(g.u))]
    A = WT.make_arm(g, jm, depth=2*tip_past, shift_closing=0., open_pct=open_pct, obstacles=obs,
                    joint_margin_deg=joint_margin_deg)
    if obstacles:
        kin = A.kin.kin
        m = kin.model
        wheel = m.geom('wheel').id
        body = lambda i: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[i])
        name = lambda i: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or ''
        solid = ('fixed_jaw_box1', 'fixed_jaw_box2', 'moving_jaw_box1')

        def keep(a, b):
            if wheel not in (a, b):
                return True
            o = b if a == wheel else a
            if body(o) in ('gripper', 'moving_jaw_so101_v1'):
                return name(o) in solid                # finger pads / finger meshes touch the wheel by design
            return True
        kin._pairs = [(a, b) for a, b in kin._pairs if keep(a, b)]
        A.rim_h, A.bowl_axis = rim_h, base
    A.tip_past = tip_past
    return A


def _fns(text, stage, held):
    sub = text.split(f'### stage {stage} sub-goal constraints')[1].split(f'### stage {stage} path')[0]
    path = text.split(f'### stage {stage} path constraints')[1].split('### stage' if stage == 1 else 'grasp_keypoints')[0]
    cost = (lambda i: 0.) if held else (lambda i: 1.)
    return load_functions_from_txt(sub, cost), load_functions_from_txt(path, cost)


def _solvers(A, config):
    pc = dict(config['path_solver'], minimizer_options=config['path_solver']['tracked_minimizer_options'],
              interpolate_step_rad=config['path_solver']['tracked_interpolate_step_rad'])
    return SubgoalSolver(config['subgoal_solver'], A.arm), PathSolver(pc, A.arm)


def bowl_state(g, kp0, kp):
    """The bowl as the gripper carries it, from its keypoints at the grasp (kp0) and now (kp): tilt deg (pinch line
    vs level), rise m (pinch point above where it was grasped), off-line m (pinch point off its vertical line), foot
    height m, foot slide m (toward the wheel, along the axle), sideways roll deg, swing deg."""
    up = g.up
    ap = (kp0[7] - kp0[4])/ARM
    d = kp[0] - kp0[4]
    v = kp[0] - kp[1]
    return dict(tilt=float(np.degrees(np.arcsin(np.clip(v @ up/LINE, -1, 1)))), rise=float(d @ up),
                off_line=float(np.linalg.norm(d - (d @ up)*up)), foot_h=float((kp[2] - kp0[6]) @ up),
                foot_slide=float((kp[2] - kp0[2]) @ g.u),
                roll=float(np.degrees(np.arcsin(np.clip((kp[3] - kp[0]) @ up/ARM, -1, 1)))),
                swing=float(np.degrees(np.arcsin(np.clip((kp[1] - kp[0]) @ ap/LINE, -1, 1)))))


def carried(A, kp0, q_grasp, q, jaw=None):
    """The keypoints with the bowl (and the gripper's own) carried from the grasp joints to joints q."""
    jaw = A.jaw_hold if jaw is None else jaw
    T = A.kin.T_base_gripper(np.r_[np.asarray(q, float)[:5], jaw])
    Tg = A.kin.T_base_gripper(np.r_[np.asarray(q_grasp, float)[:5], jaw])
    return transform_keypoints(T @ np.linalg.inv(Tg), kp0, MOV_HELD)


# ------------------------------------------------------------------------------------------------ grasp + approach
def solve_grasp(g, A, q_now, raise_=.005, back=.065, config=None, opts=None, signs=(1, -1), verbose=print):
    """Stage 1 for both closing signs (which jaw is on the bowl side), then the hover (backed out `back` along the
    claw's finger axis, claw as at the grasp) and the approach path along that line. Returns the list of
    candidates (dicts), best first: all of grasp / hover / approach OK, then the largest clearance."""
    config = config or get_config()
    text = program_text(**(opts or {}))
    sub, psol = _solvers(A, config)
    fs, fp = _fns(text, 1, held=False)
    arm, kin = A.arm, A.kin
    q_now = np.asarray(q_now, float)[:5]
    ap = approach_dir(g)
    kp = keypoints(g, kin.T_base_gripper(np.r_[q_now, A.jaw_open]), raise_)
    out = []
    for sgn in signs:
        arm.grasp_down, arm.grasp_close = ap, sgn*g.u
        q_g, d = sub.solve(q_now, A.jaw_open, kp, MOV_GRASP, fs, fp, True, ap, from_scratch=True)
        arm.grasp_down = arm.grasp_close = None
        Tg = kin.T_base_gripper(np.r_[q_g, A.jaw_open])
        ang = lambda a, b: float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))
        e = Tg[:3, 3] - g.cen
        c = dict(sign=sgn, q_grasp=q_g, T_grasp=Tg, grasp=d, pos_err=float(np.linalg.norm(e - (e @ g.up)*g.up)), raise_=float(e @ g.up),
                 approach_off_deg=ang(Tg[:3, 0], ap), pitch_deg=float(np.degrees(np.arcsin(np.clip(Tg[:3, 0] @ g.up, -1, 1)))),
                 axle_err_deg=ang(Tg[:3, 2], sgn*g.u), margin_deg=WT.margins_deg(q_g, A.lim),
                 inner_jaw='moving' if Tg[:3, 2] @ g.u < 0 else 'fixed')
        # hover: backed out along the claw's own finger axis (the fingers slide in along their length; level when
        # the grasp is level), the claw as at the grasp (the solver's init-pose cost); approach: path on that line
        # with the fingers keeping their pitch. Joint space, no IK.
        kg = keypoints(g, Tg, k0=Tg[:3, 3])                 # re-tracked: the pinch point is where the TCP is
        pitch_g = float((kg[8] - Tg[:3, 3]) @ g.up)
        level = lambda ee, k, pitch_g=pitch_g: abs(float((k[8] - ee) @ g.up) - pitch_g) - ARM*np.sin(np.deg2rad(8.))
        p_g = Tg[:3, 3].copy()
        # the way in: along the claw's own finger axis (the fingers slide in along the wheel faces) when the arm
        # can back out that far, else straight down from above (the open jaws straddle the wheel)
        for way, ax, dist in (('along the fingers', Tg[:3, 0].copy(), back), ('from above', -g.up, .06)):
            p_h = p_g - dist*ax
            hover_goal = [lambda ee, k, p_h=p_h: float(np.linalg.norm(ee - p_h))]
            line = [lambda ee, k, ax=ax: float(np.linalg.norm(np.cross(ee - p_g, ax))), level]
            q_h, dh = sub.solve(q_g, A.jaw_open, kg, MOV_GRASP, hover_goal, [level], False, None, initial_guess=q_g)
            Th = kin.T_base_gripper(np.r_[q_h, A.jaw_open])
            path, dp = psol.solve(q_h, q_g, A.jaw_open, keypoints(g, Th, k0=Tg[:3, 3]), MOV_GRASP, line, from_scratch=False)
            path = interpolate_path(np.vstack([q_h, path]), config['path_solver']['interpolate_step_rad'])
            dev = max(float(np.linalg.norm(np.cross(kin.T_base_gripper(np.r_[q, A.jaw_open])[:3, 3] - p_g, ax))) for q in path)
            clr = min(float(np.min(kin.clearances(np.r_[q, A.jaw_open]))) for q in path)
            c.update(way=way, q_hover=q_h, path_in=path, hover=dh, approach=dp, hover_err=float(np.linalg.norm(Th[:3, 3] - p_h)),
                     hover_turn_deg=float(np.degrees(np.arccos(np.clip((np.trace(Tg[:3, :3].T @ Th[:3, :3]) - 1)/2, -1, 1)))),
                     approach_dev=dev, approach_clearance=clr, keypoints=kg,
                     margin_in_deg=WT.margins_deg(np.vstack([q_h, path]), A.lim))
            if dh['success'] and c['hover_err'] < .004 and dev < .005 and clr >= 0 and c['hover_turn_deg'] < 12:
                break
        c['ok'] = bool(d['success'] and dh['success'] and c['hover_err'] < .004 and dev < .005 and clr >= 0
                       and c['hover_turn_deg'] < 12)
        verbose(f'[side] grasp sign {sgn:+d} ({c["inner_jaw"]} jaw over the bowl): {"OK" if d["success"] else "FAIL"} '
                f'{c["pos_err"]*1e3:.1f} mm off the wheel centre line, {c["raise_"]*1e3:+.1f} mm above the located centre, approach {c["approach_off_deg"]:.1f} deg off the hinge axis (pitch '
                f'{c["pitch_deg"]:+.1f}), closing axis vs axle {c["axle_err_deg"]:.1f} deg, clearance '
                f'{d["min_clearance"]*1e3:.1f} mm, joint margin {c["margin_deg"].min():.1f} deg; way in {c["way"]}: hover {"OK" if dh["success"] else "FAIL"} '
                f'{c["hover_err"]*1e3:.1f} mm off, claw turned {c["hover_turn_deg"]:.1f} deg; approach {dev*1e3:.1f} mm off its '
                f'line, clearance {clr*1e3:.1f} mm, margin {c["margin_in_deg"].min():.1f} deg -> {"OK" if c["ok"] else "NOT OK"}')
        out.append(c)
    out.sort(key=lambda c: (not c['ok'], -min(c['grasp']['min_clearance'], c['approach_clearance'])))
    return out


# ------------------------------------------------------------------------------------------------ tilt (closed loop)
def tilt_step(g, A, kp0, q_grasp, theta_cmd, q_from, config=None, opts=None):
    """One closed-loop step (as wheel_tilt.tilt_step / the breadstick pickup's re-planning): the stage-2 program for
    tilt theta_cmd with the keypoints as grasped (kp0, at q_grasp); sub-goal SLSQP warm from q_from (dual annealing
    from scratch when that fails), then the path q_from -> sub-goal under the stage's path constraints.
    Returns (q_subgoal, dense path from q_from, sub-goal debug, path debug)."""
    config = config or get_config()
    sub, psol = _solvers(A, config)
    fs, fp = _fns(program_text(**dict(opts or {}, theta=theta_cmd)), 2, held=True)
    q_grasp, q_from = np.asarray(q_grasp, float)[:5], np.asarray(q_from, float)[:5]
    q_s, d = sub.solve(q_grasp, A.jaw_hold, kp0, MOV_HELD, fs, fp, False, None, initial_guess=q_from)
    if not d['success']:
        q2, d2 = sub.solve(q_grasp, A.jaw_hold, kp0, MOV_HELD, fs, fp, False, None, from_scratch=True)
        if d2['success'] or d2['total_cost'] < d['total_cost']:
            q_s, d = q2, d2
    kp_from = carried(A, kp0, q_grasp, q_from)
    dense, dp = psol.solve(q_from, q_s, A.jaw_hold, kp_from, MOV_HELD, fp, from_scratch=False)
    dense = interpolate_path(np.vstack([q_from, dense]), config['path_solver']['interpolate_step_rad'])
    return q_s, dense, d, dp


def tilt_chain(g, A, kp0, q_grasp, theta, step=5., config=None, opts=None, verbose=print):
    """The tilt to theta as the closed loop runs it with perfect tracking: tilt_step every `step` deg, each from the
    last goal. Returns (list of per-step dicts, reached deg)."""
    steps, q_from, reached = [], np.asarray(q_grasp, float)[:5], 0.
    for th in np.arange(step, theta + 1e-6, step):
        q_s, dense, d, dp = tilt_step(g, A, kp0, q_grasp, float(th), q_from, config, opts)
        st = [bowl_state(g, kp0, carried(A, kp0, q_grasp, q)) for q in dense]
        s = bowl_state(g, kp0, carried(A, kp0, q_grasp, q_s))
        clr = min(float(np.min(A.kin.clearances(np.r_[q, A.jaw_hold]))) for q in dense)
        worst = dict(off_line=max(x['off_line'] for x in st), foot_h=max(abs(x['foot_h']) for x in st),
                     roll=max(abs(x['roll']) for x in st), swing=max(abs(x['swing']) for x in st))
        ok = bool(d['success'] and dp['success'] and abs(s['tilt'] - th) < 1.5 and clr >= 0)
        steps.append(dict(theta=float(th), ok=ok, subgoal_ok=bool(d['success']), path_ok=bool(dp['success']), q=q_s,
                          path=dense, state=s, worst=worst, clearance=clr, annealed=bool(d['from_scratch']),
                          margin_deg=WT.margins_deg(np.vstack([q_s, dense]), A.lim),
                          move_deg=float(np.degrees(np.abs(q_s - q_from)).max()),
                          solve_s=float(d['solve_time'] + dp['solve_time'])))
        verbose(f'[side] tilt {th:4.1f}: {"OK " if ok else "FAIL"} sub-goal {"ok" if d["success"] else "x"} path '
                f'{"ok" if dp["success"] else "x"}{" (annealed)" if d["from_scratch"] else ""}; tilt {s["tilt"]:.1f}, rise '
                f'{s["rise"]*1e3:.0f} mm, foot slid {s["foot_slide"]*1e3:.0f} mm; path worst: off the line '
                f'{worst["off_line"]*1e3:.1f} mm, foot {worst["foot_h"]*1e3:.1f} mm, roll {worst["roll"]:.1f} deg, swing '
                f'{worst["swing"]:.1f} deg; clearance {clr*1e3:.0f} mm, joints moved {steps[-1]["move_deg"]:.0f} deg, margin '
                f'{steps[-1]["margin_deg"].min():.1f} deg, q {np.degrees(q_s).round(1).tolist()}')
        if not ok:
            break
        reached, q_from = float(th), q_s
    return steps, reached


def plan(g, A, q_now, theta=45., raise_=.005, back=.065, step=5., config=None, opts=None, out=None, verbose=print,
         signs=(1, -1)):
    """hover -> level approach -> grasp -> rise in place to theta, for the best closing sign whose whole chain works.
    Returns a dict (joint poses / paths: 5 joints, model rad)."""
    import time
    t0 = time.time()
    config = config or get_config()
    out = Path(out) if out else Path(tempfile.mkdtemp(prefix='wheel_side_'))
    out.mkdir(parents=True, exist_ok=True)
    text = program_text(**dict(opts or {}, theta=theta))
    (out/'output_raw.txt').write_text(text)
    ConstraintGenerator._parse_and_save_constraints(text, out)
    cands = solve_grasp(g, A, q_now, raise_, back, config, opts, signs=signs, verbose=verbose)
    best = None
    for c in cands:
        if not c['ok'] and best is not None:
            continue
        steps, reached = tilt_chain(g, A, c['keypoints'], c['q_grasp'], theta, step, config, opts, verbose)
        c.update(steps=steps, reached=reached)
        key = (not c['ok'], -reached, -min(float(s['margin_deg'].min()) for s in steps) if steps else 0.)
        if best is None or key < best[0]:
            best = (key, c)
        if c['ok'] and reached >= theta - 1e-6:
            break
    c = best[1]
    c.update(ok=bool(c['ok'] and c['reached'] >= theta - 1e-6), theta=theta, back=back,
             program_dir=str(out), seconds=time.time() - t0, tcp=A.tcp)
    return c
