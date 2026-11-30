"""ReKep task for the BOWL arm: grip the bowl rim and tilt the bowl to a requested angle / low-side azimuth.

Same contract as constraint_generation.py's programs (a ReKep program text with per-stage sub-goal and path constraint
functions over keypoints, cost <= 0 = satisfied, grasp/release keypoints), parsed with
ConstraintGenerator._parse_and_save_constraints / utils.load_functions_from_txt and solved with the unchanged
SubgoalSolver and PathSolver. Only the keypoints (from the RealSense rim fit, scoop.tilt) and the arm model / base
pose are new. Dry run only: nothing here opens a serial port.

Keypoints (all in the BOWL arm's base frame when handed to the solvers; built in the spoon-arm base frame and moved
with T_spoonbase_bowlbase):
  0  grip point: on the rim wall, grip_depth below the rim top, on the HIGH side (opposite the target low side)
  1  low-side rim point (same depth), along the target low-side direction
  2  rim-top centre
  3  inner floor centre
  4, 5  rim points (same depth) 90 deg either side (they stay level: no roll about the tilt direction)
  6  FIXED: rim-top centre before the tilt (the bowl stays in place)
  7  foot point on the low side (outer bottom rim; must stay above the table)
  8  FIXED: point one rim radius from keypoint 6 along the target low-side direction (horizontal)
  9  FIXED: table point under the bowl centre
  10 FIXED (pivot programs only): keypoint 7 before the tilt, the foot the bowl rolls on (it must stay there: the
     bowl tilts about its low-side foot on the table, it is not lifted or slid)
Keypoints 0-5 and 7 move with the gripper once grasped (ReKep's movable mask).
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .constraint_generation import ConstraintGenerator
from .path_solver import PathSolver
from .subgoal_solver import SubgoalSolver
from .utils import get_config, load_functions_from_txt, transform_keypoints

TILT_PROGRAM = '''\
# The task "tilt the bowl {theta_deg:.1f} deg, low side toward its keypoint 8" has 2 stages:
# 1. grasp the bowl rim on the high side (keypoint 0)
# 2. tilt it: the low-side rim point (1) drops below the grip point (0) by 2 r sin(theta) along the target
#    direction (6 -> 8), no sideways roll (4, 5 level), centre (2) stays over its start (6), beans stay in
#    (low rim 1 above the floor centre 3), bowl foot (7) above the table (9)
num_stages = 2

### stage 1 sub-goal constraints
def stage1_subgoal_constraint1(end_effector, keypoints):
    """Align the end-effector with the grip point on the rim (keypoint 0)."""
    return np.linalg.norm(end_effector - keypoints[0])

### stage 1 path constraints
# none for a grasping stage

### stage 2 sub-goal constraints
def stage2_subgoal_constraint1(end_effector, keypoints):
    """Tilt angle: the grip point (0) is {drop:.4f} m (= 2 r sin theta) above the low-side rim point (1)."""
    return abs(keypoints[0][2] - keypoints[1][2] - {drop:.4f}) - {drop_tol:.4f}

def stage2_subgoal_constraint2(end_effector, keypoints):
    """Tilt direction: grip point (0) -> low rim point (1) runs along the target direction 6 -> 8 (horizontally)."""
    d = (keypoints[8] - keypoints[6])[:2]
    d = d/np.linalg.norm(d)
    v = (keypoints[1] - keypoints[0])[:2]
    return abs(v[0]*d[1] - v[1]*d[0]) - {dir_tol:.4f}

def stage2_subgoal_constraint3(end_effector, keypoints):
    """No roll: the side rim points (4, 5) stay level."""
    return abs(keypoints[4][2] - keypoints[5][2]) - {level_tol:.4f}

def stage2_subgoal_constraint4(end_effector, keypoints):
    """The bowl stays in place: rim centre (2) within {centre_tol} m of its start (6), horizontally."""
    return np.linalg.norm(keypoints[2][:2] - keypoints[6][:2]) - {centre_tol}

def stage2_subgoal_constraint5(end_effector, keypoints):
    """No spill: the low rim (1) stays {spill_margin} m above the floor centre (3)."""
    return {spill_margin} - (keypoints[1][2] - keypoints[3][2])

def stage2_subgoal_constraint6(end_effector, keypoints):
    """The bowl's foot (7) stays at least {table_clear} m above the table (9)."""
    return keypoints[9][2] + {table_clear} - keypoints[7][2]

### stage 2 path constraints
def stage2_path_constraint1(end_effector, keypoints):
    """Keep the bowl grasped."""
    return get_grasping_cost_by_keypoint_idx(0)

def stage2_path_constraint2(end_effector, keypoints):
    """No spill on the way."""
    return {spill_margin} - (keypoints[1][2] - keypoints[3][2])

def stage2_path_constraint3(end_effector, keypoints):
    """Foot above the table on the way."""
    return keypoints[9][2] + {table_clear} - keypoints[7][2]

{pivot_block}grasp_keypoints = [0, -1]
release_keypoints = [-1, -1]
'''

PIVOT_BLOCK = '''### stage 2 sub-goal constraints (pivot)
def stage2_subgoal_constraint7(end_effector, keypoints):
    """Tilt about the foot: the low-side foot (7) stays within {pivot_tol} m of where it was (10)."""
    return np.linalg.norm(keypoints[7] - keypoints[10]) - {pivot_tol}

### stage 2 path constraints (pivot)
def stage2_path_constraint4(end_effector, keypoints):
    """The foot (7) stays on its spot (10) all the way."""
    return np.linalg.norm(keypoints[7] - keypoints[10]) - {pivot_path_tol}

'''

DEFAULTS = dict(grip_depth=.012, angle_tol_deg=.5, dir_tol=.006, level_tol=.004, centre_tol=.04, spill_margin=.012,
                table_clear=.0, pivot_tol=.012, pivot_path_tol=.015)   # rough calibration: the bowl may slide ~1 cm
MOVABLE = np.array([1, 1, 1, 1, 1, 1, 0, 1, 0, 0], bool)
MOVABLE_PIVOT = np.r_[MOVABLE, False]


def program_text(theta_deg, r, opts=None, pivot=False):
    o = dict(DEFAULTS, **(opts or {}))
    block = PIVOT_BLOCK.format(pivot_tol=o['pivot_tol'], pivot_path_tol=o['pivot_path_tol']) if pivot else ''
    return TILT_PROGRAM.format(theta_deg=theta_deg, drop=2*r*np.sin(np.deg2rad(theta_deg)),
                               drop_tol=2*r*(np.sin(np.deg2rad(theta_deg + o['angle_tol_deg'])) -
                                             np.sin(np.deg2rad(theta_deg))), pivot_block=block,
                               **{k: o[k] for k in ('dir_tol', 'level_tol', 'centre_tol', 'spill_margin', 'table_clear')})


def bowl_keypoints(bowl, outer_rh, R, rim_center, low_az_deg, table_z, grip_depth=DEFAULTS['grip_depth'], pivot=False):
    """The 10 keypoints (spoon-arm base frame) of a bowl with orientation R (flat: identity) and rim-top centre
    rim_center, for a tilt whose low side is toward low_az_deg (base frame). pivot=True: 11, keypoint 10 = the
    low-side foot (7) as it is now, fixed."""
    r = bowl.rim_radius + bowl.wall/2
    d = np.array([np.cos(np.deg2rad(low_az_deg)), np.sin(np.deg2rad(low_az_deg)), 0.])
    s = np.cross([0, 0, 1.], d)
    c = np.asarray(rim_center, float)
    W = lambda p: c + np.asarray(R) @ p                       # bowl frame (rim-top centre origin) -> base
    # foot: the outer edge of the resting bottom (largest radius within 0.5 mm of the lowest point; the bottom need
    # not be lowest at its centre)
    foot_r = float(outer_rh[np.where(outer_rh[:, 1] <= outer_rh[:, 1].min() + .0005)[0].max(), 0])
    kp = [W(-r*d - [0, 0, grip_depth]), W(r*d - [0, 0, grip_depth]), W(np.zeros(3)),
          W(np.r_[0, 0, bowl.inner_rh[0, 1]]), W(r*s - [0, 0, grip_depth]), W(-r*s - [0, 0, grip_depth]),
          c.copy(), W(foot_r*d + [0, 0, -bowl.height]), c + r*d, np.r_[c[:2], table_z]]
    if pivot:
        kp.append(kp[7].copy())
    return np.array(kp)


class BowlArm:
    """The bowl arm as the ReKep solvers see it: the SO-101 model (same as the spoon arm), its base pose in the
    spoon-arm base frame, its rest-regularisation pose. calibrated=False when the base pose is a placeholder.
    `kinematics`: what the solvers use (default: the bare model, gripper frame as the end-effector); see load()."""

    def __init__(self, T_spoonbase_bowlbase, reset_joints=None, calibrated=False, jaw=-.1, kinematics=None,
                 offsets_deg=None):
        from ..pickup.adapters.mujoco_model import MujocoKinematics
        self.T = np.asarray(T_spoonbase_bowlbase, float)
        self.kinematics = kinematics if kinematics is not None else MujocoKinematics()
        self.reset_joints = np.zeros(5) if reset_joints is None else np.asarray(reset_joints, float)
        self.calibrated, self.jaw = calibrated, jaw
        self.offsets_deg = np.zeros(5) if offsets_deg is None else np.asarray(offsets_deg, float)
        self.grasp_down = None          # SubgoalSolver: preferred grasp approach (None = straight down)
        self.grasp_close = None         # SubgoalSolver: preferred finger closing axis (None = any)

    @classmethod
    def load(cls, path=None, base_xy_yaw=None, bowl_xy=None, scene=False, obstacles=(), tcp=None, jaw=-.1):
        """config/calibration/bowl_arm_base.json (scripts/calibrate_bowl_arm.py --solve: T_spoonbase_bowlbase, joint
        offsets, optional reset_joints) if it exists, else a PLACEHOLDER base: `base_xy_yaw` (x, y, yaw deg,
        spoon-arm base frame, on the same table), default 0.30 m beyond the bowl on the radial line from the spoon
        arm, facing the bowl. (config/calibration/bowl_arm.json is the LeRobot MOTOR calibration, not a pose.)
        scene=True: the solvers' kinematics include the table (table_plane.json through the base pose), `obstacles`
        (bowl-arm-frame geoms, bowl_arm.box_obstacle / cylinder_obstacle) and the motor ranges; `tcp` (gripper-frame
        point) replaces the gripper frame as the end-effector."""
        from .. import bowl_arm as BA
        p = Path(path or BA.BASE_CAL)
        reset, off = None, None
        if base_xy_yaw is None and p.exists():
            j = json.loads(p.read_text())
            T, calibrated, reset, off = np.array(j['T_spoonbase_bowlbase']), True, j.get('reset_joints'), \
                j.get('model_joint_offsets_deg')
        else:
            if base_xy_yaw is None:
                b = np.asarray(bowl_xy if bowl_xy is not None else (.32, -.085), float)
                u = b/np.linalg.norm(b)
                base_xy_yaw = (*(b + .30*u), np.degrees(np.arctan2(-u[1], -u[0])))
            x, y, yaw = base_xy_yaw
            T, calibrated = BA.yaw_T(x, y, BA.GUESS_BASE_XYZ[2] if scene else 0., yaw), False
        kin = None
        if scene:
            kin = BA.arm_kinematics(T, obstacles)
            if BA.MOTOR_CAL.exists():
                kin.joint_limits_rad[:] = BA.JointMap(offsets_deg=off).limits(kin.joint_limits_rad)
            if tcp is not None:
                kin = BA.TCPKinematics(kin, tcp)
        return cls(T, reset, calibrated, jaw, kin, off)

    def to_arm(self, P):
        return (np.atleast_2d(P) - self.T[:3, 3]) @ self.T[:3, :3]

    def to_spoon(self, P):
        return np.atleast_2d(P) @ self.T[:3, :3].T + self.T[:3, 3]


def solve_tilt(arm, keypoints_spoon, theta_deg, r, opts=None, config=None, out=None, q_grasp=None, closing_inward=False,
               pre_tilt=0., approach='down'):
    """ReKep solve for the bowl arm: stage 1 grasp at keypoint 0, stage 2 tilt, path between them. 11 keypoints
    (bowl_keypoints(pivot=True)): the tilt is about the low-side foot (pivot constraints). q_grasp: skip stage 1
    (the arm already holds the bowl there). closing_inward: the fingers' closing axis (gripper z, from the fixed
    toward the moving jaw) must point into the bowl, so the fixed jaw and the gripper body stay outside the wall;
    stage 1 is re-solved locally from the roll-flipped grasp when it is not ('out': the moving jaw outside the wall
    instead, e.g. to leave wrist-roll range for a side-approach tilt). pre_tilt: the grasp's preferred approach
    is the vertical turned back by pre_tilt x theta about the tilt axis (0.5: the approach passes through vertical
    half way through the tilt, which keeps the wrist inside its range for a pivot tilt).
    approach='side': the claw lies horizontal along the rim tangent at the grip point (fingertips pointing away from
    the bowl-arm base, one finger inside and one outside the wall, closing across it), so the wrist roll turns the
    bowl about the tilt axis: a 5-joint arm can then tilt the bowl toward a side its own plane does not contain
    (e.g. grip the far side from the spoon arm, low side toward the spoon arm, with the bowl arm off to one side).
    Returns dict(q_grasp, q_tilt, path, ok, debug..., keypoints_tilted (spoon frame), achieved tilt)."""
    config = config or get_config()
    pivot = len(keypoints_spoon) == 11
    movable = MOVABLE_PIVOT if pivot else MOVABLE
    program = program_text(theta_deg, r, opts, pivot)
    out = Path(out) if out else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out/'output_raw.txt').write_text(program)
        meta = ConstraintGenerator._parse_and_save_constraints(program, out)
    else:
        import tempfile
        tmp = Path(tempfile.mkdtemp())
        meta = ConstraintGenerator._parse_and_save_constraints(program, tmp)
        out = tmp
    kp = arm.to_arm(keypoints_spoon)
    jaw = arm.jaw
    holder = SimpleNamespace(held=False, q=None)

    def grasp_cost(i):            # ReKep: 0 while the keypoint is held, 1 otherwise
        return 0. if holder.held else 1.
    fns = {s: {k: load_functions_from_txt((out/f'stage{s}_{k}_constraints.txt').read_text(), grasp_cost)
               for k in ('subgoal', 'path')} for s in (1, 2)}
    sub = SubgoalSolver(config['subgoal_solver'], arm)
    path = PathSolver(config['path_solver'], arm)
    r_dir = (kp[0] - kp[2])[:2]
    tangent = np.r_[-r_dir[1], r_dir[0], 0.]/np.linalg.norm(r_dir)     # fingers close across the rim wall
    if approach == 'side':
        t = tangent*np.sign(tangent @ np.r_[kp[0][:2], 0.]) if tangent @ np.r_[kp[0][:2], 0.] else tangent
        arm.grasp_down = t                                   # fingers point along the rim, away from the arm base
        # close across the wall (radial): gripper z (fixed -> moving jaw) inward, or outward for closing_inward='out'
        arm.grasp_close = (1. if closing_inward == 'out' else -1.)*np.r_[r_dir, 0.]/np.linalg.norm(r_dir)
        tangent = np.array([0, 0, 1.])                       # closing axis perpendicular to the vertical
    elif pre_tilt:
        from scipy.spatial.transform import Rotation
        d_low = (kp[1] - kp[0])
        d_low[2] = 0
        up = arm.T[:3, :3].T @ [0, 0, 1.]
        ax = np.cross(up, d_low/np.linalg.norm(d_low))
        arm.grasp_down = Rotation.from_rotvec(-pre_tilt*np.deg2rad(theta_deg)*ax/np.linalg.norm(ax)).as_matrix() @ -up
    if q_grasp is None:
        q_grasp, d1 = sub.solve(arm.reset_joints, jaw, kp, np.zeros(len(kp), bool), fns[1]['subgoal'], fns[1]['path'],
                                True, tangent, from_scratch=True)
        inward = np.r_[-r_dir, 0.]/np.linalg.norm(r_dir)
        z_in = lambda q: float(arm.kinematics.T_base_gripper(np.r_[q, jaw])[:3, 2] @ inward)
        want = closing_inward if closing_inward in ('in', 'out') else ('in' if closing_inward else None)
        if want is not None and (z_in(q_grasp) < 0) == (want == 'in'):
            lim = arm.kinematics.joint_limits_rad
            for flip in (np.pi, -np.pi):
                seed = q_grasp.copy()
                seed[4] += flip
                if not lim[4, 0] <= seed[4] <= lim[4, 1]:
                    continue
                q2, d2_ = sub.solve(arm.reset_joints, jaw, kp, np.zeros(len(kp), bool), fns[1]['subgoal'],
                                    fns[1]['path'], True, tangent, initial_guess=seed)
                if d2_['success'] and (z_in(q2) > 0) == (want == 'in'):
                    q_grasp, d1 = q2, d2_
                    break
        d1['closing_inward'] = z_in(q_grasp)
    else:
        q_grasp = np.asarray(q_grasp, float)[:5]
        d1 = dict(success=True, subgoal_violation=[], min_clearance=float(np.min(arm.kinematics.clearances(
            np.r_[q_grasp, jaw]))), given=True)
    arm.grasp_down = None
    arm.grasp_close = None
    holder.held = True
    q_tilt, d2 = sub.solve(q_grasp, jaw, kp, movable, fns[2]['subgoal'], fns[2]['path'], False, None,
                           from_scratch=True)
    dense, d3 = path.solve(q_grasp, q_tilt, jaw, kp, movable, fns[2]['path'])
    T0 = arm.kinematics.T_base_gripper(np.r_[q_grasp, jaw])
    T1 = arm.kinematics.T_base_gripper(np.r_[q_tilt, jaw])
    moved = transform_keypoints(T1 @ np.linalg.inv(T0), kp, movable)
    ks = arm.to_spoon(moved)
    axis = ks[2] - ks[3]
    from ..scoop.tilt import tilt_of
    th, az = tilt_of(axis)
    grip_err = float(np.linalg.norm(T0[:3, 3] - kp[0]))
    return dict(q_grasp=q_grasp, q_tilt=q_tilt, path=dense, keypoints_tilted=ks, theta_deg=th, az_deg=az,
                rim_center=ks[2], axis=axis/np.linalg.norm(axis), grip_err=grip_err,
                ok=bool(d1['success'] and d2['success'] and d3['success'] and grip_err < .005),
                grasp=d1, tilt=d2, path_debug=d3, program_dir=str(out), meta=meta)
