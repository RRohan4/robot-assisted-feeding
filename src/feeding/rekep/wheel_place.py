"""Offline ReKep placement with position AND bowl lean as decision variables.

Camera-registered scanned body points supply table support throughout the path;
the contact point can migrate as the bowl tilts. Rigid body transport is a local
planning approximation, not a model of wheel friction or physical grip slip.
"""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import wheel_side as WS, wheel_translate as TR
from .utils import get_config, interpolate_path, load_functions_from_txt, transform_keypoints


PROGRAM = '''\
num_stages = 3
### stage 3 sub-goal constraints
def stage3_subgoal_constraint1(end_effector, keypoints):
    """Camera-registered rim centre at the target position."""
    return np.linalg.norm(keypoints[2] - keypoints[6])
def stage3_subgoal_constraint2(end_effector, keypoints):
    """Bowl opening axis at the target tilt and low-side direction."""
    return np.linalg.norm(keypoints[3] - keypoints[2] - (keypoints[7] - keypoints[4]))
def stage3_subgoal_constraint3(end_effector, keypoints):
    """Wheel axle turned about the table normal by the requested azimuth (horizontal parts): the wheel spins in the
    jaws, so the low side only turns if the AXLE turns (Rohan, Nov 30 run 8: a rigid-bowl solve turned the lean with
    lift/elbow and the pan moved 2.7 deg)."""
    up = (keypoints[5] - keypoints[4]) / .1
    a = keypoints[1] - keypoints[0]; g = keypoints[8] - keypoints[4]
    return np.linalg.norm((a - (a @ up)*up) - (g - (g @ up)*up))
### stage 3 path constraints
def stage3_path_constraint1(end_effector, keypoints):
    """Wheel stays grasped."""
    return get_grasping_cost_by_keypoint_idx(0)
def stage3_path_constraint2(end_effector, keypoints):
    """Scanned body's lowest point stays on the measured table."""
    up = (keypoints[5] - keypoints[4]) / .1
    return abs(np.min((keypoints[11:] - keypoints[4]) @ up))
def stage3_path_constraint3(end_effector, keypoints):
    """Lean stays in a band between its observed and requested axes."""
    a = keypoints[3] - keypoints[2]
    start = keypoints[9] - keypoints[4]
    goal = keypoints[7] - keypoints[4]
    return np.linalg.norm(a-start) + np.linalg.norm(a-goal) - np.linalg.norm(start-goal) - .003
# Spin of the round bowl about its own axis is free, as in wheel_swing.
# Grasped wheel/axle keypoints still move rigidly with the hand; prescribing
# a particular final axle would add an unnecessary sixth pose requirement
# to this five-joint arm.
grasp_keypoints = [0, -1, -1]
release_keypoints = [-1, -1, -1]
'''


def registration(pose, tilt, azimuth_offset):
    from ..paths import PROJECT_ROOT, CALIBRATION_DIR
    from ..two_camera import CameraCal
    centre, axis, up, d = TR.camera_geometry(pose)
    rc = json.loads((PROJECT_ROOT/'config/scoop_real.json').read_text())
    profile = json.loads((PROJECT_ROOT/rc['bowl_profile']).read_text())
    rh = np.asarray(profile['outer_rh'])
    rh = rh[np.linspace(0, len(rh)-1, 24).astype(int)]
    n = np.asarray(pose['axis']); n /= np.linalg.norm(n)
    nt = np.asarray(pose['table'][0]); nt /= np.linalg.norm(nt)
    low = n - (n @ nt)*nt
    if np.linalg.norm(low) < 1e-5:
        raise ValueError('flat reference has no observed low-side direction')
    low /= np.linalg.norm(low)
    az = np.deg2rad(azimuth_offset)
    low_goal = np.cos(az)*low + np.sin(az)*np.cross(nt, low)
    goal_metric_axis = np.cos(np.deg2rad(tilt))*nt + np.sin(np.deg2rad(tilt))*low_goal
    u = np.cross(n, [1., 0., 0.])
    if np.linalg.norm(u) < .1:
        u = np.cross(n, [0., 1., 0.])
    u /= np.linalg.norm(u); v = np.cross(n, u)
    angles = np.linspace(0, 2*np.pi, 36, endpoint=False)
    body = np.vstack([r*(np.cos(angles)[:, None]*u + np.sin(angles)[:, None]*v) + h*n for r, h in rh])
    c = np.asarray(pose['rim_centre'])
    dc = json.loads((CALIBRATION_DIR/Path(pose['calib']).name).read_text())['depth_correction']['realsense']
    T = CameraCal.load('realsense').T_base_camera

    def to_arm(points):
        z = points[:, 2:3]
        raw = points*((z-dc['b'])/dc['a'])/z
        return raw @ T[:3, :3].T + T[:3, 3]

    body = to_arm(body + c)
    # Map the target rim and refit its normal exactly as BowlPose.pose_to_arm.
    Rmetric = Rotation.align_vectors([goal_metric_axis], [n])[0].as_matrix()
    ring = c + (profile['rim_inner_diameter_m']/2)*(np.cos(angles)[:, None]*u + np.sin(angles)[:, None]*v) @ Rmetric.T
    ring = to_arm(ring)
    target_axis = np.linalg.svd(ring-ring.mean(0))[2][-1]
    if target_axis @ (T[:3, :3] @ goal_metric_axis) < 0:
        target_axis = -target_axis
    return centre, axis, up, d, body, target_axis


def solve(A, q_from, pose, xy_spoon, tilt, azimuth_offset, path_tol=.003):
    from .. import bowl_arm as BA
    centre, axis, up, d, body, target_axis = registration(pose, tilt, azimuth_offset)
    q_from = np.asarray(q_from, float)[:5]
    rotation = Rotation.align_vectors([target_axis], [axis/np.linalg.norm(axis)])[0].as_matrix()
    S = BA.load_base()['T']
    up_s = S[:3, :3] @ up
    current_s = S[:3, :3] @ centre + S[:3, 3]
    delta_s = np.r_[np.asarray(xy_spoon) - current_s[:2], 0.]
    delta_s[2] = -delta_s[:2] @ up_s[:2]/up_s[2]
    target = centre + S[:3, :3].T @ delta_s
    # Contact sets HEIGHT; horizontal x/y are preserved in the spoon frame.
    rotated_body = (body-centre) @ rotation.T
    support_error = float(np.min((rotated_body+target) @ up + d))
    target_s = S[:3, :3] @ target + S[:3, 3]
    target_s[2] -= support_error/up_s[2]
    target = S[:3, :3].T @ (target_s - S[:3, 3])
    if np.linalg.norm(target-centre) > .1:
        raise ValueError('offline placement exceeds 100 mm domain')
    origin = centre - (centre @ up + d)*up
    Tg = A.kin.T_base_gripper(np.r_[q_from, A.jaw_hold])
    axle = .1*Tg[:3, 2]
    # the requested axle: the current one turned about the table normal by the azimuth (same sign as the low side).
    # Arm-frame `up` vs the camera-frame table normal of `registration`: both point up, so the sense matches
    # (a rotation by +az about up turns the low side +az).
    axle_goal = Rotation.from_rotvec(np.deg2rad(azimuth_offset)*up/np.linalg.norm(up)).apply(axle)
    kp = np.vstack([Tg[:3, 3], Tg[:3, 3]+axle, centre, centre+.1*axis,
                    origin, origin+.1*up, target, origin+.1*target_axis,
                    origin+axle_goal, origin+.1*axis, origin+axle, body])
    mov = np.r_[[True]*4, [False]*7, [True]*len(body)]
    fs = load_functions_from_txt(PROGRAM.split('### stage 3 sub-goal constraints')[1].split('### stage 3 path')[0], lambda i: 0.)
    fp = load_functions_from_txt(PROGRAM.split('### stage 3 path constraints')[1].split('grasp_keypoints')[0], lambda i: 0.)
    config = get_config(); sub, path = WS._solvers(A, config)
    # seeds: the current joints, and the pan turned by the azimuth (+pan = clockwise from above = negative azimuth).
    # SLSQP from the current joints alone stalled at pan -1.5 deg on a -30 deg turn (run 9, Nov 30)
    seeds = [q_from] + ([np.r_[q_from[0] - np.deg2rad(azimuth_offset), q_from[1:]]] if abs(azimuth_offset) > 1 else [])
    best = None
    for q0_ in seeds:
        qs_, ds_ = sub.solve(q_from, A.jaw_hold, kp, mov, fs, fp, False, None, initial_guess=q0_)
        T_ = A.kin.T_base_gripper(np.r_[qs_, A.jaw_hold])
        e_ = max(f(k[0], k) for k in [transform_keypoints(T_ @ np.linalg.inv(Tg), kp, mov)] for f in fs)
        if best is None or (ds_['success'], -e_) > (best[1]['success'], -best[2]):
            best = (qs_, ds_, e_)
    qs, ds = best[:2]
    dense, dp = path.solve(q_from, qs, A.jaw_hold, kp, mov, fp, from_scratch=False)
    dense = interpolate_path(np.vstack([q_from, dense]), config['path_solver']['interpolate_step_rad'])

    def carried(q):
        T = A.kin.T_base_gripper(np.r_[q, A.jaw_hold])
        return transform_keypoints(T @ np.linalg.inv(Tg), kp, mov)

    states = [carried(q) for q in dense]
    costs = np.array([[f(k[0], k) for f in fp] for k in states])
    errors = [f(states[-1][0], states[-1]) for f in fs]
    clr = min(float(np.min(A.kin.clearances(np.r_[q, A.jaw_hold]))) for q in dense)
    ok = bool(ds['success'] and dp['success'] and max(errors) <= .003 and costs.max() <= path_tol and clr >= 0)
    return dict(ok=ok, q=qs, axle_error_m=float(errors[2]) if len(errors) > 2 else 0., path=dense, position_error_m=float(errors[0]), clearance_m=clr,
                path_constraint_max_m=float(costs.max()), subgoal_success=bool(ds['success']),
                path_success=bool(dp['success']), target_spoon_xyz=target_s,
                target_axis_spoon=S[:3, :3] @ target_axis)
