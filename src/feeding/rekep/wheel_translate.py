"""Camera-registered planar bowl translation; planning only, no serial access.

The camera rim centre/axis register the bowl at the CURRENT hand pose, never at
the old grasp pose. The wheel may have rotated in the jaws during the rise.
Rigid transport is only a local planning approximation; measure again after
each bounded move. This program preserves lean and axle direction, allowing
the hand to turn about the axle. All coordinates are in the bowl-arm frame.
"""
import numpy as np

from . import wheel_side as WS
from .utils import get_config, interpolate_path, load_functions_from_txt, transform_keypoints

# 0 pinch, 1 axle endpoint, 2 camera rim centre, 3 lowest foot,
# 4 camera axis endpoint; 5 fixed origin, 6 fixed up endpoint,
# 7 fixed target centre, 8 fixed axle vector endpoint, 9 fixed axis endpoint.
MOV = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0], bool)


def camera_geometry(pose, metric_calibration=None):
    """Transform the estimator's measured table, rim and axis into arm frame."""
    from ..two_camera import CameraCal
    from ..paths import CALIBRATION_DIR
    import json
    from pathlib import Path
    if pose.get('frame') != 'metric (RealSense camera)' or pose.get('bowl_scale') != 1.0:
        raise ValueError('require metric two-camera pose at scale 1.0')
    T = CameraCal.load('realsense').T_base_camera
    # BowlPose.pose_to_arm first undoes the measured depth calibration along
    # pixel rays. Apply that SAME mapping to a local table patch before fitting
    # its plane; transforming the metric plane rigidly mixes coordinate systems.
    calibration = Path(metric_calibration) if metric_calibration else CALIBRATION_DIR / Path(pose['calib']).name
    dc = json.loads(calibration.read_text())['depth_correction']['realsense']
    n, d = pose['table']; n = np.asarray(n, float)
    c = np.asarray(pose['rim_centre'], float)
    p = c - (c @ n + d)*n
    tangent = np.cross(n, [1., 0., 0.])
    if np.linalg.norm(tangent) < .1:
        tangent = np.cross(n, [0., 1., 0.])
    tangent /= np.linalg.norm(tangent)
    lateral = np.cross(n, tangent)
    points = np.array([p + x*tangent + y*lateral for x in (-.05, 0., .05) for y in (-.05, 0., .05)])
    z = points[:, 2:3]
    raw = points * ((z - dc['b']) / dc['a']) / z
    mapped = raw @ T[:3, :3].T + T[:3, 3]
    origin = mapped.mean(0)
    up = np.linalg.svd(mapped - origin)[2][-1]
    if up @ (T[:3, :3] @ n) < 0:
        up = -up
    return (np.asarray(pose['rim_centre_arm'], float), np.asarray(pose['axis_arm'], float),
            up, float(-up @ origin))


def camera_contact(pose):
    """Lowest scanned-profile point, mapped with the estimator's calibration.

    This avoids applying metric bowl dimensions directly in the arm's raw-depth
    calibration frame. No projection or offset is used to make contact fit.
    """
    import json
    from pathlib import Path
    from ..paths import PROJECT_ROOT, CALIBRATION_DIR
    from ..two_camera import CameraCal
    profile_name = pose.get('profile', {}).get('path')
    if profile_name:
        profile = PROJECT_ROOT / 'config' / Path(profile_name).name
    else:
        rc = json.loads((PROJECT_ROOT/'config/scoop_real.json').read_text())
        profile = PROJECT_ROOT / rc['bowl_profile']
    rh = np.asarray(json.loads(profile.read_text())['outer_rh'], float)
    n, _ = pose['table']; n = np.asarray(n, float)
    axis = np.asarray(pose['axis'], float)
    c = np.asarray(pose['rim_centre'], float)
    direction = -n + (n @ axis)*axis
    direction /= max(np.linalg.norm(direction), 1e-9)
    points = c + rh[:, 1, None]*axis + rh[:, 0, None]*direction
    point = points[np.argmin(points @ n)]
    dc = json.loads((CALIBRATION_DIR/Path(pose['calib']).name).read_text())['depth_correction']['realsense']
    raw = point*((point[2]-dc['b'])/dc['a'])/point[2]
    T = CameraCal.load('realsense').T_base_camera
    return T[:3, :3] @ raw + T[:3, 3]


PROGRAM = '''\
# Translate the gripped bowl on the table, preserving its measured lean.
num_stages = 3
### stage 3 sub-goal constraints
def stage3_subgoal_constraint1(end_effector, keypoints):
    """Camera-registered rim centre goes to the planar target."""
    return np.linalg.norm(keypoints[2] - keypoints[7]) - {position_tol}
### stage 3 path constraints
def stage3_path_constraint1(end_effector, keypoints):
    """Keep the wheel grasped."""
    return get_grasping_cost_by_keypoint_idx(0)
def stage3_path_constraint2(end_effector, keypoints):
    """Keep the camera-registered lowest foot on the table."""
    up = (keypoints[6] - keypoints[5]) / .1
    return abs((keypoints[3] - keypoints[5]) @ up) - {foot_tol}
def stage3_path_constraint3(end_effector, keypoints):
    """Preserve camera bowl axis (tilt and low side), not hand roll."""
    return np.linalg.norm(keypoints[4] - keypoints[2] - (keypoints[9] - keypoints[5])) - {direction_tol}
def stage3_path_constraint4(end_effector, keypoints):
    """Keep the pinch axle direction; the wheel can spin about it."""
    return np.linalg.norm(keypoints[1] - keypoints[0] - (keypoints[8] - keypoints[5])) - {direction_tol}
def stage3_path_constraint5(end_effector, keypoints):
    """Bound travel of the bowl centre from its measured start."""
    return np.linalg.norm(keypoints[2] - keypoints[7]) - {travel_band}
grasp_keypoints = [0, -1, -1]
release_keypoints = [-1, -1, -1]
'''


def keypoints(A, q_from, centre, axis, up, table_offset, delta, foot_r=.045, axis_h=.065, contact=None,
              max_translation=.035):
    centre, axis, up, delta = [np.asarray(v, float) for v in (centre, axis, up, delta)]
    axis = axis / np.linalg.norm(axis)
    up = up / np.linalg.norm(up)
    if not np.isfinite(np.r_[centre, axis, up, delta, table_offset]).all():
        raise ValueError('nonfinite camera geometry')
    if abs(delta @ up) > 1e-6 or np.linalg.norm(delta) > max_translation:
        raise ValueError(f'translation must be planar and at most {max_translation*1e3:g} mm')
    T = A.kin.T_base_gripper(np.r_[q_from[:5], A.jaw_hold])
    bottom = centre - axis_h * axis
    # Lowest point on a ring normal to the observed bowl axis.
    down = -up + (up @ axis) * axis
    foot = bottom + foot_r * down / max(np.linalg.norm(down), 1e-9)
    if contact is not None:
        foot = np.asarray(contact, float)
    height = float(foot @ up + table_offset)
    if abs(height) > .003:
        raise ValueError(f'camera bowl/table geometry disagrees by {height*1e3:.1f} mm')
    origin = foot - height*up  # fixed table reference; the foot itself is unmodified
    return np.array([T[:3, 3], T[:3, 3] + .1*T[:3, 2], centre, foot, centre + .1*axis,
                     origin, origin + .1*up, centre + delta, origin + .1*T[:3, 2], origin + .1*axis])


def carried(A, kp, q_from, q):
    T0 = A.kin.T_base_gripper(np.r_[q_from[:5], A.jaw_hold])
    T = A.kin.T_base_gripper(np.r_[q[:5], A.jaw_hold])
    return transform_keypoints(T @ np.linalg.inv(T0), kp, MOV)


def solve(A, q_from, centre, axis, up, table_offset, delta, config=None, contact=None, max_translation=.035):
    config = config or get_config()
    q_from = np.asarray(q_from, float)[:5]
    delta = np.asarray(delta, float)
    kp = keypoints(A, q_from, centre, axis, up, table_offset, delta, contact=contact, max_translation=max_translation)
    # Solver accepts <=3 mm by default; use zero bands and independently
    # validate every dense waypoint below (including the start).
    text = PROGRAM.format(position_tol=0., foot_tol=0., direction_tol=0.,
                          travel_band=float(np.linalg.norm(delta) + .003))
    fs = load_functions_from_txt(text.split('### stage 3 sub-goal constraints')[1].split('### stage 3 path')[0], lambda i: 0.)
    fp = load_functions_from_txt(text.split('### stage 3 path constraints')[1].split('grasp_keypoints')[0], lambda i: 0.)
    sub, path = WS._solvers(A, config)
    qs, ds = sub.solve(q_from, A.jaw_hold, kp, MOV, fs, fp, False, None, initial_guess=q_from)
    dense, dp = path.solve(q_from, qs, A.jaw_hold, kp, MOV, fp, from_scratch=False)
    dense = interpolate_path(np.vstack([q_from, dense]), config['path_solver']['interpolate_step_rad'])
    states = [carried(A, kp, q_from, q) for q in dense]
    costs = np.array([[f(k[0], k) for f in fp] for k in states])
    error = float(np.linalg.norm(states[-1][2] - kp[7]))
    clearance = min(float(np.min(A.kin.clearances(np.r_[q, A.jaw_hold]))) for q in dense)
    ok = bool(ds['success'] and dp['success'] and error <= .003 and costs.max() <= .003 and clearance >= 0.)
    return dict(ok=ok, q=qs, path=dense, position_error_m=error, clearance_m=clearance,
                path_constraint_max_m=float(costs.max()), program=text, keypoints=kp,
                subgoal_success=bool(ds['success']), path_success=bool(dp['success']))
