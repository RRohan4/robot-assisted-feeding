"""Helpers shared by the stages; ReKep keeps the same kind of helpers in utils.py."""
from pathlib import Path

import numpy as np
import yaml

CONFIG = Path(__file__).with_name('configs')/'config.yaml'


def get_config(path=None):
    return yaml.safe_load(Path(path or CONFIG).read_text())


def load_functions_from_txt(txt, get_grasping_cost_fn, food_clearance_fn=None):
    """Same contract as ReKep: execute a file of constraint functions and return them in definition order.
    Helpers the programs may call: get_grasping_cost_by_keypoint_idx(i) and food_clearance(keypoints)."""
    if not txt.strip():
        return []
    namespace = {'np': np, 'get_grasping_cost_by_keypoint_idx': get_grasping_cost_fn,
                 'food_clearance': food_clearance_fn}
    exec(txt, namespace)
    return [f for name, f in namespace.items() if name.startswith('stage') and callable(f)]


def smooth_hinge(violation, softness):
    """max(violation, 0) with the corner rounded over about `softness` (softplus), so the penalty's slope
    ramps from 0 to 1 instead of jumping where a constraint becomes active."""
    return softness*np.logaddexp(0., np.asarray(violation, float)/softness)


def food_clearance(keypoints, shape, plane_softness, food_softness, samples=10):
    """Smooth signed distance (m) from the food to the head; negative inside it.

    Head: `shape`, the convex hull of the fitted face (face_tracking.hull_planes) as planes in the face frame
    (origin at the mouth, keypoint 6; x along mouth -> feed point, 6 -> 7, horizontal; z up). Outside a convex
    shape the distance is about the largest of the distances to its planes (never more than the true
    distance, so conservative), taken here as a soft-max (temperature plane_softness). Food: `samples` points
    from end 1 to end 2 (keypoints 1 and 2), so the nearest point slides along it; nearest by soft-min
    (temperature food_softness, at most food_softness*log(samples) below the true minimum)."""
    out = (keypoints[7]-keypoints[6])/np.linalg.norm(keypoints[7]-keypoints[6])
    up = np.array([0., 0., 1.])
    frame = np.c_[out, np.cross(up, out), up]
    food = keypoints[1] + np.linspace(0., 1., samples)[:, None]*(keypoints[2]-keypoints[1])
    planes = ((food-keypoints[6]) @ frame) @ shape[:, :3].T + shape[:, 3]
    top = planes.max(1)
    d = top + plane_softness*np.log(np.sum(np.exp((planes-top[:, None])/plane_softness), axis=1))
    nearest = d.min()
    return float(nearest - food_softness*np.log(np.sum(np.exp(-(d-nearest)/food_softness))))


def normalize_vars(x, bounds):
    return 2*(np.asarray(x)-bounds[:, 0])/(bounds[:, 1]-bounds[:, 0]) - 1


def unnormalize_vars(x, bounds):
    return bounds[:, 0] + (np.asarray(x)+1)/2*(bounds[:, 1]-bounds[:, 0])


def transform_keypoints(T, keypoints, movable_mask):
    """Move the keypoints held by the gripper by T (candidate gripper pose relative to the current one)."""
    moved = keypoints.copy()
    moved[movable_mask] = keypoints[movable_mask] @ T[:3, :3].T + T[:3, 3]
    return moved


def quintic(f):
    """Zero velocity and acceleration at both ends."""
    return f**3*(10-15*f+6*f**2)


def interpolate_path(control_points, step):
    """Dense joint-space samples along consecutive control points (start excluded)."""
    dense = []
    for a, b in zip(control_points[:-1], control_points[1:]):
        n = max(1, int(np.ceil(np.max(np.abs(b-a))/step)))
        dense += [a + f*(b-a) for f in np.linspace(0, 1, n+1)[1:]]
    return np.array(dense)
