"""Helpers shared by the stages; ReKep keeps the same kind of helpers in utils.py."""
from pathlib import Path

import numpy as np
import yaml

CONFIG = Path(__file__).with_name('configs')/'config.yaml'


def get_config(path=None):
    return yaml.safe_load(Path(path or CONFIG).read_text())


def load_functions_from_txt(txt, get_grasping_cost_fn):
    """Same contract as ReKep: execute a file of constraint functions and return them in definition order."""
    if not txt.strip():
        return []
    namespace = {'np': np, 'get_grasping_cost_by_keypoint_idx': get_grasping_cost_fn}
    exec(txt, namespace)
    return [f for name, f in namespace.items() if name.startswith('stage') and callable(f)]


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
