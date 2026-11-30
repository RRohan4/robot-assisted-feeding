"""Synthetic support/angle checks for the offline joint-pose program."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from feeding.rekep.wheel_place import PROGRAM
from feeding.rekep.utils import load_functions_from_txt


def constraints():
    sub = load_functions_from_txt(PROGRAM.split('### stage 3 sub-goal constraints')[1].split('### stage 3 path')[0], lambda i: 0.)
    path = load_functions_from_txt(PROGRAM.split('### stage 3 path constraints')[1].split('grasp_keypoints')[0], lambda i: 0.)
    return sub, path


def points():
    kp = np.zeros((15, 3))
    kp[5] = [0., 0., .1]
    kp[2] = kp[6] = [0., 0., .065]
    kp[3] = kp[2] + [0., 0., .1]
    kp[7] = kp[9] = [0., 0., .1]
    kp[11:] = [[-.04, -.04, 0.], [-.04, .04, 0.], [.04, -.04, 0.], [.04, .04, 0.]]
    return kp


def test_table_support_can_move_to_a_different_body_point():
    _, path = constraints()
    kp = points()
    assert path[1](kp[0], kp) == 0.
    R = Rotation.from_euler('y', 20, degrees=True).as_matrix()
    moved = kp.copy()
    moved[11:] = kp[11:] @ R.T
    moved[11:, 2] -= moved[11:, 2].min()
    assert path[1](moved[0], moved) == pytest.approx(0.)
    assert moved[11, 2] > .02  # original contact has lifted; another point supports it


@pytest.mark.parametrize('height', [-.01, .01])
def test_table_penetration_and_floating_are_both_rejected(height):
    _, path = constraints()
    kp = points(); kp[11:, 2] += height
    assert path[1](kp[0], kp) > .003


def test_correct_position_does_not_excuse_wrong_bowl_angle():
    sub, _ = constraints()
    kp = points()
    assert sub[0](kp[0], kp) == 0.
    kp[7] = Rotation.from_euler('y', 15, degrees=True).apply([0, 0, .1])
    assert sub[1](kp[0], kp) > .02


def test_round_bowl_spin_is_not_an_extra_pose_requirement():
    sub, path = constraints()
    kp = points()
    R = Rotation.from_euler('z', 45, degrees=True).as_matrix()
    moved = kp.copy()
    moved[:4] = (kp[:4]-kp[2]) @ R.T + kp[2]
    moved[11:] = (kp[11:]-kp[2]) @ R.T + kp[2]
    assert max(f(moved[0], moved) for f in sub) < 1e-10
    assert max(f(moved[0], moved) for f in path) < 1e-10
