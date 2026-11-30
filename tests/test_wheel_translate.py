"""Synthetic geometry tests; no hardware, perception server, or physics jobs."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from feeding.rekep import wheel_translate as TR
from feeding.rekep.utils import load_functions_from_txt


def fixture_geometry():
    A = SimpleNamespace(jaw_hold=0., kin=SimpleNamespace(T_base_gripper=lambda q: np.eye(4)))
    axis = np.array([np.sin(.2), 0., np.cos(.2)])
    centre = .065*axis + [0., 0., .045*np.sin(.2)]
    kp = TR.keypoints(A, np.zeros(5), centre, axis, [0., 0., 1.], 0., [.02, 0., 0.])
    program = TR.PROGRAM.format(position_tol=0., foot_tol=0., direction_tol=0., travel_band=.023)
    sub = load_functions_from_txt(program.split('### stage 3 sub-goal constraints')[1].split('### stage 3 path')[0], lambda i: 0.)
    path = load_functions_from_txt(program.split('### stage 3 path constraints')[1].split('grasp_keypoints')[0], lambda i: 0.)
    return A, kp, sub, path


def test_translation_keeps_foot_and_lean_but_reaches_target():
    _, kp, sub, path = fixture_geometry()
    for x in np.linspace(0., .02, 11):
        moved = kp.copy(); moved[TR.MOV] += [x, 0., 0.]
        assert max(f(moved[0], moved) for f in path) <= 1e-10
    assert sub[0](moved[0], moved) < 1e-10
    assert sub[0](kp[0], kp) == pytest.approx(.02)


@pytest.mark.parametrize('kind', ['lift', 'yaw', 'tilt', 'overshoot'])
def test_unsafe_motion_is_not_a_planar_translation(kind):
    _, kp, _, path = fixture_geometry()
    moved = kp.copy()
    if kind == 'lift':
        moved[TR.MOV] += [0., 0., .015]
    elif kind == 'overshoot':
        moved[TR.MOV] += [.06, 0., 0.]
    else:
        R = Rotation.from_euler('z' if kind == 'yaw' else 'y', 20, degrees=True).as_matrix()
        moved[TR.MOV] = (kp[TR.MOV] - kp[0]) @ R.T + kp[0]
    assert max(f(moved[0], moved) for f in path) > .003


def test_contact_residual_is_preserved_instead_of_projected_away():
    A, kp, _, _ = fixture_geometry()
    contact = np.array([0., 0., .002])
    new = TR.keypoints(A, np.zeros(5), kp[2], (kp[4]-kp[2])/.1, [0., 0., 1.], 0., [.01, 0., 0.], contact=contact)
    assert np.array_equal(new[3], contact)
    assert new[5, 2] == 0.
    with pytest.raises(ValueError, match='disagrees'):
        TR.keypoints(A, np.zeros(5), kp[2], (kp[4]-kp[2])/.1, [0., 0., 1.], 0., [.01, 0., 0.], contact=[0, 0, .008])


def test_camera_table_transform_preserves_signed_height(monkeypatch, tmp_path):
    from feeding.two_camera import CameraCal
    R = Rotation.from_euler('xy', [20, -10], degrees=True).as_matrix()
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = [.3, -.2, .5]
    monkeypatch.setattr(CameraCal, 'load', lambda name: SimpleNamespace(T_base_camera=T))
    n = np.array([0., 0., 1.]); p = np.array([.1, .2, .7])
    import json
    calibration = tmp_path / 'metric.json'
    calibration.write_text(json.dumps(dict(depth_correction=dict(realsense=dict(a=1., b=0.)))))
    pose = dict(frame='metric (RealSense camera)', bowl_scale=1., table=[n, -.6], rim_centre=p,
                rim_centre_arm=R @ p + T[:3, 3], axis_arm=R @ n)
    c, axis, up, d = TR.camera_geometry(pose, calibration)
    assert c @ up + d == pytest.approx(.1)
    pose['bowl_scale'] = .94
    with pytest.raises(ValueError, match='scale 1.0'):
        TR.camera_geometry(pose, calibration)


def test_measured_depth_calibration_applies_to_table_too(monkeypatch, tmp_path):
    from feeding.two_camera import CameraCal
    import json
    monkeypatch.setattr(CameraCal, 'load', lambda name: SimpleNamespace(T_base_camera=np.eye(4)))
    calibration = tmp_path / 'metric.json'
    calibration.write_text(json.dumps(dict(depth_correction=dict(realsense=dict(a=.8, b=.06)))))
    # A frontoparallel plane has an analytic inverse-calibration depth.
    pose = dict(frame='metric (RealSense camera)', bowl_scale=1., table=[[0, 0, 1], -.7],
                rim_centre=[0, 0, .8], rim_centre_arm=[0, 0, (.8-.06)/.8], axis_arm=[0, 0, 1])
    c, _, up, d = TR.camera_geometry(pose, calibration)
    assert d == pytest.approx(-(.7-.06)/.8)
    assert c @ up + d == pytest.approx(.1/.8)


def test_invalid_table_contact_and_nonplanar_goals_are_rejected():
    A, _, _, _ = fixture_geometry()
    with pytest.raises(ValueError, match='disagrees'):
        TR.keypoints(A, np.zeros(5), [0., 0., .2], [0., 0., 1.], [0., 0., 1.], 0., [.01, 0., 0.])
    with pytest.raises(ValueError, match='planar'):
        TR.keypoints(A, np.zeros(5), [0., 0., .065], [0., 0., 1.], [0., 0., 1.], 0., [0., 0., .01])
