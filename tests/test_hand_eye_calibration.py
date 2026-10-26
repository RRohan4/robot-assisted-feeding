"""Known-transform checks for the OpenCV calibration wrapper, without hardware."""
import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from feeding.hand_eye_calibration import board_points, solve


def synthetic_session():
    def T(rotation, translation):
        result = np.eye(4)
        result[:3, :3], result[:3, 3] = rotation, translation
        return result
    camera_to_gripper = T(Rotation.from_euler('xyz', [5, 15, -10], degrees=True).as_matrix(), [.03, -.02, .08])
    base_board = T(np.eye(3), [.1, -.1, 0.])
    K = np.array([[500., 0, 640], [0, 500., 360], [0, 0, 1]])
    session = {'board': {'columns': 6, 'rows': 9, 'square_m': .025},
               'intrinsics': {'camera_matrix': K.tolist(), 'distortion_coefficients': [0.]*5,
                              'image_size': {'width': 1280, 'height': 720}}, 'samples': []}
    rng = np.random.default_rng(17)
    for _ in range(20):
        orientation = Rotation.from_euler('xyz', rng.uniform(-20, 20, 3), degrees=True).as_matrix()
        base_camera = T(orientation @ np.diag([1., -1., -1.]),
                        np.array([.16, 0., .4])+rng.uniform(-.04, .04, 3))
        camera_board = np.linalg.inv(base_camera) @ base_board
        pixels, _ = cv2.projectPoints(board_points(), cv2.Rodrigues(camera_board[:3, :3])[0],
                                     camera_board[:3, 3], K, np.zeros(5))
        session['samples'].append({'corners_px': pixels.reshape(-1, 2).tolist(),
            'T_base_gripper': (base_camera @ np.linalg.inv(camera_to_gripper)).tolist()})
    return session, camera_to_gripper


def test_recovers_camera_to_gripper_with_correct_metric_scale():
    session, expected = synthetic_session()
    result = solve(session)
    np.testing.assert_allclose(result['T_gripper_camera'], expected, atol=1e-5)
    assert result['stationary_board_translation_rms_mm'] < .01
    assert result['stationary_board_rotation_rms_deg'] < .01
    assert result['board_reprojection_rms_px'] < .001
    assert board_points().shape == (54, 3)
    np.testing.assert_allclose(board_points()[-1], [.125, .2, 0.])


def test_requires_pose_pairs():
    session, _ = synthetic_session()
    session['samples'] = session['samples'][:2]
    with pytest.raises(ValueError, match='three'):
        solve(session)


def test_identical_poses_are_not_a_calibration():
    session, _ = synthetic_session()
    session['samples'] = [session['samples'][0]]*5
    with pytest.raises(ValueError, match='degenerate'):
        solve(session)


def test_validation_holds_transform_fixed(monkeypatch):
    session, expected = synthetic_session()
    def must_not_refit(*args, **kwargs):
        pytest.fail('Validation must not fit a new hand-eye transform')
    monkeypatch.setattr(cv2, 'calibrateHandEye', must_not_refit)
    result = solve(session, expected)
    assert result['method'] == 'Fixed-transform validation'
    assert result['stationary_board_translation_rms_mm'] < .01
    np.testing.assert_array_equal(result['T_gripper_camera'], expected)
    wrong = expected.copy()
    wrong[:3, 3] += [.05, -.03, .02]
    assert solve(session, wrong)['stationary_board_translation_rms_mm'] > 5
