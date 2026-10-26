"""Verify OpenCV wrapper recovers known intrinsics from varied board views."""
import cv2
import numpy as np
from feeding.checkerboard_calibration import calibrate
from feeding.hand_eye_calibration import board_points


def test_recovers_intrinsics():
    matrix = np.array([[500., 0, 640.], [0, 510., 360.], [0, 0, 1.]])
    rng = np.random.default_rng(7)
    corners = []
    for _ in range(20):
        rotation = rng.uniform(-.5, .5, 3)
        position = np.r_[rng.uniform(-.12, .02, 2), rng.uniform(.35, .65)]
        pixels, _ = cv2.projectPoints(board_points(), rotation, position, matrix, np.zeros(5))
        corners.append(pixels)
    result = calibrate(corners, (1280, 720))
    np.testing.assert_allclose(result['camera_matrix'], matrix, atol=.01)
    assert result['rms_reprojection_error_px'] < .001
    assert result['views'] == 20
