"""Independent geometry checks, including a nonzero base/table offset."""
from dataclasses import replace
import cv2
import numpy as np
import pytest
from feeding.pickup.geometry import TableGeometry, reconstruct
from feeding.pickup.interfaces import CameraCalibration, Observation


class FixedKinematics:
    def T_base_gripper(self, q):
        # Non-identity gripper transform exercises calibration composition.
        T = np.eye(4)
        T[:3, 3] = [.15, .08, .3]
        return T


@pytest.fixture
def case():
    camera = np.eye(4)
    camera[:3, :3] = np.diag([1., -1., -1.])
    camera[:3, 3] = [.1, -.1, .5]
    model = FixedKinematics()
    mount = np.linalg.inv(model.T_base_gripper(None)) @ camera
    calibration = CameraCalibration(np.array([[500., 0, 320], [0, 500., 240], [0, 0, 1]]),
                                    np.zeros(5), mount, 640, 480)
    table = TableGeometry(np.array([0., 0., 1.]), -.05, .02, np.array([-1.]*3), np.array([1.]*3))
    truth = np.array([[.15, -.1, .07], [.25, -.1, .07], [.2, -.1, .07]])
    points_camera = (truth-camera[:3, 3]) @ camera[:3, :3]
    homogeneous = points_camera @ calibration.intrinsics.T
    pixels = homogeneous[:, :2] / homogeneous[:, 2, None]
    observation = Observation(np.zeros((480, 640, 3), dtype=np.uint8), np.zeros(6), 0.)
    return pixels, observation, calibration, model, table, truth, points_camera


def test_transform_and_nonzero_table_plane(case):
    p, o, c, k, t, truth, _ = case
    result = reconstruct(p, o, c, k, t)
    np.testing.assert_allclose(result.points_base, truth, atol=1e-12)
    np.testing.assert_allclose(result.long_axis_base, [1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(result.grasp_point_base, truth[2], atol=1e-12)


def test_distorted_pixels(case):
    _, o, c, k, t, truth, points_camera = case
    c = replace(c, distortion=np.array([.1, -.03, .001, -.002, .005]))
    p, _ = cv2.projectPoints(points_camera, np.zeros(3), np.zeros(3), c.intrinsics, c.distortion)
    np.testing.assert_allclose(reconstruct(p.reshape(3, 2), o, c, k, t).points_base, truth, atol=1e-8)


@pytest.mark.parametrize('bad', [np.zeros((2, 2)), np.full((3, 2), np.nan),
                                np.full((3, 2), -1.), np.full((3, 2), 640.)])
def test_invalid_pixels_rejected(case, bad):
    _, o, c, k, t, *_ = case
    with pytest.raises(ValueError):
        reconstruct(bad, o, c, k, t)


def test_parallel_rays_rejected(case):
    p, o, c, k, t, *_ = case
    mount = c.T_gripper_camera.copy()
    mount[:3, :3] = np.array([[0., 0, 1], [1., 0, 0], [0., 1, 0]])
    with pytest.raises(ValueError, match='parallel'):
        reconstruct(p, o, replace(c, T_gripper_camera=mount), k, t)


def test_behind_camera_rejected(case):
    p, o, c, k, t, *_ = case
    with pytest.raises(ValueError, match='behind'):
        reconstruct(p, o, c, k, replace(t, observed_surface_height=.6))


def test_workspace_rejected(case):
    p, o, c, k, t, *_ = case
    with pytest.raises(ValueError, match='workspace'):
        reconstruct(p, o, c, k, replace(t, workspace_max=np.array([.1, 1, 1])))


def test_degenerate_endpoints_rejected(case):
    p, o, c, k, t, *_ = case
    with pytest.raises(ValueError, match='degenerate'):
        reconstruct(np.repeat(p[2:3], 3, axis=0), o, c, k, t)


def test_grasp_prediction_is_preserved(case):
    p, o, c, k, t, truth, _ = case
    p = p.copy()
    p[2] = p[0]
    np.testing.assert_allclose(reconstruct(p, o, c, k, t).grasp_point_base, truth[0], atol=1e-12)


def test_external_camera_uses_fixed_calibration(case):
    p, o, c, k, t, truth, _ = case
    fixed = k.T_base_gripper(o.joints_rad) @ c.T_gripper_camera
    class NoWristFK:
        def T_base_gripper(self, q):
            raise AssertionError('Fixed-camera reconstruction must not use wrist FK')
    result = reconstruct(p, o, replace(c, T_base_camera=fixed), NoWristFK(), t)
    np.testing.assert_allclose(result.points_base, truth, atol=1e-12)
