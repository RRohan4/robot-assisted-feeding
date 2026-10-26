import numpy as np
import pytest
from feeding.pickup.diagnostics.fingertip_geometry import plane_contact_in_gripper


def test_plane_contact_pixel_maps_through_camera_and_gripper_frames():
    K = np.array([[100., 0., 50.], [0., 100., 50.], [0., 0., 1.]])
    T_base_camera = np.eye(4)
    T_base_camera[:3, :3] = np.diag([1., -1., -1.])
    T_base_camera[2, 3] = 1.
    T_base_gripper = np.eye(4)
    T_base_gripper[:3, 3] = [.1, .2, .3]

    point_base, point_gripper = plane_contact_in_gripper(
        [50., 50.], K, np.zeros(5), T_base_camera,
        [0., 0., 1.], 0., T_base_gripper)

    np.testing.assert_allclose(point_base, [0., 0., 0.])
    np.testing.assert_allclose(point_gripper, [-.1, -.2, -.3])


def test_plane_contact_rejects_parallel_ray():
    K = np.eye(3)
    T_base_camera = np.eye(4)
    T_base_camera[2, 3] = 1.
    T_base_camera[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    with pytest.raises(ValueError, match='parallel'):
        plane_contact_in_gripper([0., 0.], K, np.zeros(5), T_base_camera,
            [0., 0., 1.], 0., np.eye(4))
