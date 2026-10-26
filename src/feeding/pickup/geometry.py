"""Production ray-plane reconstruction, independent of the simulator."""
from dataclasses import dataclass
import numpy as np
from .interfaces import Array, CameraCalibration, Kinematics, Observation


@dataclass(frozen=True)
class TableGeometry:
    normal: Array
    offset: float
    observed_surface_height: float
    workspace_min: Array
    workspace_max: Array

@dataclass(frozen=True)
class Reconstruction:
    points_base: Array
    camera_origin_base: Array
    rays_base: Array
    long_axis_base: Array
    grasp_point_base: Array


def reconstruct(pixels: Array, observation: Observation, calibration: CameraCalibration,
                kinematics: Kinematics, table: TableGeometry) -> Reconstruction:
    p = np.asarray(pixels, dtype=float)
    if p.shape != (3, 2) or not np.isfinite(p).all():
        raise ValueError('Expected three finite endpoint/endpoint/grasp pixels')
    if np.any(p < 0) or np.any(p >= [calibration.width, calibration.height]):
        raise ValueError('Keypoint outside image')
    K = np.asarray(calibration.intrinsics)
    if np.any(calibration.distortion):
        import cv2
        xy = cv2.undistortPoints(p.reshape(-1, 1, 2), K, calibration.distortion).reshape(-1, 2)
        rays_camera = np.c_[xy, np.ones(3)]
    else:
        rays_camera = np.linalg.solve(K, np.c_[p, np.ones(3)].T).T
    T = calibration.T_base_camera
    if T is None:
        T = kinematics.T_base_gripper(observation.joints_rad) @ calibration.T_gripper_camera
    rays = rays_camera @ T[:3, :3].T
    origin = T[:3, 3]
    denominator = rays @ table.normal
    if np.any(np.abs(denominator) < 1e-6):
        raise ValueError('Camera ray nearly parallel to observation plane')
    distance = (table.observed_surface_height - table.normal @ origin - table.offset) / denominator
    if not np.isfinite(distance).all() or np.any(distance <= 0):
        raise ValueError('Observation plane intersection behind camera or invalid')
    points = origin + distance[:, None] * rays
    if np.any(points < table.workspace_min) or np.any(points > table.workspace_max):
        raise ValueError('Reconstructed point outside permitted workspace')
    axis = points[1] - points[0]
    length = np.linalg.norm(axis)
    if length < 1e-4:
        raise ValueError('Breadstick endpoints are degenerate')
    return Reconstruction(points, origin.copy(), rays, axis / length, points[2].copy())
