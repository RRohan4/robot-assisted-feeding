"""Point reconstruction for fingertip/table contact diagnostics."""
import cv2
import numpy as np


def plane_contact_in_gripper(pixel, intrinsics, distortion, T_base_camera,
                             plane_normal, plane_offset, T_base_gripper):
    """Map an image point known to touch a plane into the gripperframe."""
    pixel = np.asarray(pixel, dtype=float)
    if pixel.shape != (2,) or not np.isfinite(pixel).all():
        raise ValueError('Expected one finite image point')
    K = np.asarray(intrinsics, dtype=float)
    D = np.asarray(distortion, dtype=float)
    Tbc = np.asarray(T_base_camera, dtype=float)
    Tbg = np.asarray(T_base_gripper, dtype=float)
    normal = np.asarray(plane_normal, dtype=float)
    if (K.shape != (3, 3) or Tbc.shape != (4, 4) or Tbg.shape != (4, 4)
            or normal.shape != (3,) or not np.isfinite(K).all()
            or not np.isfinite(Tbc).all() or not np.isfinite(Tbg).all()
            or not np.isfinite(normal).all() or not np.isfinite(plane_offset)):
        raise ValueError('Invalid camera, gripper, or plane calibration')
    xy = cv2.undistortPoints(pixel.reshape(1, 1, 2), K, D).reshape(2)
    ray_camera = np.r_[xy, 1.]
    ray_base = Tbc[:3, :3] @ ray_camera
    denominator = normal @ ray_base
    if abs(denominator) < 1e-8:
        raise ValueError('Contact ray is parallel to the table plane')
    origin = Tbc[:3, 3]
    distance = -(normal @ origin + plane_offset)/denominator
    if distance <= 0:
        raise ValueError('Table-plane intersection is behind the camera')
    point_base = origin + distance*ray_base
    point_gripper = np.linalg.inv(Tbg) @ np.r_[point_base, 1.]
    return point_base, point_gripper[:3]
