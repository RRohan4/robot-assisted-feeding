"""Test-only ground-truth point generation and scoring. No controller imports."""
import mujoco
import numpy as np


class ProjectedKeypoints:
    def __init__(self, simulation):
        self.sim = simulation

    def truth_points(self):
        body = self.sim.model.body('breadstick').id
        length, _, height = self.sim.config['breadstick_size']
        local = np.array([[-length*.4, 0, height/2], [length*.4, 0, height/2], [0, 0, height/2]])
        return local @ self.sim.data.xmat[body].reshape(3, 3).T + self.sim.data.xpos[body]

    def pixels(self, observation):
        camera = self.sim.model.camera(self.sim.config.get('camera', 'wrist_cam')).id
        R = self.sim.data.cam_xmat[camera].reshape(3, 3) @ np.diag([1., -1., -1.])
        c = self.sim.data.cam_xpos[camera]
        truth = self.truth_points()
        camera_points = (truth-c) @ R
        if np.any(camera_points[:, 2] <= 0):
            raise ValueError('Breadstick behind camera')
        homogeneous = camera_points @ self.sim.calibration.intrinsics.T
        pixels = homogeneous[:, :2] / homogeneous[:, 2, None]
        # Raycast against visible geometry, excluding duplicate collision proxies.
        for point in truth:
            direction = point-c
            distance = np.linalg.norm(direction)
            geomid = np.array([-1], dtype=np.int32)
            hit = mujoco.mj_ray(self.sim.model, self.sim.data, c, direction/distance,
                                np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8), 1, int(self.sim.model.cam_bodyid[camera]), geomid)
            if geomid[0] != self.sim.model.geom('breadstick_geom').id or abs(hit-distance) > 0.001:
                raise ValueError('Breadstick keypoint occluded')
        return pixels
