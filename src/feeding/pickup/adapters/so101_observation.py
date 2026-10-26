"""Read-only SO-101 wrist observations in the shared model convention."""
import time
import cv2
import numpy as np
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from ...paths import CALIBRATION_DIR
from .so101_joint_mapping import motor_to_model
from .mujoco_model import JOINT_NAMES
from ..interfaces import Observation


class JointReader:
    def __init__(self, port, robot_id, offsets_deg):
        self.robot = SO101Follower(SO101FollowerConfig(port=port, id=robot_id,
            calibration_dir=CALIBRATION_DIR, use_degrees=True, disable_torque_on_disconnect=False))
        self.offsets = offsets_deg

    def connect(self):
        self.robot.bus.connect()
        if not self.robot.bus.is_calibrated:
            raise ValueError('Connected motor calibration differs from the saved robot calibration')

    def positions_deg(self):
        values = self.robot.bus.sync_read('Present_Position', num_retry=2)
        return np.array([values[name] for name in JOINT_NAMES[:5]])

    def observe(self, camera):
        before = self.positions_deg()
        frame = camera.async_read()
        after = self.positions_deg()
        if np.max(np.abs(after-before)) > .3:
            raise ValueError('Hold the arm still for a 3D observation')
        q = np.r_[motor_to_model((before+after)/2, self.offsets), 0.]
        return Observation(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), q, time.monotonic())

    def close(self):
        if self.robot.bus.is_connected:
            self.robot.bus.disconnect(disable_torque=False)
