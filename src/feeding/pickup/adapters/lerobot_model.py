"""LeRobot FK/IK in the existing calibrated grasp frame, with collision queries."""
import numpy as np
from lerobot.model.kinematics import RobotKinematics

from .mujoco_model import JOINT_NAMES, PROJECT_ROOT, MujocoKinematics

ROBOT_URDF = PROJECT_ROOT / 'sim/vendor/lerobot_so101/so101_new_calib.urdf'
# Fixed transform from the URDF's gripper_link to our calibrated gripperframe.
# Its x axis approaches the object; its z axis is the finger closing direction.
T_LINK_GRIPPER = np.array([[0., 0., 1., .012],
                           [0., 1., 0., -.000218],
                           [-1., 0., 0., -.098127],
                           [0., 0., 0., 1.]])


class LeRobotKinematics:
    joint_names = JOINT_NAMES

    def __init__(self, table=None):
        self.kinematics = RobotKinematics(str(ROBOT_URDF), 'gripper_link', list(JOINT_NAMES[:5]))
        self.kinematics.solver.enable_joint_limits(True)
        self.kinematics.solver.mask_dof('gripper')
        self.collisions = MujocoKinematics(table)
        self.joint_limits_rad = self.collisions.joint_limits_rad.copy()

    def T_base_gripper(self, joints_rad):
        return self.kinematics.forward_kinematics(np.rad2deg(joints_rad[:5])) @ T_LINK_GRIPPER

    def inverse_kinematics(self, current, target, jaw):
        link_target = target @ np.linalg.inv(T_LINK_GRIPPER)
        degrees = self.kinematics.inverse_kinematics(np.rad2deg(current[:5]), link_target,
            position_weight=1., orientation_weight=.01, max_iters=30)
        return np.r_[np.deg2rad(degrees), jaw]

    def clearances(self, joints_rad):
        return self.collisions.clearances(joints_rad)

    def jaw_gap(self, angle):
        return self.collisions.jaw_gap(angle)
