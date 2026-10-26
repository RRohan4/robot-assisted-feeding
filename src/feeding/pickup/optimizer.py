"""Handwritten grasp objectives and constraints, independent of robot I/O."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class GraspSettings:
    open_jaw: float = .5
    closed_jaw: float = -.10
    contact_height: float = .012
    pregrasp_height: float = .12
    last_observation_height: float = .04
    lift_height: float = .08
    clearance: float = .001
    joint_speed: float = .5
    joint_acceleration: float = 1.5
    step_seconds: float = .02
    joint_tolerance_rad: float = .025
    settle_seconds: float = 0.


class GraspOptimizer:
    def __init__(self, kinematics, table, settings=GraspSettings()):
        self.kinematics = kinematics
        self.table = table
        self.settings = settings

    def solve(self, current, position, long_axis, jaw, approach_tolerance=.25):
        """Five arm joints; approach direction is soft to respect attainable poses."""
        def joints(x):
            return np.r_[x, jaw]

        def residuals(x):
            T = self.kinematics.T_base_gripper(joints(x))
            # Site x is the approach axis; site z is the finger closing direction.
            return np.r_[(T[:3, 3]-position)/.005,
                         (T[:3, 0]+self.table.normal)/.15,
                         np.dot(T[:3, 2], long_axis)/.10,
                         .02*(x-current[:5])]

        def clearance(x):
            return self.kinematics.clearances(joints(x))-self.settings.clearance

        approach = -self.table.normal
        closing = np.cross(approach, long_axis)
        closing /= np.linalg.norm(closing)
        # Either cross-object direction is valid. Keep the nearer wrist roll
        # rather than asking pose IK to turn the fingers through half a turn.
        if closing @ self.kinematics.T_base_gripper(current)[:3, 2] < 0:
            closing = -closing
        target = np.eye(4)
        target[:3, :3] = np.column_stack((approach, np.cross(closing, approach), closing))
        target[:3, 3] = position
        seed = self.kinematics.inverse_kinematics(current, target, jaw)
        seed = np.clip(seed[:5], *self.kinematics.joint_limits_rad[:5].T)
        # LeRobot supplies pose IK; this refinement retains task-specific axis
        # freedom and hard table/self-clearance constraints.
        result = minimize(lambda x: np.sum(residuals(x)**2), seed, method='SLSQP',
                          bounds=self.kinematics.joint_limits_rad[:5],
                          constraints={'type': 'ineq', 'fun': clearance},
                          options={'maxiter': 120, 'ftol': 1e-8})
        q = joints(result.x)
        T = self.kinematics.T_base_gripper(q)
        if (not result.success or np.linalg.norm(T[:3, 3]-position) > .003
                or np.linalg.norm(T[:3, 0]+self.table.normal) > approach_tolerance
                or abs(np.dot(T[:3, 2], long_axis)) > .15
                or np.min(clearance(result.x)) < -1e-5):
            raise ValueError(f'No feasible grasp configuration: {result.message}')
        return q
