"""Small staged pickup controller shared by simulation and hardware adapters."""
from dataclasses import dataclass
import numpy as np
from .optimizer import GraspOptimizer, GraspSettings
from .sensing import observe_target


@dataclass
class PickupResult:
    success: bool
    stages: list[str]
    reason: str = ''


class PickupController:
    def __init__(self, robot, keypoints, kinematics, table, verify, settings=GraspSettings()):
        self.robot = robot
        self.keypoints = keypoints
        self.kinematics = kinematics
        self.table = table
        self.verify = verify
        self.settings = settings
        self.optimizer = GraspOptimizer(kinematics, table, settings)
        self.stages = []
        self._command = robot.joint_positions()

    def _step(self, current, target):
        # Check the short swept motion, not only its endpoint.
        for q in [current, (current+target)/2, target]:
            if np.min(self.kinematics.clearances(q)) < 0:
                raise ValueError('Motion would collide with table or robot')
        self.robot.command_joints(target, max_delta_rad=.1)
        self._command = target.copy()
        self.robot.wait(self.settings.step_seconds)

    def _move_speed(self, goal):
        """Adapters may select a speed for the stage and target height."""
        return self.settings.joint_speed

    def _move(self, goal, holding=False):
        s = self.settings
        start = self._command.copy()
        goal = goal.copy()
        if holding:
            goal[-1] = start[-1]  # Maintain closing pressure instead of resetting from measured jaw position.
        distance = np.max(np.abs(goal-start))
        if distance < 1e-6:
            return
        # Quintic timing: all joints start/finish together, with zero endpoint velocity/acceleration.
        duration = max(1.875*distance/self._move_speed(goal),
                       np.sqrt(5.774*distance/s.joint_acceleration))
        steps = max(1, int(np.ceil(duration/s.step_seconds)))
        for fraction in np.linspace(0, 1, steps+1)[1:]:
            blend = fraction**3*(10-15*fraction+6*fraction**2)
            self._step(self.robot.joint_positions(), start+blend*(goal-start))
        if s.settle_seconds:
            self.robot.wait(s.settle_seconds)
        error = (goal-self.robot.joint_positions())[:5 if holding else 6]
        if np.max(np.abs(error)) > s.joint_tolerance_rad:
            raise ValueError(f'Joint motion did not converge: worst error {np.rad2deg(np.max(np.abs(error))):.1f} deg')

    def _close_gripper(self):
        s = self.settings
        close_seconds = max(2., (s.open_jaw-s.closed_jaw)/s.joint_speed+.5)
        for _ in range(round(close_seconds/s.step_seconds)):
            current = self.robot.joint_positions()
            q = self._command.copy()
            # Advance the requested target even when friction stalls the encoder.
            q[-1] = max(s.closed_jaw, self._command[-1]-s.joint_speed*s.step_seconds)
            self._step(current, q)

    def _observe(self):
        _, _, target = observe_target(self.robot, self.keypoints, self.kinematics, self.table)
        return target

    def run(self, *, stop_after_pregrasp=False):
        s = self.settings
        try:
            self.stages.append('OBSERVE')
            q = self.robot.joint_positions()
            q[-1] = max(q[-1], s.open_jaw)
            self._move(q)
            target = self._observe()
            axis = target.long_axis_base
            # Surface observation and finger contact height are distinct.
            contact = target.grasp_point_base + self.table.normal*(s.contact_height-self.table.observed_surface_height)
            self.stages.append('PREGRASP')
            q = self.optimizer.solve(self.robot.joint_positions(), contact+self.table.normal*s.pregrasp_height,
                                     axis, s.open_jaw, approach_tolerance=.6)
            self._move(q)
            if stop_after_pregrasp:
                return PickupResult(True, self.stages, 'Pregrasp only; no pickup attempted')
            target = self._observe()
            axis = target.long_axis_base
            contact = target.grasp_point_base + self.table.normal*(s.contact_height-self.table.observed_surface_height)
            self.stages.append('ALIGN/APPROACH')
            # Last observation is above the object; do not depend on seeing through fingers.
            for height in np.linspace(s.pregrasp_height, 0, 13)[1:]:
                q = self.optimizer.solve(self.robot.joint_positions(), contact+self.table.normal*height,
                                         axis, s.open_jaw, approach_tolerance=max(.25, 4*height))
                self._move(q)
                if np.isclose(height, s.last_observation_height):
                    target = self._observe()
                    axis = target.long_axis_base
                    contact = target.grasp_point_base + self.table.normal*(s.contact_height-self.table.observed_surface_height)
            self.stages.append('CLOSE')
            self._close_gripper()
            self.stages.append('LIFT')
            for height in np.linspace(0, s.lift_height, 9)[1:]:
                q = self.optimizer.solve(self.robot.joint_positions(), contact+self.table.normal*height,
                                         axis, self.robot.joint_positions()[-1])
                q[-1] = s.closed_jaw
                self._move(q, holding=True)
            self.stages.append('VERIFY')
            supported = []
            for _ in range(10):
                self.robot.wait(.05)
                supported.append(self.verify())
            if not all(supported):
                raise ValueError('Breadstick was not lifted and supported throughout the hold')
            return PickupResult(True, self.stages)
        except ValueError as error:
            reason = f'{self.stages[-1]}: {error}'
            self.robot.stop()
            self.stages.append('FAILED')
            return PickupResult(False, self.stages, reason)
