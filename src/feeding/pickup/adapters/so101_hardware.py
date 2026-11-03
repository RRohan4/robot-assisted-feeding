"""SO-101 motor I/O for the shared pickup controller; calibration lives here."""
import time
import cv2
import numpy as np
from .so101_observation import JointReader
from .so101_joint_mapping import motor_to_model, model_to_motor
from .mujoco_model import JOINT_NAMES
from ..interfaces import Observation


class SO101Hardware:
    def __init__(self, camera, calibration, port, robot_id, offsets, jaw_mapping, motor_settings=None):
        self.camera = camera
        self.calibration = calibration
        self.reader = JointReader(port, robot_id, offsets)
        self.offsets = offsets
        self.jaw = jaw_mapping
        self.motor_settings = motor_settings or {}
        self.enabled = False
        self.last = None
        self.preview_time = 0.

    def connect(self):
        self.reader.connect()
        self.camera.connect()
        calibration = self.reader.robot.calibration
        self.motor_limits = np.array([[-(calibration[n].range_max-calibration[n].range_min)*180/4095,
                                       (calibration[n].range_max-calibration[n].range_min)*180/4095]
                                      for n in JOINT_NAMES[:5]])
        self.last = self.joint_positions()

    def jaw_to_model(self, percent):
        return self.jaw['reference_model_rad'] + (percent-self.jaw['reference_motor_percent'])*self.jaw['radians_per_percent']

    def jaw_to_motor(self, radians):
        return self.jaw['reference_motor_percent'] + (radians-self.jaw['reference_model_rad'])/self.jaw['radians_per_percent']

    def joint_positions(self):
        values = self.reader.robot.bus.sync_read('Present_Position', num_retry=2)
        arm = motor_to_model([values[n] for n in JOINT_NAMES[:5]], self.offsets)
        return np.r_[arm, self.jaw_to_model(values['gripper'])]

    def observe(self):
        before = self.joint_positions()
        image = self.camera.async_read()
        after = self.joint_positions()
        if np.max(np.abs(after[:5]-before[:5])) > np.deg2rad(.3):
            raise ValueError('Arm must settle before observing the target')
        return Observation(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), (before+after)/2, time.monotonic())

    def motor_targets(self, target):
        arm = model_to_motor(target[:5], self.offsets)
        jaw = self.jaw_to_motor(target[-1])
        if (not np.isfinite(target).all() or np.any(arm < self.motor_limits[:, 0])
                or np.any(arm > self.motor_limits[:, 1]) or not 0 <= jaw <= 100):
            raise ValueError('Requested command exceeds calibrated motor limits')
        return dict(zip(JOINT_NAMES, [*arm, jaw]))

    def enable(self):
        # Latch the present pose before enabling torque, so old goals cannot move the arm.
        current = self.joint_positions()
        self.reader.robot.bus.sync_write('Goal_Position', self.motor_targets(current))
        for motor, registers in self.motor_settings.items():
            for register, value in registers.items():
                self.reader.robot.bus.write(register, motor, value, normalize=False, num_retry=2)
        self.enabled = True
        self.reader.robot.bus.enable_torque(num_retry=2)
        self.last = current.copy()

    def command_joints(self, target_rad, *, max_delta_rad):
        target = np.asarray(target_rad)
        current = self.joint_positions()
        arm_error = np.abs(target[:5]-current[:5])
        jaw_command_step = abs(target[-1]-self.last[-1])
        if arm_error.max() > max_delta_rad or jaw_command_step > max_delta_rad:
            worst = int(np.argmax(arm_error))
            raise ValueError(f'Arm tracking error or jaw command increment exceeds its bound: {JOINT_NAMES[worst]} '
                             f'{np.rad2deg(arm_error[worst]):.1f} deg from the command, jaw step '
                             f'{np.rad2deg(jaw_command_step):.1f} deg')
        if not self.enabled:
            raise ValueError('Torque has not been enabled for this attempt')
        self.reader.robot.bus.sync_write('Goal_Position', self.motor_targets(target))
        self.last = target.copy()
        return current

    def grip_resistance(self, *, closed_jaw, reference_jaw,
                        reference_tolerance=.08, minimum_resistance=.08,
                        maximum_arm_error=.05, closed_tolerance=.02):
        """Hardware proxy requiring a closing command and resistance near the calibrated width."""
        actual = self.joint_positions()
        commanded = self.last
        return bool(commanded[-1] <= closed_jaw+closed_tolerance
                    and abs(actual[-1]-reference_jaw) <= reference_tolerance
                    and actual[-1]-commanded[-1] >= minimum_resistance
                    and np.max(np.abs(actual[:5]-commanded[:5])) < maximum_arm_error)

    def wait(self, seconds):
        start = time.monotonic()
        if start-self.preview_time >= .2:
            frame = self.camera.async_read()
            cv2.putText(frame, 'Pickup running | q/Esc: STOP AND HOLD', (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 255), 2)
            cv2.imshow('Physical pickup', frame)
            self.preview_time = time.monotonic()
        if cv2.waitKey(1) & 0xff in (ord('q'), ord('Q'), 27):
            raise KeyboardInterrupt
        time.sleep(max(0., seconds-(time.monotonic()-start)))

    def stop(self):
        if self.enabled:
            pose = self.joint_positions()
            pose[-1] = self.last[-1]  # Retain grip pressure while stopping the arm.
            self.reader.robot.bus.sync_write('Goal_Position', self.motor_targets(pose))

    def close(self):
        try:
            if self.camera.is_connected:
                self.camera.disconnect()
        finally:
            self.reader.close()  # Do not drop a supported arm or held object by releasing torque.
            cv2.destroyAllWindows()
