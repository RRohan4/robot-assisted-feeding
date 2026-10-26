"""Boundary between task logic and a simulated or measured robot.

All distances are metres, joint angles radians, images RGB uint8, and camera
coordinates OpenCV (+x right, +y down, +z forward). T_A_B maps B into A.
Hardware adapters must convert motor units/offsets and synchronize image/state.
"""
from dataclasses import dataclass
from typing import Protocol
import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


@dataclass(frozen=True)
class CameraCalibration:
    intrinsics: Array
    distortion: Array  # OpenCV Brown-Conrady k1,k2,p1,p2,k3; zero in simulation
    T_gripper_camera: Array
    width: int
    height: int
    T_base_camera: Array | None = None  # Fixed external camera; otherwise use wrist FK.


@dataclass(frozen=True)
class Observation:
    rgb: NDArray[np.uint8]
    joints_rad: Array
    timestamp_s: float


class Kinematics(Protocol):
    joint_names: tuple[str, ...]
    joint_limits_rad: Array

    def T_base_gripper(self, joints_rad: Array) -> Array: ...
    def inverse_kinematics(self, current: Array, target: Array, jaw: float) -> Array: ...
    def clearances(self, joints_rad: Array) -> Array: ...


class RobotIO(Protocol):
    """Commands must be checked for limits and bounded increments by adapters."""
    calibration: CameraCalibration

    def observe(self) -> Observation: ...
    def joint_positions(self) -> Array: ...
    def command_joints(self, target_rad: Array, *, max_delta_rad: float) -> None: ...
    def wait(self, seconds: float) -> None: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...


class KeypointSource(Protocol):
    """Returns endpoint, endpoint, grasp pixels; no object pose in this contract."""
    def pixels(self, observation: Observation) -> Array: ...
