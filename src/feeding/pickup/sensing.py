"""Shared observation-to-target pipeline for simulator or hardware adapters."""
from .geometry import reconstruct
from .interfaces import RobotIO, KeypointSource, Kinematics


def observe_target(robot: RobotIO, keypoints: KeypointSource, kinematics: Kinematics, table):
    observation = robot.observe()
    pixels = keypoints.pixels(observation)
    estimate = reconstruct(pixels, observation, robot.calibration, kinematics, table)
    return observation, pixels, estimate
