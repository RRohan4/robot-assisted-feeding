"""Motor/model angle conversion; offsets are added to motor degrees before FK."""
import numpy as np


def motor_to_model(joints_deg, offsets_deg):
    """Five rigid-arm joints, excluding normalized jaw opening."""
    return np.deg2rad(np.asarray(joints_deg) + np.asarray(offsets_deg))


def model_to_motor(joints_rad, offsets_deg):
    return np.rad2deg(joints_rad) - np.asarray(offsets_deg)
