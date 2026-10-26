from types import SimpleNamespace
import numpy as np
import pytest
from feeding.pickup.adapters.so101_observation import JointReader


def reader_with_positions(values):
    reader = JointReader.__new__(JointReader)
    reader.offsets = [0., -6., -6.5, 0., 0.]
    samples = iter(values)
    reader.positions_deg = lambda: np.array(next(samples), float)
    return reader


def test_observation_converts_motor_angles_and_bgr_image():
    reader = reader_with_positions([[10.,20.,30.,40.,50.]]*2)
    frame = np.array([[[10,20,30]]], dtype=np.uint8)
    observation = reader.observe(SimpleNamespace(async_read=lambda: frame))
    np.testing.assert_allclose(np.rad2deg(observation.joints_rad), [10.,14.,23.5,40.,50.,0.])
    np.testing.assert_array_equal(observation.rgb, [[[30,20,10]]])


def test_moving_arm_does_not_produce_a_stationary_observation():
    reader = reader_with_positions([[0.]*5,[1.]*5])
    with pytest.raises(ValueError, match='Hold the arm still'):
        reader.observe(SimpleNamespace(async_read=lambda: np.zeros((1,1,3),np.uint8)))
