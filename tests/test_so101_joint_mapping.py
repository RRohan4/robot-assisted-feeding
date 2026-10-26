import numpy as np
from feeding.pickup.adapters.so101_joint_mapping import motor_to_model, model_to_motor


def test_offsets_are_added_before_fk_and_removed_for_commands():
    motors = [10., 20., -30., 40., 50.]
    offsets = [0., -6., -6.5, 0., 0.]
    model = motor_to_model(motors, offsets)
    np.testing.assert_allclose(np.rad2deg(model), [10., 14., -36.5, 40., 50.])
    np.testing.assert_allclose(model_to_motor(model, offsets), motors)
