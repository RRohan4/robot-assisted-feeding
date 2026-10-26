from types import SimpleNamespace
import numpy as np
import pytest
from feeding.pickup.adapters.so101_hardware import SO101Hardware


def adapter():
    a = SO101Hardware.__new__(SO101Hardware)
    a.jaw = {'reference_model_rad': .18, 'reference_motor_percent': 17.3, 'radians_per_percent': .0227}
    a.offsets = [0., -6., -6.5, 0., 0.]
    a.motor_settings = {}
    a.motor_limits = np.array([[-100., 100.]]*5)
    return a


def test_motor_conversion_preserves_measured_grip_reference():
    a = adapter()
    assert a.jaw_to_motor(.18) == pytest.approx(17.3)
    assert a.jaw_to_model(a.jaw_to_motor(.5)) == pytest.approx(.5)
    values = a.motor_targets(np.r_[np.deg2rad([10., 14., 23.5, 40., 50.]), .18])
    assert values['shoulder_lift'] == pytest.approx(20.)
    assert values['elbow_flex'] == pytest.approx(30.)
    assert values['gripper'] == pytest.approx(17.3)


def test_commands_outside_hardware_limits_are_rejected():
    a = adapter()
    with pytest.raises(ValueError, match='limits'):
        a.motor_targets(np.r_[np.deg2rad([110., 0., 0., 0., 0.]), .18])
    with pytest.raises(ValueError, match='limits'):
        a.motor_targets(np.r_[np.zeros(5), 5.])


def test_enable_latches_current_pose_before_enabling_torque():
    a = adapter()
    events = []
    a.reader = SimpleNamespace(robot=SimpleNamespace(bus=SimpleNamespace(
        sync_write=lambda *args: events.append(('goal', args)),
        enable_torque=lambda **kwargs: events.append(('torque', kwargs)))))
    q = np.r_[np.zeros(5), .18]
    a.joint_positions = lambda: q.copy()
    a.enable()
    assert [e[0] for e in events] == ['goal', 'torque']
    np.testing.assert_array_equal(a.last, q)


def test_selected_gains_are_applied_after_latching_before_torque_enable():
    a = adapter()
    a.motor_settings = {'shoulder_lift': {'P_Coefficient': 32, 'I_Coefficient': 1}}
    events = []
    a.reader = SimpleNamespace(robot=SimpleNamespace(bus=SimpleNamespace(
        sync_write=lambda *args: events.append(('goal', args)),
        write=lambda *args, **kwargs: events.append(('gain', args)),
        enable_torque=lambda **kwargs: events.append(('torque', kwargs)))))
    a.joint_positions = lambda: np.r_[np.zeros(5), .18]
    a.enable()
    assert [e[0] for e in events] == ['goal', 'gain', 'gain', 'torque']
    assert events[1][1] == ('P_Coefficient', 'shoulder_lift', 32)
    assert events[2][1] == ('I_Coefficient', 'shoulder_lift', 1)


def test_grip_hold_allows_jaw_resistance_while_arm_bounds_remain_measured():
    a = adapter()
    a.enabled = True
    a.last = np.r_[np.zeros(5), -.1]
    measured = np.r_[np.zeros(5), .18]
    a.joint_positions = lambda: measured.copy()
    writes = []
    a.reader = SimpleNamespace(robot=SimpleNamespace(bus=SimpleNamespace(
        sync_write=lambda *args: writes.append(args))))
    a.motor_targets = lambda target: {'gripper': a.jaw_to_motor(target[-1])}

    a.command_joints(a.last.copy(), max_delta_rad=.1)

    assert len(writes) == 1
    np.testing.assert_array_equal(a.last, np.r_[np.zeros(5), -.1])

    measured[0] = .11
    with pytest.raises(ValueError, match='Arm tracking error'):
        a.command_joints(a.last.copy(), max_delta_rad=.1)


def test_grip_resistance_requires_closed_command_and_calibrated_width():
    a = adapter()
    reference = a.jaw['reference_model_rad']
    a.last = np.r_[np.zeros(5), -.1]
    measured = np.r_[np.zeros(5), reference]
    a.joint_positions = lambda: measured.copy()
    assert a.grip_resistance(closed_jaw=-.1, reference_jaw=reference)

    a.last[-1] = .49
    measured[-1] = .49
    assert not a.grip_resistance(closed_jaw=-.1, reference_jaw=reference)

    a.last[-1] = -.1
    measured[-1] = -.1
    assert not a.grip_resistance(closed_jaw=-.1, reference_jaw=reference)

    measured[-1] = .4
    assert not a.grip_resistance(closed_jaw=-.1, reference_jaw=reference)
