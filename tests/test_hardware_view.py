from types import SimpleNamespace
import numpy as np
import pytest
import feeding.hardware_pickup as app


@pytest.mark.parametrize('failed_long_retreat', [False, True])
def test_clipped_target_retreats_back_along_optical_axis(monkeypatch, failed_long_retreat):
    controller = app.PhysicalController.__new__(app.PhysicalController)
    controller.allow_view_moves = True
    controller.stages = []
    camera = np.diag([1., -1., -1., 1.])
    controller.robot = SimpleNamespace(joint_positions=lambda: np.zeros(6), enabled=True,
        calibration=SimpleNamespace(T_gripper_camera=camera), motor_targets=lambda q: {})
    controller.kinematics = SimpleNamespace(T_base_gripper=lambda q: np.eye(4), joint_limits_rad=np.zeros((6,2)))
    controller.settings = SimpleNamespace(clearance=.005)
    controller.keypoints = controller.table = None
    goals = []
    def solve(q, position, axis, jaw, **kwargs):
        goals.append(position.copy())
        if failed_long_retreat and len(goals)==1:
            raise ValueError('No feasible grasp configuration')
        return np.zeros(6)
    controller.optimizer = SimpleNamespace(solve=solve)
    moves = []
    controller._move = lambda q, holding: moves.append(holding)
    calls = []
    def observe(*args):
        calls.append(True)
        if len(calls)==1:
            raise ValueError('purple target is clipped by the image boundary')
        return ('observation', 'pixels', 'target')
    monkeypatch.setattr(app, 'observe_target', observe)
    monkeypatch.setattr(app, 'joint_route', lambda *args: [np.zeros(6)])
    assert controller.acquire_target() == ('observation', 'pixels', 'target')
    np.testing.assert_allclose(goals[-1], [0.,0.,.025 if failed_long_retreat else .05])
    assert moves == [True]


def test_ambiguous_targets_do_not_trigger_blind_camera_motion(monkeypatch):
    controller = app.PhysicalController.__new__(app.PhysicalController)
    controller.allow_view_moves = True
    controller.robot = controller.keypoints = controller.kinematics = controller.table = None
    def observe(*args):
        raise ValueError('Multiple purple targets in RGB image')
    monkeypatch.setattr(app, 'observe_target', observe)
    with pytest.raises(ValueError, match='Multiple'):
        controller.acquire_target()


def test_hardware_speed_tapers_with_height_and_is_slowest_at_contact():
    controller = app.PhysicalController.__new__(app.PhysicalController)
    controller.settings = SimpleNamespace(joint_speed=.15, contact_height=.012)
    controller.stages = ['ALIGN/APPROACH']
    controller.table = SimpleNamespace(normal=np.array([0., 0., 1.]), offset=0.)
    controller.kinematics = SimpleNamespace(T_base_gripper=lambda q: np.array([
        [1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., q[0]], [0., 0., 0., 1.]]))

    speeds = [controller._move_speed(np.array([z])) for z in (.012, .032, .052)]

    np.testing.assert_allclose(speeds, [.08, .215, .35])


def test_hardware_result_summary_never_calls_proxy_a_visual_pickup():
    from types import SimpleNamespace

    result = SimpleNamespace(success=True, stages=['CLOSE', 'LIFT', 'VERIFY'])
    summary = app.hardware_result_summary(result, pregrasp_only=False)
    assert summary['sequence_completed']
    assert summary['proxy_checks_passed']
    assert summary['visually_confirmed_pickup'] is None
    assert summary['pickup_status'] == 'proxy_passed_visual_confirmation_required'

    pregrasp = app.hardware_result_summary(
        SimpleNamespace(success=True, stages=['OBSERVE', 'PREGRASP']), pregrasp_only=True)
    assert not pregrasp['proxy_checks_passed']
    assert pregrasp['pickup_status'] == 'pregrasp_complete_no_pickup_attempted'


def test_unvalidated_fingertip_geometry_fails_closed():
    assert not app.contact_geometry_is_validated({'status': 'unvalidated'})
    assert not app.contact_geometry_is_validated({
        'status': 'validated', 'planning_geometry_matches_hardware': True,
        'camera_frame_preserved': False})
    assert app.contact_geometry_is_validated({
        'status': 'validated', 'planning_geometry_matches_hardware': True,
        'camera_frame_preserved': True})


def test_jaw_reference_changes_with_target_width_without_changing_calibration():
    from feeding.pickup.adapters.mujoco_model import MujocoKinematics
    model = MujocoKinematics()
    wide = app.jaw_reference_for_width(model, .029)
    narrow = app.jaw_reference_for_width(model, .014)
    assert wide == pytest.approx(.1805300908, abs=1e-7)
    assert -.1 < narrow < wide
