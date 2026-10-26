"""Task-level checks stay here, outside the runtime demo and controller."""
import numpy as np
import pytest
from feeding.pickup.adapters.mujoco_sim import MujocoSimulation
from feeding.pickup.adapters.lerobot_model import LeRobotKinematics
from feeding.pickup.adapters.sim_keypoints import ProjectedKeypoints
from feeding.pickup.adapters.sim_verification import PickupVerification
from feeding.pickup.controller import PickupController
from feeding.pickup.geometry import TableGeometry
from feeding.pickup.optimizer import GraspOptimizer, GraspSettings


@pytest.fixture
def setup():
    with MujocoSimulation() as sim:
        c = sim.config
        table = TableGeometry(np.array([0., 0., 1.]), -c['table_top_z'], c['observed_surface_height'],
                              np.array(c['workspace_min']), np.array(c['workspace_max']))
        yield sim, table, LeRobotKinematics(table), GraspSettings(contact_height=c['finger_contact_height'])


def test_physical_pickup_and_release(setup):
    sim, table, model, settings = setup
    verifier = PickupVerification(sim)
    assert not verifier()
    verifier.samples.clear()
    unexpected = []
    trajectory = []
    controller = PickupController(sim, ProjectedKeypoints(sim), model, table, verifier, settings)
    def contacts(s):
        trajectory.append((controller.stages[-1], s.data.site_xpos[s._grasp, 2], s.data.ctrl[s._act_ids[:5]].copy()))
        for contact in s.data.contact:
            names = {s.model.body(s.model.geom_bodyid[int(g)]).name for g in contact.geom}
            if names not in [{'world', 'breadstick'}, {'gripper', 'breadstick'},
                             {'moving_jaw_so101_v1', 'breadstick'}]:
                unexpected.append(names)
    sim.on_step = contacts
    result = controller.run()
    assert result.success, result.reason
    assert result.stages == ['OBSERVE', 'PREGRASP', 'ALIGN/APPROACH', 'CLOSE', 'LIFT', 'VERIFY']
    assert len(verifier.samples) == 10
    assert min(s['rise_m'] for s in verifier.samples) > .07
    assert all(s['both_fingers'] for s in verifier.samples)
    assert not unexpected
    # Actual motion should not bounce between otherwise descending/ascending waypoints.
    for stage, direction in [('ALIGN/APPROACH', -1), ('LIFT', 1)]:
        heights = np.array([z for name, z, _ in trajectory if name == stage])
        assert np.maximum(-direction*np.diff(heights), 0).sum() < .001
    commands = np.array([q for _, _, q in trajectory])
    assert np.max(np.abs(np.diff(commands, axis=0))) < .011
    # Opening the jaw must cause a real fall, while the arm stays lifted.
    jaw_command = sim.data.ctrl[sim._act_ids[-1]]
    for _ in range(15):
        q = np.clip(sim.joint_positions(), model.joint_limits_rad[:, 0], model.joint_limits_rad[:, 1])
        jaw_command = min(.5, jaw_command+.04)
        q[-1] = jaw_command
        sim.command_joints(q, max_delta_rad=.1)
        sim.wait(.08)
    sim.wait(.5)
    assert not verifier()


@pytest.mark.parametrize('position', [[1., 0., .01], [.23, 0., -.03]])
def test_optimizer_rejects_unreachable_or_table_collision(setup, position):
    sim, table, model, settings = setup
    optimizer = GraspOptimizer(model, table, settings)
    with pytest.raises(ValueError, match='No feasible grasp'):
        optimizer.solve(sim.joint_positions(), np.array(position), np.array([1., 0., 0.]), .5)


def test_invalid_perception_stops_before_motion(setup):
    sim, table, model, settings = setup
    class InvalidPoints:
        def pixels(self, observation):
            return np.full((3, 2), np.nan)
    before = sim.joint_positions()
    result = PickupController(sim, InvalidPoints(), model, table, lambda: False, settings).run()
    assert not result.success
    assert result.stages == ['OBSERVE', 'FAILED']
    np.testing.assert_allclose(sim.joint_positions(), before)


@pytest.mark.parametrize('tolerance, accepted', [(.025, False), (np.deg2rad(3.), True)])
def test_configurable_arrival_tolerance_after_settling(tolerance, accepted):
    from types import SimpleNamespace
    actual = np.zeros(6)
    waits = []
    def command(target, **kwargs):
        actual[:] = target
        actual[0] -= .04
    robot = SimpleNamespace(joint_positions=lambda: actual.copy(), command_joints=command, wait=waits.append)
    model = SimpleNamespace(clearances=lambda q: np.array([.03]))
    settings = GraspSettings(joint_tolerance_rad=tolerance, settle_seconds=.5)
    controller = PickupController(robot, None, model, None, None, settings)
    goal = np.zeros(6); goal[0] = .1
    if accepted:
        controller._move(goal)
    else:
        with pytest.raises(ValueError, match='worst error'):
            controller._move(goal)
    assert waits[-1] == .5


def test_jaw_close_target_progresses_when_measured_jaw_is_stalled():
    from types import SimpleNamespace
    from feeding.pickup.controller import PickupController

    measured = np.r_[np.zeros(5), .2]
    commands = []
    robot = SimpleNamespace(
        joint_positions=lambda: measured.copy(),
        command_joints=lambda target, **kwargs: commands.append(target.copy()),
        wait=lambda seconds: None,
    )
    model = SimpleNamespace(clearances=lambda q: np.array([.02]))
    settings = GraspSettings(open_jaw=.2, closed_jaw=-.1,
                             joint_speed=.5, step_seconds=.1)
    controller = PickupController(robot, None, model, None, None, settings)

    controller._close_gripper()

    jaw_targets = np.array([q[-1] for q in commands])
    assert jaw_targets[0] < measured[-1]
    assert np.all(np.diff(jaw_targets) <= 0)
    assert jaw_targets[-1] == pytest.approx(settings.closed_jaw)
    assert np.unique(jaw_targets).size > 2


def test_pregrasp_only_reaches_pregrasp_without_closing_or_verifying(setup):
    sim, table, model, settings = setup
    def must_not_verify():
        pytest.fail('Pregrasp-only mode must not report a pickup')
    controller = PickupController(sim, ProjectedKeypoints(sim), model, table, must_not_verify, settings)
    result = controller.run(stop_after_pregrasp=True)
    assert result.success, result.reason
    assert result.stages == ['OBSERVE', 'PREGRASP']
    assert 'no pickup attempted' in result.reason
