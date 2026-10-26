"""Migration checks for units, calibrated frames, LeRobot IK and collision limits."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from feeding.pickup.adapters.lerobot_model import LeRobotKinematics
from feeding.pickup.adapters.mujoco_model import MujocoKinematics
from feeding.pickup.geometry import TableGeometry
from feeding.pickup.optimizer import GraspOptimizer, GraspSettings


@pytest.fixture(scope='module')
def models():
    return LeRobotKinematics(), MujocoKinematics()


def test_fk_preserves_existing_calibration_frame_across_joint_range(models):
    current, previous = models
    rng = np.random.default_rng(4)
    poses = rng.uniform(previous.joint_limits_rad[:, 0], previous.joint_limits_rad[:, 1], (50, 6))
    for q in np.vstack((np.zeros(6), poses)):
        actual = current.T_base_gripper(q)
        expected = previous.T_base_gripper(q)
        # URDF joint rotations are rounded to fewer digits than the MJCF.
        assert np.linalg.norm(actual[:3, 3]-expected[:3, 3]) < 5e-6
        assert Rotation.from_matrix(actual[:3, :3] @ expected[:3, :3].T).magnitude() < 2e-5


def test_lerobot_ik_round_trip_preserves_requested_jaw(models):
    model, _ = models
    target_joints = np.array([.1, -.3, .4, .5, .2, .25])
    target = model.T_base_gripper(target_joints)
    start = target_joints + np.array([.03, -.02, .02, .03, -.03, 0.])
    q = model.inverse_kinematics(start, target, jaw=-.05)
    actual = model.T_base_gripper(q)
    assert np.linalg.norm(actual[:3, 3]-target[:3, 3]) < 1e-4
    assert Rotation.from_matrix(actual[:3, :3] @ target[:3, :3].T).magnitude() < 1e-3
    assert q[-1] == -.05
    assert np.all(q >= model.joint_limits_rad[:, 0])
    assert np.all(q <= model.joint_limits_rad[:, 1])


def test_collision_distances_and_jaw_mapping_are_preserved(models):
    current, previous = models
    q = np.array([.1, -.3, .4, .5, .2, .25])
    np.testing.assert_array_equal(current.clearances(q), previous.clearances(q))
    assert current.jaw_gap(.1805300908) == pytest.approx(.029, abs=1e-8)


def test_task_optimizer_uses_lerobot_ik_and_keeps_clearance(monkeypatch):
    table = TableGeometry(np.array([0., 0., 1.]), .0024, .018,
                          np.array([.08, -.25, -.003]), np.array([.45, .25, .4]))
    model = LeRobotKinematics(table)
    settings = GraspSettings()
    calls = []
    original = model.kinematics.inverse_kinematics
    def inverse(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)
    monkeypatch.setattr(model.kinematics, 'inverse_kinematics', inverse)
    start = np.array([.1156, -.7358, .0022, 1.60, -1.7667, 1.0])
    position = np.array([.23, 0., -.0024+settings.contact_height+settings.pregrasp_height])
    axis = np.array([np.cos(.35), np.sin(.35), 0.])
    q = GraspOptimizer(model, table, settings).solve(start, position, axis, .5, approach_tolerance=.6)
    assert calls
    assert abs(q[4]-start[4]) < np.pi/2
    assert np.linalg.norm(model.T_base_gripper(q)[:3, 3]-position) < .003
    assert model.clearances(q).min() >= settings.clearance-1e-5
    assert np.all(q >= model.joint_limits_rad[:, 0])
    assert np.all(q <= model.joint_limits_rad[:, 1])
