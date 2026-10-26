import mujoco
import numpy as np
import pytest
from feeding.pickup.adapters.mujoco_sim import MujocoSimulation
from feeding.pickup.adapters.mujoco_model import transform
from feeding.pickup.adapters.sim_keypoints import ProjectedKeypoints
from feeding.pickup.geometry import TableGeometry, reconstruct
from feeding.pickup.interfaces import Observation


@pytest.fixture
def sim():
    with MujocoSimulation() as simulation:
        yield simulation


def test_independent_fk_and_camera_convention(sim):
    # FK uses an isolated data instance populated only by measured joints.
    for q in [sim.config['observation_joints_rad'], [0.2, -.5, .1, 1.2, -1.2, .8]]:
        sim.data.qpos[sim._qadr] = q
        mujoco.mj_forward(sim.model, sim.data)
        actual = transform(sim.data.site_xpos[sim._grasp], sim.data.site_xmat[sim._grasp])
        calculated = sim.kinematics.T_base_gripper(np.array(q))
        np.testing.assert_allclose(calculated, actual, atol=1e-12)
        cam = sim.model.camera('wrist_cam').id
        expected_camera = transform(sim.data.cam_xpos[cam],
                                   sim.data.cam_xmat[cam].reshape(3, 3) @ np.diag([1., -1., -1.]))
        np.testing.assert_allclose(calculated @ sim.calibration.T_gripper_camera, expected_camera, atol=1e-12)


def test_settled_geometry_and_only_table_object_contacts(sim):
    c = sim.config
    observation = Observation(np.zeros((c['height'], c['width'], 3), dtype=np.uint8),
                              sim.data.qpos[sim._qadr].copy(), sim.data.time)
    source = ProjectedKeypoints(sim)
    pixels = source.pixels(observation)
    table = TableGeometry(np.array([0., 0., 1.]), -c['table_top_z'], c['observed_surface_height'],
                          np.array(c['workspace_min']), np.array(c['workspace_max']))
    estimate = reconstruct(pixels, observation, sim.calibration, sim.kinematics, table)
    assert np.max(np.linalg.norm(estimate.points_base-source.truth_points(), axis=1)) < .0005
    assert sim.data.ncon > 0
    for contact in sim.data.contact:
        assert {sim.model.geom(int(g)).name for g in contact.geom} == {'table', 'breadstick_geom'}


def test_invalid_and_unreachable_joint_requests(sim):
    current = sim.data.qpos[sim._qadr].copy()
    sim.command_joints(current, max_delta_rad=.05)
    with pytest.raises(ValueError, match='increment'):
        sim.command_joints(current + np.array([.2, 0, 0, 0, 0, 0]), max_delta_rad=.05)
    for q in [np.full(6, 99.), np.full(6, np.nan), np.zeros(5)]:
        with pytest.raises(ValueError):
            sim.command_joints(q, max_delta_rad=.05)
    with pytest.raises(ValueError, match='bound'):
        sim.command_joints(current, max_delta_rad=1.)
    sim.stop()
    np.testing.assert_allclose(sim.data.ctrl[sim._act_ids], current)


def test_scene_configuration(sim):
    c = sim.calibration
    assert np.isfinite(c.intrinsics).all()
    assert c.intrinsics[0, 0] > 0 and c.intrinsics[1, 1] > 0
    q = np.array(sim.config['observation_joints_rad'])
    limits = sim.kinematics.joint_limits_rad
    assert np.all((q >= limits[:, 0]) & (q <= limits[:, 1]))
    assert np.all(np.array(sim.config['workspace_min']) < sim.config['workspace_max'])


@pytest.mark.parametrize('perturbation', ['height_low', 'height_high', 'camera_mount', 'joint_reading'])
def test_geometry_sensitivity(sim, perturbation):
    """Calibration probes belong in tests, not in every demo run."""
    from dataclasses import replace
    c = sim.config
    observation = Observation(np.zeros((c['height'], c['width'], 3), dtype=np.uint8),
                              sim.data.qpos[sim._qadr].copy(), sim.data.time)
    source = ProjectedKeypoints(sim)
    pixels = source.pixels(observation)
    table = TableGeometry(np.array([0., 0., 1.]), -c['table_top_z'], c['observed_surface_height'],
                          np.array(c['workspace_min']), np.array(c['workspace_max']))
    calibration = sim.calibration
    if perturbation.startswith('height_'):
        delta = -.002 if perturbation == 'height_low' else .002
        table = replace(table, observed_surface_height=table.observed_surface_height + delta)
    elif perturbation == 'camera_mount':
        mount = calibration.T_gripper_camera.copy()
        mount[0, 3] += .002
        calibration = replace(calibration, T_gripper_camera=mount)
    else:
        q = observation.joints_rad.copy()
        q[1] += np.deg2rad(1)
        observation = replace(observation, joints_rad=q)
    result = reconstruct(pixels, observation, calibration, sim.kinematics, table)
    max_error = np.max(np.linalg.norm(result.points_base-source.truth_points(), axis=1))
    assert .001 < max_error < .005
