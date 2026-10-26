"""RGB-only detection, camera geometry, and image-driven physical pickup."""
from types import SimpleNamespace
import cv2
import numpy as np
import pytest
from feeding.pickup.perception import ColorKeypoints
from feeding.pickup.geometry import TableGeometry, reconstruct
from feeding.pickup.adapters.mujoco_sim import MujocoSimulation, load_config
from feeding.pickup.adapters.lerobot_model import LeRobotKinematics
from feeding.pickup.adapters.sim_verification import PickupVerification
from feeding.pickup.controller import PickupController
from feeding.pickup.optimizer import GraspSettings


def test_perspective_and_shadow_from_rgb_only():
    image = np.zeros((480, 640, 3), np.uint8)
    corners = np.array([[200, 140], [400, 170], [360, 300], [180, 260]], np.int32)
    cv2.fillConvexPoly(image, corners, (20, 100, 240))
    # A shadow divides the lit surface, while leaving the blue component intact.
    cv2.rectangle(image, (230, 190), (345, 230), (8, 40, 100), -1)
    H = cv2.getPerspectiveTransform(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32), corners.astype(np.float32))
    truth = cv2.perspectiveTransform(np.array([[[.1, .5], [.9, .5], [.5, .5]]], np.float32), H)[0]
    # This object has ONLY rgb: simulator state and joint readings are unavailable.
    pixels = ColorKeypoints().pixels(SimpleNamespace(rgb=image))
    np.testing.assert_allclose(pixels[2], truth[2], atol=2)
    errors = [np.linalg.norm(pixels[:2]-truth[:2]), np.linalg.norm(pixels[:2]-truth[1::-1])]
    assert min(errors) < 3


@pytest.mark.parametrize('scene', ['missing', 'ambiguous', 'clipped'])
def test_invalid_rgb_observations(scene):
    image = np.zeros((480, 640, 3), np.uint8)
    if scene == 'ambiguous':
        cv2.rectangle(image, (100, 100), (200, 150), (20, 100, 240), -1)
        cv2.rectangle(image, (300, 100), (400, 150), (20, 100, 240), -1)
    elif scene == 'clipped':
        cv2.rectangle(image, (0, 100), (100, 150), (20, 100, 240), -1)
    with pytest.raises(ValueError):
        ColorKeypoints().pixels(SimpleNamespace(rgb=image))


@pytest.mark.parametrize('camera', ['wrist_cam', 'external_cam'])
def test_rgb_drives_physical_pickup(camera):
    config = load_config()
    config.update(camera=camera, breadstick_size=[.055, .025, .025], breadstick_yaw=-.25,
                  observed_surface_height=.025, finger_contact_height=.016, object_rgba=[.08, .4, .95, 1.])
    table = TableGeometry(np.array([0., 0., 1.]), -config['table_top_z'], config['observed_surface_height'],
                          np.array(config['workspace_min']), np.array(config['workspace_max']))
    model = LeRobotKinematics(table)
    with MujocoSimulation(config) as sim:
        errors = []
        class ScoredRGB(ColorKeypoints):
            def pixels(self, observation):
                pixels = super().pixels(observation)
                estimate = reconstruct(pixels, observation, sim.calibration, model, table)
                # Ground truth is used only to score, and never supplies a target.
                body = sim.model.body('breadstick').id
                truth = sim.data.xpos[body] + sim.data.xmat[body].reshape(3, 3) @ np.array([0, 0, .0125])
                errors.append(np.linalg.norm(estimate.grasp_point_base-truth))
                return pixels
        settings = GraspSettings(contact_height=.016, last_observation_height=.08)
        verifier = PickupVerification(sim)
        result = PickupController(sim, ScoredRGB(), model, table, verifier, settings).run()
        assert result.success, result.reason
        assert len(errors) == 3
        assert max(errors) < .005
        assert all(s['both_fingers'] and s['rise_m'] > .07 for s in verifier.samples)


@pytest.mark.parametrize('hue_shift', [0, -15])
def test_light_purple_target_ignores_blue_background(hue_shift):
    hsv = np.zeros((480, 640, 3), np.uint8)
    # Low saturation lavender top, darker side, and unrelated blue screen areas.
    cv2.rectangle(hsv, (185, 140), (200, 300), (133+hue_shift, 30, 125), -1)
    cv2.rectangle(hsv, (200, 140), (400, 300), (144+hue_shift, 32, 181), -1)
    cv2.rectangle(hsv, (20, 20), (100, 100), (110, 210, 240), -1)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    pixels = ColorKeypoints('purple').pixels(SimpleNamespace(rgb=image))
    np.testing.assert_allclose(pixels[2], [300, 220], atol=2)
