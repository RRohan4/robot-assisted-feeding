"""A rigid base rotation must not turn separated wrist/jaw boxes into contact."""
import mujoco
import numpy as np
from feeding.pickup.adapters.mujoco_model import MujocoKinematics


def test_wrist_jaw_distance_is_invariant_under_base_rotation():
    model = MujocoKinematics()
    q = np.array([-.14499658401183663, -.8492838101856851, .18830892249990125,
                  1.7230810988919842, -.03452299619329443, .16825524773478623])
    wrist = model.model.body('wrist').id
    wrist_boxes = [i for i in range(model.model.ngeom)
                   if model.model.geom_bodyid[i] == wrist
                   and model.model.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX]
    jaw = model.model.geom('moving_jaw_box1').id
    distances = []
    for yaw in [q[0], 0., .1]:
        q[0] = yaw
        model.T_base_gripper(q)
        distances.append([mujoco.mj_geomDistance(model.model, model._data, box, jaw, .1, None)
                          for box in wrist_boxes])
    assert min(np.ravel(distances)) > .005
    np.testing.assert_allclose(distances, np.tile(distances[0], (3, 1)), atol=1e-10)
