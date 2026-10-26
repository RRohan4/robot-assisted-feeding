"""The lightweight display must never change the physical or camera model."""
import numpy as np
from feeding.pickup.adapters.mujoco_sim import MujocoSimulation
from feeding.pickup.adapters.sim_visualization import _display_model


def test_overview_is_an_independent_display_copy():
    with MujocoSimulation() as sim:
        faces = sim.model.mesh_face.copy()
        normals = sim.model.mesh_normal.copy()
        display = _display_model(sim.model)
        assert not np.shares_memory(display.mesh_face, sim.model.mesh_face)
        np.testing.assert_array_equal(sim.model.mesh_face, faces)
        np.testing.assert_array_equal(sim.model.mesh_normal, normals)
        np.testing.assert_array_equal(display.jnt_range, sim.model.jnt_range)
        assert display.mesh_facenum.sum() < .1*sim.model.mesh_facenum.sum()
        assert np.all(display.mesh_normalnum <= sim.model.mesh_normalnum)
