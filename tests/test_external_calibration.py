import numpy as np
from scipy.spatial.transform import Rotation
from feeding.external_camera import project, solve


def workspace_error(T, truth):
    """Worst base-frame error for camera-measured points across the pickup work area."""
    grid = np.stack(np.meshgrid(np.linspace(.1, .4, 4), np.linspace(-.2, .2, 4), [0., .15]), -1).reshape(-1, 3)
    camera_points = (grid-truth[:3, 3]) @ truth[:3, :3]
    return np.max(np.linalg.norm(camera_points @ T[:3, :3].T + T[:3, 3] - grid, axis=1))


def test_solve_recovers_camera_and_tip_offset_from_noisy_clicks():
    rng = np.random.default_rng(1)
    K = np.array([[615., 0, 320], [0, 615, 240], [0, 0, 1]])
    truth = np.eye(4)
    z = np.array([.25, 0, .05]) - np.array([.37, -.44, .33])
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.])
    x /= np.linalg.norm(x)
    truth[:3, :3] = np.c_[x, np.cross(z, x), z]
    truth[:3, 3] = [.37, -.44, .33]
    offset = np.array([0., .007, -.021])
    grippers, pixels = [], []
    while len(grippers) < 15:
        G = np.eye(4)
        G[:3, :3] = Rotation.from_euler('xyz', rng.uniform([-.6, -.6, -np.pi], [.6, .6, np.pi])).as_matrix()
        G[:3, 3] = rng.uniform([.15, -.15, .05], [.35, .15, .25])
        uv, depth = project(truth, K, G[:3, :3] @ offset + G[:3, 3])
        if depth[0] > 0 and 0 < uv[0, 0] < 640 and 0 < uv[0, 1] < 480:
            grippers.append(G)
            pixels.append(uv[0] + rng.normal(0, 1., 2))
    pixels[3] = pixels[3] + [25, 0]  # one mis-click
    T, estimated_offset, errors = solve(pixels, grippers, np.zeros(3), K)
    assert workspace_error(T, truth) < .01  # worst case at the grid corners with 1 px click noise
    assert np.linalg.norm(estimated_offset-offset) < .004
    assert np.argmax(errors) == 3
