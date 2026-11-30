"""Wrist-camera renders of the same thin-layer scenes (run on Macchiato after gen_scenes.py; MUJOCO_GL=egl).

The look pose: joints solved (least squares on MuJoCo FK, within joint limits) so that so101.xml's wrist_cam
sits LOOK_OFFSET from the bowl rim centre and its optical axis points at the bowl floor centre. Same pose for
every scene.  python wrist_scenes.py SCENES_DIR
Writes sceneXX/wrist.png and sceneXX/wrist.npz (depth, K, T OpenCV base<-camera, q_look).
"""
import json
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_scenes import make_cfg  # noqa: E402
from feeding.scoop.scene import ScoopScene  # noqa: E402

LOOK_OFFSET = np.array([-.10, 0., .17])     # camera: 10 cm towards the robot, 17 cm above the rim
W, H = 640, 480


def cam_pose(scene, cam):
    d = scene.data
    return d.cam_xpos[cam].copy(), d.cam_xmat[cam].reshape(3, 3) @ np.diag([1., -1., -1.])   # OpenCV axes


def solve_look(scene, cam):
    m, b = scene.model, scene.bowl
    target = b.center + LOOK_OFFSET
    floor = np.r_[b.center[:2], b.z_inner(0.)]
    want = (floor-target)/np.linalg.norm(floor-target)
    lo = np.array([m.jnt_range[m.joint(j).id][0] for j in range(5)]) + .05
    hi = np.array([m.jnt_range[m.joint(j).id][1] for j in range(5)]) - .05

    def res(q):
        scene.set_arm(q)
        p, R = cam_pose(scene, cam)
        return np.r_[p-target, .1*(R[:, 2]-want)]
    best = None
    for q0 in ([0, -.5, .5, 1.2, 0], [0, 0, 0, 1.5, 0], [0, -1, 1, 1, 1.5], [0, -.3, .3, 1.4, -1.5]):
        r = least_squares(res, np.clip(q0, lo, hi), bounds=(lo, hi))
        if best is None or r.cost < best.cost:
            best = r
    scene.set_arm(best.x)
    p, R = cam_pose(scene, cam)
    return best.x, np.linalg.norm(p-target), np.degrees(np.arccos(np.clip(R[:, 2] @ want, -1, 1)))


def visible_fraction(bowl, depth, K, T, step=.003):
    """Fraction of the bowl's inner surface (inside the rim, top-down area) the camera sees, from the depth
    render: a surface point counts if it projects into the frame and nothing but beans (< 2 cm) is in front."""
    c, R = bowl.center, bowl.rim_radius
    g = np.arange(-R, R, step)
    gx, gy = np.meshgrid(g, g)
    keep = np.hypot(gx, gy) < R - .003
    rho = np.hypot(gx, gy)[keep]
    P = np.column_stack([c[0]+gx[keep], c[1]+gy[keep], bowl.z_inner(rho)])
    pc = (P - T[:3, 3]) @ T[:3, :3]
    z = pc[:, 2]
    uv = pc[:, :2]/z[:, None]*[K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < depth.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < depth.shape[0])
    u, v = uv[ok].astype(int).T
    seen = np.zeros(len(P), bool)
    # depth render = distance along the optical axis
    seen[np.flatnonzero(ok)] = depth[v, u] > z[ok] - .02
    return float(seen.mean())


def main():
    root = Path(sys.argv[1])
    cfg = make_cfg()
    q_look = None
    for sd in sorted(root.glob('scene[0-9]*')):
        s = np.load(sd/'scene.npz')
        scene = ScoopScene(json.loads(json.dumps(cfg)), seed=int(s['seed']), n_beans=int(s['n']), cache_dir=root/'_cache')
        scene.data.qpos[:] = s['qpos']
        cam = scene.model.camera('wrist_cam').id
        if q_look is None:
            q_look, pos_err, ang_err = solve_look(scene, cam)
            print(f'look pose {np.round(q_look, 3).tolist()}  camera {pos_err*1e3:.1f} mm / {ang_err:.1f} deg off', flush=True)
        scene.set_arm(q_look)
        m = scene.model
        m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, W), max(m.vis.global_.offheight, H)
        r = mujoco.Renderer(m, H, W)
        r.update_scene(scene.data, camera=cam)
        rgb = r.render().copy()
        r.enable_depth_rendering()
        depth = r.render().copy()
        r.close()
        p, Rc = cam_pose(scene, cam)
        T = np.eye(4); T[:3, :3], T[:3, 3] = Rc, p
        f = H/(2*np.tan(np.deg2rad(m.cam_fovy[cam])/2))
        K = np.array([[f, 0, W/2], [0, f, H/2], [0, 0, 1.]])
        ext = np.load(sd/'scene.npz')
        vis_w = visible_fraction(scene.bowl, depth, K, T)
        vis_e = visible_fraction(scene.bowl, ext['depth'], ext['K'], ext['T'])
        cv2.imwrite(str(sd/'wrist.png'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        np.savez_compressed(sd/'wrist.npz', depth=depth.astype(np.float32), K=K, T=T, q_look=q_look,
                            visible_wrist=vis_w, visible_external=vis_e)
        print(sd.name, f'visible: wrist {vis_w:.2f} external {vis_e:.2f}', flush=True)


if __name__ == '__main__':
    main()
