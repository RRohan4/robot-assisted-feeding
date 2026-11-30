"""Thin-layer bean scenes for the Molmo pilot (run on Macchiato: MUJOCO_GL=egl).

Reuses ScoopScene (bowl, beans, arm) and the scoop_real.py --sim external-camera render. Beans are placed by
hand in clusters (single layer, small mounds at most) and then settled with full physics; no new physics.

  python gen_scenes.py OUT_DIR [N_SCENES]
Writes OUT_DIR/sceneXX/{rgb.png, scene.npz} (bean xyz, depth, K, T, full qpos, layout).
"""
import json
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from feeding.scoop.scene import ScoopScene, load_config  # noqa: E402

# camera pose and intrinsics of the existing scoop_real.py --sim renders (outputs/scoop_real/2026-11-15/*/obs.npz)
K = np.array([[616.0241, 0, 320], [0, 616.0241, 240], [0, 0, 1.]])
T_CAM = np.array([[0.9359, -0.2083, 0.2841, 0.195], [-0.3523, -0.5533, 0.7548, -0.5219],
                  [0., -0.8065, -0.5912, 0.4308], [0, 0, 0, 1.]])
BOWL_XY = [0.40, 0.0]              # scoop_real.py --sim uses bowl_xy_nominal


def make_cfg():
    cfg = load_config()
    cfg['bowl_center_xy'] = BOWL_XY
    cfg['beans']['settle_seconds'] = .01   # we place and settle the beans ourselves
    return cfg


def render(scene):
    """scoop_real.sim_observation, copied (that script imports the hardware env at module level)."""
    m, d = scene.model, scene.data
    H, W = 480, 640
    m.vis.global_.fovy = np.degrees(2*np.arctan(H/2/K[1, 1]))
    m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, W), max(m.vis.global_.offheight, H)
    cam = mujoco.MjvCamera()
    axis, pos = T_CAM[:3, 2], T_CAM[:3, 3]
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = .6
    cam.lookat[:] = pos + .6*axis
    cam.azimuth, cam.elevation = np.degrees(np.arctan2(axis[1], axis[0])), np.degrees(np.arcsin(axis[2]))
    r = mujoco.Renderer(m, H, W)
    r.update_scene(d, camera=cam)
    rgb = r.render().copy()
    r.enable_depth_rendering()
    depth = r.render().copy()
    r.disable_depth_rendering()
    gl = r.scene.camera
    p = (np.array(gl[0].pos) + np.array(gl[1].pos))/2
    fwd, up = np.array(gl[0].forward), np.array(gl[0].up)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([np.cross(fwd, up), -up, fwd])
    T[:3, 3] = p
    f = H/2/np.tan(np.radians(m.vis.global_.fovy)/2)
    depth[depth > 3] = 0
    r.close()
    return rgb, depth, np.array([[f, 0, W/2], [0, f, H/2], [0, 0, 1.]]), T


LAYOUTS = ['center', 'off_center', 'wall', 'wall', 'two', 'two', 'sparse_cluster', 'sparse_cluster',
           'off_center', 'wall', 'scatter', 'two', 'wall', 'off_center', 'sparse_cluster', 'wall', 'two',
           'center', 'wall', 'scatter']


def layout_xy(kind, n, rng):
    """Bean xy offsets from the bowl axis (m) and a description."""
    def blob(k, rho_rng, sigma):
        rho, phi = rng.uniform(*rho_rng), rng.uniform(0, 2*np.pi)
        c = rho*np.array([np.cos(phi), np.sin(phi)])
        return c, c + rng.normal(0, sigma, (k, 2))
    def scatter(k):
        r, phi = .062*np.sqrt(rng.uniform(0, 1, k)), rng.uniform(0, 2*np.pi, k)
        return np.column_stack([r*np.cos(phi), r*np.sin(phi)])
    if kind == 'center':
        c, p = blob(n, (0, .012), rng.uniform(.012, .018)); cs = [c]
    elif kind == 'off_center':
        c, p = blob(n, (.025, .045), rng.uniform(.010, .016)); cs = [c]
    elif kind == 'wall':
        c, p = blob(n, (.058, .066), rng.uniform(.010, .015)); cs = [c]
    elif kind == 'two':
        k1 = int(n*rng.uniform(.6, .75))
        c1, p1 = blob(k1, (.02, .06), .012)
        while True:
            c2, p2 = blob(n-k1, (.02, .06), .010)
            if np.linalg.norm(c2-c1) > .06:
                break
        p, cs = np.vstack([p1, p2]), [c1, c2]
    elif kind == 'sparse_cluster':
        k1 = int(n*.55)
        c, p1 = blob(k1, (.015, .055), .011)
        p, cs = np.vstack([p1, scatter(n-k1)]), [c]
    else:  # scatter
        p, cs = scatter(n), []
    rho = np.linalg.norm(p, axis=1, keepdims=True)
    p = np.where(rho > .072, p/rho*.072, p)      # keep inside the lower wall
    return p, [c.tolist() for c in cs]


def place(scene, xy, rng):
    """Single layer where there is room; a bean that cannot fit within 8 mm of its target sits one layer up."""
    bowl, d = scene.bowl, scene.data
    c, rb = bowl.center, scene.cfg['beans']['radius']
    placed = []
    for i, p in enumerate(xy):
        z_layer = 0
        for _ in range(30):
            q = p + rng.normal(0, .004, 2)
            if all(np.hypot(*(q-a[:2])) > .009 or abs(a[2]-z_layer) > .5 for a in placed):
                break
        else:
            q, z_layer = p, 1
        placed.append(np.r_[q, z_layer])
        rho = np.hypot(*q)
        z = bowl.z_inner(min(rho, bowl.rim_radius)) + rb + .002 + z_layer*.008
        a = scene.bean_qadr[i]
        # lying beans (capsule axis horizontal) settle quickly
        ang = rng.uniform(0, np.pi)
        quat = np.array([np.cos(np.pi/4), np.sin(np.pi/4)*np.cos(ang), np.sin(np.pi/4)*np.sin(ang), 0])
        d.qpos[a:a+3] = [c[0]+q[0], c[1]+q[1], z]
        d.qpos[a+3:a+7] = quat
    d.qvel[:] = 0
    mujoco.mj_forward(scene.model, d)


def main():
    out = Path(sys.argv[1])
    n_scenes = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    cfg = make_cfg()
    for i in range(n_scenes):
        rng = np.random.default_rng(1000+i)
        kind = LAYOUTS[i % len(LAYOUTS)]
        n = int(rng.integers(40, 151))
        scene = ScoopScene(json.loads(json.dumps(cfg)), seed=i, n_beans=n, cache_dir=out/'_cache')
        scene.set_arm(np.array(cfg['park_joints']))
        xy, centres = layout_xy(kind, n, rng)
        place(scene, xy, rng)
        scene.settle(1.5)
        pos = scene.bean_positions()
        c = scene.bowl.center
        rho = np.hypot(pos[:, 0]-c[0], pos[:, 1]-c[1])
        inside = (rho < scene.bowl.rim_radius) & (pos[:, 2] < c[2])
        rgb, depth, Kr, T = render(scene)
        sd = out/f'scene{i:02d}'
        sd.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(sd/'rgb.png'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        np.savez_compressed(sd/'scene.npz', beans=pos, depth=depth.astype(np.float32), K=Kr, T=T, qpos=scene.data.qpos,
                            bowl_center=c, rim_radius=scene.bowl.rim_radius, n=n, seed=i)
        (sd/'meta.json').write_text(json.dumps(dict(layout=kind, n_beans=n, cluster_centres_mm=(np.array(centres)*1e3).round(1).tolist(),
                                                    beans_in_bowl=int(inside.sum()), max_bean_height_mm=float((pos[:, 2]-scene.bowl.z_inner(np.minimum(rho, scene.bowl.rim_radius))).max()*1e3))))
        print(i, kind, n, int(inside.sum()), flush=True)


if __name__ == '__main__':
    main()
