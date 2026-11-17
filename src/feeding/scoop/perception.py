"""Bean depth map from the overhead depth camera, and deterministic entry selection.

Sim stand-ins: the bean mask comes from MuJoCo's segmentation render (the hardware uses SAM), and the bowl
pose is known (the hardware refits the rim every scoop). Depth gets Gaussian noise and a median filter.
"""
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy import ndimage


@dataclass
class DepthMap:
    origin: np.ndarray      # world xy of cell (0, 0)
    step: float
    surface: np.ndarray     # (n, n) world z of the bean surface (NaN outside the bowl)
    depth: np.ndarray       # (n, n) bean depth = surface - z_inner (0 where no beans, NaN outside)

    def lookup(self, xy, field='depth'):
        grid = getattr(self, field)
        ij = np.round((np.atleast_2d(xy)-self.origin)/self.step).astype(int)
        ok = (ij >= 0).all(1) & (ij < grid.shape[0]).all(1)
        out = np.full(len(ij), np.nan)
        out[ok] = grid[ij[ok, 0], ij[ok, 1]]
        return out


def observe(scene, rng=None):
    """Render bean depth with the arm parked; return world points of bean pixels (sim stand-in for SAM)."""
    m, d = scene.model, scene.data
    dc = scene.cfg['depth_camera']
    W, H = dc['width'], dc['height']
    r = getattr(scene, '_depth_renderer', None)
    if r is None:
        r = scene._depth_renderer = mujoco.Renderer(m, H, W)
    cam = m.camera('depth_cam').id
    # beans live in geom group 1: a depth render of that group alone gives the bean mask and depth in one pass
    # (MuJoCo's segmentation render returns corrupted ids under NVIDIA EGL on the compute server)
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[1] = 1
    r.update_scene(d, camera=cam, scene_option=opt)
    r.enable_depth_rendering()
    depth = r.render().copy()
    r.disable_depth_rendering()
    is_bean = depth < dc['height_above_rim'] + .2
    if rng is not None and dc['noise_m'] > 0:
        depth = depth + rng.normal(0, dc['noise_m'], depth.shape)
    depth = np.where(is_bean, ndimage.median_filter(np.where(is_bean, depth, np.nan), 3, mode='nearest'), depth)
    is_bean &= np.isfinite(depth)
    f = H/(2*np.tan(np.deg2rad(m.cam_fovy[cam])/2))
    v, u = np.nonzero(is_bean)
    z = depth[v, u]
    pc = np.column_stack([(u-W/2+.5)*z/f, (v-H/2+.5)*z/f, z])          # OpenCV camera frame
    R = d.cam_xmat[cam].reshape(3, 3) @ np.diag([1., -1., -1.])
    return pc @ R.T + d.cam_xpos[cam]


def bean_depth_map(points, bowl, step=.004):
    c, R = bowl.center, bowl.rim_radius
    n = int(np.ceil(2*R/step)) + 1
    origin = c[:2] - R
    surface = np.full((n, n), -np.inf)
    ij = np.round((points[:, :2]-origin)/step).astype(int)
    ok = (ij >= 0).all(1) & (ij < n).all(1)
    np.maximum.at(surface, (ij[ok, 0], ij[ok, 1]), points[ok, 2])
    gx, gy = np.meshgrid(origin[0]+step*np.arange(n), origin[1]+step*np.arange(n), indexing='ij')
    rho = np.hypot(gx-c[0], gy-c[1])
    z_in = bowl.z_inner(np.minimum(rho, R))
    has = np.isfinite(surface)
    # fill holes between bean pixels (grey-closing), then empty cells sit on the bowl surface
    filled = np.where(has, surface, np.nan)
    filled = ndimage.generic_filter(filled, np.nanmedian, size=3, mode='nearest')
    surface = np.where(np.isfinite(filled), filled, z_in)
    surface = np.maximum(surface, z_in)
    inside = rho < R
    depth = np.where(inside, surface-z_in, np.nan)
    return DepthMap(origin, step, np.where(inside, surface, np.nan), depth)


@dataclass
class Entry:
    p: np.ndarray           # world xy where the drag starts (tip at insert depth)
    u: np.ndarray           # unit horizontal drag direction (radial from the robot base)
    surface_z: float
    score: float
    n_valid: int


def select_entry(dmap, bowl, spoon_width, insert_depth, sweep_len, cfg, feasible=None, offset=np.zeros(2)):
    """Max summed bean depth over the swept strip; reject strips that are too shallow anywhere or end within
    far_wall_clearance of the wall at the tip's height ("too shallow" = 10th percentile of the strip depth). `feasible(entry) -> bool` adds a geometric check
    (insertion pose clears the bowl). `offset` shifts the chosen entry (sensitivity test only)."""
    step, margin = cfg['grid_step'], cfg['entry_margin']
    c, R = bowl.center, bowl.rim_radius
    g = np.arange(-R, R+1e-9, step)
    best, n_valid, ranked = None, 0, []
    s = np.linspace(0, sweep_len, max(int(sweep_len/.005)+1, 2))
    w = np.linspace(-spoon_width/2, spoon_width/2, 5)
    for x in g:
        for y in g:
            if np.hypot(x, y) > R - .01:
                continue
            p = c[:2] + [x, y]
            u = p/np.linalg.norm(p)
            v = np.array([-u[1], u[0]])
            pts = (p + s[:, None, None]*u + w[None, :, None]*v).reshape(-1, 2)
            dep = dmap.lookup(pts)
            # 10th percentile, not min: the surface of discrete beans is bumpy at the bean scale (~7 mm)
            if not np.all(np.isfinite(dep)) or np.percentile(dep, 10) < insert_depth + margin:
                continue
            zs = float(np.nanmedian(dmap.lookup(p[None] + w[:, None]*v, 'surface')))
            z_tip = zs - insert_depth
            end = p + sweep_len*u
            if bowl.wall_radius(z_tip) - np.hypot(*(end-c[:2])) < cfg['far_wall_clearance']:
                continue
            ranked.append((float(dep.sum()*step), p, u, zs))
    ranked.sort(key=lambda t: -t[0])
    for score, p, u, zs in ranked:
        e = Entry(p+offset, u, zs, score, len(ranked))
        if feasible is None or feasible(e):
            return e
    return None
