"""Bowl reconstruction recovers a known profile from noisy synthetic RGB-D views."""
import numpy as np
import pytest

from scipy.spatial import cKDTree

from feeding.bowl_scan import Intrinsics, Profile, build_model, frame_points, resample, revolve

K = Intrinsics(425., 425., 424., 240., 848, 480)


def true_profile(thick=.004):
    r = np.linspace(0, .09, 120)
    inner = np.c_[r, -.065 + .065*(r/.09)**2]          # paraboloid: not a sphere, so the axis is observable
    t = np.gradient(inner, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    normal = np.c_[t[:, 1], -t[:, 0]]                   # points out of the material (down/outwards)
    outer = inner + thick*normal
    outer[0, 0] = 0
    outer = outer[outer[:, 1] <= 0]
    inner = np.vstack([inner, [.09, 0.]])
    outer = np.vstack([outer, [outer[-1, 0], 0.]])
    return Profile(inner, outer)


def sample_surface(profile, n, rng):
    V, F = revolve(profile, segments=180)
    tri = V[F]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cross, axis=1)
    pick = rng.choice(len(F), n, p=area/area.sum())
    u, v = rng.random((2, n))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    p = tri[pick, 0] + u[:, None]*(tri[pick, 1] - tri[pick, 0]) + v[:, None]*(tri[pick, 2] - tri[pick, 0])
    return p, cross[pick]/area[pick, None]


def rotation_to(z):
    z = z/np.linalg.norm(z)
    x = np.cross([0, 1., 0], z)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1., 0, 0])
    x /= np.linalg.norm(x)
    return np.c_[x, np.cross(z, x), z]


def render(points, normals, R, t, rng, hand=False):
    p = points @ R.T + t
    n = normals @ R.T
    facing = np.einsum('ij,ij->i', n, -p) > 0
    p = p[facing]
    uv = p[:, :2]/p[:, 2:]*[K.fx, K.fy] + [K.cx, K.cy]
    iu, iv = np.round(uv).astype(int).T
    ok = (iu >= 0) & (iu < K.width) & (iv >= 0) & (iv < K.height)
    zbuf = np.full(K.height*K.width, np.inf)
    np.minimum.at(zbuf, iv[ok]*K.width + iu[ok], p[ok, 2])
    zbuf = zbuf.reshape(K.height, K.width)
    bowl = np.isfinite(zbuf)
    depth = np.where(bowl, zbuf, .9)                      # wall behind
    bgr = np.where(bowl[..., None], np.array([25, 20, 190], np.uint8), np.array([120, 120, 120], np.uint8))
    if hand:  # skin-coloured occluder in front of part of the bowl
        ys, xs = np.nonzero(bowl)
        cy, cx = ys.max() - 10, int(np.median(xs))
        yy, xx = np.indices(depth.shape)
        blob = (yy - cy)**2 + (xx - cx)**2 < 45**2
        depth[blob] = np.where(bowl[blob], zbuf[blob] - .02, .9)
        bgr[blob] = (120, 150, 210)
    depth = depth + rng.normal(0, .001, depth.shape)
    return bgr.astype(np.uint8), np.round(depth, 4)


@pytest.fixture(scope='module')
def scene():
    rng = np.random.default_rng(1)
    truth = true_profile()
    pts, nrm = sample_surface(truth, 1_500_000, rng)
    frames, axes = [], {}
    # camera elevation above the rim plane: views into the bowl, plus a side and an underside view
    for i, elev in enumerate([*np.linspace(25, 85, 8), 0, -50]):
        e = np.radians(elev)
        az = rng.uniform(0, 2*np.pi)
        view = -np.array([np.cos(e)*np.cos(az), np.cos(e)*np.sin(az), np.sin(e)])  # camera +z in bowl frame
        R_bc = rotation_to(view)                     # camera axes in the bowl frame
        R = R_bc.T                                   # bowl -> camera
        centre = np.array([0, 0, -.03]) @ R.T
        t = np.array([rng.uniform(-.03, .03), rng.uniform(-.02, .02), .45]) - centre
        bgr, depth = render(pts, nrm, R, t, rng, hand=i % 3 == 0)
        f = frame_points(bgr, depth, K, index=i)
        if f is not None:
            frames.append(f)
            axes[i] = R[:, 2]
    return truth, frames, axes


def test_recovers_profile(scene):
    truth, frames, axes = scene
    model = build_model(frames, iters=4, log=lambda *_: None)
    est = model.profile
    true_d, est_d = truth.dims(), est.dims()
    # a sharp square lip loses its outermost 1-2 mm to silhouette erosion
    assert abs(est_d['rim_outer_diameter_m'] - true_d['rim_outer_diameter_m']) < .003
    assert abs(est_d['height_m'] - true_d['height_m']) < .002
    assert abs(est_d['inner_depth_m'] - true_d['inner_depth_m']) < .002
    assert abs(est_d['wall_thickness_m'] - true_d['wall_thickness_m']) < .0015
    surface = resample(est.polygon, .001)
    err = cKDTree(resample(truth.polygon, .0001)).query(surface)[0]
    assert np.median(err) < .0008
    assert np.percentile(err, 90) < .002
    assert len(model.poses) >= 6
    for i, axis in model.poses.items():  # any view that was kept has the right axis
        # a view of only the outer wall is located against the profile, not used to shape it
        tol = 1.5 if model.stats[i]['inner_frac'] > .2 else 3.
        assert np.degrees(np.arccos(np.clip(axis.a @ axes[i], -1, 1))) < tol, i
