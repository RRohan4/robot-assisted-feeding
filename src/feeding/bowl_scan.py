"""Metric bowl model from RGB-D frames, using only the bowl's rotational symmetry.

The bowl is smooth and featureless, so frames are not registered to each other
with 6-DoF poses. A surface of revolution only needs its axis in each frame: a
unit direction `a` (pointing out of the opening) and an origin `o` on the axis
at the rim-top plane. Every point then maps to profile coordinates
(r = distance from the axis, h = height along it), and all frames share one 2D
profile. Rotation about the axis is irrelevant, so moving the bowl by hand in
front of a fixed camera and moving the camera around a still bowl are the same.

Pipeline (deterministic, CPU only):
  1. segment the bowl by colour and depth; back-project; normals from depth;
  2. per frame, search axis directions: for the right one, each height slab of
     points is a circle with a shared centre and every normal is coplanar
     with the axis;
  3. keep views into the bowl, where the axis is unambiguous; its sign comes
     from the bowl widening towards its opening;
  4. alternate: fit the inner and outer profile curves from all frames' points,
     then refine every frame's axis by Gauss-Newton on the profile's signed
     distance field, dropping frames that do not fit;
  5. revolve the closed profile into a watertight mesh in metres.

Bowl frame: origin at the centre of the rim-top plane, +z out of the opening.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from matplotlib.path import Path as PolygonPath
from scipy import ndimage
from scipy.optimize import minimize
from scipy.signal import savgol_filter
from scipy.spatial import cKDTree


# --------------------------------------------------------------------------- frames

@dataclass(frozen=True)
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @property
    def matrix(self):
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.]])


@dataclass(frozen=True)
class Segmentation:
    hue_tol: int = 7         # OpenCV hue units (0-180) either side of pure red
    hue_center: int = 0
    sat_min: int = 130
    val_min: int = 35
    near: float = .2         # metres
    far: float = 1.5
    edge_jump: float = .012  # drop pixels whose 5x5 depth range exceeds this (flying pixels)
    erode_px: int = 2
    max_hole_px: int = 200
    min_area: int = 1500


def bowl_mask(bgr, depth, seg=Segmentation()):
    """Largest coloured blob with valid depth, eroded away from silhouettes and holes."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    dh = np.abs(hsv[..., 0].astype(int) - seg.hue_center)
    dh = np.minimum(dh, 180 - dh)
    valid = (depth > seg.near) & (depth < seg.far)
    mask = (dh <= seg.hue_tol) & (hsv[..., 1] >= seg.sat_min) & (hsv[..., 2] >= seg.val_min) & valid
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count < 2 or stats[1:, cv2.CC_STAT_AREA].max() < seg.min_area:
        return np.zeros(depth.shape, bool)
    blob = labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    # Fill small holes (depth dropouts, highlights) so erosion trims only the outline;
    # big holes such as a fingertip on the inside stay out.
    n, holes, hstats, _ = cv2.connectedComponentsWithStats((~blob).astype(np.uint8), connectivity=4)
    small = np.flatnonzero(hstats[:, cv2.CC_STAT_AREA] <= seg.max_hole_px)
    blob |= np.isin(holes, small[small > 0]) & (holes != holes[0, 0])
    d32 = depth.astype(np.float32)
    k = np.ones((5, 5), np.uint8)
    dmax = cv2.dilate(np.where(valid, d32, 0).astype(np.float32), k)
    dmin = cv2.erode(np.where(valid, d32, 10).astype(np.float32), k)
    keep = blob & (dmax - dmin < seg.edge_jump)  # trim the outline and every depth jump (rim occlusions)
    if seg.erode_px:
        size = 2*seg.erode_px + 1
        keep = cv2.erode(keep.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))) > 0
    return keep & valid


def backproject(depth, K: Intrinsics):
    v, u = np.indices(depth.shape)
    return np.dstack([(u - K.cx)*depth/K.fx, (v - K.cy)*depth/K.fy, depth])


def depth_normals(depth, support, K: Intrinsics, sigma=2., step=3):
    """Camera-facing unit normals from depth smoothed inside `support` (NaN where undefined).

    Smoothing averages only pixels with depth, so `support` may span small
    dropouts: the smoothed surface bridges them and their neighbours keep normals.
    """
    have = support & (depth > 0)
    m = have.astype(np.float32)
    num = cv2.GaussianBlur(np.where(have, depth, 0).astype(np.float32), (0, 0), sigma)
    den = cv2.GaussianBlur(m, (0, 0), sigma)
    smooth = np.where(den > 1e-3, num/np.maximum(den, 1e-3), 0)
    P = backproject(smooth, K)
    s = step
    du = np.zeros_like(P)
    dv = np.zeros_like(P)
    du[:, s:-s] = P[:, 2*s:] - P[:, :-2*s]
    dv[s:-s] = P[2*s:] - P[:-2*s]
    n = np.cross(du, dv)
    ok = np.zeros(depth.shape, bool)
    ok[s:-s, s:-s] = (support[s:-s, 2*s:] & support[s:-s, :-2*s] & support[2*s:, s:-s] & support[:-2*s, s:-s])
    norm = np.linalg.norm(n, axis=2)
    ok &= norm > 0
    n = n/np.maximum(norm, 1e-12)[..., None]
    flip = np.einsum('ijk,ijk->ij', n, P) > 0  # make normals face the camera
    n[flip] *= -1
    n[~ok] = np.nan
    return n


@dataclass
class FramePoints:
    index: int
    points: np.ndarray    # (N, 3) camera frame, metres
    normals: np.ndarray   # (N, 3) camera-facing
    sparse: np.ndarray    # indices of the subset used for axis fitting


def frame_points(bgr, depth, K: Intrinsics, index=0, seg=Segmentation(), max_dense=20000,
                 max_sparse=3000, min_cos=.3):
    """Bowl points and normals of one frame, or None if the bowl is not found."""
    mask = bowl_mask(bgr, depth, seg)
    if mask.sum() < 500:
        return None
    closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    support = cv2.dilate(closed, np.ones((5, 5), np.uint8)) > 0
    support &= ~((depth > 0) & ((depth < seg.near) | (depth > seg.far)))
    N = depth_normals(depth, support, K)
    P = backproject(depth, K)
    sel = mask & np.isfinite(N[..., 0])
    p, n = P[sel], N[sel]
    view = -p/np.linalg.norm(p, axis=1, keepdims=True)
    keep = np.einsum('ij,ij->i', n, view) > min_cos  # grazing views are noisy
    p, n = p[keep], n[keep]
    if len(p) < 500:
        return None
    rng = np.random.default_rng(index)
    if len(p) > max_dense:
        pick = np.sort(rng.choice(len(p), max_dense, replace=False))
        p, n = p[pick], n[pick]
    sparse = np.sort(rng.choice(len(p), min(max_sparse, len(p)), replace=False))
    return FramePoints(index, p, n, sparse)


# --------------------------------------------------------------------------- axis geometry

def basis(a):
    """Two unit vectors completing `a` to a right-handed orthonormal frame."""
    helper = np.array([1., 0, 0]) if abs(a[0]) < .9 else np.array([0, 1., 0])
    u = np.cross(a, helper)
    u /= np.linalg.norm(u)
    return u, np.cross(a, u)


def profile_coords(P, N, a, o):
    """r, h, and inner/outer class of each point for axis (a, o).

    A camera-facing normal points out of the material. On the inner surface it
    points up and towards the axis; on the outer surface down and away.
    """
    d = P - o
    h = d @ a
    w = d - h[:, None]*a
    r = np.linalg.norm(w, axis=1)
    er = w/np.maximum(r, 1e-9)[:, None]
    inner = (N @ a) - np.einsum('ij,ij->i', N, er) > 0
    return r, h, inner


def _slab_fit(P, N, a, slab=.004, min_count=6):
    """Shared-centre circle fit over height slabs along `a`. Returns (score, centre, slope)."""
    u, v = basis(a)
    x, y, z = P @ u, P @ v, P @ a
    sel = np.abs(N @ a) < .85  # horizontal surfaces span many radii in one slab
    if sel.sum() < .25*len(P) or sel.sum() < 50:
        return np.inf, None, 0.
    xs, ys, zs = x[sel], y[sel], z[sel]
    k = np.floor((zs - zs.min())/slab).astype(int)
    cnt = np.bincount(k)
    good = cnt[k] >= min_count
    if good.sum() < 50:
        return np.inf, None, 0.
    xs, ys, zs, k = xs[good], ys[good], zs[good], k[good]
    c = np.maximum(np.bincount(k), 1)
    mean = lambda q: (np.bincount(k, q)/c)[k]
    dz = zs - mean(zs)
    szz = np.maximum(np.bincount(k, dz*dz), 1e-12)

    def detrend(q):
        """Remove a per-slab intercept and linear trend in height (the wall's slope)."""
        dq = q - mean(q)
        return dq - (np.bincount(k, dq*dz)/szz)[k]*dz

    # Kasa: x^2 + y^2 = 2 x cx + 2 y cy + k(z), with k(z) linear inside each slab
    X, Y, Q = detrend(xs), detrend(ys), detrend(xs*xs + ys*ys)
    A = np.array([[X @ X, X @ Y], [X @ Y, Y @ Y]])
    if np.linalg.cond(A) > 1e8:
        return np.inf, None, 0.
    cx, cy = np.linalg.solve(A, [X @ Q, Y @ Q])/2
    r = np.hypot(xs - cx, ys - cy)
    geo = np.mean(np.minimum(np.abs(detrend(r)), .01))
    R = np.bincount(k, r)/c
    # normal coplanarity with the axis, over all points
    w = (x - cx)[:, None]*u + (y - cy)[:, None]*v
    er = w/np.maximum(np.linalg.norm(w, axis=1), 1e-9)[:, None]
    tang = np.mean(np.minimum(np.abs(np.einsum('ij,ij->i', N, np.cross(a, er))), .5))
    # radius trend along the axis: a bowl widens towards its opening
    used = np.unique(k)
    zc = (np.bincount(k, zs)/c)[used]
    wts = c[used]
    slope = np.cov(zc, R[used], aweights=wts)[0, 1] if len(used) > 2 else 0.
    return geo/.002 + tang/.1, cx*u + cy*v, slope


def fibonacci_hemisphere(n):
    i = np.arange(n) + .5
    z = i/n
    phi = i*np.pi*(3 - np.sqrt(5))
    s = np.sqrt(1 - z*z)
    return np.stack([s*np.cos(phi), s*np.sin(phi), z], 1)


@dataclass
class Axis:
    a: np.ndarray
    o: np.ndarray
    score: float = np.inf


def axis_hypotheses(P, N, directions=600, keep=4, separation_deg=20.):
    """Best few distinct axis lines (as oriented axes with a rough origin) for one frame."""
    D = fibonacci_hemisphere(directions)
    scores = np.array([_slab_fit(P, N, d)[0] for d in D])
    order = np.argsort(scores)
    starts = []
    for i in order:
        if not np.isfinite(scores[i]):
            break
        if all(abs(D[i] @ D[j]) < np.cos(np.radians(separation_deg)) for j in starts):
            starts.append(i)
        if len(starts) == keep:
            break
    out = []
    for i in starts:
        a0 = D[i]
        u, v = basis(a0)

        def direction(t):
            a = a0 + t[0]*u + t[1]*v
            return a/np.linalg.norm(a)

        res = minimize(lambda t: _slab_fit(P, N, direction(t))[0], np.zeros(2), method='Nelder-Mead',
                       options=dict(initial_simplex=[[0, 0], [.05, 0], [0, .05]], xatol=2e-3, fatol=1e-3,
                                    maxiter=80))
        a = direction(res.x)
        score, centre, slope = _slab_fit(P, N, a)
        if centre is None:
            continue
        if slope < 0:
            a = -a
        z = P @ a
        out.append(Axis(a, centre + np.percentile(z, 99)*a, score))
    return out


def shifted(axis: Axis, dh):
    """Same axis with heights increased by dh (the origin moves down the axis)."""
    return Axis(axis.a, axis.o - dh*axis.a, axis.score)


# --------------------------------------------------------------------------- profile

@dataclass
class Profile:
    inner: np.ndarray            # (n, 2) r, h from the axis bottom to the rim
    outer: np.ndarray            # (m, 2) r, h from the axis bottom to the rim
    underside_filled: bool = False
    notes: list = field(default_factory=list)

    @property
    def polygon(self):
        """Closed cross-section: inner bottom -> inner rim -> outer rim -> outer bottom."""
        return np.vstack([self.inner, self.outer[::-1]])

    def dims(self):
        poly = self.polygon
        dense_outer = resample(self.outer, .0002)
        tree = cKDTree(dense_outer)
        n = len(self.inner)
        mid = self.inner[n//5: 4*n//5]
        thick = float(np.median(tree.query(mid)[0])) if len(mid) else float('nan')
        return dict(rim_outer_diameter_m=2*float(self.outer[:, 0].max()),
                    rim_inner_diameter_m=2*float(self.inner[:, 0].max()),
                    height_m=float(poly[:, 1].max() - self.outer[:, 1].min()),
                    inner_depth_m=float(poly[:, 1].max() - self.inner[:, 1].min()),
                    wall_thickness_m=thick)


def resample(curve, spacing):
    seg = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    t = np.arange(0, s[-1] + 1e-12, spacing)
    return np.c_[np.interp(t, s, curve[:, 0]), np.interp(t, s, curve[:, 1])]


def _bin_medians(phi, rho, binw, nbins):
    b = np.clip((phi/binw).astype(int), 0, nbins - 1)
    order = np.lexsort((rho, b))
    b, rho = b[order], rho[order]
    cnt = np.bincount(b, minlength=nbins)
    start = np.r_[0, np.cumsum(cnt)[:-1]]
    med = np.full(nbins, np.nan)
    has = cnt > 0
    med[has] = rho[start[has] + cnt[has]//2]
    return med, cnt


def _longest_run(valid, max_gap):
    idx = np.flatnonzero(valid)
    if len(idx) == 0:
        return None
    breaks = np.flatnonzero(np.diff(idx) > max_gap + 1)
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks, len(idx) - 1]
    sizes = ends - starts
    j = int(np.argmax(sizes))
    return idx[starts[j]], idx[ends[j]]


def extract_profile(r, h, inner, bin_deg=.25, min_count=None, max_gap_deg=1.5, smooth_bins=9, wall=.003,
                    min_outer_deg=10.):
    """Inner and outer profile curves from pooled (r, h) points.

    Curves are medians in polar bins around a point 1 cm above the rim on the
    axis: rays from there meet the inner surface (or rim top) first and leave
    the material through the outer surface, so each curve is single-valued.
    """
    notes = []
    h_top = np.percentile(h[inner], 99.7)
    hc = h_top + .01
    phi = np.arctan2(r, hc - h)
    rho = np.hypot(r, hc - h)
    binw = np.radians(bin_deg)
    nbins = int(np.ceil(np.pi/2/binw)) + 1
    if min_count is None:
        min_count = max(8, int(2e-4*len(r)))
    curves = {}
    for name, sel in (('inner', inner), ('outer', ~inner)):
        med, cnt = _bin_medians(phi[sel], rho[sel], binw, nbins)
        run = _longest_run(cnt >= min_count, int(max_gap_deg/bin_deg))
        min_bins = 20 if name == 'inner' else int(min_outer_deg/bin_deg)
        if run is None or run[1] - run[0] < min_bins:
            curves[name] = None
            continue
        i0, i1 = run
        ids = np.arange(i0, i1 + 1)
        ok = cnt[ids] >= min_count
        vals = np.interp(ids, ids[ok], med[ids][ok])
        if len(vals) >= smooth_bins:
            vals = savgol_filter(vals, smooth_bins, 2)
        curves[name] = (ids, vals)
    if curves['inner'] is None:
        raise ValueError('not enough inner-surface data to fit a profile')
    ids_in, rho_in = curves['inner']
    end_in = ids_in[-1]
    filled = False
    if curves['outer'] is None:
        end_out = end_in
        allb = np.arange(0, end_out + 1)
        rho_in_all = np.interp(allb, ids_in, rho_in)  # flat extension to the axis
        rho_out_all = rho_in_all + wall
        filled = True
        notes.append(f'too little outer-wall data (need views from lower down): outer wall is the inner wall '
                     f'+ {wall*1e3:.1f} mm (assumed; pass the measured wall thickness)')
    else:
        ids_out, rho_out = curves['outer']
        end_out = max(ids_out[-1], end_in)
        allb = np.arange(0, end_out + 1)
        rho_in_all = np.interp(allb, ids_in, rho_in)
        rho_out_all = np.interp(allb, ids_out, rho_out)
        if ids_out[0] > 20:  # more than 5 degrees of the underside unseen
            overlap = (allb >= ids_out[0]) & (allb <= min(ids_out[0] + 20, end_in))
            thick = float(np.median(rho_out_all[overlap] - rho_in_all[overlap])) if overlap.any() else wall
            fill = allb < ids_out[0]
            rho_out_all[fill] = rho_in_all[fill] + thick
            filled = True
            notes.append(f'underside unseen within {np.degrees(ids_out[0]*binw):.0f} deg of the axis: '
                         f'filled with the inner wall + {thick*1e3:.1f} mm')
        wall = allb <= end_in  # outer must stay outside the inner surface
        rho_out_all[wall] = np.maximum(rho_out_all[wall], rho_in_all[wall] + .0008)
    phis = (allb + .5)*binw

    def to_rh(ph, rh):
        return np.c_[rh*np.sin(ph), hc - rh*np.cos(ph)]

    inner_c = to_rh(phis[:end_in + 1], rho_in_all[:end_in + 1])
    outer_c = to_rh(phis, rho_out_all)
    inner_c = np.vstack([[0, inner_c[0, 1]], inner_c])
    outer_c = np.vstack([[0, outer_c[0, 1]], outer_c])
    top = max(inner_c[:, 1].max(), outer_c[:, 1].max())
    inner_c[:, 1] -= top
    outer_c[:, 1] -= top
    return Profile(inner_c, outer_c, filled, notes), top


class SignedDistance:
    """Signed distance to the profile's inner and outer surfaces, positive in air.

    Each point is compared with the surface its normal says it is on: points
    facing up/inwards with the inner surface (including the rim top), points
    facing down/outwards with the outer one. Otherwise a view of only one wall
    could slide by the wall thickness onto the other wall.
    """

    def __init__(self, profile: Profile, res=.0005, pad=.03):
        poly = profile.polygon
        rmax = poly[:, 0].max() + pad
        self.h0, h1 = poly[:, 1].min() - pad, poly[:, 1].max() + pad
        self.r0, self.res = -rmax, res
        R, H = np.meshgrid(np.arange(-rmax, rmax + res/2, res), np.arange(self.h0, h1 + res/2, res))
        pts = np.c_[R.ravel(), H.ravel()]
        self.grids = []
        # inner: axis -> rim, then across the rim top; its air side is up/inwards
        for curve, side in ((np.vstack([profile.inner, profile.outer[-1:]]), 1.), (profile.outer, -1.)):
            q = resample(curve, res/5)
            t = np.gradient(q, axis=0)
            n = side*np.c_[-t[:, 1], t[:, 0]]
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            q = np.vstack([q, q*[-1, 1]])        # mirror across the axis
            n = np.vstack([n, n*[-1, 1]])
            _, j = cKDTree(q).query(pts)
            g = np.einsum('ij,ij->i', pts - q[j], n[j]).reshape(R.shape)
            self.grids.append((g, *np.gradient(g, res)[::-1]))

    def __call__(self, r, h, inner):
        ri = (r - self.r0)/self.res
        hi = (h - self.h0)/self.res
        shape = self.grids[0][0].shape
        ok = (ri >= 0) & (ri <= shape[1] - 1) & (hi >= 0) & (hi <= shape[0] - 1)
        coords = np.vstack([hi, ri])
        out = []
        for k in range(3):  # value, d/dr, d/dh
            vals = [ndimage.map_coordinates(g[k], coords, order=1, mode='nearest') for g in self.grids]
            out.append(np.where(inner, vals[0], vals[1]))
        return (*out, ok)


def refine_axis(P, N, axis: Axis, sdf: SignedDistance, iters=25, huber=.0015, reject=.01):
    """Gauss-Newton on point-to-profile signed distance over the 5 axis DOF."""
    a, o = axis.a.copy(), axis.o.copy()
    for _ in range(iters):
        r, h, inner = profile_coords(P, N, a, o)
        d = P - o
        w = d - h[:, None]*a
        e, gr, gh, ok = sdf(r, h, inner)
        use = ok & (r > .002) & (np.abs(e) < reject)
        if use.sum() < 50:
            break
        d, h, w, r, e, gr, gh = d[use], h[use], w[use], r[use], e[use], gr[use], gh[use]
        u, v = basis(a)
        B = np.c_[u, v]
        J = np.c_[(gh - gr*h/r)[:, None]*(d @ B), -gh[:, None]*a - gr[:, None]*w/r[:, None]]
        wt = np.where(np.abs(e) < huber, 1., huber/np.abs(e))
        JW = J*wt[:, None]
        A = JW.T @ J
        A += 1e-6*np.trace(A)/5*np.eye(5)
        step = np.linalg.solve(A, -JW.T @ e)
        a = a + B @ step[:2]
        a /= np.linalg.norm(a)
        o = o + step[2:]
        if np.linalg.norm(step[:2]) < 1e-5 and np.linalg.norm(step[2:]) < 1e-6:
            break
    return Axis(a, o, fit_stats(P, N, Axis(a, o), sdf)['cost'])


def fit_stats(P, N, axis: Axis, sdf: SignedDistance, inlier=.004):
    r, h, inner = profile_coords(P, N, axis.a, axis.o)
    e, _, _, ok = sdf(r, h, inner)
    e = np.where(ok, np.abs(e), 1.)
    inl = e < inlier
    return dict(cost=float(np.mean(np.minimum(e, inlier))), inlier_frac=float(inl.mean()),
                rms_inlier=float(np.sqrt(np.mean(e[inl]**2))) if inl.any() else float('nan'),
                inner_frac=float(inner.mean()))


def _angle(a, b):
    return np.degrees(np.arccos(np.clip(a @ b, -1, 1)))


def elevation_deg(axis: Axis):
    """Camera elevation above the rim plane: positive when the camera looks into the bowl."""
    to_camera = -axis.o/np.linalg.norm(axis.o)
    return float(np.degrees(np.arcsin(np.clip(to_camera @ axis.a, -1, 1))))


# --------------------------------------------------------------------------- full build

@dataclass
class BowlModel:
    profile: Profile
    poses: dict                 # frame index -> Axis
    stats: dict                 # frame index -> fit stats
    rejected: dict              # frame index -> reason


def _pooled_profile(frames, pose, wall=.003, min_inner_frac=.2):
    """Pool every frame's points into one profile.

    A frame that sees only the outer wall can slide along it by up to the wall
    thickness, so its outer points do not shape the profile. Outer points from
    frames that also see the inside do, since the inner surface pins them.
    """
    pool = []
    for f in frames:
        r, h, inner = profile_coords(f.points, f.normals, pose[f.index].a, pose[f.index].o)
        keep = inner | (inner.mean() >= min_inner_frac)
        pool.append((r[keep], h[keep], inner[keep]))
    r, h, inner = (np.concatenate(x) for x in zip(*pool))
    profile, top = extract_profile(r, h, inner, wall=wall)
    for i in pose:  # move the gauge so the rim top is h = 0
        pose[i] = shifted(pose[i], -top)
    return profile


def build_model(frames: list[FramePoints], iters=4, core_elevation_deg=40., agree_deg=3., rival_margin=1.1,
                wall=.003, log=print):
    """Profile from views into the bowl; other views are kept only if they fit it.

    Looking well into the bowl (camera >= ~40 deg above the rim plane) the
    visible rim, far inner wall and near outer wall fix the axis to about a
    degree, and independent starts of the axis search agree. Those "core"
    frames alone define the profile. A frame counts as unambiguous when every
    axis fit scoring within `rival_margin` of its best agrees with it. Shallower, side and underside views can
    have several near-equal axis fits, so they are fitted against the core
    profile and kept only if nearly all of their points land on it.
    """
    rejected, hyps, core = {}, {}, []
    for f in sorted(frames, key=lambda f: f.index):
        hyps[f.index] = axis_hypotheses(f.points[f.sparse], f.normals[f.sparse])
        if not hyps[f.index]:
            rejected[f.index] = 'no axis found'
            continue
        h0 = min(hyps[f.index], key=lambda h: h.score)
        rivals = [h for h in hyps[f.index] if h.score <= rival_margin*h0.score]
        hyps[f.index] = [h0] + [h for h in hyps[f.index] if h is not h0]
        if elevation_deg(h0) >= core_elevation_deg and max(_angle(h.a, h0.a) for h in rivals) <= agree_deg:
            core.append(f)
    log(f'  {len(core)}/{len(frames)} frames look into the bowl with an unambiguous axis')
    if len(core) < 2:
        raise ValueError('fewer than 2 frames look clearly into the bowl: tilt the opening towards the camera')
    pose = {f.index: hyps[f.index][0] for f in core}
    used = list(core)

    def joint(passes, label):
        nonlocal used
        for it in range(passes):
            sdf = SignedDistance(_pooled_profile(used, pose, wall))
            for f in used:
                pose[f.index] = refine_axis(f.points[f.sparse], f.normals[f.sparse], pose[f.index], sdf)
                stats[f.index] = fit_stats(f.points, f.normals, pose[f.index], sdf)
            rms = np.nanmedian([stats[f.index]['rms_inlier'] for f in used])
            bad = [f for f in used if stats[f.index]['inlier_frac'] < .7 or stats[f.index]['rms_inlier'] > 2*rms]
            if len(used) - len(bad) >= 2:
                for f in bad:
                    s = stats[f.index]
                    rejected[f.index] = f"poor fit (inliers {s['inlier_frac']:.2f}, RMS {s['rms_inlier']*1e3:.1f} mm)"
                    del pose[f.index]
                used = [f for f in used if f.index in pose]
            log(f'  {label} pass {it + 1}/{passes}: {len(used)} frames, median fit RMS {rms*1e3:.2f} mm')
        return rms

    stats = {}
    core_rms = joint(iters, 'core')
    others = [f for f in frames if f.index not in pose and f.index not in rejected]
    if others:
        sdf = SignedDistance(_pooled_profile(used, pose, wall))
        for f in others:
            P, N = f.points[f.sparse], f.normals[f.sparse]
            fit = min((refine_axis(P, N, h, sdf) for h in hyps[f.index]), key=lambda ax: ax.score)
            s = fit_stats(f.points, f.normals, fit, sdf)
            if s['inlier_frac'] >= .85 and s['rms_inlier'] <= 1.5*core_rms:
                pose[f.index], stats[f.index] = fit, s
                used.append(f)
            else:
                rejected[f.index] = (f"shallow/side view that does not fit the core profile "
                                     f"(inliers {s['inlier_frac']:.2f}, RMS {s['rms_inlier']*1e3:.1f} mm)")
        log(f'  {len(used) - len(core)}/{len(others)} other views fit the core profile')
        if len(used) > len(core):
            joint(2, 'all')
    profile = _pooled_profile(used, pose, wall)
    sdf = SignedDistance(profile)
    for f in used:
        stats[f.index] = fit_stats(f.points, f.normals, pose[f.index], sdf)
    return BowlModel(profile, pose, stats, rejected)


# --------------------------------------------------------------------------- outputs

def revolve(profile: Profile, segments=256):
    """Watertight triangle mesh (vertices, faces) of the revolved cross-section, z up."""
    poly = profile.polygon
    # drop the two on-axis endpoints; they become poles
    body = poly[1:-1]
    theta = np.linspace(0, 2*np.pi, segments, endpoint=False)
    ring = np.stack([np.cos(theta), np.sin(theta)], 1)
    V = [np.array([[0, 0, poly[0, 1]]])]
    for r, h in body:
        V.append(np.c_[r*ring, np.full(segments, h)])
    V.append(np.array([[0, 0, poly[-1, 1]]]))
    V = np.vstack(V)
    F = []
    j = np.arange(segments)
    jn = (j + 1) % segments
    first, last = 1, 1 + (len(body) - 1)*segments
    F.append(np.c_[np.zeros(segments, int), first + jn, first + j])
    for k in range(len(body) - 1):
        a0, b0 = 1 + k*segments, 1 + (k + 1)*segments
        F.append(np.c_[a0 + j, a0 + jn, b0 + jn])
        F.append(np.c_[a0 + j, b0 + jn, b0 + j])
    pole = len(V) - 1
    F.append(np.c_[np.full(segments, pole), last + j, last + jn])
    F = np.vstack(F)
    tri = V[F]
    volume = np.einsum('ij,ij->i', tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum()/6
    if volume < 0:
        F = F[:, ::-1]
    return V, F


def write_ply(path, V, F):
    with open(path, 'w') as fh:
        fh.write(f'ply\nformat ascii 1.0\ncomment units: metres\nelement vertex {len(V)}\n'
                 'property float x\nproperty float y\nproperty float z\n'
                 f'element face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n')
        np.savetxt(fh, V, fmt='%.6f')
        np.savetxt(fh, np.c_[np.full(len(F), 3), F], fmt='%d')


def write_obj(path, V, F):
    with open(path, 'w') as fh:
        fh.write('# bowl model, metres, origin at rim-top centre, +z out of the opening\n')
        np.savetxt(fh, V, fmt='v %.6f %.6f %.6f')
        np.savetxt(fh, F + 1, fmt='f %d %d %d')


def T_camera_bowl(axis: Axis):
    """4x4 pose of the bowl frame in the camera frame (x is arbitrary about the axis)."""
    z = axis.a
    x = np.array([1., 0, 0]) - z[0]*z
    if np.linalg.norm(x) < 1e-3:
        x = np.array([0, 1., 0]) - z[1]*z
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.c_[x, np.cross(z, x), z]
    T[:3, 3] = axis.o
    return T


def save_model(model: BowlModel, out: Path, extra=None):
    out.mkdir(parents=True, exist_ok=True)
    V, F = revolve(model.profile)
    write_ply(out/'bowl.ply', V, F)
    write_obj(out/'bowl.obj', V, F)
    dims = model.profile.dims()
    summary = dict(units='metres', frame='origin at rim-top centre, +z along the axis out of the opening',
                   **dims, frames_used=len(model.poses), frames_rejected=len(model.rejected),
                   median_inlier_rms_m=float(np.nanmedian([model.stats[i]['rms_inlier'] for i in model.poses])),
                   underside_filled=model.profile.underside_filled, notes=model.profile.notes, **(extra or {}))
    (out/'bowl_profile.json').write_text(json.dumps(dict(
        summary, inner_rh=model.profile.inner.round(6).tolist(), outer_rh=model.profile.outer.round(6).tolist()),
        indent=1))
    np.savez(out/'frame_poses.npz', frames=np.array(sorted(model.poses)),
             T_camera_bowl=np.array([T_camera_bowl(model.poses[i]) for i in sorted(model.poses)]))
    (out/'rejected_frames.json').write_text(json.dumps({str(k): v for k, v in sorted(model.rejected.items())},
                                                       indent=1))
    return summary
