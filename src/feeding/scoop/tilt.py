"""Scooping from a TILTED bowl (held by the second arm, or propped): geometry, rim-plane perception, entry choice,
planning and "why not" diagnostics. Nothing here changes the flat-bowl path (bowl.Bowl, perception.select_entry,
controller.Planner are untouched; the runner only uses this module when the bowl is tilted).

Geometry (ported from experiments/bimanual_tilt/bt.py TiltedBowl): the scanned bowl is a rigid body x' = R x + t
applied to the flat bowl (`base`, a bowl.Bowl). `floor(xy)` is a 0.5 mm height field of the tilted scan (inner
surface, rim top, outer wall; table elsewhere), dilated horizontally by 5 mm like Bowl.floor, so Planner.clamp_z,
insert_length, the floor-following drag, real.Clearance and plan_summary all work unchanged on it. At 0 deg it matches
Bowl.floor within ~1 mm (sim: 0.1-0.7 mm median).

Conventions: tilt `theta` (deg) = angle of the bowl axis from vertical; low-side azimuth `az` (deg, base frame) =
direction (from the rim centre) in which the rim is lowest, i.e. where the beans pool. The axis tips toward the low
side. `rel_az` = az measured from the radial line spoon-arm base -> bowl: 0 = low side on the far wall (away from
the spoon arm), 180 = low side toward the spoon arm, +90 = to the left seen from the spoon arm. The sim's best
wedge recipe (experiments/bimanual_tilt/MORNING_SUMMARY_2026-11-20.md) is theta 15, rel_az -45.
"""
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import maximum_filter, median_filter
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .bowl import Bowl
from .perception import DepthMap, Entry


# ------------------------------------------------------------------ geometry
def tilt_rotation(theta_deg, az_deg):
    """Rotation by theta about the horizontal axis perpendicular to the low-side direction az (the axis tips
    toward az)."""
    d = np.array([np.cos(np.deg2rad(az_deg)), np.sin(np.deg2rad(az_deg)), 0.])
    return Rotation.from_rotvec(np.cross([0., 0., 1.], d)*np.deg2rad(theta_deg)).as_matrix()


def rotation_to(normal):
    """Minimal rotation taking +z to `normal` (a tilt with no spin about the axis)."""
    n = np.asarray(normal, float)
    n = n/np.linalg.norm(n)
    if n[2] < 0:
        n = -n
    th = np.degrees(np.arccos(np.clip(n[2], -1, 1)))
    return tilt_rotation(th, np.degrees(np.arctan2(n[1], n[0])) if th > 1e-9 else 0.)


def tilt_of(normal):
    """(theta deg, low-side azimuth deg) of a bowl axis."""
    n = np.asarray(normal, float)/np.linalg.norm(normal)
    n = n if n[2] > 0 else -n
    return float(np.degrees(np.arccos(np.clip(n[2], -1, 1)))), float(np.degrees(np.arctan2(n[1], n[0])))


def _revolve(rh, c0, dphi_arc=.0003, rmin_n=8):
    out = []
    for r, h in rh:
        n = max(rmin_n, int(np.ceil(2*np.pi*r/dphi_arc)))
        ph = np.linspace(0, 2*np.pi, n, endpoint=False)
        out.append(np.column_stack([c0[0] + r*np.cos(ph), c0[1] + r*np.sin(ph), np.full(n, c0[2] + h)]))
    return np.vstack(out)


def _resample(rh, ds=.00025):
    s = np.r_[0, np.cumsum(np.hypot(np.diff(rh[:, 0]), np.diff(rh[:, 1])))]
    k = np.linspace(0, s[-1], max(int(s[-1]/ds), 2))
    return np.column_stack([np.interp(k, s, rh[:, 0]), np.interp(k, s, rh[:, 1])])


def load_outer(profile):
    """Outer profile (r, h) of a bowl-profile dict, r increasing."""
    o = np.array(profile['outer_rh'], float)
    return o[np.argsort(o[:, 0])]


class TiltedBowl:
    """bowl.Bowl stand-in for a rigidly tilted bowl (see the module docstring). `center` = the TILTED rim-top centre
    (used for the lift's top height and the dump target), `axis` = the bowl axis (unit, up-ish)."""
    CELL, HALF, INFL = .0005, .145, .005

    def __init__(self, base, outer_rh, R, t, table_z):
        self.base, self.R, self.t, self.tz = base, np.asarray(R, float), np.asarray(t, float), float(table_z)
        self.outer_rh = np.asarray(outer_rh, float)
        self.rim_radius, self.wall, self.height, self.inner_rh = base.rim_radius, base.wall, base.height, base.inner_rh
        c0 = base.center
        self.center = self.R @ c0 + self.t
        self.axis = self.R[:, 2].copy()
        self.theta_deg, self.az_deg = tilt_of(self.axis)
        inner = _revolve(_resample(base.inner_rh), c0)
        rim = _revolve(np.column_stack([np.linspace(base.rim_radius, base.rim_radius + base.wall, 6), np.zeros(6)]), c0)
        outer = _revolve(_resample(self.outer_rh), c0)
        n = self.n = int(round(2*self.HALF/self.CELL))
        self.x0, self.y0 = self.center[0] - self.HALF, self.center[1] - self.HALF
        Fmax, Fin = np.full((n, n), -np.inf), np.full((n, n), np.inf)
        for P, both in ((inner, True), (rim, False), (outer, False)):
            W = P @ self.R.T + self.t
            i = np.floor((W[:, 0] - self.x0)/self.CELL).astype(int)
            j = np.floor((W[:, 1] - self.y0)/self.CELL).astype(int)
            k = (i >= 0) & (i < n) & (j >= 0) & (j < n)
            np.maximum.at(Fmax, (i[k], j[k]), W[k, 2])
            if both:
                np.minimum.at(Fin, (i[k], j[k]), W[k, 2])
        Fmax[~np.isfinite(Fmax)] = self.tz
        rr = int(round(self.INFL/self.CELL))
        yy, xx = np.mgrid[-rr:rr+1, -rr:rr+1]
        self.F = maximum_filter(Fmax, footprint=(xx**2 + yy**2) <= rr*rr, mode='nearest')
        Fin[~np.isfinite(Fin)] = np.nan
        self.Fin = Fin
        ring = _revolve(np.array([[base.rim_radius + base.wall/2, 0.]]), c0, .001)
        self.rim_pts = ring @ self.R.T + self.t
        self.rim_max, self.rim_min = float(self.rim_pts[:, 2].max()), float(self.rim_pts[:, 2].min())
        self.lowest_outer = float(((outer[::7] - c0) @ self.R.T)[:, 2].min() + self.center[2])

    # -- constructors
    @classmethod
    def from_rim(cls, base, outer_rh, rim_center, normal, table_z):
        """Bowl whose rim-top centre is `rim_center` and axis `normal` (e.g. from fit_rim_3d)."""
        R = rotation_to(normal)
        return cls(base, outer_rh, R, np.asarray(rim_center, float) - R @ base.center, table_z)

    @classmethod
    def resting(cls, base, outer_rh, theta_deg, az_deg, rim_xy, table_z):
        """Tilted by theta toward az with its rim-top centre over rim_xy and its lowest outer point on the table
        (a propped bowl / wedge, or the arm holding the low side down)."""
        R = tilt_rotation(theta_deg, az_deg)
        low = float(((_revolve(_resample(np.asarray(outer_rh, float), .002), np.zeros(3), .002)) @ R.T)[:, 2].min())
        rim_center = np.r_[rim_xy, table_z - low]
        return cls(base, outer_rh, R, rim_center - R @ base.center, table_z)

    @classmethod
    def hinged(cls, base, outer_rh, theta_deg, az_deg, table_z, foot_r=.045):
        """The sim's wedge (bt.tilt_tf): the flat bowl `base` rotated about a horizontal hinge on its foot rim at the
        low side, then raised so no outer point is below the table."""
        R = tilt_rotation(theta_deg, az_deg)
        d = np.array([np.cos(np.deg2rad(az_deg)), np.sin(np.deg2rad(az_deg)), 0.])
        h = np.r_[base.center[:2] + foot_r*d[:2], table_z]
        P = _revolve(np.asarray(outer_rh, float)[::4], base.center, .002)
        dz = max(0., table_z - ((P - h) @ R.T + h)[:, 2].min())
        return cls(base, outer_rh, R, h + [0, 0, dz] - R @ h, table_z)

    # -- queries (Bowl API used by the planner / clearance code)
    def _interp(self, F, xy):
        xy = np.atleast_2d(np.asarray(xy, float))
        fx = (xy[:, 0] - self.x0)/self.CELL - .5
        fy = (xy[:, 1] - self.y0)/self.CELL - .5
        i0 = np.clip(np.floor(fx).astype(int), 0, self.n - 2)
        j0 = np.clip(np.floor(fy).astype(int), 0, self.n - 2)
        ax, ay = np.clip(fx - i0, 0, 1), np.clip(fy - j0, 0, 1)
        return (1-ax)*(1-ay)*F[i0, j0] + ax*(1-ay)*F[i0+1, j0] + (1-ax)*ay*F[i0, j0+1] + ax*ay*F[i0+1, j0+1]

    def floor(self, xy, inflate=.005):
        """Lowest allowed z for a spoon point above world xy (as Bowl.floor; built for the default 5 mm inflate)."""
        assert abs(inflate - self.INFL) < 1e-9, 'TiltedBowl.floor is built for the default 5 mm inflate'
        xy = np.atleast_2d(np.asarray(xy, float))
        out = np.full(len(xy), self.tz)
        ins = (np.abs(xy[:, 0] - self.center[0]) < self.HALF - .002) & (np.abs(xy[:, 1] - self.center[1]) < self.HALF - .002)
        out[ins] = self._interp(self.F, xy[ins])
        return out

    def inner_z(self, xy):
        """Inner-surface z at xy (no dilation; NaN outside the inner surface): bean heights are above this."""
        xy = np.atleast_2d(np.asarray(xy, float))
        i = np.floor((xy[:, 0] - self.x0)/self.CELL).astype(int)
        j = np.floor((xy[:, 1] - self.y0)/self.CELL).astype(int)
        ok = (i >= 0) & (i < self.n) & (j >= 0) & (j < self.n)
        out = np.full(len(xy), np.nan)
        out[ok] = self.Fin[i[ok], j[ok]]
        return out

    def to_bowl(self, P):
        """World points -> (rho, h) in the bowl frame (h = 0 at the rim top, negative inside)."""
        q = (np.atleast_2d(P) - self.center) @ self.R
        return np.hypot(q[:, 0], q[:, 1]), q[:, 2]

    def low_point(self):
        """Where beans pool with no bean knowledge: centroid of the inner-surface cells within 3 mm of the lowest."""
        F = self.Fin
        k = np.isfinite(F) & (F < np.nanmin(F) + .003)
        i, j = np.where(k)
        return np.array([self.x0 + (i.mean() + .5)*self.CELL, self.y0 + (j.mean() + .5)*self.CELL])

    def z_inner(self, rho):
        raise NotImplementedError('flat-bowl z_inner used with a tilted bowl')

    def wall_radius(self, z):
        raise NotImplementedError('flat-bowl wall_radius used with a tilted bowl')

    def describe(self):
        return describe_tilt(self.theta_deg, self.az_deg, self.center[:2])


def rel_azimuth(az_deg, bowl_xy):
    """Low-side azimuth relative to the radial line base -> bowl (0 = far side, 180 = toward the arm, +90 = left)."""
    return float((az_deg - np.degrees(np.arctan2(bowl_xy[1], bowl_xy[0])) + 180.) % 360. - 180.)


def abs_azimuth(rel_deg, bowl_xy):
    return float((rel_deg + np.degrees(np.arctan2(bowl_xy[1], bowl_xy[0])) + 180.) % 360. - 180.)


def describe_tilt(theta, az, bowl_xy):
    rel = rel_azimuth(az, bowl_xy)
    names = ['away from the spoon arm (far side)', 'far-left', 'left (seen from the spoon arm)', 'near-left',
             'toward the spoon arm (near side)', 'near-right', 'right (seen from the spoon arm)', 'far-right']
    name = names[int(np.round(((rel % 360)/45.))) % 8]
    return (f'tilted {theta:.1f} deg, low side {name}: azimuth {az:+.0f} deg in the base frame, {rel:+.0f} deg from '
            'the radial line (0 = far side, 180 = toward the spoon arm)')


# ------------------------------------------------------------------ perception
def fit_rim_3d(P, base, guess_xy, z_guess, table_z, cfg, start_xy=None, n_sectors=36, iters=4):
    """Rim plane + centre from the camera points. Along any ray out from the bowl axis the rim is the highest part of
    the bowl (walls, floor and a thin bean layer are below it, the outer wall drops away), so: in each of n_sectors
    azimuth sectors around the current centre (radii 0.55-1.25 x rim radius) take the highest point that has two more
    within 3 mm below it,
    fit a plane to those (robust, soft-L1: a sector covered by the bowl arm's gripper is an outlier), then the rim
    circle (known radius) in that plane gives the centre; iterate. Start: start_xy (the flat rim fit) or the centroid
    of the bowl's upper part near guess_xy. Returns dict(center (3,), normal, theta_deg, az_deg, n (rim sectors used),
    rms (plane residual of those), arc_deg, ok, why)."""
    guess_xy = np.asarray(guess_xy, float)
    r = base.rim_radius + base.wall/2
    zlo, zhi = table_z + .012, z_guess + r*np.sin(np.deg2rad(50.)) + .03
    band = P[(P[:, 2] > zlo) & (P[:, 2] < zhi) & (np.hypot(*(P[:, :2] - guess_xy).T) < r + cfg.get('rim_search', .08) + .03)]
    out = dict(center=np.r_[guess_xy, z_guess], normal=np.array([0, 0, 1.]), theta_deg=0., az_deg=0., n=0,
               rms=np.nan, arc_deg=0., ok=False, why='')
    if len(band) < cfg.get('rim_min_points', 150):
        out['why'] = f'only {len(band)} points near the bowl'
        return out
    if start_xy is None:
        up = band[(band[:, 2] > table_z + .03) & (np.hypot(*(band[:, :2] - guess_xy).T) < r + .05)]
        start_xy = up[:, :2].mean(0) if len(up) > 50 else guess_xy
    c = np.r_[start_xy, z_guess]
    n = np.array([0, 0, 1.])
    for _ in range(iters):
        q = band - c
        h = q @ n
        e1 = np.cross(n, [1., 0, 0]) if abs(n[0]) < .9 else np.cross(n, [0, 1., 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        u, v = q @ e1, q @ e2
        rho, phi = np.hypot(u, v), np.arctan2(v, u)
        k = (rho > .55*r) & (rho < 1.25*r)
        sec = np.floor((phi[k] + np.pi)/(2*np.pi)*n_sectors).astype(int)
        rim = []
        for j in range(n_sectors):
            m = np.flatnonzero(sec == j)
            if len(m) >= 5:               # highest point with 2 more within 3 mm below it (the rim is thin and sparse)
                o = m[np.argsort(-h[k][m])]
                hs = h[k][o]
                i = next((i for i in range(len(o) - 2) if hs[i] - hs[i+2] < .003), None)
                if i is not None:
                    rim.append(band[k][o[i]])
        rim = np.array(rim)
        if len(rim) < 8:
            out['why'] = f'rim found in only {len(rim)} of {n_sectors} sectors'
            return out
        # plane z = a + b x + c y (robust)
        A = np.column_stack([np.ones(len(rim)), rim[:, 0] - c[0], rim[:, 1] - c[1]])
        pl = least_squares(lambda w: A @ w - rim[:, 2], np.r_[c[2], 0., 0.], loss='soft_l1', f_scale=.003).x
        n = np.array([-pl[1], -pl[2], 1.])
        n /= np.linalg.norm(n)
        z0 = pl[0]
        # rim circle of the known radius in that plane -> centre
        proj = rim - np.outer((rim - np.r_[c[:2], z0]) @ n, n)

        def circ(x):
            cc = np.r_[x, z0 + (pl[1]*(x[0] - c[0]) + pl[2]*(x[1] - c[1]))]
            return np.linalg.norm(proj - cc, axis=1) - r
        cxy = least_squares(circ, c[:2], loss='soft_l1', f_scale=.004).x
        c = np.r_[cxy, z0 + pl[1]*(cxy[0] - c[0]) + pl[2]*(cxy[1] - c[1])]
    resid = np.abs((rim - c) @ n)
    inl = resid < .006
    th, az = tilt_of(n)
    ang = np.sort(np.arctan2(*((rim[inl] - c) @ np.column_stack([e2, e1])).T))
    gaps = np.diff(np.r_[ang, ang[0] + 2*np.pi]) if len(ang) else np.array([2*np.pi])
    out.update(center=c, normal=n, theta_deg=th, az_deg=az, n=int(inl.sum()),
               rms=float(np.sqrt(np.mean(resid[inl]**2))) if inl.any() else np.nan,
               arc_deg=float(np.degrees(2*np.pi - gaps.max())))
    shift = float(np.hypot(*(c[:2] - guess_xy)))
    if inl.sum() < cfg.get('rim_min_sectors', 8):
        out['why'] = f'only {inl.sum()} rim sectors on one plane'
    elif out['arc_deg'] < 100:
        out['why'] = f'rim seen over only {out["arc_deg"]:.0f} deg'
    elif shift > cfg.get('rim_max_shift', .06):
        out['why'] = f'fitted centre is {shift*100:.1f} cm from the nominal spot'
    else:
        out['ok'] = True
    return out


# ---- whole-surface fit (default measurement): the RealSense ~0.8 m away sees the 3 mm rim badly (depth smoothing,
# mixed pixels: rim-band heights per sector 31-80 mm on a flat 65 mm bowl, no rim points on the camera side), so the
# rim plane read 5-10 deg on flat bowls. Instead every visible bowl point (outer wall facing the camera, rim, inner
# wall above the beans) is fitted to the scanned bowl, and the tilt is taken relative to the table plane fitted
# around the bowl (the base-frame table reads ~5 deg from an arm-model error; that error cancels).
def bowl_colour_mask(rgb, hue_max=11., sat_min=.6, val_min=35, erode=2):
    """Bright red bowl pixels (hue <= hue_max or >= 340 deg, saturated). The dark red-brown beans (hue ~15-17) and the
    orange arm (~17) fall outside; `erode` px shaves the silhouettes, where the depth is a mix of bowl and table."""
    from matplotlib.colors import rgb_to_hsv
    from scipy.ndimage import binary_erosion
    hsv = rgb_to_hsv(np.asarray(rgb)[..., :3]/255.)
    H, S, V = hsv[..., 0]*360, hsv[..., 1], hsv[..., 2]*255
    m = ((H <= hue_max) | (H >= 340.)) & (S >= sat_min) & (V >= val_min)
    return binary_erosion(m, iterations=erode) if erode else m


class BowlSurface:
    """Signed distance (air side positive) to the scanned bowl's two visible surface sheets in the (rho, h) half-plane
    of the bowl frame (h = 0 at the rim top): 'inner' = inner wall + floor + rim top, 'outer' = outer wall + underside
    + rim top, each with its air-side normal, on a 0.5 mm grid (a surface of revolution: the 2-D distance is the 3-D
    one)."""
    R0, R1, H0, H1, CELL = 0., .17, -.11, .07, .0005

    def __init__(self, base, outer_rh):
        from scipy.spatial import cKDTree
        ri, wall = base.rim_radius, base.wall
        rim = np.column_stack([np.linspace(ri, ri + wall, 13), np.zeros(13)])
        inner = _resample(np.asarray(base.inner_rh, float), .0002)
        outer = _resample(np.asarray(outer_rh, float), .0002)

        def normals(c, sgn):
            t = np.gradient(c, axis=0)
            n = sgn*np.column_stack([-t[:, 1], t[:, 0]])
            return n/np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        sheets = dict(inner=(np.vstack([inner, rim]), np.vstack([normals(inner, 1.), np.tile([0., 1.], (13, 1))])),
                      outer=(np.vstack([outer, rim]), np.vstack([normals(outer, -1.), np.tile([0., 1.], (13, 1))])))
        r = np.arange(self.R0, self.R1 + 1e-9, self.CELL)
        h = np.arange(self.H0, self.H1 + 1e-9, self.CELL)
        G = np.stack(np.meshgrid(r, h, indexing='ij'), -1).reshape(-1, 2)
        self.shape = (len(r), len(h))
        self.fields = {}
        for k, (C, N) in sheets.items():
            d, i = cKDTree(C).query(G)
            s = np.where(np.einsum('ij,ij->i', G - C[i], N[i]) >= 0, d, -d)
            self.fields[k] = np.stack([s.reshape(self.shape), N[i, 0].reshape(self.shape), N[i, 1].reshape(self.shape)])

    def _lookup(self, k, rho, h):
        from scipy.ndimage import map_coordinates
        c = np.vstack([(rho - self.R0)/self.CELL, (h - self.H0)/self.CELL])
        F = self.fields[k]
        s = map_coordinates(F[0], c, order=1, mode='nearest')
        out = (rho > self.R1) | (h < self.H0) | (h > self.H1)
        s = np.where(out, np.sign(s)*np.maximum(np.abs(s), .03), s)
        return s, map_coordinates(F[1], c, order=0, mode='nearest'), map_coordinates(F[2], c, order=0, mode='nearest')

    def residuals(self, Q, V=None, hidden=.012):
        """Q (n, 3) points and V (n, 3) directions to the camera, both in the bowl frame -> (signed distance to the
        nearest sheet that faces the camera there, sheet index 0 inner / 1 outer). A point that matches only
        back-facing surface (e.g. a bean against the near inner wall) gets at least `hidden` (an outlier)."""
        rho = np.hypot(Q[:, 0], Q[:, 1])
        ux, uy = Q[:, 0]/np.maximum(rho, 1e-9), Q[:, 1]/np.maximum(rho, 1e-9)
        best, which = None, None
        for j, k in enumerate(('inner', 'outer')):
            s, nr, nh = self._lookup(k, rho, Q[:, 2])
            a = np.abs(s)
            if V is not None:
                face = nr*(ux*V[:, 0] + uy*V[:, 1]) + nh*V[:, 2] > -.05*np.linalg.norm(V, axis=1)
                a = np.where(face, a, np.maximum(a, hidden))
            if best is None:
                best, which, sgn = a, np.zeros(len(a), int), np.sign(s)
            else:
                b = a < best
                best, which, sgn = np.where(b, a, best), np.where(b, j, which), np.where(b, np.sign(s), sgn)
        return sgn*best, which


_SURF_CACHE = {}


def bowl_surface(base, outer_rh):
    key = (base.rim_radius, base.wall, base.height, len(base.inner_rh), float(np.sum(base.inner_rh)),
           float(np.sum(outer_rh)))
    if key not in _SURF_CACHE:
        _SURF_CACHE[key] = BowlSurface(base, outer_rh)
    return _SURF_CACHE[key]


def local_table_plane(P, center_xy, table_z, r_in, r_out=None, exclude=None, thresh=.003, seed=0):
    """Table plane around the bowl: RANSAC on the points r_in..r_out from center_xy within 3 cm of table_z (minus
    `exclude`, e.g. bowl-coloured points), refined by least squares. Returns (unit normal (up), offset d with
    n.p + d = 0, n inliers) or None."""
    r_out = r_in + .1 if r_out is None else r_out
    rr = np.hypot(*(P[:, :2] - center_xy).T)
    k = (rr > r_in) & (rr < r_out) & (np.abs(P[:, 2] - table_z) < .03)
    if exclude is not None:
        k &= ~exclude
    T = P[k]
    if len(T) < 100:
        return None
    rng = np.random.default_rng(seed)
    S = T if len(T) < 20000 else T[rng.choice(len(T), 20000, replace=False)]
    best = None
    for _ in range(200):
        s = S[rng.choice(len(S), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        n = n/np.linalg.norm(n)*np.sign(n[2] if n[2] else 1.)
        if n[2] < .9:                          # within ~25 deg of the base z
            continue
        cnt = int((np.abs((S - s[0]) @ n) < thresh).sum())
        if best is None or cnt > best[0]:
            best = (cnt, n, s[0])
    if best is None:
        return None
    inl = np.abs((T - best[2]) @ best[1]) < thresh
    Q = T[inl]
    A = np.column_stack([Q[:, 0], Q[:, 1], np.ones(len(Q))])
    a, b, c0 = np.linalg.lstsq(A, Q[:, 2], rcond=None)[0]
    n = np.array([-a, -b, 1.])/np.linalg.norm([-a, -b, 1.])
    return n, float(-c0*n[2]), int(inl.sum())


def _tilt_R(tx, ty):
    return Rotation.from_rotvec([-ty, tx, 0.]).as_matrix()


def fit_bowl_surface(P, base, outer_rh, guess_xy, table_z, cfg, cam=None, bowl_mask=None, start_xy=None,
                     n_fit=3000, seed=0):
    """Pose of the scanned bowl from all of its visible surface. P (n, 3) camera points in the base frame, cam the
    camera position (visibility: each point is matched only to surface facing the camera), bowl_mask (n,) bool =
    bowl-coloured points (bowl_colour_mask; None = geometry only: beans are then rejected as points inside the bowl,
    off its surface). Steps: local table plane (ring 4.5-14 cm outside the rim), bowl points (near the bowl, 5-140 mm
    above that plane, not inside the bowl's air volume), then a robust (Cauchy, 2 mm) 5-DOF fit (rim-top centre
    x, y, z, tilt 2-vector) from 13 starts (level with the table; 15 and 30 deg at 6 azimuths). Returns dict like
    fit_rim_3d (center = rim-top centre, base frame; theta_deg / az_deg RELATIVE TO THE LOCAL TABLE, the low-side
    azimuth in the base frame) plus normal_base, theta_base_deg, table_normal, foot_mm (lowest outer point above the
    table), inlier_frac, method='surface'."""
    guess_xy = np.asarray(guess_xy, float)
    r = base.rim_radius + base.wall
    out = dict(center=np.r_[guess_xy, table_z + base.height], normal=np.array([0, 0, 1.]), theta_deg=0., az_deg=0.,
               normal_base=np.array([0, 0, 1.]), theta_base_deg=0., table_normal=np.array([0, 0, 1.]), n=0,
               rms=np.nan, arc_deg=0., foot_mm=np.nan, inlier_frac=0., ok=False, why='', method='surface')
    c_xy = np.asarray(start_xy, float) if start_xy is not None else guess_xy
    if start_xy is None:                         # centroid of the bowl-coloured / raised points near the guess
        near = np.hypot(*(P[:, :2] - guess_xy).T) < r + .04
        up = near & (P[:, 2] > table_z + .015) & (P[:, 2] < table_z + .15)
        if bowl_mask is not None and (up & bowl_mask).sum() > 200:
            up &= bowl_mask
        if up.sum() > 100:
            c_xy = P[up, :2].mean(0)
    tp = local_table_plane(P, c_xy, table_z, r + .045, r + .14, exclude=bowl_mask)
    if tp is None:
        out['why'] = 'no table points around the bowl'
        return out
    tn, td, _ = tp
    out['table_normal'] = tn
    hgt = P @ tn + td
    sel = (np.hypot(*(P[:, :2] - c_xy).T) < r + .045) & (hgt > .005) & (hgt < .14)
    if bowl_mask is not None:
        sel &= bowl_mask
    Q = P[sel]
    if len(Q) < cfg.get('surface_min_points', 300):
        out['why'] = f'only {len(Q)} bowl points'
        return out
    rng = np.random.default_rng(seed)
    if len(Q) > n_fit:
        Q = Q[rng.choice(len(Q), n_fit, replace=False)]
    cam = None if cam is None else np.asarray(cam, float)
    surf = bowl_surface(base, outer_rh)
    t0 = np.array(tilt_of(tn))
    tn_xy = np.deg2rad(t0[0])*np.array([np.cos(np.deg2rad(t0[1])), np.sin(np.deg2rad(t0[1]))])

    def res(x, Q, full=False):
        R = _tilt_R(x[3], x[4])
        q = (Q - x[:3]) @ R
        v = None if cam is None else (cam - Q) @ R
        s, w = surf.residuals(q, v)
        return (s, w, q) if full else s

    def pose_from(th_rel, az):                    # start: tilted th_rel toward az relative to the table, resting on it
        Rt = rotation_to(tn)
        a = Rt @ tilt_rotation(th_rel, az)[:, 2]
        th, azb = tilt_of(a)
        R = tilt_rotation(th, azb)
        low = float(((_revolve(_resample(np.asarray(outer_rh, float), .003), np.zeros(3), .003)) @ R.T @ tn).min())
        c0 = np.r_[c_xy, 0.]
        c0[2] = (-td - tn[:2] @ c_xy - low*1.)/tn[2]  # rim centre above the table by -low along the table normal (approx)
        return np.r_[c0, np.deg2rad(th)*np.cos(np.deg2rad(azb)), np.deg2rad(th)*np.sin(np.deg2rad(azb))]
    starts = [pose_from(0., 0.)] + [pose_from(th, az) for th in (15., 30.) for az in range(0, 360, 60)]
    sub = Q[:min(len(Q), 1000)]
    best = None
    for x0 in starts:
        sol = least_squares(res, x0, args=(sub,), loss='cauchy', f_scale=.003, max_nfev=60,
                            x_scale=[.01, .01, .01, .1, .1], diff_step=1e-4)
        if best is None or sol.cost < best.cost:
            best = sol
    x = best.x
    for fs in (.003, .002):                       # refine on all points, then drop the beans / gross outliers
        sol = least_squares(res, x, args=(Q,), loss='cauchy', f_scale=fs, max_nfev=100, x_scale=[.01, .01, .01, .1, .1],
                            diff_step=1e-4)
        x = sol.x
        s, w, q = res(x, Q, True)
        rho = np.hypot(q[:, 0], q[:, 1])
        bean = (w == 0) & (s > .006) & (rho < base.rim_radius - .003) & (q[:, 2] < -.004)
        Q = Q[~bean | (np.abs(s) < .006)]
    s, w, q = res(x, Q, True)
    inl = np.abs(s) < .006
    R = _tilt_R(x[3], x[4])
    nb = R[:, 2]
    Rt = rotation_to(tn)
    th, az = tilt_of(Rt.T @ nb)
    foot = float(((_revolve(_resample(np.asarray(outer_rh, float), .002), np.zeros(3), .002)) @ R.T @ tn).min()
                 + x[:3] @ tn + td)
    ang = np.arctan2(q[inl, 1], q[inl, 0])
    ang = np.sort(ang)
    gaps = np.diff(np.r_[ang, ang[0] + 2*np.pi]) if len(ang) else np.array([2*np.pi])
    out.update(center=x[:3].copy(), normal=Rt.T @ nb, theta_deg=th, az_deg=az, normal_base=nb,
               theta_base_deg=tilt_of(nb)[0], n=int(inl.sum()), rms=float(np.sqrt(np.mean(s[inl]**2))) if inl.any()
               else np.nan, arc_deg=float(np.degrees(2*np.pi - gaps.max())), foot_mm=foot*1e3,
               inlier_frac=float(inl.mean()), height_mm=float((x[:3] @ tn + td)*1e3))
    shift = float(np.hypot(*(x[:2] - guess_xy)))
    if inl.sum() < cfg.get('surface_min_points', 300):
        out['why'] = f'only {inl.sum()} points on the bowl surface'
    elif out['inlier_frac'] < .5:
        out['why'] = f"only {out['inlier_frac']*100:.0f}% of the bowl points fit the bowl"
    elif out['arc_deg'] < 120:
        out['why'] = f"bowl seen over only {out['arc_deg']:.0f} deg"
    elif shift > cfg.get('rim_max_shift', .06):
        out['why'] = f'fitted centre is {shift*100:.1f} cm from the nominal spot'
    else:
        out['ok'] = True
    return out


def bean_depth_map_tilted(P, tb, step=.004):
    """Bean surface and depth (vertical, above the tilted inner surface) on a grid around the tilted bowl. Cells the
    camera did not see count as empty floor (a pooled layer cannot be assumed level). Returns (DepthMap, observed
    fraction of the cells inside the rim)."""
    from scipy.stats import binned_statistic_2d
    c = tb.center
    R = tb.rim_radius + .06
    n = int(np.ceil(2*R/step)) + 1
    origin = c[:2] - R
    rho, h = tb.to_bowl(P)
    zf = tb.inner_z(P[:, :2])
    keep = (rho < tb.rim_radius - .004) & (h < .005) & np.isfinite(zf) & (P[:, 2] > zf - .004)
    Q = P[keep]
    edges = origin[0] - step/2 + step*np.arange(n+1), origin[1] - step/2 + step*np.arange(n+1)
    surface = (binned_statistic_2d(Q[:, 0], Q[:, 1], Q[:, 2], 'median', bins=edges).statistic if len(Q)
               else np.full((n, n), np.nan))
    gx, gy = np.meshgrid(origin[0] + step*np.arange(n), origin[1] + step*np.arange(n), indexing='ij')
    gxy = np.column_stack([gx.ravel(), gy.ravel()])
    gz = tb.inner_z(gxy).reshape(n, n)
    grho, _ = tb.to_bowl(np.column_stack([gxy, gz.ravel()]))
    inside = np.isfinite(gz) & (grho.reshape(n, n) < tb.rim_radius - .002)
    seen = np.isfinite(surface) & inside
    observed = float(seen.sum()/max(inside.sum(), 1))
    surface = np.where(seen, surface, gz)
    surface = np.where(inside, median_filter(np.where(inside, surface, -1.), 3, mode='nearest'), np.nan)
    surface = np.where(inside, np.maximum(surface, gz), np.nan)
    return DepthMap(origin, step, surface, surface - gz), observed


def bean_pool(dmap, tb, min_depth=.003):
    """Depth-weighted centroid of the cells with beans (None if there are none)."""
    d = np.nan_to_num(dmap.depth)
    k = d > min_depth
    if k.sum() < 3:
        return None
    i, j = np.nonzero(k)
    w = np.minimum(d[k], .04)
    xy = dmap.origin + dmap.step*np.column_stack([i, j])
    return (xy*w[:, None]).sum(0)/w.sum()


# ------------------------------------------------------------------ planning
V10 = dict(dr=-.0056, dt=.0063, L=.05, press=.0018, d0=-43.8, d1=-30.8, lift_el=5., lift_t=.3, margin=.010,
           lift_wall=.004)
"""The sim's final wedge recipe (bimanual_tilt tilt15.py: robust candidate 9 + dt 8 mm, margin 10 mm). V10 hard-codes
a 50 mm drag (the 'L 0.04' in the summary is ignored by tilt7.plan_v)."""


def scene_like(bowl, spoon, cfg):
    return SimpleNamespace(bowl=bowl, spoon=spoon, cfg=cfg)


def v10_planner(scene, recipe, overrides=None):
    """controller.scrape_planner with the recipe's press and claw margin (lift: margin + 4 mm, spoon 4 mm)."""
    from .controller import scrape_planner
    m = recipe['margin']
    return scrape_planner(scene, recipe['press'], recipe.get('lift_wall', .004),
                          dict(overrides or {}, claw_margin=m, claw_margin_lift=m + .004))


def floor_slope(tb, xy, u2):
    a, b = tb.inner_z(xy + .005*u2)[0], tb.inner_z(xy - .005*u2)[0]
    if not (np.isfinite(a) and np.isfinite(b)):
        a, b = tb.floor(xy + .005*u2)[0], tb.floor(xy - .005*u2)[0]
    return float(np.arctan2(a - b, .01))


def _clampz(pl, xy, z, a, n, lift=False):
    pts = np.r_[xy, 0.] + pl.under @ np.column_stack([a, np.cross(n, a), n]).T
    c = pl.cfg
    wall = c.get('wall_margin_lift', c['wall_margin']) if lift else c['wall_margin']
    margin = np.where(pl.is_claw, c['claw_margin_lift' if lift else 'claw_margin'], wall)
    return max(z, float((pl.bowl.floor(pts[:, :2]) + margin - pts[:, 2]).max()))


def plan_v10(pl, ik, pool, recipe, pull=False):
    """The sim's V10 primitive (tilt4.plan4 with spoon out, no flick / sweep / roll): radial floor-following drag of
    length L whose dish centre ENDS at pool + (dr radial, dt tangential) -- push = moving away from the base into the
    low wall, pull = moving toward the base; dish pitch = local floor slope + d0 -> d1 deg; insert = vertical descent
    onto the first drag pose; lift = pitch about the dish centre to lift_el (lift_t of it in place) while rising
    15 mm, then up to inspect_above_rim over the rim centre. Heights from the press planner's clamp (spoon `press` into
    the floor, claw `margin` above it). Returns the plan_and_solve tuple (wps, phases, dts, info, Q, ok, pe, ae)."""
    from .controller import _initial_guess, spoon_axes
    tb, c, s = pl.bowl, pl.cfg, pl.cfg['waypoint_step']
    c.setdefault('wall_margin_lift', recipe.get('lift_wall', .004))      # spoon margin in the lift
    pool = np.asarray(pool, float)
    ur = pool/np.linalg.norm(pool)
    ut = np.array([-ur[1], ur[0]])
    end = pool + recipe['dr']*ur + recipe['dt']*ut
    urad = end/np.linalg.norm(end)
    dd = -urad if pull else urad
    L = float(recipe['L'])
    dref = pl.spoon.bowl_center - pl.spoon.tip
    wps, phases, dts = [], [], []

    def axes(elev):
        a, n, _ = spoon_axes(urad, elev)
        return a, n

    def add(tip, elev, ph, dt):
        a, n = axes(elev)
        wps.append((np.asarray(tip, float), a, n))
        phases.append(ph)
        dts.append(dt)
    n_d = max(int(L/s), 2)
    drag = []
    for k in range(n_d + 1):
        f = k/n_d
        ref = end - dd*L*(1 - f)
        elev = (0. if recipe.get('abs_pitch') else floor_slope(tb, ref, urad)) \
            + np.deg2rad(recipe['d0'] + (recipe['d1'] - recipe['d0'])*f)   # abs_pitch: d0/d1 from horizontal
        a, n = axes(elev)
        txy = ref - (dref[0]*a + dref[2]*n)[:2]
        drag.append((np.r_[txy, _clampz(pl, txy, -1., a, n) + 1e-5], elev))
    tip0, e0 = drag[0]
    a0, n0 = axes(e0)
    for dz in np.arange(.04, 0., -s):
        z = _clampz(pl, tip0[:2], tip0[2] + dz, a0, n0)
        add(np.r_[tip0[:2], z], e0, 'approach' if dz > .015 else 'insert',
            s/(2.5*c['insert_speed']) if dz > .015 else s/c['insert_speed'])
    add(tip0, e0, 'insert', s/c['insert_speed'])
    for k in range(1, len(drag)):
        tip, elev = drag[k]
        add(tip, elev, 'drag', max(L/n_d/c['drag_speed'], np.rad2deg(abs(elev - drag[k-1][1]))/c['pitch_rate_deg']))
    n_drag_end = len(wps) - 1
    tip_e, elev_e = drag[-1]
    a_e, n_e = axes(elev_e)
    ref_e = tip_e + dref[0]*a_e + dref[2]*n_e
    el_l, lt = np.deg2rad(recipe['lift_el']), recipe['lift_t']
    out = float(recipe.get('lift_out', 0.))         # outward (away from the base) shift of the dish during lift A
    n_a = max(int(np.rad2deg(abs(el_l - elev_e))/2), 3)
    for k in range(1, n_a + 1):
        f = k/n_a
        fp = min(f/max(lt, 1e-3), 1.) if lt > 0 else f
        fr = 0. if f <= lt else (f - lt)/max(1 - lt, 1e-3)
        elev = elev_e + (el_l - elev_e)*fp
        a, n = axes(elev)
        tip = ref_e + np.r_[out*f*urad, .015*fr] - (dref[0]*a + dref[2]*n)
        add(np.r_[tip[:2], _clampz(pl, tip[:2], tip[2], a, n, lift=True)], elev, 'lift',
            max(np.rad2deg(abs(el_l - elev_e)/n_a)/c['pitch_rate_deg'], .01))
    tip = wps[-1][0].copy()
    z_top = tb.center[2] + c['inspect_above_rim']
    n_b = max(int((z_top - tip[2])/s), 1)
    a, n = axes(el_l)
    for k in range(1, n_b + 1):
        zz = tip[2] + (z_top - tip[2])*k/n_b
        add(np.r_[tip[:2], _clampz(pl, tip[:2], zz, a, n, lift=True)], el_l, 'lift', s/c['lift_speed'])
    wps, phases, dts = _densify_lift(pl, wps, phases, dts, s)
    cl = []
    for (tp, a, n), ph in zip(wps, phases):
        if ph == 'drag':
            w = (tp + pl.under @ np.column_stack([a, np.cross(n, a), n]).T)[~pl.is_claw]
            cl.append(float((w[:, 2] - tb.floor(w[:, :2])).min()))
    info = dict(kind='v10', pull=bool(pull), lift_out=out, pool=pool.tolist(), end=end.tolist(), approach_height=.025,
                frac_press=float(np.mean(np.array(cl) < -recipe['press'] + .001)) if cl else 0.,
                clear_med=float(np.median(cl)) if cl else None)
    q0 = _initial_guess(ik, *wps[0], urad)
    Q, ok, pe, ae = ik.solve_path(wps[:n_drag_end+1], q0, c['ik_pos_tol'], c['ik_axis_tol_deg'])
    import os
    if os.environ.get('V10_DEBUG') and not ok:
        k = len(Q)
        print(f'[v10 debug] pull={pull} IK stops at waypoint {k}/{n_drag_end+1} ({phases[min(k, len(phases)-1)]}); '
              f'pos err {pe*1e3:.1f} mm, axis err {ae:.1f} deg; first tip {np.round(wps[0][0]*1e3)} mm, '
              f'axis {np.round(wps[0][1], 2)}; drag start tip {np.round(drag[0][0]*1e3)} elev {np.rad2deg(drag[0][1]):.0f} deg; '
              f'q0 {np.round(np.rad2deg(q0), 0)}', flush=True)
    if ok:      # the lift (dish out of the beans) may miss the spoon-axis direction by up to lift_axis_tol_deg (5-DoF
        #         arm with the side-mounted spoon: ~3 deg is typical); real.Clearance re-checks the solved poses
        Q2, ok, pe2, ae2 = ik.solve_path(wps[n_drag_end+1:], Q[-1], c['ik_pos_tol'],
                                         max(c['ik_axis_tol_deg'], recipe.get('lift_axis_tol_deg', 6.)))
        Q, pe, ae = np.vstack([Q, Q2]), max(pe, pe2), max(ae, ae2)
    if not ok and phases[len(Q)-1] == 'lift' and len(Q) > n_drag_end + 3 and ik.fk(Q[-2])[0][2] > tb.rim_max + .05:
        n = len(Q) - 1
        wps, phases, dts, Q, ok = wps[:n], phases[:n], dts[:n], Q[:n], True
        info['lift_cut_above_rim'] = float(ik.fk(Q[-1])[0][2] - tb.rim_max)
    return wps, phases, np.asarray(dts), info, np.asarray(Q), ok, pe, ae


def _densify_lift(pl, wps, phases, dts, step):
    """Split lift moves longer than 1.5 waypoint steps (the clamp can jump the spoon over a near rim in one waypoint,
    which the warm-started IK cannot follow); intermediate poses are re-clamped."""
    out_w, out_p, out_d = [wps[0]], [phases[0]], [dts[0]]
    for k in range(1, len(wps)):
        (t0, a0, n0), (t1, a1, n1) = wps[k-1], wps[k]
        m = max(int(np.ceil(np.linalg.norm(t1 - t0)/(1.5*step))), 1) if phases[k] == 'lift' else 1
        for i in range(1, m):
            f = i/m
            a = (1-f)*a0 + f*a1
            a /= np.linalg.norm(a)
            n = (1-f)*n0 + f*n1
            n = n - (n @ a)*a
            n /= np.linalg.norm(n)
            t = (1-f)*t0 + f*t1
            out_w.append((np.r_[t[:2], _clampz(pl, t[:2], t[2], a, n, lift=True)], a, n))
            out_p.append('lift')
            out_d.append(dts[k]/m)
        out_w.append(wps[k])
        out_p.append(phases[k])
        out_d.append(dts[k]/m)
    return out_w, out_p, out_d


def entry_entry(info, tb):
    """An Entry for logging / the debug picture from a V10 plan."""
    end, pool = np.asarray(info['end']), np.asarray(info['pool'])
    u = end/np.linalg.norm(end)
    return Entry(end, u, float(tb.inner_z(pool)[0]), 0., 1)


def plan_tilt_scrape(pl, ik, pool, recipe):
    """V10 at the pool: push into the low wall if the pool is on the far half of the bowl (seen from the base), else
    pull toward the near wall; then the other one. A lift the arm cannot reach (near the base the level spoon needs
    the elbow past its limit) is retried moving the dish 3 / 6 cm outward while it rises (lift_out). Returns (plan, why)
    with plan None if nothing solves."""
    far = (np.asarray(pool) - pl.bowl.center[:2]) @ pl.bowl.center[:2] > 0
    why = []
    order = (False, True) if far else (True, False)
    if recipe.get('dir') in ('push', 'pull'):         # forced (scoop_real --v10-dir): no fallback to the other
        order = (recipe['dir'] == 'pull',)
    for pull in order:
        for out in (recipe.get('lift_out', 0.), .03, .06):
            plan = plan_v10(pl, ik, pool, dict(recipe, lift_out=out), pull=pull)
            if plan[5]:
                return plan, None
            ph = plan[1][len(plan[4])-1]
            if ph != 'lift':
                break
        why.append(f"{'pull' if pull else 'push'}: IK fails in the {ph} phase"
                   + (' (arm reach / joint limits)' if ph in ('approach', 'insert', 'drag', 'lift') else ''))
    return None, '; '.join(why)


def select_entry_tilted(dmap, tb, spoon_width, insert_depth, sweep_len, cfg, feasible=None, pool=None, top=None,
                        near_max=None, stats=None):
    """select_entry for a tilted bowl: radial strips (from the base) of the drag, scored by their summed bean depth
    above the tilted floor, must be at least insert_depth + entry_margin deep (10th percentile). Ties go to the strip
    starting nearest the pool; near_max (m): only strips starting that close to the pool (an explicit --aim).
    Returns the best feasible Entry (or the `top` ranked feasible ones as a list)."""
    step, margin = cfg['grid_step'], cfg['entry_margin']
    c, R = tb.center, tb.rim_radius + .02
    g = np.arange(-R, R + 1e-9, step)
    s = np.linspace(0, sweep_len, max(int(sweep_len/.005) + 1, 2))
    w = np.linspace(-spoon_width/2, spoon_width/2, 5)
    ranked = []
    for x in g:
        for y in g:
            p = c[:2] + [x, y]
            if not np.isfinite(dmap.lookup(p[None])[0]):
                continue
            u = p/np.linalg.norm(p)
            v = np.array([-u[1], u[0]])
            near = 0. if pool is None else float(np.hypot(*(p - pool)))
            if near_max is not None and near > near_max:
                continue
            if stats is not None:
                stats['near'] = stats.get('near', 0) + 1
            dep = dmap.lookup((p + s[:, None, None]*u + w[None, :, None]*v).reshape(-1, 2))
            zs = float(np.nanmedian(dmap.lookup(p[None] + w[:, None]*v, 'surface')))
            if near_max is not None:                      # explicit aim (camera-picked pile): beans must be there;
                fin = np.isfinite(dep)                    # the planner's floor clamp sets how deep the spoon goes
                if fin.mean() >= .5 and np.median(dep[fin]) >= .003:
                    ranked.append((float(np.nansum(dep)*step) - 1e-3*near, p, u, zs))
                elif stats is not None:
                    stats['no beans seen'] = stats.get('no beans seen', 0) + 1
                continue
            if not np.all(np.isfinite(dep)) or np.percentile(dep, 10) < insert_depth + margin:
                continue
            ranked.append((float(dep.sum()*step) - 1e-3*near, p, u, zs))
    ranked.sort(key=lambda t: -t[0])
    out = []
    for score, p, u, zs in ranked:
        e = Entry(p, u, zs, score, len(ranked))
        ok = feasible is None or feasible(e)
        if stats is not None and not ok:
            stats['insertion blocked'] = stats.get('insertion blocked', 0) + 1
        if ok:
            if top is None:
                return e
            out.append(e)
            if len(out) >= top:
                break
    return out if top is not None else None


def plan_tilt_scoop(planner, ik, dmap, tb, P, cfg, pool=None, depths=None, max_ik=4, sweeps=None, near_max=None,
                    stats=None):
    """The plain (stiff, not floor-following) scoop on a tilted bowl: controller.Planner with the tilted floor and the
    normal margins, entry from select_entry_tilted (deepest bean strip, preferring the pool), insert depth stepped down
    (depths) until an insertion clears, then the same with shorter drags (sweeps, default only P's). Returns
    (entry, P_used, plan) or (None, P, None)."""
    from dataclasses import replace
    from .controller import plan_and_solve
    for sweep in sweeps or (P.sweep_len,):       # a pool is short: shorter drags fit inside it
        for ins in depths or [P.insert_depth]:
            Pk = replace(P, insert_depth=float(ins), sweep_len=float(sweep))
            cands = select_entry_tilted(dmap, tb, planner.spoon.s['width'], Pk.insert_depth, Pk.sweep_len, cfg,
                                        feasible=planner.insertion_feasible(Pk), pool=pool, top=max_ik,
                                        near_max=near_max, stats=stats)
            for e in cands:
                plan = plan_and_solve(planner, ik, e, Pk)
                if plan[5]:
                    return e, Pk, plan
                if stats is not None:
                    stats['IK failed'] = stats.get('IK failed', 0) + 1
    return None, P, None


def plan_tilt_near_edge(scene, ik, tb, P, ne, stats=None):
    """The parameterized scoop (P: alpha, sweep, pitch timing, final pitch) started at the NEAR edge of a tilted bowl:
    the dish goes in on the near side (dish-centre radial offset from the rim centre ne['start'], m, negative = toward
    the spoon arm; tried from there up to ne.get('start_max', -0.03) in 5 mm steps), then drags radially AWAY from
    the spoon arm along the floor (floor-following: the spoon's lowest point wall_margin above the floor, the claw /
    camera at claw_margin) for P.sweep_len, through the pool toward the far / low corner. The drag line is offset
    sideways toward the low point (ne.get('lat'), m, + = left seen from the spoon arm; default: the low point's own
    offset, also tried at 1/2 and 0). P.insert_depth is not used (the floor sets the depth).
    Returns (entry, P_used, plan, planner) or (None, P, None, planner); stats counts why candidates failed."""
    from dataclasses import replace
    from .controller import plan_and_solve, spoon_axes
    pl = _near_edge_planner(scene)
    c = tb.center[:2]
    rad = c/np.linalg.norm(c)
    lat_ax = np.array([-rad[1], rad[0]])
    low = tb.low_point()
    lat_low = float(np.clip((low - c) @ lat_ax, -.035, .035))
    lats = [float(ne['lat'])] if ne.get('lat') is not None else sorted({round(lat_low, 4), round(lat_low/2, 4), 0.},
                                                                       key=lambda v: abs(v - lat_low))
    starts = np.arange(float(ne['start']), float(ne.get('start_max', -.03)) + 1e-9, .005)
    e0 = -np.deg2rad(P.alpha_deg)
    d_ref = scene.spoon.bowl_center - scene.spoon.tip
    stats = {} if stats is None else stats
    for s0 in starts:
        for lat in lats:
            D = c + s0*rad + lat*lat_ax                     # dish centre at the start of the drag
            u = D/np.linalg.norm(D)
            a0, n0, _ = spoon_axes(u, e0)
            p = D - (d_ref[0]*a0 + d_ref[2]*n0)[:2]         # tip xy for that dish centre
            u = p/np.linalg.norm(p)
            z_I = pl.clamp_z(p, -1., u, e0) + 1e-5
            if ne.get('from_above'):                        # ONLY the straight-down entry, from this much higher
                # (Rohan, Nov 28: the low slide over the near rim pushed the bowl off its wheel)
                pl.above = float(ne['from_above'])
                Pk = replace(P, insert_depth=.004)
                entry = Entry(p, u, z_I + .004, 0., 0)
                plan = None
            else:
                for ds in (.01, .007, .004, .002):          # straight insertion into the floor-clamped insert end
                    Pk = replace(P, insert_depth=ds)
                    entry = Entry(p, u, z_I + ds, 0., 0)
                    if pl.insert_length(entry, Pk) is not None:
                        plan = plan_and_solve(pl, ik, entry, Pk)
                        break
                else:
                    plan = None
            if (plan is None or not plan[5]) and ne.get('vertical', True):   # straight-down entry instead
                pl.vertical = True
                # from_above: the highest straight drop the arm reaches (plan_and_solve adds 3 / 1.5 / 0 cm itself)
                for ab in ((float(ne['from_above']), .015, 0.) if ne.get('from_above') else (pl.above,)):
                    pl.above = ab
                    plan = plan_and_solve(pl, ik, entry, Pk)
                    if plan[5] or plan[1][len(plan[4]) - 1] != 'approach':   # a lower drop only helps a failed approach
                        break
                pl.vertical = False
                if plan[5]:
                    plan[3]['vertical_insert'] = True
                    plan[3]['drop_from'] = float(pl.above + plan[3].get('approach_height', 0.))
            if plan is None:
                stats['insertion blocked'] = stats.get('insertion blocked', 0) + 1
                continue
            if not plan[5]:
                ph = plan[1][len(plan[4]) - 1]
                stats[f'IK fails in {ph}'] = stats.get(f'IK fails in {ph}', 0) + 1
                continue
            wps, phases = plan[0], plan[1]
            dish = np.array([t + d_ref[0]*a + d_ref[2]*n for (t, a, n), ph in zip(wps, phases) if ph == 'drag'])
            tips = np.array([t for (t, a, n), ph in zip(wps, phases) if ph == 'drag'])
            low_sp, bound = [], []                          # lowest spoon point above the floor beneath it; what
            for (t, a, n), ph in zip(wps, phases):          # sets the height (claw/camera or spoon margin)
                if ph == 'drag':
                    w = pl.world_points(t, u, np.arcsin(np.clip(a[2], -1, 1)))
                    low_sp.append(np.nanmin(w[~pl.is_claw, 2] - tb.inner_z(w[~pl.is_claw, :2])))
                    need = tb.floor(w[:, :2]) + np.where(pl.is_claw, pl.cfg['claw_margin'], pl.cfg['wall_margin']) - w[:, 2]
                    bound.append('C' if pl.is_claw[int(np.argmax(need))] else 's')
            fl = tb.inner_z(dish[:, :2])
            plan[3]['near_edge'] = dict(
                start_target=float(s0), lat=float(lat), lat_low=float(lat_low), low_point=low.tolist(),
                dish_radial_mm=((dish[:, :2] - c) @ rad*1e3).round(0).tolist(),
                dish_lat_mm=((dish[:, :2] - c) @ lat_ax*1e3).round(0).tolist(),
                dish_above_floor_mm=((dish[:, 2] - fl)*1e3).round(1).tolist(),
                spoon_low_above_floor_mm=(np.array(low_sp)*1e3).round(1).tolist(),
                tip_z_mm=(tips[:, 2]*1e3).round(1).tolist(), bound_by=''.join(bound))
            entry.n_valid = 1
            return entry, Pk, plan, pl
    return None, P, None, pl


def _near_edge_planner(scene):
    """Floor-following controller.Planner at the scene's normal margins (spoon wall_margin above the floor, claw /
    camera claw_margin). With .vertical set, the insertion is a straight-down descent onto the insert-end pose
    (it clears whenever that pose clears: the floor is a height field) instead of a slide along the spoon axis, which
    the near wall blocks when the dish starts right next to it."""
    from .controller import Planner

    class NearEdgePlanner(Planner):
        vertical = False
        above = .03          # extra approach height of the straight-down entry (m)

        def insert_length(self, entry, P):
            return 0. if self.vertical else super().insert_length(entry, P)

        def plan(self, entry, P, approach=.03):
            return super().plan(entry, P, approach + (self.above if self.vertical else 0.))
    return NearEdgePlanner(scene, floor_follow=True)


def describe_near_edge(info):
    ne = info['near_edge']
    r, h, sl = ne['dish_radial_mm'], ne['dish_above_floor_mm'], ne['spoon_low_above_floor_mm']
    return (f"[tilt] near-edge drag: dish centre radial {r[0]:+.0f} -> {r[-1]:+.0f} mm (- = toward the spoon arm), "
            f"lateral {ne['dish_lat_mm'][0]:+.0f} -> {ne['dish_lat_mm'][-1]:+.0f} mm (low point at "
            f"{ne['lat_low']*1e3:+.0f}); dish centre above the floor {h[0]:.0f} -> {h[-1]:.0f} mm "
            f"(min {np.nanmin(h):.0f}), lowest spoon point above the floor {np.nanmin(sl):.0f}.."
            f"{np.nanmax(sl):.0f} mm")


# ------------------------------------------------------------------ diagnostics
def why_blocked(pl, p, u, elev, z_tip):
    """Why a spoon pose (tip at (p, z_tip), axis along u at elev) needs raising: the worst point, what it is over and
    by how much (m) it would have to rise to keep its margin."""
    from .controller import spoon_axes
    a, n, v = spoon_axes(u, elev)
    pts = np.r_[p, z_tip] + pl.under @ np.column_stack([a, v, n]).T
    c = pl.cfg
    margin = np.where(pl.is_claw, c['claw_margin'], c['wall_margin'])
    need = pl.bowl.floor(pts[:, :2]) + margin - pts[:, 2]
    k = int(np.argmax(need))
    tb = pl.bowl
    rho, h = tb.to_bowl(pts[k:k+1]) if hasattr(tb, 'to_bowl') else (np.hypot(*(pts[k, :2] - tb.center[:2])), 0.)
    rho = float(np.atleast_1d(rho)[0])
    what = 'claw/camera' if pl.is_claw[k] else 'spoon'
    where = ('the rim' if abs(rho - tb.rim_radius - tb.wall/2) < .012 else
             'the bowl floor/wall' if rho < tb.rim_radius else 'the table / outer wall')
    side = ''
    if hasattr(tb, 'center'):
        d = pts[k, :2] - tb.center[:2]
        side = ' (near side)' if d @ tb.center[:2] < 0 else ' (far side)'
    return float(need[k]), f'{what} {need[k]*1e3:.0f} mm too low over {where}{side}'


def explain_v10(pl, pool, recipe):
    """Short reason why V10 cannot reach the pool (insert-end pose)."""
    pool = np.asarray(pool, float)
    end = pool + recipe['dr']*pool/np.linalg.norm(pool)
    u = end/np.linalg.norm(end)
    elev = floor_slope(pl.bowl, end, u) + np.deg2rad(recipe['d0'])
    from .controller import spoon_axes
    a, n, _ = spoon_axes(u, elev)
    dref = pl.spoon.bowl_center - pl.spoon.tip
    txy = end - (dref[0]*a + dref[2]*n)[:2]
    W = np.column_stack([a, np.cross(n, a), n])
    pts = np.r_[txy, 0.] + pl.under @ W.T
    sp = ~pl.is_claw
    z_want = float((pl.bowl.floor(pts[sp, :2]) - recipe['press'] - pts[sp, 2]).max())   # spoon pressed into the floor
    z_ok = _clampz(pl, txy, -1., a, n)
    lift = z_ok - z_want
    if lift < .002:
        return lift, 'the dish reaches the floor at the pool (the failure is IK reach, not clearance)'
    _, why = why_blocked(pl, txy, u, elev, z_want)
    return lift, f'at the pool the dish is held {lift*1e3:.0f} mm above where it should press; limiting point: {why}'


def nearest_plannable(make_bowl, try_plan, theta, az, bowl_xy, max_tries=10):
    """Search tilts near (theta, az) (base-frame az) for one that plans: smaller tilt at the same azimuth, then other
    azimuths, ordered by the angle between the bowl axes. make_bowl(theta, az) -> TiltedBowl, try_plan(tb) -> bool.
    Returns (theta, az) or None (nothing tilted nearby plans; flat always remains)."""
    cands = [(th, az) for th in np.arange(theta - 5., 1., -5.)] + \
            [(th, az + d) for th in (theta, max(theta - 5., 5.)) for d in (30., -30., 60., -60., 90., -90., 135., -135., 180.)]
    cands.append((0., az))

    def ang(t1, a1):
        n1 = tilt_rotation(t1, a1)[:, 2]
        n0 = tilt_rotation(theta, az)[:, 2]
        return np.degrees(np.arccos(np.clip(n1 @ n0, -1, 1)))
    cands = sorted({(round(float(t), 1), round(float((a + 180) % 360 - 180), 1)) for t, a in cands if t >= 0},
                   key=lambda c: ang(*c))
    for th, a in [c for c in cands if c[0] >= .5][:max_tries]:
        if try_plan(make_bowl(th, a)):
            return th, a
    return None


def synthetic_pool_map(tb, depth=.015, step=.004):
    """A pooled bean layer (level surface `depth` above the lowest inner point) as a DepthMap: what the beans do in
    a tilted bowl, for planning checks without a camera (diagnostics, feasibility maps)."""
    c, R = tb.center, tb.rim_radius + .06
    n = int(np.ceil(2*R/step)) + 1
    origin = c[:2] - R
    gx, gy = np.meshgrid(origin[0] + step*np.arange(n), origin[1] + step*np.arange(n), indexing='ij')
    gz = tb.inner_z(np.column_stack([gx.ravel(), gy.ravel()])).reshape(n, n)
    surf = np.maximum(gz, np.nanmin(tb.Fin) + depth)
    return DepthMap(origin, step, surf, surf - gz)


# ------------------------------------------------------------------ runner glue (scripts/scoop_real.py)
def observe_tilt(pts, base, outer_rh, guess_xy, table_z, rc, override=None, start=None, auto=True, trust_guess=False):
    """3-D rim fit on the RealSense points -> (TiltedBowl or None, fit dict, printable lines). None = treat the
    bowl as flat (fit ok and tilt below rc['tilt_min_deg'], default 2), unless `override` = (theta, rel_az deg) is
    given: then a resting bowl at the fitted (else guessed) rim centre with that tilt."""
    fit = fit_rim_3d(pts, base, guess_xy, table_z + base.height, table_z, rc, start_xy=start)
    c = fit['center']
    lines = [f"[tilt] 3-D rim fit: centre ({c[0]:.3f}, {c[1]:.3f}, {c[2]*1e3:.0f} mm), {fit['n']} rim sectors over "
             f"{fit['arc_deg']:.0f} deg, rms {fit['rms']*1e3:.1f} mm -> "
             + ('ok' if fit['ok'] else 'REJECTED: ' + fit['why'])]
    if fit['ok']:
        lines.append('[tilt] measured: ' + describe_tilt(fit['theta_deg'], fit['az_deg'], c[:2]))
    if override is not None:
        xy = c[:2] if fit['ok'] and not trust_guess else np.asarray(guess_xy, float)   # trust_guess: --no-rim-fit
        if override[1] is None and not fit['ok']:        # the low side was to come from this fit
            lines.append('[tilt] OVERRIDE with the measured low side asked, but the rim fit is rejected: no tilted model')
            return None, fit, lines
        az = fit['az_deg'] if override[1] is None else abs_azimuth(override[1], xy)
        tb = TiltedBowl.resting(base, outer_rh, override[0], az, xy, table_z)
        lines.append('[tilt] OVERRIDE (--bowl-tilt-deg' + (', low side as measured' if override[1] is None else '/--bowl-tilt-az')
                     + '), resting on the table: ' + tb.describe())
        return tb, fit, lines
    if not fit['ok'] or fit['theta_deg'] < rc.get('tilt_min_deg', 2.):
        return None, fit, lines
    if not auto:
        lines.append('[tilt] measured tilt NOT used for planning (flat preset and config tilt_auto false): pass '
                     '--bowl-tilt-deg / --bowl-tilt-az, a tilt preset, or set tilt_auto once the fit is trusted')
        return None, fit, lines
    tb = TiltedBowl.from_rim(base, outer_rh, c, fit['normal'], table_z)
    lines.append(f'[tilt] using the tilted-bowl model: low rim {(tb.rim_min - table_z)*1e3:.0f} mm, high rim '
                 f'{(tb.rim_max - table_z)*1e3:.0f} mm above the table; bowl foot {(tb.lowest_outer - table_z)*1e3:+.0f}'
                 ' mm from the table (about 0 = resting on it)')
    return tb, fit, lines


def _plan_mode(mode, tb, geo, ik, P, preset, cfg, dmap=None, depths=None, aim=None):
    """One planning attempt on bowl tb. Returns (entry, P_used, plan, planner, why)."""
    from .controller import Planner
    scene = scene_like(tb, geo.spoon, geo.cfg)
    if mode == 'tilt_scrape':
        recipe = dict(V10, **preset.get('tilt', {}))
        pl = v10_planner(scene, recipe, preset.get('scoop_overrides'))
        pool = aim if aim is not None else tb.low_point()
        plan, why = plan_tilt_scrape(pl, ik, pool, recipe)
        if plan is None:
            return None, P, None, pl, f'{why}; {explain_v10(pl, pool, recipe)[1]}'
        return entry_entry(plan[3], tb), P, plan, pl, None
    if preset.get('near_edge'):                   # --near-edge: start at the near wall, drag outward along the floor
        stats = {}
        entry, P_used, plan, pl = plan_tilt_near_edge(scene, ik, tb, P, preset['near_edge'], stats)
        if plan is None:
            return None, P, None, pl, (f"near-edge drag: no start between {preset['near_edge']['start']*1e3:+.0f} and "
                                       f"{preset['near_edge'].get('start_max', -.03)*1e3:+.0f} mm plans "
                                       f"(alpha {P.alpha_deg:.0f} deg, sweep {P.sweep_len*1e3:.0f} mm): {stats}")
        return entry, P_used, plan, pl, None
    pl = Planner(scene)
    dmap = dmap if dmap is not None else synthetic_pool_map(tb)
    pool = aim if aim is not None else (bean_pool(dmap, tb) if bean_pool(dmap, tb) is not None else tb.low_point())
    sweeps = [P.sweep_len] + [v for v in (.035, .02) if v < P.sweep_len - 1e-6]
    stats = {}
    entry, P_used, plan = plan_tilt_scoop(pl, ik, dmap, tb, P, cfg['scoop'], pool=pool, depths=depths, sweeps=sweeps,
                                          near_max=None if aim is None else .025, stats=stats)
    if plan is None and aim is not None:          # --aim is a hard choice: no fallback elsewhere in the bowl
        return None, P, None, pl, (f'no scoop plans within 25 mm of the aim ({aim[0]:.3f}, {aim[1]:.3f}); entry strips '
                                   f'(all sweeps/depths tried): {stats}')
    if plan is not None:
        return entry, P_used, plan, pl, None
    # fallback without the torque cap: the V10 path geometry (vertical descent at the pool, floor-following drag) with
    # the dish HOVERING wall_margin above the floor instead of pressing, claw/camera at the normal margins, stiff
    sc = cfg['scoop']
    hover = dict(V10, press=-sc['wall_margin'], margin=sc['claw_margin'], lift_wall=sc['wall_margin'])
    hpl = v10_planner(scene, hover, dict(claw_margin_lift=sc.get('claw_margin_lift', sc['claw_margin'] + .005)))
    hpl.cfg['claw_margin_lift'] = sc.get('claw_margin_lift', sc['claw_margin'] + .005)
    hplan, hwhy = plan_tilt_scrape(hpl, ik, tb.low_point(), hover)
    if hplan is not None:
        hplan[3]['kind'] = 'hover'
        return entry_entry(hplan[3], tb), P, hplan, hpl, None
    # why: the insertion pose at the pool, the deepest it could go
    u = pool/np.linalg.norm(pool)
    z = float(np.nanmax(dmap.lookup(pool[None], 'surface'))) - min(depths or [P.insert_depth])
    tip = pool                                    # tip at the pool, the dish behind it
    _, why = why_blocked(pl, tip, u, -np.deg2rad(P.alpha_deg), z)
    return None, P, None, pl, (f'no insertion clears the bowl at insert {min(depths or [P.insert_depth])*1e3:.0f} mm '
                               f'(alpha {P.alpha_deg:.0f} deg) anywhere the beans are; at the pool: {why}')


def plan_tilted(tb, geo, ik, P, preset, cfg, dmap, depths, diagnose=True, max_tries=8, aim=None):
    """Entry + plan on a tilted bowl for the preset's mode ('tilt_scrape' = the sim's V10 recipe with the torque cap;
    anything else = the plain stiff scoop at the normal margins, entering where the beans pool). On failure: the
    reason and the nearest plannable tilt (same rim centre, resting on the table, synthetic 15 mm pool).
    Returns (entry, P_used, plan, planner, lines)."""
    mode = 'tilt_scrape' if preset.get('mode') == 'tilt_scrape' else 'scoop'
    entry, P_used, plan, pl, why = _plan_mode(mode, tb, geo, ik, P, preset, cfg, dmap, depths,
                                              aim=None if aim is None else np.asarray(aim, float))
    lines = []
    if plan is not None:
        i = plan[3]
        kind = ('V10 scrape' if mode == 'tilt_scrape' else
                'hover scrape (stiff, no torque cap: dish held wall_margin above the floor; the plain scoop did not plan)'
                if i.get('kind') == 'hover' else 'near-edge scoop' if 'near_edge' in i else 'plain scoop')
        lines.append(f"[tilt] {kind}{' (' + ('pull' if i.get('pull') else 'push') + ')' if 'pull' in i else ''}"
                     f" at the pool ({entry.p[0]:.3f}, {entry.p[1]:.3f})"
                     + (f", dish at its floor target on {i['frac_press']*100:.0f}% of the drag" if 'frac_press' in i else ''))
        if 'near_edge' in i:
            lines.append(describe_near_edge(i))
        if tb.theta_deg > 20:
            lines.append('[tilt] WARNING: above ~20 deg the GPU sim had the forearm hit the raised rim (140-470 N at 25-35 deg, '
                         'experiments/tilt_port) although these claw/spoon margins held: only the claw, camera and spoon '
                         'are checked here')
        return entry, P_used, plan, pl, lines
    lines.append(f"[tilt] NOT PLANNABLE ({mode}) at {tb.describe()}: {why}")
    if diagnose:
        th0, az0 = tb.theta_deg, tb.az_deg
        base, outer, tz, xy = tb.base, tb.outer_rh, tb.tz, tb.center[:2]
        mk = lambda th, az: TiltedBowl.resting(base, outer, th, az, xy, tz)
        ok = lambda b: _plan_mode(mode, b, geo, ik, P, preset, cfg, None, depths)[2] is not None
        near = nearest_plannable(mk, ok, th0, az0, xy, max_tries)
        lines.append('[tilt] nearest plannable: ' + (describe_tilt(near[0], near[1], xy) if near else
                                                    f'none within {max_tries} tries (smaller tilts / other sides); '
                                                    'flat always works'))
    return None, P, None, pl, lines
