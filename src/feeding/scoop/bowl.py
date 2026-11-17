"""The scanned bowl as a surface of revolution (bowl frame: origin at rim-top centre, +z up)."""
import json
from dataclasses import dataclass

import numpy as np


@dataclass
class Bowl:
    inner_rh: np.ndarray       # (N, 2) inner profile, r increasing, h <= 0 (rim top at h = 0)
    wall: float                # wall thickness (m)
    height: float              # outside height, table to rim top (m)
    center: np.ndarray         # (3,) world position of the rim-top centre

    @classmethod
    def from_json(cls, path, center_xy, table_z):
        p = json.loads(open(path).read())
        rh = np.array(p['inner_rh'], float)
        rh = rh[np.argsort(rh[:, 0])]
        height = float(p['height_m'])
        return cls(rh, float(p['wall_thickness_m']), height, np.array([*center_xy, table_z+height]))

    @property
    def rim_radius(self):
        return float(self.inner_rh[-1, 0])

    def z_inner(self, rho):
        """World z of the inner surface at radial distance rho from the axis (rim height beyond the rim)."""
        rho = np.asarray(rho, float)
        h = np.interp(rho, self.inner_rh[:, 0], self.inner_rh[:, 1])
        return self.center[2] + h

    def floor(self, xy, inflate=.005):
        """Lowest allowed z for a spoon point above world xy: inner surface inside, rim top over the rim,
        table outside (the outer wall is approximated by the rim top out to rim + wall). The inner surface is
        dilated horizontally by `inflate`, so a vertical margin on top of it is also a margin from the
        near-vertical upper wall (a 4 mm vertical margin there is only ~1 mm from the wall)."""
        xy = np.atleast_2d(xy)
        rho = np.hypot(xy[:, 0]-self.center[0], xy[:, 1]-self.center[1])
        inside = rho < self.rim_radius - inflate
        over_rim = ~inside & (rho <= self.rim_radius+self.wall+inflate)
        z = np.where(inside, self.z_inner(np.minimum(rho+inflate, self.rim_radius)), self.center[2]-self.height)
        return np.where(over_rim, self.center[2], z)

    def wall_radius(self, z):
        """Inner radius of the bowl at world height z (profile inverted on its monotone wall part)."""
        h = z - self.center[2]
        r, hh = self.inner_rh[:, 0], self.inner_rh[:, 1]
        i0 = int(np.argmin(hh))                 # deepest point; the wall rises monotonically beyond it
        hw, rw = np.maximum.accumulate(hh[i0:]), r[i0:]
        out = np.interp(h, hw, rw, left=rw[0], right=rw[-1])
        return float(out) if np.ndim(out) == 0 else out

    def collision_boxes(self, n_azimuth=48, n_segments=18, thickness=.004):
        """Static boxes whose inner faces follow the profile (MuJoCo would fill a concave mesh).
        Returns a flat-bottom cylinder (pos, radius, half-height) and a list of (pos, quat, half_size)."""
        r, h = self.inner_rh[:, 0], self.inner_rh[:, 1]
        bottom = h[r <= .03].mean()
        flat_r = float(r[np.argmax(np.abs(h-bottom) > .0015)])   # where the bottom stops being flat
        # resample the wall part by arc length
        mask = r >= flat_r*.9
        rr, hh = r[mask], h[mask]
        s = np.r_[0, np.cumsum(np.hypot(np.diff(rr), np.diff(hh)))]
        knots = np.linspace(0, s[-1], n_segments+1)
        rk, hk = np.interp(knots, s, rr), np.interp(knots, s, hh)
        boxes = []
        c = self.center
        for i in range(n_segments):
            (r0, h0), (r1, h1) = (rk[i], hk[i]), (rk[i+1], hk[i+1])
            length = np.hypot(r1-r0, h1-h0)
            t = np.array([r1-r0, h1-h0])/length              # tangent in (radial, z)
            nrm = np.array([-t[1], t[0]])                     # points into the bowl (up/inward)
            if nrm[1] < 0:
                nrm = -nrm
            mid = np.array([(r0+r1)/2, (h0+h1)/2]) - nrm*thickness/2
            half_tan = max(mid[0], .005)*np.pi/n_azimuth*1.25
            for j in range(n_azimuth):
                phi = 2*np.pi*j/n_azimuth
                radial = np.array([np.cos(phi), np.sin(phi), 0.])
                tangential = np.array([-np.sin(phi), np.cos(phi), 0.])
                ax = t[0]*radial + np.array([0, 0, t[1]])     # box x along the profile
                az = nrm[0]*radial + np.array([0, 0, nrm[1]])  # box z along the inward normal
                R = np.column_stack([ax, np.cross(az, ax), az])
                pos = c + mid[0]*radial + np.array([0, 0, mid[1]])
                boxes.append((pos, _quat(R), np.array([length/2*1.06, half_tan, thickness/2])))
        disk = (c + np.array([0, 0, bottom-thickness/2]), flat_r*1.02, thickness/2)
        return disk, boxes


def _quat(R):
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return np.array([w, x, y, z])
