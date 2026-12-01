"""Last few beans: trace the bowl's inside surface in CONTACT, from the near side through the pool into the far wall,
then ladle up the wall. Joint space, forward kinematics only (5 DoF): every control tick is a small SLSQP over the
5 joint angles on FK costs (lip position, spoon pitch, lip edge flush), warm-started from the last command; nothing
is a pose-IK that can "fail", orientation is a soft cost.

What the controller is ALLOWED to know:
  est     a coarse tilted-bowl estimate (the external camera): wrong by centimetres / degrees on purpose (see --err)
  q       measured joint angles (FK of them = where the lip really is)
  wrist   the wrist image: a bean mask (here MuJoCo's segmentation render stands in for SAM) and the lip's fixed pixel
It never reads the true bowl or the bean positions (those are only used to score the run).

How the errors of `est` are absorbed:
  height / tilt   contact. The command is kept `press` below the MEASURED lip (lag between commanded and measured
                  FK lip, joints torque-capped), so the lip rides the real surface wherever it is.
  sideways        wrist pixels, no depth: the lip is on the surface and so are the beans, so "beans left/right of
                  the lip's pixel column" is a sideways error on the surface; servo it to zero.
  along the path  the wall. Forward progress stalls (commanded lip runs ahead of the measured one) = the wall.

    MUJOCO_GL=egl python experiments/few_beans/trace.py --live            # loop episodes on the live stream (8770)
    MUJOCO_GL=egl python experiments/few_beans/trace.py --sweep quick     # batch, table of captured beans
"""
import argparse, itertools, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(Path(__file__).resolve().parent)]
import mujoco
from scipy.optimize import minimize
from sim import FewBeanSim
from feeding.scoop import tilt as tiltmod

A_SCALE = np.radians(2.)          # 2 deg of spoon orientation costs as much as 1 mm of lip position
DEF = dict(alpha=35., press=.003, speed=.03, cap=.3, wrist=True, dt=.02, hover=.06, level=15., climb=.028,
           back=.006, lat_gain=.15, heading='radial', pitch_deg=2., flush_deg=2., roll_cap=1., enter_back=.05, lat_max=.03,
           block=.004, turn=1.2, rise_max=.05, past=.04,
           nreg=.3, up_rate=.05,            # normal regulation gain; fastest the command may back OFF the surface (m/s)
           phi_mode='meas', phi_rate=.5, rise_flat=.02, flat_end=0.,    # travel direction from measured motion, or 'est': bowl shape + slow offset (rad/s); 'fixed' (with turn=0): the landing slope, never turned (Rohan Nov 29: keep it flat, go straight across); 'plane': travel/press/pitch in the estimated bowl-bottom plane, pitch flattens from alpha to flat_end deg over rise_flat m above it
           speed2=None, speed2_at=-.02,     # speed once the lip is within speed2_at (m, along the heading) of the estimated pool
           dither_amp=0., dither_hz=4., dither_s=1.,   # forward-back shake when first blocked
           lift1=.012, lift2=.03, lift_s=2.,  # lift: lift1 m/s for the first 40 % of lift_s s, lift2 after (Rohan Nov 30: faster: shorter lift_s, faster lift1/2)
           wrist_up_rate=30.,               # deg/s, the wrist-up turn after the drag (pitch: the beans fall to the dish centre)
           nose_hold=None, wall_stop=65.,   # ladle: once the dish is nose_hold deg nose-down keep THAT, slide the lip up the wall to wall_stop deg
           hold_s=0.,                       # wait there (beans roll back into the dish) before leaving the wall
           pitch_rate=60., ds_max=.025,
           blade='front', psi_max=50., lat_win=1., fwd_win=.09,
           reland=3, hop=.015, early=.014,
           pumps=0, pump_back=.015, pump_speed=.08, pump_extra=.004,
           tuck_s=0., carry=None, rock=None, rock_s=.7,
           through=False,
           land_alpha=None,                 # land steeper than the trace (deg; None = alpha): the lip meets the bowl first (Rohan, Nov 29)
           desc_fast=.04, desc_slow=.012,   # descent speeds (m/s) well above / within 2 cm of the estimated surface
           move_base=False,                 # contact = lag over the lag measured in the first ticks of the DESCENT (not at rest)
           back_slide=False, back_v=.01, back_max=.09, back_off=.01, back_clear=.02,
           stall_s=None, stall_mm=3., wrist_aim=False, aim_max=.04, slide_back=True, tuck_rise=0., rim_stop=.008, exit_back=0., flatten=0., land_rim=0., land_centre=False, wrist_up=0.,
           ride=False, ride_v=.015, ride_nd=-35., ride_s=8., ride_top=.01, ride_out=.10, ride_react='retreat',   # exit up the wall (Rohan Nov 29), see run()
             # trace: no progress for stall_s s -> the wall; tuck: rise (m/s) instead of pressing   # land near the bowl centre (back_off m past it), slide BACK
                                            # to the near wall until it stalls, trace forward from there (Rohan, Nov 29)
           strip_cap=30.,                   # robot: with _strip_dir (the RealSense bean strip), turn the drag onto it by up to this (deg)
           line_cap=0.,                     # robot, with wrist_aim: drag ALONG the bean line the wrist camera sees, turned off the spoon
                                            # axis by up to line_cap deg, leading with the matching rim point (set_blade), its edge flush
                                            # with the surface (Rohan Nov 29); 0 = straight out along the spoon
           entry_clear=None, corridor=.025) # land on bare bowl: lip this far (m) short of the nearest bean (_beans_xy) in the
                                            # corridor of this half-width along the travel line, then drag along the bowl into them                   # pool on the near side: push it all the way across the floor and ladle at the far wall           # tip-in finish: after the wall, turn the dish to `carry` deg nose-down while still pressed, then lift   # at the wall: back off pump_back and drive in again, `pumps` times              # after touching down: slide test, and up to `reland` hops of `hop` m further in if it does not slide      # 'front' lip straight out; 'auto' / a number (deg): travel turned toward the pool's wall, leading with that part of the rim     # deg/s the pitch target may turn; 'est2': how far the bowl model may slide along the heading


def estimate(sim, tilt, az_rel, err):
    """The bowl as the external camera would report it: true pose + err = (dx, dy [m], dtilt, daz [deg], dz [m])."""
    dx, dy, dt_, da, dz = err
    xy = np.array(sim.cfg['bowl_center_xy'], float)
    return tiltmod.TiltedBowl.resting(sim.sc.bowl, sim.outer_rh, float(tilt + dt_), tiltmod.abs_azimuth(az_rel, xy) + da,
                                      xy + [dx, dy], sim.table_z + dz)


def on_dish(sim):
    """Beans really IN the dish: inside its outline and above its inner surface (a bean under the dish does not count)."""
    sp = sim.sc.spoon
    org, R = sim.spoon_pose()
    q = (sim.sc.bean_positions() - org) @ R
    r2 = ((q[:, 0] - sp.xc)/sp.a)**2 + (q[:, 1]/sp.b)**2
    surf = -sp.d*(1 - np.clip(r2, 0, 1))
    return int(np.sum((r2 < 1.1) & (q[:, 2] > surf + .001) & (q[:, 2] < .02)))


def fates(sim, alive=None):
    """Where the beans are relative to the spoon (truth, for diagnosis): in the dish, under it, ahead of the lip,
    beside the dish, elsewhere."""
    sp = sim.sc.spoon
    org, R = sim.spoon_pose()
    q = (sim.sc.bean_positions() - org) @ R
    if alive is not None:
        q = q[alive]
    r2 = ((q[:, 0] - sp.xc)/sp.a)**2 + (q[:, 1]/sp.b)**2
    surf = -sp.d*(1 - np.clip(r2, 0, 1))
    near = np.abs(q[:, 2]) < .03
    inn = (r2 < 1.1) & (q[:, 2] > surf + .001) & (q[:, 2] < .02)
    und = (r2 < 1.1) & (q[:, 2] <= surf + .001) & (q[:, 2] > -.03)
    ahead = ~inn & ~und & (q[:, 0] > sp.xc + .6*sp.a) & (np.abs(q[:, 1]) < 1.5*sp.b) & near
    side = ~inn & ~und & ~ahead & (np.abs(q[:, 1]) < 3*sp.b) & (np.abs(q[:, 0] - sp.xc) < 1.5*sp.a) & near
    return dict(inn=int(inn.sum()), under=int(und.sum()), ahead=int(ahead.sum()), side=int(side.sum()),
                other=int(len(q) - inn.sum() - und.sum() - ahead.sum() - side.sum()))


class Tracer:
    def __init__(self, sim, est, on_frame=None, say=None, **kw):
        self.sim, self.est, self.o = sim, est, dict(DEF, **kw)
        self.fk = sim.ik.fk
        lo, hi = sim.m.actuator_ctrlrange[sim.sc.act[:5]].T
        self.bounds = list(zip(lo + .02, hi - .02))
        self.on_frame, self.say = on_frame, (say or (lambda s: None))
        self.full = sim.m.actuator_forcerange[sim.sc.act[:5]].copy()
        self.n_s = est.axis/np.linalg.norm(est.axis)                 # the floor's normal, as estimated
        sp = sim.sc.spoon                                            # points of the spoon / claw that must not touch the bowl
        th = np.radians(np.arange(30, 331, 30))                      # dish rim (all but the lip itself) and its underside
        rim = np.column_stack([sp.xc + sp.a*np.cos(th), sp.b*np.sin(th), np.zeros(len(th))])
        und = np.column_stack([sp.xc + .5*sp.a*np.cos(th), .5*sp.b*np.sin(th), np.full(len(th), -.75*sp.d - .003)])
        claw = np.asarray(getattr(sp, 'claw_dense', sp.extra_points), float)   # claw/wrist surfaces <= 6 mm apart: corners ([::3] of them) let the jaws ride on the near rim (sim, Nov 29)
        self.pts_free = np.vstack([claw, np.asarray(sp.keel_points, float), rim, und, [[sp.xc, 0, -sp.d - .003]]])
        back = (th > np.radians(119)) & (th < np.radians(241))       # in contact: the lip half of the dish may touch
        self.pts_touch = np.vstack([claw, rim[back]])
        self.body_pts, self.margin = self.pts_free, .003
        self._claw, self._rim, self._th = claw, rim, th
        # the BLADE: the edge of the dish that leads and rides the surface. Front lip by default; set_blade() for a side.
        self.bpt, self.fs, self.ts, self.side = np.asarray(sp.tip, float), np.array([1., 0, 0]), np.array([0, 1., 0]), 0
        self.dz = 0.                                                 # height of the real surface over the estimate (from contact)
        self.log = []

    def set_blade(self, theta):
        """Lead with the point of the dish rim at angle theta (rad, from the front lip toward the spoon's +y side):
        0 = the front lip, +-90 deg = a long side. forward = the rim's outward normal there, ts = along the rim."""
        sp = self.sim.sc.spoon
        self.side = float(theta)
        self.bpt = np.array([sp.xc + sp.a*np.cos(theta), sp.b*np.sin(theta), 0.])
        f = np.array([np.cos(theta)/sp.a, np.sin(theta)/sp.b, 0.]); self.fs = f/np.linalg.norm(f)
        self.ts = np.array([-self.fs[1], self.fs[0], 0.])
        trail = np.cos(self._th - theta) < -.45                      # the rim opposite the blade must stay off the bowl
        self.pts_touch = np.vstack([self._claw, self._rim[trail]])

    def lead_with(self, psi, T, wv):
        """Travel turned psi (rad) off the spoon's axis toward wv: lead with the rim point whose outward normal is the
        travel direction (on the dish ellipse), so that edge goes into the beans; the flush term keeps it on the surface."""
        if abs(psi) < 1e-6:
            self.set_blade(0.); return
        sp_ = self.sim.sc.spoon
        q_ref = np.r_[np.arctan2(T[1], T[0]), -.4, .8, .8, -np.pi/2]
        sy = 1. if self.fk(q_ref)[1][:2, 1] @ wv > 0 else -1.        # which way the spoon's +y points
        self.set_blade(sy*np.sign(psi)*np.arctan(sp_.b/sp_.a*np.tan(abs(psi))))

    def blade(self, q):
        tip, R = self.fk(q)
        return tip + R @ (self.bpt - self.sim.sc.spoon.tip)

    def blade_gap(self):
        """Truth, for scoring: height of the blade point over the bowl's inner surface."""
        org, R = self.sim.spoon_pose()
        b = org + R @ self.bpt
        return float(b[2] - self.sim.tb.inner_z(b[:2])[0])

    # ------------------------------------------------------------ FK-only pose solve
    def solve(self, p, a_t, q0, seeds=()):
        n_s = self.n_s

        est, tipl, dz, mg = self.est, self.sim.sc.spoon.tip, self.dz, self.margin
        Ap, Af = np.radians(self.o['pitch_deg']), np.radians(self.o['flush_deg'])
        bpt, fs, ts = self.bpt, self.fs, self.ts

        def cost(q):
            tip, R = self.fk(q)
            B = tip + (self.body_pts - tipl) @ R.T
            fl = self.floor(B[:, :2])
            viol = np.clip(np.where(np.isfinite(fl), fl + dz + mg - B[:, 2], 0.), 0., None)
            bp = tip + R @ (bpt - tipl)
            return (np.sum(((bp - p)/1e-3)**2) + 2*(1 - (R @ fs) @ a_t)/Ap**2 + ((R @ ts) @ n_s)**2/Af**2
                    + np.sum((viol/1e-3)**2) + np.sum(((q - q0)/.5)**2) + 4000.*max(0., .5 - R[2, 2])**2)   # dish opens upward
        best = None
        for s in (q0, *seeds):
            r = minimize(cost, s, method='SLSQP', bounds=self.bounds, options=dict(maxiter=60, ftol=1e-5))
            if best is None or r.fun < best.fun:
                best = r
        return best.x, float(best.fun)

    def floor(self, xy):
        """est.floor (surface + 5 mm), NaN for points off its grid."""
        e = self.est; L = e.n*e.CELL - 2*e.CELL
        ins = (xy[:, 0] > e.x0 + e.CELL) & (xy[:, 0] < e.x0 + L) & (xy[:, 1] > e.y0 + e.CELL) & (xy[:, 1] < e.y0 + L)
        out = np.full(len(xy), np.nan)
        if ins.any():
            out[ins] = e.floor(xy[ins])
        return out

    def axis_target(self, u3, alpha_deg):
        """Spoon axis pitched alpha below the surface tangent t (t = u3 made tangent to the estimated floor)."""
        n = self.n_s
        t = u3 - (u3 @ n)*n; t /= np.linalg.norm(t)
        a = np.radians(alpha_deg)
        return np.cos(a)*t - np.sin(a)*n, t

    def cap(self, frac):
        r = self.full.copy()
        r[1:4] *= frac                                             # shoulder lift, elbow, wrist flex: bounded push
        if frac < 1:
            r[4] *= self.o['roll_cap']                               # weak wrist roll: the lip settles flat on the surface
        self.sim.m.actuator_forcerange[self.sim.sc.act[:5]] = r

    # ------------------------------------------------------------ wrist camera: sideways error in pixels
    def wrist_lateral(self):
        """Sideways offset of the beans ahead of the lip, from wrist pixels alone. Returns (metres at the lip's
        depth, + = toward the spoon's lateral axis; number of bean pixels) or (None, 0)."""
        s = self.sim; m, d, r = s.m, s.d, s.renderer
        if r is None:
            return self.wrist_lateral_geom()
        r.update_scene(d, camera=s.wrist_cam)                        # bean mask: beans drawn white, the rest black
        isb = s.sc.geom_is_bean                                      # (MuJoCo's own segmentation render crashes on this scene)
        for i in range(r.scene.ngeom):
            g = r.scene.geoms[i]
            if g.rgba[3] == 0:
                continue
            bean = g.objtype == mujoco.mjtObj.mjOBJ_GEOM and isb[g.objid]
            g.rgba[:] = (1, 1, 1, 1) if bean else (0, 0, 0, 1)
            g.emission, g.specular, g.shininess = (1. if bean else 0.), 0., 0.
        mask = r.render()[..., 0] > 128
        if mask.sum() < 6:
            return None, 0
        H, W = mask.shape
        f = .5*H/np.tan(np.radians(m.cam_fovy[s.wrist_cam])/2)
        cp, cR = d.cam_xpos[s.wrist_cam], d.cam_xmat[s.wrist_cam].reshape(3, 3)

        def pix(P):
            c = (P - cp) @ cR
            return np.array([W/2 + f*c[0]/-c[2], H/2 - f*c[1]/-c[2]])
        tip, ax, _ = s.lip(); lat = s.spoon_pose()[1][:, 1]
        # the lip's pixel and the image directions "ahead" / "sideways": fixed by the rigid camera-spoon mount
        # (on the robot: three constants from the wrist calibration)
        p0 = pix(tip); gf = pix(tip + .02*ax) - p0; gl = pix(tip + .01*lat) - p0
        v, u = np.nonzero(mask)
        rel = np.column_stack([u, v]) - p0
        ahead = rel @ (gf/np.linalg.norm(gf))
        return self._wrist_err(rel, gf, gl, 6)

    def wrist_lateral_geom(self, H=240, W=320):
        """The same quantity without rendering (batch runs): bean centres projected through the wrist camera; a
        bean is hidden when the dish is between it and the camera or it is outside the image."""
        s = self.sim; m, d, sp = s.m, s.d, s.sc.spoon
        f = .5*H/np.tan(np.radians(m.cam_fovy[s.wrist_cam])/2)
        cp, cR = d.cam_xpos[s.wrist_cam], d.cam_xmat[s.wrist_cam].reshape(3, 3)
        B = s.sc.bean_positions()
        c = (B - cp) @ cR
        front = -c[:, 2] > .01
        z = np.where(front, -c[:, 2], 1.)
        px = np.column_stack([W/2 + f*c[:, 0]/z, H/2 - f*c[:, 1]/z])
        vis = front & (px[:, 0] > 0) & (px[:, 0] < W) & (px[:, 1] > 0) & (px[:, 1] < H)
        org, R = s.spoon_pose()
        cs, bs = (cp - org) @ R, (B - org) @ R                       # camera and beans in the spoon frame
        dz = bs[:, 2] - cs[2]
        t = np.where(np.abs(dz) > 1e-9, -cs[2]/np.where(np.abs(dz) > 1e-9, dz, 1.), -1.)   # ray crosses the rim plane at t
        hit = cs + t[:, None]*(bs - cs)
        hid = (t > 0) & (t < 1) & (((hit[:, 0] - sp.xc)/sp.a)**2 + (hit[:, 1]/sp.b)**2 < 1)
        vis &= ~hid
        if vis.sum() < 1:
            return None, 0

        def pix(P):
            c_ = (P - cp) @ cR
            return np.array([W/2 + f*c_[0]/-c_[2], H/2 - f*c_[1]/-c_[2]])
        tip = org + R @ sp.tip
        p0 = pix(tip); gf = pix(tip + .02*R[:, 0]) - p0; gl = pix(tip + .01*R[:, 1]) - p0
        rel = px[vis] - p0
        return self._wrist_err(rel, gf, gl, 1)

    def _wrist_err(self, rel, gf, gl, n_min):
        """From pixels relative to the lip's pixel (rel) and the image directions ahead (gf, per 2 cm) and sideways
        (gl, per 1 cm): where the beans in front of the BLADE sit across the travel direction (metres at the lip's
        depth, along +self.ts). No depth: lip and beans are on the same surface."""
        sp = self.sim.sc.spoon
        ah = rel @ (gf/np.linalg.norm(gf))/(np.linalg.norm(gf)/.02) - (self.bpt[0] - sp.tip[0])   # metres along the spoon, from the blade point
        sd = rel @ (gl/np.linalg.norm(gl))/(np.linalg.norm(gl)/.01) - self.bpt[1]                  # metres toward the spoon's +y
        fwd = ah*self.fs[0] + sd*self.fs[1]; acr = ah*self.ts[0] + sd*self.ts[1]
        keep = (fwd > -.003) & (fwd < self.o['fwd_win']) & (np.abs(acr) < self.o['lat_win'])
        if keep.sum() < n_min:
            return None, int(len(rel))
        return float(np.median(acr[keep])), int(keep.sum())

    # ------------------------------------------------------------ one control tick
    def tick(self, q_cmd):
        s = self.sim
        s.step_for(self.o['dt'], q_cmd, self.on_frame)
        q = s.arm_q()
        return q, self.blade(q), self.blade(q_cmd)

    # ------------------------------------------------------------ the motion
    def run(self):
        s, est, o = self.sim, self.est, self.o
        dt = o['dt']
        res = dict(contact=False, wall=False, captured=0, n=s.n, lat_corr_mm=0., gap_mm=[], why='')
        # --- where to enter and which way to go, from the coarse estimate only
        T = np.asarray(est.low_point() if o.get('_target') is None else o['_target'], float)   # pool (estimated), or a coarse bean-cluster position
        u = T/np.linalg.norm(T)                                      # radially away from the arm: the spoon's own axis
        wv = np.array([-u[1], u[0]]); dC = T - est.center[:2]        # tangential direction; where the pool is in the bowl
        # travel direction: straight out along the spoon (psi = 0, front lip), or turned by psi toward where the pool
        # sits against the wall, leading with the matching part of the dish rim ('auto': as far as psi_max allows)
        psi = 0.
        if o['blade'] == 'auto' and np.linalg.norm(dC) > .008:
            psi = float(np.clip(np.arctan2(dC @ wv, dC @ u), -np.radians(o['psi_max']), np.radians(o['psi_max'])))
        elif isinstance(o['blade'], (int, float)):
            psi = float(np.radians(o['blade']))*(1. if dC @ wv >= 0 else -1.)
        if o.get('_strip_dir') is not None:                         # robot: drag ALONG the measured bean strip (Rohan Nov 30),
            sd = np.asarray(o['_strip_dir'], float)[:2]; sd = sd/np.linalg.norm(sd)*(1. if sd @ u >= 0 else -1.)   # turned at most strip_cap
            psi = float(np.clip(np.arctan2(sd @ wv, sd @ u), -np.radians(o['strip_cap']), np.radians(o['strip_cap'])))
            res['strip_off_deg'] = round(float(np.degrees(np.arctan2(sd @ wv, sd @ u))), 1)
        res['psi_deg'] = float(np.degrees(psi)); side = abs(psi) > np.radians(3.)
        if side:
            self.lead_with(psi, T, wv)
            u = np.cos(psi)*u + np.sin(psi)*wv
        rh = np.asarray(est.inner_rh, float)
        r_floor = rh[rh[:, 1] <= rh[:, 1].min() + .004, 0].max()
        ss = -np.arange(o['enter_back'], .009, -.008)                # behind the pool, as far back as the bowl allows
        Bx = o.get('_beans_xy')
        if o['entry_clear'] is not None and Bx is not None and len(Bx):
            Bx = np.asarray(Bx, float)[:, :2]
            sb, lb = (Bx - T) @ u, (Bx - T) @ np.array([-u[1], u[0]])
            inn = np.abs(lb) < o['corridor']
            if inn.any():                                            # bare bowl just short of the first bean on the line, closest first
                s0 = float(sb[inn].min()) - o['entry_clear']
                ss = s0 - np.arange(0., .03, .004)
                res['entry_beans_mm'] = round(o['entry_clear']*1e3)
        if o['back_slide']:                                          # land on the line from the pile back toward the arm (the drag goes through it)
            C_ = T + ((est.center[:2] - T) @ u)*u if o['land_centre'] else T   # Rohan Nov 29: enter near the CENTRE, on the drag line through the pile
            P = np.array([C_ - ds*u for ds in np.arange(0., .061, .01)])   # goes through it; Nov 29: no sideways steps, a 2 cm one dragged beside the pile)
            P = P[np.argsort(np.hypot(*(P - C_).T))]
            if Bx is not None and len(Bx):                           # bare bowl (SAM beans) first, then the rest: the slide back
                dB = np.min(np.linalg.norm(P[:, None, :] - np.asarray(Bx, float)[None, :, :2], axis=2), axis=1)   # takes it off the pile
                P = np.r_[P[dB > o['back_clear']], P[dB <= o['back_clear']]]
        else:
            P = T + ss[:, None]*u
        z = est.inner_z(P)
        zf, zb = est.inner_z(P + .008*u), est.inner_z(P - .008*u)    # really inside: surface on both sides, below the rim
        ok = np.nonzero(np.isfinite(z) & np.isfinite(zf) & np.isfinite(zb) & ((z < est.rim_min - .008) | o['back_slide']))[0]   # steep bowl: mid-floor is above the low rim
        if o['land_rim'] > 0:                                        # robot: the whole dish inside the rim (Nov 29: landed on the rim + wheel, shoved the bowl)
            d_rim = est.rim_radius - np.linalg.norm(P - est.center[:2], axis=1)
            ok = ok[d_rim[ok] >= o['land_rim']]
        if not len(ok):
            res['why'] = 'no entry on the estimated floor'; return res
        u3 = np.r_[u, 0.]
        zhat = np.array([0., 0., 1.])

        def slope(xy, hi=35., default=0.):                           # the estimated surface's slope along the heading
            zz = est.inner_z(np.array([xy + .006*u, xy - .006*u]))
            return float(np.clip(np.arctan2(zz[0] - zz[1], .012), np.radians(-70.), np.radians(hi))) if np.all(np.isfinite(zz)) else default

        def pitched(ph, alpha=o['alpha']):                           # spoon axis alpha below the travel direction (angle ph)
            t_ = np.cos(ph)*u3 + np.sin(ph)*zhat; n_ = -np.sin(ph)*u3 + np.cos(ph)*zhat
            return np.cos(np.radians(alpha))*t_ - np.sin(np.radians(alpha))*n_
        near = bool((T - est.center[:2]) @ u < -.005)                # pool behind the travel direction: the way in is DOWN the near wall
        res['near_pool'] = near
        # --- hover pose above the entry: FK-only, multistart (stands in for the ReKep transit stage)
        rng = np.random.default_rng(0)
        pan = np.arctan2(T[1], T[0])
        seeds = [np.r_[pan + rng.normal(0, .2), rng.uniform(-1.2, .6), rng.uniform(-.2, 1.5), rng.uniform(-.5, 1.5),
                       -np.pi/2 + rng.normal(0, .3 + abs(psi))] for _ in range(16)]
        best = None
        self.body_pts = self.pts_touch                               # judged on the TOUCH pose: lip on the floor, claw clear of the rim
        for i in ok:
            E, zE = P[i], float(z[i])
            a_t = pitched(slope(E), o['land_alpha'] or o['alpha'])   # pitched to the surface it lands on (floor or wall)
            q_t, c = self.solve(np.r_[E, zE + .001], a_t, seeds[0] if best is None else best[1], seeds[1:] if best is None else seeds[1:5])
            if o.get('_land_ok') is not None:                        # robot: hover and touch pose both clear of the bowl arm
                q_h_, _ = self.solve(np.r_[E, zE + o['hover']], a_t, q_t)
                if not (o['_land_ok'](q_h_) and o['_land_ok'](q_t)):
                    continue
            if best is None or c < best[0]:
                best = (c, q_t, E, zE, a_t)
            if c < 30:                                               # ~ within 2 mm / 6 deg and clear of the bowl
                break
        if best is None:
            res['why'] = 'every entry is blocked (bowl-arm keep-out)'; return res
        c, q_t, E, zE, a_t = best
        res['touch_cost'] = c; res['land_from_centre_mm'] = np.round((E - est.center[:2])*1e3).tolist()
        p_h = np.r_[E, zE + o['hover']]
        q_cmd, c = self.solve(p_h, a_t, q_t)
        tip, R = self.fk(q_cmd)
        res['hover_cost'] = c; res['entry_back_mm'] = float((T - E) @ u*1e3)
        res['hover_err_mm'] = float(np.linalg.norm(self.blade(q_cmd) - p_h)*1e3)
        res['pitch_err_deg'] = float(np.degrees(np.arccos(np.clip((R @ self.fs) @ a_t, -1, 1))))
        if res['hover_err_mm'] > 8:
            res['why'] = 'entry out of reach'; return res
        s.sc.set_arm(q_cmd)                                          # placed there (transit not simulated)
        self.say('hover above the entry')
        self.cap(o['cap'])
        for _ in range(int(.7/dt)):
            q, tm, tc = self.tick(q_cmd)
        e_free = float(tm[2] - tc[2])                                # sag with no contact (torque cap already on)
        res['sag_mm'] = e_free*1e3; res['hover_forces'] = {k: round(v, 2) for k, v in s.forces().items()}
        res['hover_gap_mm'] = self.blade_gap()*1e3
        if o.get('debug'):
            org, Rs = s.spoon_pose(); seen = {}
            for c in s.d.contact[:s.d.ncon]:
                n1, n2 = s.m.geom(c.geom1).name, s.m.geom(c.geom2).name
                b1, b2 = s.m.body(s.m.geom_bodyid[c.geom1]).name, s.m.body(s.m.geom_bodyid[c.geom2]).name
                if 'bean' in b1 or 'bean' in b2:
                    continue
                seen[(b1, n1[:14], b2, n2[:14])] = np.round(((c.pos - org) @ Rs)*1e3).astype(int).tolist()
            print('HOVER CONTACTS (pos in spoon frame, mm):', seen, flush=True)
            print('timing', self.o.get('_t'), flush=True)
        p = tc.copy(); lat = 0.
        # --- sideways aim from the wrist before touching down
        q = q_cmd
        if o['wrist']:
            for _ in range(int(.8/dt)):
                e, npx = self.wrist_lateral()
                if e is not None:                                    # e is along the spoon's own lateral axis (FK)
                    w = self.fk(q)[1] @ self.ts; w = w - (w @ self.n_s)*self.n_s; w /= np.linalg.norm(w)
                    step = float(np.clip(o['lat_gain']*e, -6e-4, 6e-4))
                    if abs(lat + step) < o['lat_max']:
                        lat += step; p = p + step*w
                q_cmd, _ = self.solve(p, a_t, q_cmd)
                q, tm, tc = self.tick(q_cmd)
        if o['wrist_aim']:                                           # robot: wrist-camera bean pile onto the dish (pixels), RealTracer.aim
            p, q_cmd, q, tm, tc = self.aim(p, a_t, q_cmd, u3)
            E = p[:2].copy(); res['aim'] = self.aim_log
            b_ = (self.aim_log or {}).get('beta_deg')
            if o['line_cap'] > 0 and b_ is not None and abs(b_) >= 3. and not side and o.get('_strip_dir') is None:   # the RealSense strip wins over the wrist line   # turn onto the bean line, a bit at a time
                u_r, n_r = u.copy(), 8
                for j in range(1, n_r + 1):
                    ps_ = np.radians(b_)*j/n_r
                    self.lead_with(ps_, T, wv); u = np.cos(ps_)*u_r + np.sin(ps_)*wv; u3 = np.r_[u, 0.]
                    a_t = pitched(slope(E), o['land_alpha'] or o['alpha'])
                    for _ in range(int(.15/dt)):
                        q_cmd, _ = self.solve(p, a_t, q_cmd)
                        q, tm, tc = self.tick(q_cmd)
                tip_, R_ = self.fk(q_cmd)
                res['psi_deg'] = float(b_); res['line_turn'] = dict(blade_deg=round(float(np.degrees(self.side)), 1),
                    pos_err_mm=round(float(np.linalg.norm(self.blade(q_cmd) - p)*1e3), 1),
                    point_err_deg=round(float(np.degrees(np.arccos(np.clip((R_ @ self.fs) @ a_t, -1, 1)))), 1),
                    edge_tilt_deg=round(float(np.degrees(np.arcsin(np.clip(abs((R_ @ self.ts) @ self.n_s), 0, 1)))), 1))
                self.say(f'turned onto the bean line: {b_:+.0f} deg off the spoon axis, blade {np.degrees(self.side):+.0f} deg; {res["line_turn"]}')
            near = res['near_pool'] = False                          # the wrist put the pile ahead: no stop at the model pool's `past` (Nov 29: stopped the drag at 18 mm)
        # --- down until the lip is held up by something (lag of the measured lip over the command)
        self.say('descending to contact')
        self.body_pts, self.margin = self.pts_touch, .003            # the dish is allowed down; the claw still is not
        st = dict(p=p, q_cmd=q_cmd, q=q, tm=tm, tc=tc)

        def step_to(pn):
            st['p'] = pn
            st['q_cmd'], _ = self.solve(pn, a_t, st['q_cmd'])
            st['q'], st['tm'], st['tc'] = self.tick(st['q_cmd'])

        def z_est():                                                 # where the estimate puts the surface under the blade
            ze = est.inner_z(st['tm'][:2])[0]
            return float(ze) if np.isfinite(ze) else zE

        def descend():
            z0 = st['p'][2]; lags = []; e0 = e_free
            while st['p'][2] > z0 - (o['hover'] + .04):
                fast = st['p'][2] > z_est() + .02                    # quick while well above where the surface can be
                step_to(st['p'] - np.array([0, 0, (o['desc_fast'] if fast else o['desc_slow'])*dt]))
                e = st['tm'][2] - st['tc'][2]
                if o['move_base'] and len(lags) < 15:                # free-air lag while moving: the baseline
                    lags.append(e)
                    if len(lags) == 15:
                        e0 = max(e_free, float(np.median(lags[5:])))
                        res['move_base_mm'] = round(e0*1e3, 1)
                    continue
                if e - e0 > (.005 if fast else .002):
                    return True
            return False
        res['contact'] = descend(); res['relands'] = 0
        # is it the floor? Held up well above where the surface should be, or held up but unable to slide (the dish's
        # heel on the near wall, the rim): not the floor. Hop up and further in, come down again.
        while res['contact'] and res['relands'] < o['reland']:
            early = st['tm'][2] - z_est() > o['early']
            if not early:
                start = st['tm'].copy()
                for _ in range(int(.4/dt)):
                    step_to(st['p'] + np.r_[.02*dt*u, 0.])
                if (st['tm'] - start)[:2] @ u > .004:
                    break
            res['relands'] += 1
            for _ in range(int(.5/dt)):
                step_to(st['p'] + np.r_[o['hop']/(.5/dt)*u, .03*dt])
            res['contact'] = descend()
        if res['contact'] and o['back_slide'] and o['slide_back']:                      # slide back along the floor until the near wall stops it
            self.say('sliding back to the near wall')
            t0_ = st['tm'].copy(); res['back_wall'] = False; hist = []
            st['p'] = st['tm'].copy() - np.r_[0., 0., o['press']]   # from where the lip IS (hops leave the command elsewhere)
            win = int(1./dt)
            for k in range(int(o['back_max']/o['back_v']/dt) + int(3./dt)):
                hist.append(float(st['tm'][:2] @ -u))
                pn = st['p'] + np.r_[-o['back_v']*dt*u, 0.]
                pn[2] = st['tm'][2] - o['press']                    # keep pressed onto whatever it is on
                ahead = float((pn[:2] - st['tm'][:2]) @ -u)
                if ahead > .008:                                     # no wind-up: at most 8 mm ahead of the lip
                    pn[:2] = st['tm'][:2] - .008*u
                stall = len(hist) > win and hist[-1] - hist[-1 - win] < o['stall_mm']*1e-3   # under 3 mm in 0.5 s: held
                if o.get('_land_ok') is not None and not o['_land_ok'](self.solve(pn, a_t, st['q_cmd'])[0]):
                    res['back_keepout'] = True; gone = float((t0_ - st['tm'])[:2] @ u); break   # the bowl arm is behind: start here
                step_to(pn)
                gone = float((t0_ - st['tm'])[:2] @ u)
                if stall:
                    res['back_wall'] = True; break
                if gone > o['back_max'] or st['tm'][2] - t0_[2] > .03:   # far enough, or climbing the wall: stop there
                    res['back_wall'] = res['back_wall'] or st['tm'][2] - t0_[2] > .03
                    break
            res['back_mm'] = round(gone*1e3, 1); res['back_rise_mm'] = round(float(st['tm'][2] - t0_[2])*1e3, 1)
            self.say(f"{'stopped at the bowl-arm keep-out' if res.get('back_keepout') else 'near wall ' + ('hit' if res['back_wall'] else 'NOT hit')} after {gone*1e3:.0f} mm back, lip rose {res['back_rise_mm']:.0f} mm")
            E = st['tm'][:2].copy()
        p, q_cmd, q, tm, tc = st['p'], st['q_cmd'], st['q'], st['tm'], st['tc']
        if not res['contact']:
            tipc, Rc = self.fk(q_cmd)
            B = tipc + (self.body_pts - s.sc.spoon.tip) @ Rc.T
            fl = self.floor(B[:, :2]); viol = np.where(np.isfinite(fl), fl + self.margin - B[:, 2], -1)
            k = int(np.argmax(viol))
            res.update(end_cmd_minus_target_mm=float((tipc[2] - p[2])*1e3), end_gap_mm=self.blade_gap()*1e3,
                       end_pitch_deg=float(np.degrees(np.arcsin(-Rc[2, 0]))), worst_pt_mm=np.round(self.body_pts[k]*1e3).tolist(),
                       worst_viol_mm=float(viol[k]*1e3), end_forces={kk: round(v, 2) for kk, v in s.forces().items()},
                       lag_mm=float((tm[2] - tc[2])*1e3))
            self.cap(1.); res['why'] = 'no contact in 60 mm'; return res
        zc = est.inner_z(tm[:2])[0]
        self.dz = float(tm[2] - zc) if np.isfinite(zc) else 0.       # the contact calibrates the estimate's height
        self.margin = -.004                                          # floor() is the surface + 5 mm: keep 1 mm off the real one
        res['contact_z_err_mm'] = self.dz*1e3; res['contact_gap_mm'] = self.blade_gap()*1e3
        res['contact_forces'] = {k: round(v, 2) for k, v in s.forces().items()}
        # --- trace the surface: ONE rule from the floor to the top of the wall. In the vertical plane of the heading,
        # travel direction t (angle phi above horizontal) and normal n. The command leads the measured lip along t
        # and stays `press` under it along n. Blocked ahead (command runs ahead of the lip) -> turn t upward;
        # otherwise phi follows the direction the lip really moved. The spoon keeps a fixed pitch alpha to t, so
        # as the surface curves up into the wall the dish levels by itself; stop when it is lip-up by -level.
        self.say('tracing the surface')
        phi = slope(E)
        res['phi_start_deg'] = float(np.degrees(phi))
        phi0, ref, s_go, z_c, n_block = phi, tm.copy(), 0., float(tm[2]), 0
        res['wall'] = False; peak = 0; corner = []
        n_tick = 0; dphi = 0.; t_dith = -1.; phi_cap = np.radians(o['alpha'] - o['level'] + 25.)
        nd_cmd = (o['land_alpha'] or o['alpha']) - np.degrees(phi); dS = 0.; lost = 0   # from the landing pitch, turned at pitch_rate
        plane = o['phi_mode'] == 'plane'
        if plane:                                                    # Rohan Nov 29: guess the bottom plane (the bowl model's axis), go ACROSS it,
            n_up = self.n_s if self.n_s[2] > 0 else -self.n_s        # lip level on it side to side (the IK's flush term, same normal),
            t_pl = u3 - (u3 @ n_up)*n_up; t_pl /= np.linalg.norm(t_pl)   # pitch measured from the plane, flattening as the lip rises off it
            nd_cmd = float(o['land_alpha'] or o['alpha']); tm_pl = tm.copy()
            res['plane_tilt_deg'] = round(float(np.degrees(np.arccos(n_up[2]))), 1)
        ladle = o['nose_hold'] is not None and (not near or o['through'])
        if ladle:
            phi_cap = np.radians(o['wall_stop'] + 12.)
        v2 = o['speed'] if o['speed2'] is None else o['speed2']
        prog = []
        rp_ = np.asarray(est.rim_pts, float)[:, :2] - est.center[:2]; ra_ = np.arctan2(rp_[:, 1], rp_[:, 0]); rr_ = np.hypot(*rp_.T)

        def rim_r(xy):                                               # horizontal distance inside the rim, along the ray from the centre
            d_ = np.asarray(xy, float) - est.center[:2]
            k_ = int(np.argmin(np.abs(np.angle(np.exp(1j*(ra_ - np.arctan2(d_[1], d_[0])))))))
            return float(rr_[k_] - np.hypot(*d_))
        while s_go < .22 and n_tick < int(9./dt):
            n_tick += 1
            t_h = np.cos(phi)*u3 + np.sin(phi)*zhat; n_h = -np.sin(phi)*u3 + np.cos(phi)*zhat
            if plane:
                t_h, n_h = t_pl, n_up
            L = tc - tm
            ahead, pressed = float(L @ t_h), float(-(L @ n_h)) - e_free*np.cos(phi)
            v = v2 if (tm[:2] - T) @ u > o['speed2_at'] else o['speed']
            if ahead > o['block'] + .5*v*dt:
                n_block += 1
                if t_dith < 0 and o['dither_amp'] > 0:
                    t_dith = 0.
                if o['phi_mode'] == 'est2':                          # the wall is nearer than the model says: slide the model toward us
                    dS = min(dS + max(v, .02)*dt, o['ds_max'])
                    if dS >= o['ds_max']:
                        dphi += o['turn']*dt
                elif o['phi_mode'] == 'est':
                    dphi += o['turn']*dt
                else:
                    phi = min(phi + o['turn']*dt, phi_cap)
            else:
                p += v*dt*t_h; s_go += v*dt
                d = tm - ref
                if np.hypot(d[:2] @ u, d[2]) > .005:                 # the lip really moved 5 mm: that is the surface
                    pm = float(np.arctan2(d[2], d[:2] @ u)); ref = tm.copy()
                    if o['phi_mode'] == 'est':                       # shape from the bowl model, only its offset is learnt (slowly)
                        dphi += float(np.clip(.35*(pm - phi), -o['phi_rate']*.2, o['phi_rate']*.2))
                    elif o['phi_mode'] == 'meas':
                        phi += .35*(pm - phi)
                if o['phi_mode'] == 'est2':                          # no contact where the model says wall: it is further away
                    lost = lost + 1 if pressed < .3*o['press'] else 0
                    if lost > 5:
                        dS = max(dS - v*dt, -o['ds_max'])
            if o['phi_mode'] == 'est':
                phi = min(slope(tm[:2], 80., phi - dphi) + dphi, phi_cap)
            elif o['phi_mode'] == 'est2':
                phi = min(slope(tm[:2] + dS*u, 80., phi - dphi) + dphi, phi_cap)
            p += float(np.clip(o['nreg']*(pressed - o['press']), -1e-3, o['up_rate']*dt))*n_h
            if o['wrist'] and phi < np.radians(35.):
                e, npx = self.wrist_lateral()
                if e is not None:
                    w = self.fk(q)[1] @ self.ts; w = w - (w @ self.n_s)*self.n_s; w /= np.linalg.norm(w)
                    step = float(np.clip(o['lat_gain']*e, -6e-4, 6e-4))
                    if abs(lat + step) < o['lat_max']:
                        lat += step; p = p + step*w
            p_c = p
            if 0 <= t_dith < o['dither_s']:                          # shake along the travel direction
                t_dith += dt; p_c = p + o['dither_amp']*np.sin(2*np.pi*o['dither_hz']*t_dith)*t_h
            a_now = o['alpha']
            if o['flatten'] > 0 and o['land_alpha']:                 # dig in steep (land_alpha), flatten to alpha over the first `flatten` m of drag (Rohan Nov 29)
                a_now = o['alpha'] + (o['land_alpha'] - o['alpha'])*max(0., 1. - s_go/o['flatten'])
            nd_des = a_now - np.degrees(phi)                         # world nose-down of the dish: alpha below the travel direction
            if ladle and not plane:
                nd_des = max(nd_des, o['nose_hold'])                 # ...but no flatter than nose_hold: the lip keeps climbing instead
            if plane:                                                # nose-down from the PLANE: alpha on the floor -> flat_end at rise_flat up
                f_ = float(np.clip((tm - tm_pl) @ n_up/o['rise_flat'], 0., 1.))
                nd_des = a_now*(1. - f_) + o['flat_end']*f_
            nd_cmd += float(np.clip(nd_des - nd_cmd, -o['pitch_rate']*dt, o['pitch_rate']*dt))
            a_k = (np.cos(np.radians(nd_cmd))*t_pl - np.sin(np.radians(nd_cmd))*n_up) if plane else \
                np.cos(np.radians(nd_cmd))*u3 - np.sin(np.radians(nd_cmd))*zhat
            q_cmd, _ = self.solve(p_c, a_k, q_cmd)
            q, tm, tc = self.tick(q_cmd)
            tc = tc - (p_c - p)                                      # lag is judged against the un-shaken command
            g = self.blade_gap()
            if np.isfinite(g) and phi < np.radians(35.):
                res['gap_mm'].append(g*1e3)
                org_, R_ = s.spoon_pose(); sp_ = s.sc.spoon                # truth, for scoring: are both lip corners down?
                cs = [org_ + R_ @ np.array([sp_.xc + sp_.a*np.cos(t_), sp_.b*np.sin(t_), 0.]) for t_ in (np.radians(40), -np.radians(40))]
                gz = [c_[2] - s.tb.inner_z(c_[:2])[0] for c_ in cs]
                if np.all(np.isfinite(gz)):
                    corner.append((gz[0] - gz[1])*1e3)
            peak = max(peak, on_dish(s))
            nose_down = float(np.degrees(np.arcsin(np.clip(-(self.fk(q)[1] @ self.fs)[2], -1, 1))))   # MEASURED dish tip-in angle (FK)
            if ladle:
                if np.degrees(phi) >= o['wall_stop'] and nose_down <= o['nose_hold'] + 6.:
                    res['wall'] = True; break
            elif nose_down <= o['level']:                            # dish really lip-up: the beans are in
                res['wall'] = True; break
            if near and not o['through'] and (tm[:2] - T) @ u > o['past']:   # near pool: through the V and out along the floor
                res['wall'] = True; break
            if tm[2] - z_c > o['rise_max']:
                break
            if o['back_slide'] and rim_r(tm[:2]) < o['rim_stop']:             # within 8 mm of the rim (the low rim is low): stop
                res['wall'] = True; res['at_rim'] = True; self.say('at the rim'); break
            if o['stall_s']:                                         # no progress (lip moved < stall_mm in stall_s): treat as the wall
                prog.append(tm.copy()); w_ = int(o['stall_s']/dt)
                if len(prog) > w_ and np.linalg.norm(prog[-1] - prog[-1 - w_]) < o['stall_mm']*1e-3:
                    res['wall'] = True; res['stalled'] = True; self.say(f'stalled at {s_go*1e3:.0f} mm: no progress in {o["stall_s"]:.1f} s'); break
        tq, Rq = self.fk(q_cmd)
        Bq = tq + (self.body_pts - s.sc.spoon.tip) @ Rq.T
        flq = self.floor(Bq[:, :2]); vq = np.where(np.isfinite(flq), flq + self.dz + self.margin - Bq[:, 2], -1.); kq = int(np.argmax(vq))
        lo_, hi_ = np.array(self.bounds).T
        res['end_diag'] = dict(cmd_pos_err_mm=round(float(np.linalg.norm(tq - p)*1e3), 1),
                               dish_up=round(float(Rq[2, 2]), 2), cmd_nose_down=round(float(np.degrees(np.arcsin(np.clip(-Rq[2, 0], -1, 1)))), 1),
                               target_nose_down=round(float(np.degrees(np.arcsin(np.clip(-a_k[2], -1, 1)))), 1),
                               worst_clear_mm=round(float(vq[kq]*1e3), 1), worst_pt=np.round(self.body_pts[kq]*1e3).tolist(),
                               q_cmd=np.round(q_cmd, 2).tolist(), at_bound=[int(i) for i in np.nonzero((q_cmd < lo_ + .01) | (q_cmd > hi_ - .01))[0]],
                               lag_mm=np.round((tc - tm)*1e3, 1).tolist(), forces={k_: round(v, 1) for k_, v in s.forces().items()})
        res['drag_mm'] = s_go*1e3; res['lat_corr_mm'] = lat*1e3; res['phi_end_deg'] = float(np.degrees(phi))
        res['corner_diff_mm'] = float(np.median(np.abs(corner))) if corner else float('nan')
        res['fate_trace'] = fates(s, self.o.get('_alive')); res['dS_mm'] = dS*1e3
        res['peak_on_dish'] = int(peak); res['at_wall_on_dish'] = on_dish(s); res['nose_down_end_deg'] = nose_down; res['rise_mm'] = float((tm[2] - z_c)*1e3); res['blocked_ticks'] = n_block
        for k_p in range(int(o['pumps'])):                           # pump: back off along the surface and push in again
            for sgn, vv, dist in ((-1., o['speed'], o['pump_back']), (1., o['pump_speed'], o['pump_back'] + o['pump_extra'])):
                for _ in range(int(dist/(vv*dt))):
                    L = tc - tm
                    pressed = float(-(L @ n_h)) - e_free*np.cos(phi)
                    if sgn > 0 and float(L @ t_h) > o['block'] + .5*vv*dt:
                        break
                    p += sgn*vv*dt*t_h + float(np.clip(o['nreg']*(pressed - o['press']), -1e-3, o['up_rate']*dt))*n_h
                    q_cmd, _ = self.solve(p, a_k, q_cmd)
                    q, tm, tc = self.tick(q_cmd)
        res['after_pump_on_dish'] = on_dish(s)
        # still pressed on the wall: rock the dish nose-DOWN (its lip face goes flat on the wall, a bean held in front of
        # the lip tips over it), then lip-UP under the beans (they roll in)
        if o['ride']:                                                # Rohan Nov 29: keep dragging, UP the wall, out over the rim
            # Wherever the trace stopped (wall / stall / rim): rise at ride_v while pressing `press` into the wall along the
            # heading (the lip follows the wall as it flares out), turning the dish lip-up toward ride_nd deg (world
            # nose-down) only as far as the claw, keel and camera housing stay above the bowl model (incl. its rim);
            # ride_top below the rim at this azimuth: stop pressing, 5 mm inward, keep rising to ride_out above the rim.
            self.say('riding up the wall')
            rz_ = np.asarray(est.rim_pts, float)[:, 2]
            head_pts = np.vstack([self._claw, np.asarray(self.sim.sc.spoon.keel_points, float)])

            def clear(qq):                                           # worst (allowed floor - z) of the handle points; <= 0 is clear
                t_, R_ = self.fk(qq); B_ = t_ + (head_pts - self.sim.sc.spoon.tip) @ R_.T
                f_ = self.floor(B_[:, :2])
                return float(np.max(np.where(np.isfinite(f_), f_ + self.dz - B_[:, 2], -1.)))
            p = p.copy(); out_, k_out, t_try = False, 0, 0
            nd_lo, n_st, n_caught, press_r = (nd_cmd if o['ride_nd'] is None else o['ride_nd']), 0, 0, o['press']             # lip-up limit (raised when the arm gets caught)
            res['ride_log'] = rl_ = []
            for k in range(int(o['ride_s']/dt)):
                d_ = tm[:2] - est.center[:2]
                kr = int(np.argmin(np.abs(np.angle(np.exp(1j*(ra_ - np.arctan2(d_[1], d_[0])))))))
                rim_z = float(rz_[kr])
                if not out_ and tm[2] > rim_z - o['ride_top']:
                    out_ = True; self.say('at the rim: rising out'); res['ride_rim_s'] = round(k*dt, 2)
                if out_:
                    if k_out < int(.5/dt):
                        p[:2] -= .005/(.5/dt)*u; k_out += 1
                    if tm[2] > rim_z + .02:
                        self.cap(1.)
                    if tm[2] > rim_z + o['ride_out']:
                        break
                else:
                    pushed = float((tc - tm) @ u3)                   # the command leads the lip into the wall by this much
                    p += float(np.clip(o['nreg']*(press_r - pushed), -1e-3, 1e-3))*u3
                if p[2] - tm[2] < .015:                              # never lead the lip upward by more than 15 mm
                    p[2] += (o['ride_v'] if not out_ else 2*o['ride_v'])*dt
                # caught: the lip stops rising while the command leads it by 12 mm for 0.3 s. Sim: the fixed jaw on the NEAR
                # rim (the lip-up turn swings the handle down; the bowl estimate's rim was 11 mm low there). Turn back 10 deg
                # nose-down (lifts the jaw) and flatten no further.
                n_st = n_st + 1 if p[2] - tm[2] >= .012 else 0
                if n_st >= int(.3/dt) and n_caught < 4:
                    n_caught += 1; n_st = 0; res['ride_caught'] = n_caught
                    if o['ride_react'] == 'pitch':
                        nd_lo = min(nd_cmd + 10., 40.)
                    else:                                            # 'retreat': stop pressing, 4 mm off the wall, flatten no further; then +5 deg
                        press_r = 0.; p[:2] -= .004*u; p[2] = tm[2] + .005
                        nd_lo = nd_cmd if n_caught == 1 else min(nd_cmd + 5., 40.)
                    self.say(f'arm caught: dish back to {nd_lo:.0f} deg nose-down')
                if nd_cmd < nd_lo:
                    nd_cmd = min(nd_lo, nd_cmd + .5*o['pitch_rate']*dt)
                    a_k = np.cos(np.radians(nd_cmd))*u3 - np.sin(np.radians(nd_cmd))*zhat
                    q_cmd, _ = self.solve(p, a_k, q_cmd)
                elif nd_cmd > nd_lo and k >= t_try:                  # try turning further lip-up; keep it only if the handle clears
                    nd_ = max(nd_lo, nd_cmd - .5*o['pitch_rate']*dt)
                    a_ = np.cos(np.radians(nd_))*u3 - np.sin(np.radians(nd_))*zhat
                    q_, _ = self.solve(p, a_, q_cmd)
                    if clear(q_) <= 0.:
                        nd_cmd, q_cmd, a_k = nd_, q_, a_
                    else:
                        t_try = k + 5; q_cmd, _ = self.solve(p, a_k, q_cmd)
                else:
                    q_cmd, _ = self.solve(p, a_k, q_cmd)
                q, tm, tc = self.tick(q_cmd)
                res['ride_arm_bowl_N'] = max(res.get('ride_arm_bowl_N', 0.), round(float(s.forces().get('arm_bowl', 0.)), 1))
                if k % 10 == 0:                                      # every 0.2 s: lip vs rim, upward lead, wall push, pitch, handle clearance
                    rl_.append([round(k*dt, 1), round((tm[2] - rim_z)*1e3), round((p[2] - tm[2])*1e3, 1), round(float((tc - tm) @ u3)*1e3, 1), round(float(nd_cmd)), round(clear(q_cmd)*1e3, 1), round(float(tc[2] - tm[2])*1e3, 1), round(float(np.linalg.norm(self.blade(q_cmd) - p))*1e3, 1)])
            res['ride_forces'] = {k_: round(v_, 2) for k_, v_ in s.forces().items()}
            res['ride_nd_end'] = round(float(nd_cmd), 1); res['ride_top_mm'] = round(float((tm[2] - rim_z)*1e3), 1)
            res['ride_out'] = bool(out_)
            self.say(f'ride done: dish {nd_cmd:.0f} deg nose-down, lip {res["ride_top_mm"]:.0f} mm over the rim')
            self.cap(1.)
            for _ in range(int(.8/dt)):
                self.tick(q_cmd)
            res['captured'] = on_dish(s); res['fate_end'] = fates(s, self.o.get('_alive'))
            g = np.array(res.pop('gap_mm') or [np.nan])
            res['gap_med_mm'], res['gap_max_mm'] = float(np.median(g)), float(np.max(g))
            return res
        if o['wrist_up'] > 0:                                        # Rohan Nov 29: no tuck; turn the WRIST up (the dish swings up about it)
            self.say('wrist up')
            e3 = np.eye(len(q_cmd))[3]
            nd = lambda qq: -(self.fk(qq)[1] @ self.fs)[2]
            sg = 1. if nd(q_cmd + .01*e3) < nd(q_cmd) else -1.
            for _ in range(int(o['wrist_up']/o['wrist_up_rate']/dt)):
                q_cmd = q_cmd + sg*np.radians(o['wrist_up_rate'])*dt*e3
                q, tm, tc = self.tick(q_cmd)
        else:
            self.say('tuck')
        for tgt, secs in (() if o['wrist_up'] > 0 else ((o['rock'], o['rock_s'] if o['rock'] is not None else 0.), (o['carry'], o['tuck_s']))):
            for _ in range(int(secs/dt)):
                L = tc - tm
                pressed = float(-(L @ n_h)) - e_free*np.cos(phi)
                if o['tuck_rise'] > 0:                               # robot: rise off the wall while turning (pressed, the heel hit the bowl)
                    p = p + np.r_[-(1. if o['exit_back'] > 0 else .5)*o['tuck_rise']*dt*u, o['tuck_rise']*dt]
                else:
                    p += float(np.clip(o['nreg']*(pressed - o['press']), -1e-3, o['up_rate']*dt))*n_h
                nd_cmd += float(np.clip(tgt - nd_cmd, -o['pitch_rate']*dt, o['pitch_rate']*dt))
                a_k = np.cos(np.radians(nd_cmd))*u3 - np.sin(np.radians(nd_cmd))*zhat
                q_cmd, _ = self.solve(p, a_k, q_cmd)
                q, tm, tc = self.tick(q_cmd)
            if tgt == o['rock']:
                res['after_rock_on_dish'] = on_dish(s)
        res['after_tuck_on_dish'] = on_dish(s)
        for _ in range(int(o['hold_s']/dt)):                         # stay pressed on the wall: beans above the lip roll into the dish
            q, tm, tc = self.tick(q_cmd)
        res['after_hold_on_dish'] = on_dish(s)
        # --- away from the wall and up, holding the dish as it is
        self.say('lift')
        p = tm.copy()                                                # from where the lip IS (not the pressed-in command): no jolt
        lv = np.radians(((o['nose_hold'] if ladle else o['level']) - 7.) if o['carry'] is None or o['tuck_s'] <= 0 else o['carry'])
        a_k = self.fk(q_cmd)[1] @ self.fs if o['wrist_up'] > 0 else np.cos(lv)*u3 - np.sin(lv)*zhat   # wrist up: lift as the dish is
        t1, t2 = .4*o['lift_s'], .6*o['lift_s']                    # default 0.8 s + 1.2 s
        for k in range(int((t1 + t2)/dt)):                           # straight up first (slowly), back only once clear
            if k == int(t1/dt):
                self.cap(1.)                                         # full torque only once clear of the bowl
            p[2] += (o['lift1'] if k*dt < t1 else o['lift2'])*dt
            if k*dt < t1 and o['exit_back'] > 0:              # robot: away from the wall WHILE rising (straight up hooked the far rim, Nov 29)
                p[:2] -= o['exit_back']/(t1/dt)*u
            if k*dt >= t1:
                p[:2] -= o['back']/(t2/dt)*u
            q_cmd, _ = self.solve(p, a_k, q_cmd)
            q, tm, tc = self.tick(q_cmd)
        self.cap(1.)
        for _ in range(int(.4*o['lift_s']/dt)):                     # settle (0.8 s by default)
            self.tick(q_cmd)
        res['captured'] = on_dish(s); res['fate_end'] = fates(s, self.o.get('_alive'))
        g = np.array(res.pop('gap_mm') or [np.nan])
        res['gap_med_mm'], res['gap_max_mm'] = float(np.median(g)), float(np.max(g))
        return res


def ramp_tilt(sim, az, th1, on_frame=None):
    """Tilt the bowl from where it is to th1 deg (0.4 deg steps, physics running): what the bowl arm does."""
    from scipy.spatial.transform import Rotation, Slerp
    R0, t0, th0 = sim.tb.R.copy(), sim.tb.t.copy(), sim.tb.theta_deg
    sim.set_tilt(float(th1), az)                                     # the final pose (and model); ramp the body there
    R1, t1 = sim.tb.R.copy(), sim.tb.t.copy()
    sl = Slerp([0, 1], Rotation.from_matrix([R0, R1]))
    for f in np.linspace(0, 1, int(abs(th1 - th0)/.4) + 2)[1:]:
        x, y, z, w = sl(f).as_quat()
        sim.d.mocap_pos[0], sim.d.mocap_quat[0] = t0 + f*(t1 - t0), [w, x, y, z]
        sim.step_for(.03, on_frame=on_frame)


def shake_tilt(sim, az, th, amp=4., secs=1.5, hz=2.5, on_frame=None):
    """The bowl arm rocks the tilt by +-amp deg around th: beans run together."""
    from scipy.spatial.transform import Rotation, Slerp
    xy0 = np.array(sim.cfg['bowl_center_xy'], float)
    P = []
    for a_ in (th, th + amp, th - amp):
        tb = tiltmod.TiltedBowl.resting(sim.sc.bowl, sim.outer_rh, float(a_), tiltmod.abs_azimuth(az, xy0), xy0, sim.table_z)
        P.append((Rotation.from_matrix(tb.R), tb.t))
    for _ in range(int(round(secs*hz))):
        for i, j, n_ in [(0, 1, 4), (1, 2, 8), (2, 0, 4)]:
            sl = Slerp([0, 1], Rotation.concatenate([P[i][0], P[j][0]]))
            for f in np.linspace(0, 1, n_ + 1)[1:]:
                x, y, z, w = sl(f).as_quat()
                sim.d.mocap_pos[0], sim.d.mocap_quat[0] = P[i][1] + f*(P[j][1] - P[i][1]), [w, x, y, z]
                sim.step_for(1./(hz*16), on_frame=on_frame)


def pool_and_lower(sim, az, tilt, pool=None, jiggle=0., on_frame=None):
    """Tilt to `pool` deg (beans run to the low side), optionally rock, come down to `tilt` for the scoop."""
    if pool and pool > tilt:
        ramp_tilt(sim, az, pool, on_frame); sim.step_for(.6, on_frame=on_frame)
        if jiggle:
            shake_tilt(sim, az, pool, secs=jiggle, on_frame=on_frame); sim.step_for(.3, on_frame=on_frame)
    ramp_tilt(sim, az, tilt, on_frame)
    sim.step_for(1., on_frame=on_frame)


def place_then_tilt(n, tilt, az, seed, size=(480, 640), on_frame=None, on_built=None, pool=None, sim=None, jiggle=0.):
    """Beans dropped in the FLAT bowl, then the bowl is tilted and they pool by themselves. pool (deg): tilt that
    far first (beans run to the low side), then come back down to `tilt` for the scoop."""
    if sim is None:
        sim = FewBeanSim(n, 0., az, seed=seed, size=size)
    else:                                                            # reuse: bowl flat again, arm parked, beans re-dropped
        sim.set_tilt(0., az); sim.reset(seed, on_frame=on_frame)
    if on_built:
        on_built(sim)
    pool_and_lower(sim, az, tilt, pool, jiggle, on_frame)
    return sim


def episode(cfg):
    """One scored run in a fresh simulator (for the batch sweep). cfg: dict(tilt, az, err, seed, beans, opts)."""
    t0 = time.time()
    sim = place_then_tilt(cfg.get('beans', 8), cfg['tilt'], cfg['az'], cfg['seed'], size=(240, 320), pool=cfg.get('pool'))
    t1 = time.time()
    est = estimate(sim, cfg['tilt'], cfg['az'], cfg['err'])
    bp = sim.sc.bean_positions()
    in_bowl = int(np.sum(np.isfinite(sim.tb.inner_z(bp[:, :2])) & (bp[:, 2] < sim.tb.center[2])))
    try:
        r = Tracer(sim, est, **cfg.get('opts', {})).run()
    except Exception as e:                                           # a sweep must not die on one case
        r = dict(captured=0, n=sim.n, why=f'{type(e).__name__}: {e}', contact=False, wall=False)
    return dict(cfg, **r, in_bowl=in_bowl, build_s=round(t1 - t0, 1), run_s=round(time.time() - t1, 1))


def rand_err(rng, xy=.02, ang=5., az=15., z=.008):
    return [float(rng.uniform(-xy, xy)), float(rng.uniform(-xy, xy)), float(rng.uniform(-ang, ang)),
            float(rng.uniform(-az, az)), float(rng.uniform(-z, z))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--live', action='store_true')
    ap.add_argument('--record', default='', help='write the clearing routine to this .mp4 instead of streaming')
    ap.add_argument('--runs', type=int, default=2)
    ap.add_argument('--beans', type=int, default=0, help='0 = random 1..20')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--sweep', default='')
    ap.add_argument('--port', type=int, default=8770)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--speed', type=float, default=1.)
    ap.add_argument('--opts', default='{}', help='JSON overrides of the controller options')
    ap.add_argument('--out', default=str(ROOT/'outputs/few_beans/sweep.jsonl'))
    a = ap.parse_args()
    opts = json.loads(a.opts)
    if a.live or a.record:
        # the whole clearing routine, shown live (MJPEG on --port) or written to a video file (--record PATH --runs N):
        # beans placed flat -> bowl arm tilts to 30 deg and lowers -> scoop -> bowl arm re-pools -> scoop ... until empty
        import cv2
        import night as N
        from live import LiveStream, side_by_side
        live = LiveStream(a.port) if a.live else None
        pol = dict(N.BASE, **N.PSTAR, **opts); pol.pop('repool', None)
        rng = np.random.default_rng(a.seed)
        st = dict(text='', tw=time.time(), ts=0.)
        vw = None; k = 0
        while a.live or k < a.runs:
            tilt, az = float(rng.uniform(8, 14)), float(rng.uniform(-90, 90))
            err = rand_err(rng)
            nb = int(rng.choice([1, 2, 3, 5, 10, 20])) if a.beans <= 0 else a.beans
            sim = FewBeanSim(nb, 0., az, seed=int(rng.integers(1e6)))

            def frame(s_):
                nonlocal vw
                out, wr = s_.render()
                img = side_by_side(out, wr, labels=['outside', 'wrist camera'])
                if live is not None:
                    live.status(st['text']); live.push(img)
                    if a.speed > 0:
                        ahead = (s_.d.time - st['ts'])/a.speed - (time.time() - st['tw'])
                        if ahead > 0:
                            time.sleep(min(ahead, .2))
                else:
                    for j, line in enumerate(st['text'].split('\n')[:2]):
                        cv2.putText(img, line[:118], (10, img.shape[0] - 34 + 22*j), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
                    if vw is None:
                        Path(a.record).parent.mkdir(parents=True, exist_ok=True)
                        vw = cv2.VideoWriter(a.record, cv2.VideoWriter_fourcc(*'mp4v'), 25., (img.shape[1], img.shape[0]))
                    vw.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            head = (f'run {k}: {nb} bean(s), scoop tilt {tilt:.0f} deg, low side {az:+.0f} deg; camera estimate off by {err[0]*1e3:+.0f}, {err[1]*1e3:+.0f} mm, '
                    f'{err[2]:+.0f} deg tilt, {err[3]:+.0f} deg direction, {err[4]*1e3:+.0f} mm height')

            def say(t):
                st.update(text=f'{head}\n{t}', tw=time.time(), ts=sim.d.time)
            say('beans placed flat; the bowl arm tilts to 30 deg and lowers'); pool_and_lower(sim, az, tilt, 30., 0., frame)
            est = estimate(sim, tilt, az, err)
            alive = np.ones(nb, bool); got_all = 0
            for sc_k in range(6):
                bp = sim.sc.bean_positions()
                alive &= np.isfinite(sim.tb.inner_z(bp[:, :2])) & (bp[:, 2] < sim.tb.center[2] + .01)
                if not alive.any():
                    break
                r = Tracer(sim, est, frame, lambda t, c=sc_k: say(f'scoop {c + 1}: {t}   carried so far {got_all} of {nb}'), _alive=alive.copy(), **pol).run()
                got = N.in_dish(sim) & alive; got_all += int(got.sum())
                say(f'scoop {sc_k + 1}: carried {int(got.sum())}   total {got_all} of {nb}'); sim.step_for(.8, on_frame=frame)
                for i in np.nonzero(got)[0]:
                    a_, v_ = sim.sc.bean_qadr[i], sim.sc.bean_dofadr[i]
                    sim.d.qpos[a_:a_+3] = [1.5 + .03*i, 1.5, .05]; sim.d.qvel[v_:v_+6] = 0
                alive &= ~got
                sim.m.actuator_forcerange[:] = sim.full_range
                sim.sc.set_arm(sim.park); sim.step_for(.5, on_frame=frame)
                if alive.any():
                    say(f'bowl arm re-pools ({int(alive.sum())} left)'); pool_and_lower(sim, az, tilt, 30., 0., frame)
            say(f'done: {got_all} of {nb} carried in {sc_k + 1} scoop(s)'); sim.step_for(1.5, on_frame=frame)
            print(json.dumps(dict(k=k, beans=nb, tilt=round(tilt, 1), az=round(az), carried=got_all)), flush=True)
            sim.renderer.close(); k += 1
        if vw is not None:
            vw.release()
        return
    rng = np.random.default_rng(7)
    cases = []
    if a.sweep == 'quick':
        for tilt, az, seed in itertools.product([10, 20, 30], [-60, 0, 60], [0, 1]):
            cases.append(dict(tilt=tilt, az=az, seed=seed, err=rand_err(rng), opts=opts))
    elif a.sweep == 'exact':
        for tilt, az, seed in itertools.product([10, 20, 30], [-60, 0, 60], [0, 1]):
            cases.append(dict(tilt=tilt, az=az, seed=seed, err=[0, 0, 0, 0, 0], opts=opts))
    elif a.sweep == 'full':
        for tilt, az, seed in itertools.product([8, 12, 16, 20, 25, 30], [-90, -60, -30, 0, 30, 60, 90], [0, 1, 2]):
            cases.append(dict(tilt=tilt, az=az, seed=seed, err=rand_err(rng), opts=opts))
    elif a.sweep == 'wide':                                        # every side of the bowl low, 5..20 beans
        for tilt, az, nb in itertools.product([10, 20, 30], [-135, -90, -45, 0, 45, 90, 135, 180], [5, 12, 20]):
            cases.append(dict(tilt=tilt, az=az, seed=len(cases), beans=nb, err=rand_err(rng), opts=opts))
    elif a.sweep == 'far':                                         # low side on the far half only
        for tilt, az, nb in itertools.product([10, 15, 20, 25, 30], [-90, -45, 0, 45, 90], [5, 12, 20]):
            cases.append(dict(tilt=tilt, az=az, seed=len(cases), beans=nb, err=rand_err(rng), opts=opts))
    elif a.sweep == 'pooled':                                      # pool at 30 deg, come down to a low tilt, then trace
        for tilt, az, nb in itertools.product([8, 12], [-135, -90, -45, 0, 45, 90, 135, 180], [5, 10, 20]):
            cases.append(dict(tilt=tilt, az=az, seed=len(cases), beans=nb, pool=30, err=rand_err(rng), opts=opts))
    elif a.sweep == 'near':                                        # low side TOWARD the spoon arm, no lowering
        for tilt, az, nb in itertools.product([20, 30], [180, 135, -135], [5, 10, 20]):
            cases.append(dict(tilt=tilt, az=az, seed=200 + len(cases), beans=nb, err=rand_err(rng), opts=opts))
    elif a.sweep == 'farpool':                                     # low side on the far half, pooled at 30 then 10 deg
        for az, nb in itertools.product([-90, -45, 0, 45, 90], [5, 10, 20]):
            cases.append(dict(tilt=10, az=az, seed=100 + len(cases), beans=nb, pool=30, err=rand_err(rng), opts=opts))
    elif a.sweep == 'tune':                                        # small set, same cases for every option set
        for tilt, az in itertools.product([10, 20, 30], [-90, -45, 0, 45, 90]):
            cases.append(dict(tilt=tilt, az=az, seed=len(cases), beans=10, err=rand_err(rng), opts=opts))
    elif a.sweep == 'mini':                                        # 3 fixed cases for trying ideas quickly
        for k, (tilt, az) in enumerate([(20, 0), (10, 45), (30, -45)]):
            cases.append(dict(tilt=tilt, az=az, seed=k, beans=10, err=[.012, -.01, 3., -8., .005], opts=opts))
    elif a.sweep == 'minipool':                                    # 4 fixed cases, pooled at 30 then lowered to 10
        for k, az in enumerate([0, 45, -45, 90]):
            cases.append(dict(tilt=10, az=az, seed=k, beans=10, pool=30, err=[.012, -.01, 3., -8., .005], opts=opts))
    elif a.sweep == 'one':
        cases.append(dict(tilt=30, az=180, seed=0, beans=10, err=[.012, -.01, 3., -8., .005], opts=opts))
    if isinstance(opts, list):                                       # several option sets on the same cases
        cases = [dict(c, opts=o) for o in opts for c in cases]
    import multiprocessing as mp
    t0 = time.time()
    if len(cases) == 1:
        out = [episode(cases[0])]
    else:
        with mp.get_context('spawn').Pool(a.workers) as pool:
            out = pool.map(episode, cases, chunksize=1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, 'a') as f:
        for r in out:
            f.write(json.dumps(r) + '\n')
    if len(out) == 1:
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in out[0].items()})
    for r in out:
        print(f"tilt {r['tilt']:>2} az {r['az']:>4} beans {r.get('beans', 8):>2} (in bowl {r.get('in_bowl', -1)}) err {np.round(np.array(r['err'])*[1e3, 1e3, 1, 1, 1e3]).astype(int).tolist()}: "
              f"{r['captured']}/{r['n']}  contact {int(r['contact'])} wall {int(r['wall'])} drag {r.get('drag_mm', 0):.0f} mm lat {r.get('lat_corr_mm', 0):+.0f} mm "
              f"gap med {r.get('gap_med_mm', float('nan')):.1f} mm  peak {r.get('peak_on_dish', 0)} at wall {r.get('at_wall_on_dish', 0)} nose-down {r.get('nose_down_end_deg', 0):.0f} phi {r.get('phi_end_deg', 0):.0f} rise {r.get('rise_mm', 0):.0f} mm  {r.get('why', '')}", flush=True)
    if isinstance(opts, list):
        for o in opts:
            sel = [r for r in out if r['opts'] == o]
            c_ = np.array([r['captured'] for r in sel]); n_ = np.array([r.get('in_bowl', r['n']) for r in sel])
            cd_ = np.nanmedian([r.get('corner_diff_mm', np.nan) for r in sel]); gp_ = np.nanmedian([r.get('gap_med_mm', np.nan) for r in sel])
            print(f"   lip corners differ by {cd_:.1f} mm (median), lip gap {gp_:.1f} mm, bad contact {sum(1 for r in sel if not (r.get('gap_med_mm', 99) < 8))}/{len(sel)}")
            print(f"OPTS {json.dumps(o)}: {c_.sum()}/{n_.sum()} beans ({100*c_.sum()/max(n_.sum(), 1):.0f} %), "
                  f"{np.mean(c_ > 0)*100:.0f} % of runs got at least one, per run {c_.tolist()}", flush=True)
    cap = np.array([r['captured'] for r in out]); n = np.array([r['n'] for r in out])
    print(f"TOTAL {cap.sum()}/{n.sum()} beans ({100*cap.sum()/n.sum():.0f} %), {np.mean(cap > 0)*100:.0f} % of runs got at least one, "
          f"{len(out)} runs in {time.time() - t0:.0f} s  opts {opts}", flush=True)


if __name__ == '__main__':
    main()
