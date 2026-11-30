"""Few-bean simulator with a live view (CPU MuJoCo, one process): a handful of beans in the TILTED real bowl, the
side-mounted printed spoon on the spoon arm, the wrist camera. Cheap: n beans = 6 n degrees of freedom.

    MUJOCO_GL=egl python experiments/few_beans/sim.py [--beans 8] [--tilt 20] [--az -60] [--bowl 0.33,-0.04]
        [--port 8770] [--speed 1.0] [--loops 0] [--motion near_edge|none]

Live view: http://127.0.0.1:8770/ on Macchiato (laptop: bash experiments/few_beans/watch.sh). Left: outside view,
right: what the wrist camera sees. Status line: phase, beans on the dish, spoon-bowl force.

The bowl in the physics is the SAME tilted model the planner uses (feeding.scoop.tilt.TiltedBowl.resting: its R, t
are written to the bowl's mocap pose), so floor heights / wall positions from the model are the sim's own.

--motion near_edge is only a PLACEHOLDER to have something moving (the existing floor-following drag from the near
side through the pool). The finesse motion with wrist-camera corrections is to be designed with Rohan; drive the sim
from other code through FewBeanSim (step / render / lip state / beans_on_dish)."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(Path(__file__).resolve().parent)]
import mujoco
from scipy.spatial.transform import Rotation
from feeding.scoop.scene import ScoopScene, load_config
from feeding.scoop.solver import SpoonIK
from feeding.scoop import tilt as tiltmod


SPOON_STL = ROOT/'outputs/spoon/spoon_side_drop10_bend20_neck31.stl'     # Rohan's printed side-mount spoon (mm, spoon frame)


def spoon_mesh(cell_mm=.8):
    """The printed spoon's STL (379k triangles, more than MuJoCo loads) thinned by vertex clustering on a cell_mm
    grid and written in metres. Returns the path (cached). Spoon frame = the sim's spoon body frame."""
    out = ROOT/f'outputs/few_beans/cache/spoon_vis_{cell_mm:g}mm.stl'
    if out.exists() and out.stat().st_mtime > SPOON_STL.stat().st_mtime:
        return out
    raw = SPOON_STL.read_bytes()
    n = int(np.frombuffer(raw, '<u4', 1, 80)[0])
    tri = np.frombuffer(raw, np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]), n, 84)['v'].astype(float)
    key = np.round(tri.reshape(-1, 3)/cell_mm).astype(np.int64)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    cen = np.zeros((len(uniq), 3)); cnt = np.zeros(len(uniq))
    np.add.at(cen, inv.ravel(), tri.reshape(-1, 3)); np.add.at(cnt, inv.ravel(), 1)
    V = cen/cnt[:, None]
    F = inv.reshape(-1, 3)
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    F = F[np.unique(np.sort(F, 1), axis=0, return_index=True)[1]]
    T = V[F]*1e-3
    rec = np.zeros(len(T), np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]))
    nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); rec['n'] = nrm/np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    rec['v'] = T
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(b'few_beans spoon (m), thinned'.ljust(80, b' ') + np.uint32(len(T)).tobytes() + rec.tobytes())
    print(f'[sim] spoon mesh: {n} -> {len(T)} triangles ({out.name})', flush=True)
    return out


class FewBeanSim:
    def __init__(self, n_beans=8, tilt_deg=20., az_rel_deg=-60., bowl_xy=(.33, -.04), seed=0, size=(480, 640), show_collision=False,
                 render=True, spoon_over=None):
        rc = json.loads((ROOT/'config/scoop_real.json').read_text())
        cfg = load_config()
        cfg['bowl_profile'] = rc.get('bowl_profile', cfg['bowl_profile'])       # the real bowl
        cfg['spoon'].update(rc['spoon'])                                        # the printed side-mount spoon
        meta = json.loads(SPOON_STL.with_suffix('.json').read_text())
        cfg['spoon']['neck'] = meta['neck_mm']/1e3                              # the STL's own neck: collision dish = mesh dish
        cfg['spoon'].update(spoon_over or {})                                   # what-if spoons (e.g. a thinner lip)
        cfg['bowl_center_xy'] = [float(v) for v in bowl_xy]
        cfg['scoop'].update(rc.get('scoop_overrides', {}))
        cfg['beans'] = dict(cfg['beans'], settle_seconds=.01)                   # settled here, in the tilted bowl
        self.cfg, self.n, self.seed = cfg, int(n_beans), seed
        sc = ScoopScene(cfg, seed=seed, n_beans=self.n, cache_dir=ROOT/'outputs/few_beans/cache')
        spec = mujoco.MjSpec.from_string(sc.xml)                                # the bowl as a mocap body: it can be posed
        spec.body('bowl').mocap = True
        # the printed spoon's own mesh is what is SEEN (outside and wrist views); contact stays on the planner's
        # dish (a paraboloid of small boxes: a mesh would collide as its convex hull, a lid over the dish)
        spec.add_mesh(name='spoon_vis', file=str(spoon_mesh()))
        vis = spec.body('spoon').add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname='spoon_vis', contype=0, conaffinity=0,
                                          rgba=[.93, .93, .88, 1.], density=0., group=0)
        if not show_collision:
            for g in spec.geoms:
                if g.name.startswith('spoon_'):
                    g.rgba = [0, 0, 0, 0]
        m = spec.compile()
        assert m.nbody == sc.model.nbody and m.nq == sc.model.nq and m.nu == sc.model.nu
        sc.model, sc.data = m, mujoco.MjData(m)
        sc._index()                                                             # geom ids moved (one more spoon geom)
        self.sc, self.m, self.d = sc, sc.model, sc.data
        self.ik = SpoonIK(sc.spoon, cfg['closed_jaw'])
        prof = json.loads((ROOT/cfg['bowl_profile']).read_text())
        self.outer_rh = tiltmod.load_outer(prof)
        self.table_z = cfg['table_top_z']
        self.park = np.array(cfg['park_joints'], float)[:5]
        self.park[4] = -np.pi/2                                                 # side-mount spoon: claw rolled, dish beside it
        self.H, self.W = size
        self.renderer = mujoco.Renderer(self.m, self.H, self.W) if render else None   # None: no GL at all (batch runs)
        self.full_range = self.m.actuator_forcerange.copy()
        self.cam = mujoco.MjvCamera()
        self.wrist_cam = self.m.camera('wrist_cam').id
        self.set_tilt(tilt_deg, az_rel_deg)
        self.reset(seed)

    # ------------------------------------------------------------ bowl + beans
    def set_tilt(self, tilt_deg, az_rel_deg):
        """Bowl tilted by tilt_deg, low side at az_rel_deg from the radial line through the bowl (0 = far side, 180 =
        toward the spoon arm, - = right seen from the spoon arm), resting on the table."""
        xy = np.array(self.cfg['bowl_center_xy'], float)
        self.tb = tiltmod.TiltedBowl.resting(self.sc.bowl, self.outer_rh, float(tilt_deg), tiltmod.abs_azimuth(az_rel_deg, xy),
                                             xy, self.table_z)
        x, y, z, w = Rotation.from_matrix(self.tb.R).as_quat()
        self.d.mocap_pos[0], self.d.mocap_quat[0] = self.tb.t, [w, x, y, z]
        c = self.tb.center
        self.cam.lookat[:] = [.62*c[0], .62*c[1], c[2] - .01]                     # arm on the left, bowl on the right
        self.cam.distance, self.cam.elevation = .62, -36.
        self.cam.azimuth = float(np.degrees(np.arctan2(xy[1], xy[0]))) + 78.      # from the spoon arm's right side

    def reset(self, seed=None, spread=.05, settle_s=1.5, on_frame=None):
        """Arm parked, beans dropped at random over the bowl interior, settled (they roll to the low side)."""
        rng = np.random.default_rng(self.seed if seed is None else seed)
        sc, d, tb = self.sc, self.d, self.tb
        d.qvel[:] = 0
        self.m.actuator_forcerange[:] = self.full_range
        sc.set_arm(self.park)
        k = 0
        while k < self.n:
            r, a = spread*np.sqrt(rng.uniform()), rng.uniform(0, 2*np.pi)
            xy = tb.center[:2] + r*np.array([np.cos(a), np.sin(a)])
            z = float(tb.inner_z(xy)[0])
            if not np.isfinite(z):
                continue
            q = rng.normal(size=4)
            adr = sc.bean_qadr[k]
            d.qpos[adr:adr+3] = [xy[0], xy[1], z + .012 + .004*(k % 3)]
            d.qpos[adr+3:adr+7] = q/np.linalg.norm(q)
            k += 1
        mujoco.mj_forward(self.m, d)
        d.time = 0.
        self.step_for(settle_s, on_frame=on_frame)

    # ------------------------------------------------------------ stepping
    def step_for(self, seconds, q_target=None, on_frame=None, fps=25.):
        """Advance the physics; q_target (5 arm joints, rad) is the position-servo command held meanwhile.
        on_frame(self) is called every 1/fps of SIM time."""
        m, d = self.m, self.d
        if q_target is not None:
            d.ctrl[self.sc.act] = np.r_[np.asarray(q_target, float)[:5], self.cfg['closed_jaw']]
        n = max(int(round(seconds/m.opt.timestep)), 1)
        every = max(int(round(1/(fps*m.opt.timestep))), 1)
        for i in range(n):
            mujoco.mj_step(m, d)
            if on_frame is not None and (int(round(d.time/m.opt.timestep)) % every == 0):
                on_frame(self)

    def play(self, Q, dts, on_frame=None, sub=.02):
        """Follow joint waypoints Q (N, 5) with durations dts (N): the command moves linearly between waypoints."""
        q_prev = self.arm_q()
        for q, dt in zip(np.asarray(Q, float), np.asarray(dts, float)):
            k = max(int(np.ceil(dt/sub)), 1)
            for f in np.linspace(0, 1, k + 1)[1:]:
                self.step_for(dt/k, q_prev + f*(q[:5] - q_prev), on_frame)
            q_prev = q[:5].copy()

    # ------------------------------------------------------------ state
    def arm_q(self):
        return self.d.qpos[self.sc.arm_qadr][:5].copy()

    def spoon_pose(self):
        """Spoon frame in the world, from the simulation state: origin and R (columns: along the neck, lateral, dish normal)."""
        b = self.sc.spoon_body
        return self.d.xpos[b].copy(), self.d.xmat[b].reshape(3, 3).copy()

    def lip(self):
        """Spoon front lip (tip) position, spoon axis (handle -> lip) and dish normal, world (simulation state)."""
        org, R = self.spoon_pose()
        return org + R @ self.sc.spoon.tip, R[:, 0], R[:, 2]

    def fk_lip(self, q5):
        """The same lip from joint angles alone (forward kinematics, no simulation): for planning in joint space."""
        tip, R = self.ik.fk(np.asarray(q5, float)[:5])
        return tip, R[:, 0], R[:, 2]

    def lip_gap(self):
        """Height of the lip above the bowl's inner surface straight below it (m; NaN outside the bowl)."""
        tip = self.lip()[0]
        return float(tip[2] - self.tb.inner_z(tip[:2])[0])

    def beans_on_dish(self, margin=.004):
        """How many beans sit on the dish: inside the dish ellipse (spoon frame) and no more than 2 cm above it."""
        sp = self.sc.spoon
        org, R = self.spoon_pose()
        p = (self.sc.bean_positions() - org) @ R
        a, b = sp.a + margin, sp.b + margin
        inside = ((p[:, 0] - sp.xc)/a)**2 + (p[:, 1]/b)**2 < 1
        return int(np.sum(inside & (p[:, 2] > -sp.s['depth'] - .006) & (p[:, 2] < .02)))

    def forces(self):
        fb, fw, fa = self.sc.contact_forces()
        return dict(spoon_beans=float(fb), spoon_bowl=float(fw), arm_bowl=float(fa))

    # ------------------------------------------------------------ pictures
    def render(self):
        """(outside view, wrist-camera view), RGB uint8."""
        self.renderer.update_scene(self.d, camera=self.cam)
        out = self.renderer.render().copy()
        self.renderer.update_scene(self.d, camera=self.wrist_cam)
        return out, self.renderer.render().copy()

    # ------------------------------------------------------------ placeholder motion (existing planner)
    def plan_near_edge(self, alpha=40., sweep=.07, start=-.055, start_max=-.03, lat=None):
        """The EXISTING floor-following drag from the near side through the pool (tilt.plan_tilted, near-edge).
        Returns (Q, dts, phases) or None with the reason printed."""
        from feeding.scoop.controller import ScoopParams
        P = ScoopParams.from_vector([alpha, .025, sweep, .3, 50.])
        ne = dict(start=start, start_max=start_max, **({} if lat is None else {'lat': lat}))
        entry, P_used, plan, planner, lines = tiltmod.plan_tilted(self.tb, self.sc, self.ik, P, dict(near_edge=ne), self.cfg,
                                                                  None, [P.insert_depth], diagnose=False)
        if plan is None or not plan[5]:
            print('\n'.join(lines), flush=True)
            return None
        wps, phases, dts, info, Q, ok, pe, ae = plan
        return np.asarray(Q), np.asarray(dts)[:len(Q)], list(phases)[:len(Q)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--beans', type=int, default=8)
    ap.add_argument('--tilt', type=float, default=20.)
    ap.add_argument('--az', type=float, default=-60., help='low side, deg from the radial line (0 far, - right)')
    ap.add_argument('--bowl', default='0.33,-0.04', help='rim-centre x,y in the spoon-arm frame (m)')
    ap.add_argument('--port', type=int, default=8770)
    ap.add_argument('--speed', type=float, default=1., help='playback speed against real time (0 = as fast as it runs)')
    ap.add_argument('--loops', type=int, default=0, help='0 = forever')
    ap.add_argument('--motion', default='near_edge', choices=('near_edge', 'none'))
    ap.add_argument('--snapshot', default=str(ROOT/'outputs/few_beans/latest.jpg'))
    a = ap.parse_args()
    from live import LiveStream, side_by_side
    import cv2
    live = LiveStream(a.port)
    t0 = time.time()
    sim = FewBeanSim(a.beans, a.tilt, a.az, [float(v) for v in a.bowl.split(',')])
    print(f'[sim] {a.beans} beans, bowl tilted {a.tilt:.0f} deg (low side {a.az:+.0f} deg from radial), built in '
          f'{time.time() - t0:.1f} s; live on http://127.0.0.1:{a.port}/', flush=True)
    state = dict(phase='', wall=time.time(), sim=0., steps=0, t_wall0=time.time(), t_sim0=0.)

    def frame(s):
        out, wr = s.render()
        f = s.forces()
        gap = s.lip_gap()
        live.status(f"{state['phase']}   beans on the dish: {s.beans_on_dish()} / {s.n}   lip {('%.0f mm above the surface' % (gap*1e3)) if np.isfinite(gap) else 'outside the bowl'}"
                    f"   spoon-bowl {f['spoon_bowl']:.1f} N, spoon-beans {f['spoon_beans']:.2f} N   sim t {s.d.time:.1f} s")
        live.push(side_by_side(out, wr, labels=['outside', 'wrist camera']))
        if a.speed > 0:                                   # pace to (speed x) real time
            ahead = (s.d.time - state['t_sim0'])/a.speed - (time.time() - state['t_wall0'])
            if ahead > 0:
                time.sleep(min(ahead, .2))

    def mark(phase):
        state.update(phase=phase, t_wall0=time.time(), t_sim0=sim.d.time)

    Path(a.snapshot).parent.mkdir(parents=True, exist_ok=True)
    k = 0
    while a.loops == 0 or k < a.loops:
        sim.d.time = 0.
        mark(f'run {k}: beans dropped, settling'); tw = time.time(); ts = 0.
        sim.reset(seed=k, on_frame=frame)
        if k == 0:
            cv2.imwrite(a.snapshot, cv2.cvtColor(side_by_side(*sim.render(), labels=['outside', 'wrist camera']), cv2.COLOR_RGB2BGR))
            print(f'[sim] settle: {sim.d.time - ts:.1f} s of sim in {time.time() - tw:.1f} s of wall time (paced x{a.speed:g})', flush=True)
        if a.motion == 'near_edge':
            plan = sim.plan_near_edge()
            if plan is None:
                mark(f'run {k}: placeholder drag did not plan here'); sim.step_for(2., on_frame=frame)
            else:
                Q, dts, phases = plan
                mark(f'run {k}: at the start'); sim.sc.set_arm(Q[0]); sim.step_for(.6, Q[0], frame)   # placed there (as run_trial does)
                for ph in dict.fromkeys(phases):
                    idx = [i for i, p in enumerate(phases) if p == ph]
                    mark(f'run {k}: {ph} (placeholder near-edge drag)'); sim.play(Q[idx], np.maximum(dts[idx], .02), frame)
                mark(f'run {k}: holding'); sim.step_for(1.5, on_frame=frame)
                print(f'[sim] run {k}: {sim.beans_on_dish()} of {sim.n} beans on the dish', flush=True)
                mark(f'run {k}: done'); sim.step_for(1., on_frame=frame)
        else:
            sim.step_for(3., on_frame=frame)
        k += 1


if __name__ == '__main__':
    main()
