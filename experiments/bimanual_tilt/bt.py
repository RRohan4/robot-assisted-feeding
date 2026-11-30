"""Bimanual tilt-then-scoop, experiment 1: scoop a near-empty bowl held at a FIXED tilt (sim only; run on Macchiato
in ~/bimanual_tilt with ~/scoop_sim/.venv-gpu2). No second arm here: the bowl (static in the sim) is rotated about a
hinge on its foot rim (the low side stays on the table), the beans are re-settled in the tilted bowl, then the scooping
arm scoops. Everything is a copy/subclass in this folder; src/feeding/scoop is not touched.

Reused unchanged: ~/thin_layer_fixes/thin.py (torque-cap ctrl kernel, profiles), ~/soft_scrape/soft.py (PressPlanner
floor scrape, ctrl_rows, judge kernel), ~/transic_sim/transic.py (scenes, look pose, wrist render, MOT/DES).
New here:
  * TiltedBowl: planner bowl whose floor() is a 0.5 mm height field of the *tilted* scanned bowl (inner surface, rim
    top, outer wall; dilated 5 mm like Bowl.floor), so clamp_z / insert_length / the floor-following drag / the lift
    all use the tilted floor, wall profile and margins.
  * GPU runs with per-world bowl pose (mujoco_warp batched body_pos/body_quat on the static bowl body).
  * Metrics in the tilted frame: lifted = bean z > highest rim point + 2 cm after the hold; spill = outside the
    tilted bowl's footprint on the table.

  python -u bt.py check                   geometry/consistency checks (CPU)
  python -u bt.py scenes                  near-empty scenes (40/80/150 beans x 3 seeds, scatter, settled flat)
  python -u bt.py settle                  settle every scene in every tilt state (GPU) -> out/settled.npz
  python -u bt.py render                  wrist heightmaps of the settled states (EGL) -> out/fine.npy
  python -u bt.py lib                     scrape plan library: every (tilt state, entry) -> out/lib_scrape.pkl
  python -u bt.py single                  single scoops: scrape/normal x default/pool entry -> out/single.jsonl
  python -u bt.py seq                     emptying sequences -> out/seq.jsonl
  python -u bt.py gpu|gsettle|grender SPEC   internal subprocesses
BT_SMOKE=1 -> tiny counts, outputs in out_smoke/.
"""
import json, os, sys, time, subprocess, pickle
from pathlib import Path
from types import SimpleNamespace
import numpy as np

HOME = Path.home()
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME/'thin_layer_fixes'))
import thin as TH                                        # noqa: E402  (imports soft.py and transic.py)
T, S = TH.T, TH.S
on = T.on
SMOKE = bool(int(os.environ.get('BT_SMOKE', '0')))
OUT = Path(os.environ.get('BT_OUT', HERE/('out_smoke' if SMOKE else 'out')))
OUT.mkdir(parents=True, exist_ok=True)
PY = sys.executable
NPROC = int(os.environ.get('NPROC', 7))
NREND = int(os.environ.get('NREND', 6))
ALPHA0, TIMING, EXTRA = T.MOT[0], T.MOT[2], T.MOT[3]
DALPHA = 4.                       # scrape_transic: the one useful fixed edit is +4-5 deg steeper
PRESS, CAP = .003, .2
SWEEP = .05
RF = .045                         # foot radius: the outer profile is within 0.4 mm of the table out to r = 45 mm
WMAX = 320
NB = 150
THETAS = [0., 5., 10., 15., 20., 25.]
DIRS = dict(away=0., toward=180., sidep=90., sidem=-90.)    # direction of the LOW side in world xy (scooper at origin,
                                                            # bowl at +x: 'away' = low side at the far wall)
CANDS = [(round(float(dx), 4), round(float(dy), 4)) for dx in np.arange(-.06, .0601, .0075) for dy in np.arange(-.06, .0601, .01)]


EXTRA = bool(int(os.environ.get('BT_EXTRA', '0')))
JIG = (float(os.environ.get('JIG_AMP', 2.5)), float(os.environ.get('JIG_HZ', 3.)), float(os.environ.get('JIG_S', 1.)))


def state_list():
    """(key, theta, phi, jiggle). BT_EXTRA=1: the follow-up set (steeper 'away' tilts, and tilt + jiggle settles:
    the bowl oscillates +-JIG_AMP deg about the same hinge at JIG_HZ for JIG_S s before the normal settle)."""
    if os.environ.get('BT_SET') == 'exp7':          # exp 5b: states chosen from the feasibility map (tilt7.py)
        f = Path(os.environ.get('BT_OUT', HERE/'out7'))/'states.json'
        st = [('flat', 0., 0., False)]
        if f.exists():
            st += [(k, float(th), float(ph), False) for k, th, ph in json.loads(f.read_text())]
        return st
    if os.environ.get('BT_SET') == 'exp4':          # exp 4: tilt-adapted scoop search (tilt4.py)
        st = [('flat', 0., 0., False)]
        for d, ths in (('toward', (10., 15., 20., 25.)), ('sidem', (15., 20., 25.)), ('sidep', (15., 20., 25.))):
            for th in ths:
                st += [(f'{d}{th:.0f}', th, DIRS[d], False), (f'{d}J{th:.0f}', th, DIRS[d], True)]
        return st
    if EXTRA:
        st = [('flat', 0., 0., False), ('away15', 15., 0., False), ('away20', 20., 0., False), ('away25', 25., 0., False),
              ('away30', 30., 0., False), ('away35', 35., 0., False)]
        for d in ('away', 'toward', 'sidep'):
            for th in (15., 20.):
                st.append((f'{d}J{th:.0f}', th, DIRS[d], True))
        return st
    st = [('flat', 0., 0., False)]
    for th in THETAS[1:]:
        for d, phi in DIRS.items():
            st.append((f'{d}{th:.0f}', th, phi, False))
    if SMOKE:
        st = [s for s in st if s[0] in ('flat', 'away20', 'toward20')]
    return st


def dir_of(k):
    return k.rstrip('0123456789').rstrip('J')


STATES = state_list()
SKEY = [s[0] for s in STATES]


def mk_scene(n, *a):
    """overnight.make_scene with the bowl at 0.30 m and an optional bean-friction override (env BEAN_FRICTION)."""
    bo = dict(friction=float(os.environ['BEAN_FRICTION'])) if os.environ.get('BEAN_FRICTION') else None
    return on.make_scene(T.DES, .30, n, bo)


def table_z():
    return float(T.geo()['G'].cfg['table_top_z'])


_PROF = {}


def profile():
    if 'p' not in _PROF:
        G = T.geo()['G']
        p = json.loads((on.ROOT/G.cfg['bowl_profile']).read_text())
        o = np.array(p['outer_rh'], float); o = o[np.argsort(o[:, 0])]
        _PROF['p'] = o
    return _PROF['p']


def revolve(rh, c0, dphi_arc=.0003, rmin_n=8):
    """Profile (r, h) points -> world points of the surface of revolution around c0 (rim-top centre)."""
    out = []
    for r, h in rh:
        n = max(rmin_n, int(np.ceil(2*np.pi*r/dphi_arc)))
        ph = np.linspace(0, 2*np.pi, n, endpoint=False)
        out.append(np.column_stack([c0[0] + r*np.cos(ph), c0[1] + r*np.sin(ph), np.full(n, c0[2] + h)]))
    return np.vstack(out)


def resample(rh, ds=.00025):
    s = np.r_[0, np.cumsum(np.hypot(np.diff(rh[:, 0]), np.diff(rh[:, 1])))]
    k = np.linspace(0, s[-1], max(int(s[-1]/ds), 2))
    return np.column_stack([np.interp(k, s, rh[:, 0]), np.interp(k, s, rh[:, 1])])


def tilt_tf(theta, phi):
    """Rigid transform of the tilted bowl: x' = R x + t (world). Rotation by theta about a horizontal hinge on the foot
    rim at the low side (direction phi), then raised so no outer-surface point is below the table."""
    from scipy.spatial.transform import Rotation
    b = T.geo()['bowl']
    tz = table_z()
    d = np.array([np.cos(np.deg2rad(phi)), np.sin(np.deg2rad(phi)), 0.])
    ax = np.cross([0., 0., 1.], d)
    R = Rotation.from_rotvec(ax*np.deg2rad(theta)).as_matrix()
    h = np.r_[b.center[:2] + RF*d[:2], tz]
    P = revolve(profile()[::4], b.center, .002)
    Pz = (P - h) @ R.T + h
    dz = max(0., tz - Pz[:, 2].min())
    t = h + [0, 0, dz] - R @ h
    return R, t


def quat_of(R):
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return np.array([w, x, y, z])


def qmul(a, b):
    w1, x1, y1, z1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    w2, x2, y2, z2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2], -1)


def tilt_pile(pile, R, t):
    """Bowl-relative-xy bean states (parked: z < -1) of the flat bowl -> the same beans rigidly carried by the tilt."""
    c0 = T.geo()['bowl'].center
    p = np.array(pile, np.float64).copy()
    k = p[:, 2] > -1
    w = p[k, :3] + [c0[0], c0[1], 0.]
    w = w @ R.T + t
    p[k, :3] = w - [c0[0], c0[1], 0.]
    p[k, 3:7] = qmul(np.broadcast_to(quat_of(R), (k.sum(), 4)), p[k, 3:7])
    return p


class TiltedBowl:
    """Planner stand-in for feeding.scoop.bowl.Bowl with the bowl rigidly tilted. floor(xy) = lowest allowed z for a
    spoon point (dilated height field of the inner surface + rim top + outer wall; table elsewhere). Under an
    overhanging (tilted-in) wall the field is the rim above it, i.e. that region is treated as solid. center = the
    flat bowl's rim-top centre (only used for the lift's top height and the lift-cut check)."""
    CELL, HALF, INFL = .0005, .145, .005

    def __init__(self, theta, phi):
        from scipy.ndimage import maximum_filter
        b0 = T.geo()['bowl']
        self.b0, self.theta, self.phi = b0, theta, phi
        self.center = b0.center.copy()
        self.rim_radius, self.wall, self.height, self.inner_rh = b0.rim_radius, b0.wall, b0.height, b0.inner_rh
        self.R, self.t = tilt_tf(theta, phi)
        self.tz = table_z()
        c0 = b0.center
        inner = revolve(resample(b0.inner_rh), c0)
        rim = revolve(np.column_stack([np.linspace(b0.rim_radius, b0.rim_radius + b0.wall, 6), np.zeros(6)]), c0)
        outer = revolve(resample(profile()), c0)
        n = int(round(2*self.HALF/self.CELL))
        self.n = n
        self.x0, self.y0 = c0[0] - self.HALF, c0[1] - self.HALF
        Fmax = np.full((n, n), -np.inf)
        Fin = np.full((n, n), np.inf)
        for P, mode in ((inner, 'both'), (rim, 'max'), (outer, 'max')):
            W = P @ self.R.T + self.t
            i = np.floor((W[:, 0] - self.x0)/self.CELL).astype(int); j = np.floor((W[:, 1] - self.y0)/self.CELL).astype(int)
            k = (i >= 0) & (i < n) & (j >= 0) & (j < n)
            np.maximum.at(Fmax, (i[k], j[k]), W[k, 2])
            if mode == 'both':
                np.minimum.at(Fin, (i[k], j[k]), W[k, 2])
        Fmax[~np.isfinite(Fmax)] = self.tz
        rr = int(round(self.INFL/self.CELL))
        yy, xx = np.mgrid[-rr:rr+1, -rr:rr+1]
        self.F = maximum_filter(Fmax, footprint=(xx**2 + yy**2) <= rr*rr, mode='nearest')
        Fin[~np.isfinite(Fin)] = np.nan
        self.Fin = Fin
        ring = revolve(np.array([[b0.rim_radius + b0.wall/2, 0.]]), c0, .001)
        self.rim_pts = ring @ self.R.T + self.t
        self.rim_max = float(self.rim_pts[:, 2].max())
        self.rim_min = float(self.rim_pts[:, 2].min())
        self.floor_c = (np.r_[c0[:2], c0[2] + b0.inner_rh[0, 1]]) @ self.R.T + self.t     # inner bottom centre

    def _interp(self, F, xy):
        xy = np.atleast_2d(np.asarray(xy, float))
        fx = (xy[:, 0] - self.x0)/self.CELL - .5
        fy = (xy[:, 1] - self.y0)/self.CELL - .5
        i0 = np.clip(np.floor(fx).astype(int), 0, self.n - 2); j0 = np.clip(np.floor(fy).astype(int), 0, self.n - 2)
        ax = np.clip(fx - i0, 0, 1); ay = np.clip(fy - j0, 0, 1)
        return ((1-ax)*(1-ay)*F[i0, j0] + ax*(1-ay)*F[i0+1, j0] + (1-ax)*ay*F[i0, j0+1] + ax*ay*F[i0+1, j0+1])

    def floor(self, xy, inflate=.005):
        assert abs(inflate - self.INFL) < 1e-9, 'TiltedBowl.floor is built for the default 5 mm inflate'
        xy = np.atleast_2d(np.asarray(xy, float))
        out = np.full(len(xy), self.tz)
        ins = (np.abs(xy[:, 0] - self.center[0]) < self.HALF - .002) & (np.abs(xy[:, 1] - self.center[1]) < self.HALF - .002)
        out[ins] = self._interp(self.F, xy[ins])
        return out

    def inner_z(self, xy):
        """Lowest inner-surface z at xy (no dilation; NaN outside the inner surface): bean heights are above this."""
        xy = np.atleast_2d(np.asarray(xy, float))
        i = np.floor((xy[:, 0] - self.x0)/self.CELL).astype(int); j = np.floor((xy[:, 1] - self.y0)/self.CELL).astype(int)
        ok = (i >= 0) & (i < self.n) & (j >= 0) & (j < self.n)
        out = np.full(len(xy), np.nan)
        out[ok] = self.Fin[i[ok], j[ok]]
        return out

    def z_inner(self, rho):
        raise NotImplementedError('flat-bowl z_inner used with a tilted bowl')

    def wall_radius(self, z):
        raise NotImplementedError('flat-bowl wall_radius used with a tilted bowl')


_TB = {}


def tbowl(key):
    if key not in _TB:
        s = STATES[SKEY.index(key)] if key in SKEY else None
        th, phi = (s[1], s[2]) if s else tuple(json.loads(key))
        _TB[key] = TiltedBowl(th, phi)
    return _TB[key]


def tf_of(key):
    if key not in SKEY:                            # '[theta, phi]' json key (progressive / perturbed tilts)
        th, phi = json.loads(key)
        return tilt_tf(float(th), float(phi))
    s = STATES[SKEY.index(key)]
    return tilt_tf(s[1], s[2])


# ------------------------------------------------------------------ planning (CPU pool)
def _swap(pl, tb):
    pl.bowl = tb
    pl.scene.bowl = tb
    return pl


def plan_scrape(job):
    """Floor-following scrape (soft.py PressPlanner, press 3 mm, real claw/camera margins 20/25 mm) in the tilted bowl,
    alpha = transic alpha + DALPHA. job: state, entry (dx, dy from the flat bowl centre). -> plan | None"""
    from feeding.scoop.controller import ScoopParams, plan_and_solve
    try:
        tb = tbowl(job['state'])
        pl = _swap(S.press_planner(T.BOWL, PRESS), tb)
        ik = T.geo()['ik']
        p = T.BOWL + np.asarray(job['entry'], float)
        u = p/np.linalg.norm(p)
        al = ALPHA0 + job.get('dalpha', DALPHA)
        e0 = -np.deg2rad(al)
        z_I = pl.clamp_z(p, -1., u, e0) + 1e-5
        surf = z_I + .007                         # only sets the insert speed (soft.py: floor + 7 mm)
        for ds in (0., .003, .006, .009, .012):   # as st.py: a shorter straight insertion into the same insert end
            P = ScoopParams(al, surf - ds - z_I, SWEEP, TIMING, al + EXTRA)
            entry = SimpleNamespace(p=p, u=u, surface_z=surf - ds, score=0., n_valid=0)
            if pl.insert_length(entry, P) is not None:
                break
        else:
            return None
        ik.correction = (0., 0.)
        wps, phases, dts, info, Q, ok, pe, ae = plan_and_solve(pl, ik, entry, P)
        if not ok:
            return None
        dref = pl.spoon.bowl_center - pl.spoon.tip
        dish = [tip + np.column_stack([a, np.cross(n, a), n]) @ dref for (tip, a, n), ph in zip(wps, phases) if ph == 'drag']
        cl = []                      # planned spoon clearance to the (dilated) tilted floor along the drag; -PRESS = full press
        for (tip, a, n), ph in zip(wps, phases):
            if ph == 'drag':
                w = tip + pl.under @ np.column_stack([a, np.cross(n, a), n]).T
                sp_ = w[~pl.is_claw]
                cl.append(float((sp_[:, 2] - tb.floor(sp_[:, :2])).min()))
        return dict(Q=np.asarray(Q), dts=np.asarray(dts), phases=list(phases), dish=np.array(dish),
                    frac_press=float(np.mean(np.array(cl) < -PRESS + .001)), clear_min=min(cl), clear_med=float(np.median(cl)))
    except Exception as e:
        print('plan error', job.get('state'), job.get('entry'), repr(e), flush=True)
        return None


INS = [.025, .022, .019, .016, .013, .010, .007, .004, .001]


def plan_normal(job):
    """The normal scoop (transic base motion: alpha 39.3, sweep 50 mm, timing 0.21, +2.5 deg, real margins 15/20/25 mm,
    stiff) in the tilted bowl: deepest insert (25 .. 1 mm under the believed surface) whose straight insertion clears.
    job: state, entry, surf (believed bean-surface z there). -> plan | None"""
    from feeding.scoop.controller import ScoopParams, plan_and_solve
    try:
        tb = tbowl(job['state'])
        pl, ns = T.make_planner(T.BOWL, 0.)
        pl.bowl = ns.bowl = tb
        ik = T.geo()['ik']
        p = T.BOWL + np.asarray(job['entry'], float)
        u = p/np.linalg.norm(p)
        entry = SimpleNamespace(p=p, u=u, surface_z=float(job['surf']), score=0., n_valid=0)
        tried = 0
        for ins in INS:
            P = ScoopParams(ALPHA0, ins, SWEEP, TIMING, ALPHA0 + EXTRA)
            if pl.insert_length(entry, P) is None:
                continue
            ik.correction = (0., 0.)
            wps, phases, dts, info, Q, ok, pe, ae = plan_and_solve(pl, ik, entry, P)
            tried += 1
            if ok:
                dref = pl.spoon.bowl_center - pl.spoon.tip
                dish = [tip + np.column_stack([a, np.cross(n, a), n]) @ dref for (tip, a, n), ph in zip(wps, phases) if ph == 'drag']
                return dict(Q=np.asarray(Q), dts=np.asarray(dts), phases=list(phases), dish=np.array(dish), ins=ins)
            if tried >= 2:
                break
        return None
    except Exception as e:
        print('normal plan error', job.get('state'), job.get('entry'), repr(e), flush=True)
        return None


_POOL = {}


def pool():
    if 'p' not in _POOL:
        from multiprocessing import get_context
        _POOL['p'] = get_context('fork').Pool(NPROC, initializer=T.geo)
    return _POOL['p']


def pmap(fn, jobs):
    return pool().map(fn, jobs, chunksize=1) if jobs else []


# ------------------------------------------------------------------ GPU
def mocap_scene(sc):
    """Rebuild the scene model with the bowl as a mocap body (the static body's batched body_pos/body_quat is ignored
    by mujoco_warp: its geoms stay where put_data found them). Same body/joint/actuator order otherwise."""
    import mujoco
    sp = mujoco.MjSpec.from_string(sc.xml)
    sp.body('bowl').mocap = True
    m = sp.compile()
    assert m.nbody == sc.model.nbody and m.nq == sc.model.nq and m.nu == sc.model.nu
    sc.model, sc.data = m, mujoco.MjData(m)
    sc.data.qpos[:] = sc.initial_qpos
    mujoco.mj_forward(m, sc.data)
    return sc


def set_bowl_cpu(sc, R, t):
    sc.data.mocap_pos[0] = t
    sc.data.mocap_quat[0] = quat_of(R)


def gpu_data_tilt(m, d0, nw, n_beans, bowl_body, Rs, ts_):
    import inspect
    import mujoco_warp as mjw
    assert m.nmocap == 1 and m.body_mocapid[bowl_body] == 0
    mjm = mjw.put_model(m)
    nc = int(9*n_beans) + 500
    want = dict(nworld=nw, nconmax=nc, njmax=3*nc, naconmax=nc*nw)
    mjd = mjw.put_data(m, d0, **{k: v for k, v in want.items() if k in inspect.signature(mjw.put_data).parameters})
    mjd.mocap_pos.assign(np.asarray(ts_, np.float32)[:, None, :])
    mjd.mocap_quat.assign(np.stack([quat_of(R) for R in Rs]).astype(np.float32)[:, None, :])
    return mjm, mjd


def world_piles(sc, piles):
    pl = np.array(piles, np.float64).copy()
    far = pl[:, :, 2] < -1
    pl[:, :, 0] += np.where(far, 0., sc.bowl.center[0]); pl[:, :, 1] += np.where(far, 0., sc.bowl.center[1])
    return pl


def bowl_metrics(sc, xpos, Rs, ts_):
    """xpos (nw, nb, 3) world -> lifted, spill, out-of-bowl masks in the tilted bowl."""
    b = sc.bowl
    tz = b.center[2] - b.height
    loc = np.einsum('wnk,wkj->wnj', xpos - ts_[:, None, :], Rs)          # R^T (x - t): flat-bowl world frame
    rho = np.hypot(loc[..., 0] - b.center[0], loc[..., 1] - b.center[1])
    rim = []
    for w in range(len(Rs)):
        ring = revolve(np.array([[b.rim_radius + b.wall/2, 0.]]), b.center, .002)
        rim.append((ring @ Rs[w].T + ts_[w])[:, 2].max())
    rim = np.array(rim)
    lifted = xpos[..., 2] > rim[:, None] + .02
    spill = (rho > b.rim_radius + b.wall + .003) & (xpos[..., 2] < tz + .03) & (xpos[..., 2] > tz - .05)
    outb = (rho > b.rim_radius + b.wall) & (xpos[..., 2] > -1)
    return lifted, spill, outb


def gpu(spec_path):
    """Scoop batch: thin.py gpu with a per-world tilted bowl (no tip-deflection bookkeeping)."""
    import mujoco, warp as wp
    import mujoco_warp as mjw
    spec = np.load(spec_path, allow_pickle=True)
    plans, piles, kps, caps = list(spec['plans']), spec['piles'], spec['kp'], spec['cap']
    Rs, ts_ = spec['R'], spec['t']
    n_beans = int(spec['n_beans'])
    nw = len(plans)
    t0 = time.time()
    sc, cfg, _ = mk_scene(n_beans)
    sc = mocap_scene(sc)
    m = sc.model
    dt = m.opt.timestep
    A = sc.act.astype(int)
    kp = m.actuator_gainprm[A, 0].astype(np.float32)
    kv = (-m.actuator_biasprm[A, 2]).astype(np.float32)
    lim = m.actuator_forcerange[A, 1].astype(np.float32)
    jid = [int(np.where(m.jnt_qposadr == a)[0][0]) for a in sc.arm_qadr]
    dadr = np.array([m.jnt_dofadr[j] for j in jid], np.int32)
    hold = float(spec['hold']) if 'hold' in spec.files else cfg['scoop'].get('hold', 2.)
    tr = [(p['rows'], p['ph']) if 'rows' in p else S.ctrl_rows(p, dt, cfg['closed_jaw'], hold) for p in plans]
    Tn = max(len(t[0]) for t in tr)
    traj = np.stack([np.vstack([t[0], np.repeat(t[0][-1:], Tn - len(t[0]), 0)]) for t in tr]).astype(np.float32)
    ph = np.stack([np.r_[t[1], np.full(Tn - len(t[1]), 4)] for t in tr]).astype(np.int32)
    prof = [TH.profiles(ph[w], float(kps[w]), float(caps[w]), dt) for w in range(nw)]
    for w, p in enumerate(plans):                  # precomputed cap profile (exp 4: restored before a flick)
        if 'cp' in p:
            cp = np.ones((Tn, 6)); cp[:len(p['cp'])] = p['cp']
            prof[w] = (np.ones((Tn, 6)), cp)
    Sk = np.stack([p[0] for p in prof]).astype(np.float32)
    Cp = np.stack([p[1] for p in prof]).astype(np.float32)
    gff_wp = wp.array(np.zeros(nw, np.float32), dtype=float)
    q0 = np.tile(sc.data.qpos, (nw, 1))
    blk = on.bean_qpos_block(sc)
    q0[:, blk] = world_piles(sc, piles)
    q0[:, sc.arm_qadr] = traj[:, 0]
    mujoco.mj_forward(m, sc.data)
    mjm, mjd = gpu_data_tilt(m, sc.data, nw, sc.n_beans, sc.bowl_body, Rs, ts_)
    mjd.qpos.assign(q0.astype(np.float32)); mjd.qvel.zero_()
    mjd.ctrl.assign(np.zeros((nw, m.nu), np.float32))
    K, K0, KS = TH.gpu_kernels(), on.gpu_kernels(), S.gpu_kernels()
    gclass = np.zeros(m.ngeom, np.int32)
    gb = m.geom_bodyid
    gclass[(gb != 0)] = 3
    gclass[gb == sc.spoon_body] = 2
    gclass[gb == sc.bowl_body] = 1
    gclass[np.asarray(sc.geom_is_bean, bool)] = 4
    gclass_wp = wp.array(gclass, dtype=int)
    step = wp.zeros(1, dtype=int)
    traj_wp, Sk_wp, Cp_wp = (wp.array(x, dtype=float) for x in (traj, Sk, Cp))
    ph_wp = wp.array(ph, dtype=int)
    act = wp.array(sc.act.astype(np.int32), dtype=int)
    qadr = wp.array(np.asarray(sc.arm_qadr, np.int32), dtype=int)
    dadr_wp = wp.array(dadr, dtype=int)
    kp_wp, kv_wp, lim_wp = wp.array(kp, dtype=float), wp.array(kv, dtype=float), wp.array(lim, dtype=float)
    nac = mjd.contact.geom.shape[0]
    ids = wp.array(np.arange(nac, dtype=np.int32), dtype=int)
    force = wp.zeros(nac, dtype=wp.spatial_vector)
    fsb, fab = wp.zeros(nw, dtype=float), wp.zeros(nw, dtype=float)
    m_scr, m_lift, mab, imp, ema, m_ema = (wp.zeros(nw, dtype=float) for _ in range(6))
    pe_s, tq_s, sat = (wp.zeros((nw, 6), dtype=float) for _ in range(3))
    ema2, pk = wp.zeros(nw, dtype=float), wp.zeros((nw, 5), dtype=float)

    def pre():
        wp.launch(K.set_ctrl, dim=(nw, 6), inputs=[traj_wp, Sk_wp, Cp_wp, step, act, qadr, dadr_wp, mjd.qpos, mjd.qvel,
                                                   kp_wp, kv_wp, lim_wp, mjd.ctrl, ph_wp, pe_s, sat, mjd.qfrc_bias, gff_wp])

    def post():
        mjw.contact_force(mjm, mjd, ids, False, force)
        wp.launch(K0.watch, dim=nac, inputs=[mjd.nacon, mjd.contact.geom, mjd.contact.worldid, force, gclass_wp, fsb, fab])
        wp.launch(K.torque, dim=(nw, 6), inputs=[mjd.actuator_force, act, lim_wp, ph_wp, step, tq_s])
        wp.launch(K.phase_peak, dim=nw, inputs=[fsb, ph_wp, step, dt, ema2, pk])
        wp.launch(KS.judge, dim=nw, inputs=[fsb, fab, ph_wp, step, m_scr, m_lift, mab, imp, dt, ema, m_ema])
        wp.launch(K0.inc, dim=1, inputs=[step])
    rec_w = list(spec['record']) if 'record' in spec.files else []
    frames = []
    pre_fn = pre
    if any('mtraj' in p for p in plans):          # bowl moved by arm 2 during the scoop (exp 5b variants 6-8)
        MT = np.zeros((nw, Tn, 7), np.float32)
        for w, p in enumerate(plans):
            base = np.r_[ts_[w], quat_of(Rs[w])]
            MT[w] = base
            if 'mtraj' in p:
                mt = np.asarray(p['mtraj'], np.float32)[:Tn]
                MT[w, :len(mt)] = mt
                MT[w, len(mt):] = mt[-1]
        mt_wp = wp.array(MT, dtype=float)

        @wp.kernel
        def set_mocap(traj: wp.array3d(dtype=float), step: wp.array(dtype=int), mp: wp.array2d(dtype=wp.vec3),
                      mq: wp.array2d(dtype=wp.quat)):
            w = wp.tid()
            s = wp.min(step[0], traj.shape[1] - 1)
            mp[w, 0] = wp.vec3(traj[w, s, 0], traj[w, s, 1], traj[w, s, 2])
            mq[w, 0] = wp.quat(traj[w, s, 3], traj[w, s, 4], traj[w, s, 5], traj[w, s, 6])

        def pre_fn():
            wp.launch(set_mocap, dim=nw, inputs=[mt_wp, step, mjd.mocap_pos, mjd.mocap_quat])
            pre()
        from scipy.spatial.transform import Rotation as _Rot
        Rs = np.stack([_Rot.from_quat(np.r_[MT[w, -1, 4:7], MT[w, -1, 3]]).as_matrix() for w in range(nw)])
        ts_ = MT[:, -1, :3].astype(np.float64)        # metrics in the final bowl pose
    t = time.time()
    on.run_graph(mjm, mjd, Tn, pre_fn, post, every=int(spec['record_every']) if rec_w else 0,
                 cb=(lambda: frames.append(mjd.qpos.numpy()[rec_w].copy())) if rec_w else None)
    t_gpu = time.time() - t
    if rec_w:
        np.save(str(spec_path) + '.rec.npy', np.stack(frames, 1).astype(np.float32))
    xpos = mjd.xpos.numpy()[:, sc.bean_bodies].astype(np.float64)
    lifted, spill, outb = bowl_metrics(sc, xpos, Rs, ts_)
    g = (lifted*sc.bean_mass).sum(-1)*1e3
    s_ = (spill*sc.bean_mass).sum(-1)*1e3
    qf = mjd.qpos.numpy()
    res = dict(grams=g.round(3).tolist(), spill=s_.round(3).tolist(), n_lift=lifted.sum(1).tolist(),
               f_scrape=m_scr.numpy().round(2).tolist(), f_lift=m_lift.numpy().round(2).tolist(),
               f_ema=m_ema.numpy().round(2).tolist(), f_arm=mab.numpy().round(2).tolist(),
               tq_s=tq_s.numpy().round(3).tolist(), sat=sat.numpy().round(0).tolist(), f_phase=pk.numpy().round(2).tolist(),
               finite=(np.isfinite(xpos).all(axis=(1, 2)) & np.isfinite(qf).all(1)).tolist(), gpu_s=t_gpu,
               total_s=time.time()-t0, sim_s=Tn*dt)
    if 'save_state' in spec.files:
        b = sc.bowl
        st = qf[:, blk].astype(np.float64).copy()
        farf = st[:, :, 2] < -1
        st[:, :, 0] -= np.where(farf, 0., b.center[0]); st[:, :, 1] -= np.where(farf, 0., b.center[1])
        rm = (lifted | spill | outb) & ~farf
        for w in range(nw):
            idx = np.where(rm[w])[0]
            st[w, idx, :3] = np.c_[2. + .03*(idx % 40), .03*(idx // 40), np.full(len(idx), -3.)]
            st[w, idx, 3:7] = [1, 0, 0, 0]
        st[:, :, 3:7] /= np.linalg.norm(st[:, :, 3:7], axis=2, keepdims=True)
        np.save(str(spec_path) + '.state.npy', st)
        res['n_in'] = (st[:, :, 2] > -1).sum(1).tolist()
    print(f'gpu: {nw} worlds, {Tn*dt:.1f} s sim in {t_gpu:.0f} s; grams {g.mean():.2f}', flush=True)
    Path(str(spec_path) + '.res.json').write_text(json.dumps(res))


def gsettle(spec_path):
    """Settle bowl-relative bean states (nw, nb, 7) in per-world tilted bowls, arm parked. Writes states + the
    largest bean speed at the end (in-bowl beans)."""
    import mujoco
    spec = np.load(spec_path)
    init, Rs, ts_, secs = spec['init'], spec['R'], spec['t'], float(spec['seconds'])
    nw, n = init.shape[0], init.shape[1]
    sc, cfg, _ = mk_scene(n)
    sc = mocap_scene(sc)
    m = sc.model
    blk = on.bean_qpos_block(sc)
    q0 = np.tile(sc.data.qpos, (nw, 1))
    q0[:, blk] = world_piles(sc, init)
    park_j = np.array(cfg['park_joints'])
    q0[:, sc.arm_qadr] = np.r_[park_j[:5], cfg['closed_jaw']]
    mujoco.mj_forward(m, sc.data)
    mjm, mjd = gpu_data_tilt(m, sc.data, nw, n, sc.bowl_body, Rs, ts_)
    mjd.qpos.assign(q0.astype(np.float32)); mjd.qvel.zero_()
    ctrl = np.zeros((nw, m.nu), np.float32); ctrl[:, sc.act] = np.r_[park_j[:5], cfg['closed_jaw']]
    mjd.ctrl.assign(ctrl)
    t = time.time()
    if 'mtraj' in spec.files:                     # per-step bowl pose (jiggle), then hold the last pose
        import warp as wp
        mt = wp.array(spec['mtraj'].astype(np.float32), dtype=float)
        stp = wp.zeros(1, dtype=int)
        K0 = on.gpu_kernels()

        @wp.kernel
        def set_mocap(traj: wp.array3d(dtype=float), step: wp.array(dtype=int), mp: wp.array2d(dtype=wp.vec3),
                      mq: wp.array2d(dtype=wp.quat)):
            w = wp.tid()
            s = wp.min(step[0], traj.shape[1] - 1)
            mp[w, 0] = wp.vec3(traj[w, s, 0], traj[w, s, 1], traj[w, s, 2])
            mq[w, 0] = wp.quat(traj[w, s, 3], traj[w, s, 4], traj[w, s, 5], traj[w, s, 6])     # MuJoCo wxyz order
        on.run_graph(mjm, mjd, int(secs/m.opt.timestep) + spec['mtraj'].shape[1],
                     lambda: wp.launch(set_mocap, dim=nw, inputs=[mt, stp, mjd.mocap_pos, mjd.mocap_quat]),
                     lambda: wp.launch(K0.inc, dim=1, inputs=[stp]))
    else:
        on.run_graph(mjm, mjd, int(secs/m.opt.timestep))
    q = mjd.qpos.numpy().astype(np.float64)
    v = mjd.qvel.numpy()
    st = q[:, blk].copy()
    far = st[:, :, 2] < -1
    st[:, :, 0] -= np.where(far, 0., sc.bowl.center[0]); st[:, :, 1] -= np.where(far, 0., sc.bowl.center[1])
    st[:, :, 3:7] /= np.linalg.norm(st[:, :, 3:7], axis=2, keepdims=True)
    xpos = mjd.xpos.numpy()[:, sc.bean_bodies].astype(np.float64)
    _, spill, outb = bowl_metrics(sc, xpos, Rs, ts_)
    sp = np.linalg.norm(v[:, sc.bean_dofadr[:, None] + np.arange(3)], axis=2)
    vmax = np.where(far, 0., sp).max(1)
    rm = (spill | outb) & ~far
    for w in range(nw):                          # beans that left the bowl while settling are removed
        idx = np.where(rm[w])[0]
        st[w, idx, :3] = np.c_[2. + .03*(idx % 40), .03*(idx // 40), np.full(len(idx), -3.)]
        st[w, idx, 3:7] = [1, 0, 0, 0]
    np.save(str(spec_path) + '.out.npy', st)
    np.save(str(spec_path) + '.vmax.npy', np.c_[vmax, rm.sum(1)])
    print(f'settled {nw} worlds in {time.time()-t:.0f} s; vmax median {np.median(vmax):.4f} max {vmax.max():.4f}; '
          f'left bowl {rm.sum()} beans; finite {np.isfinite(st).all()}', flush=True)


def run_sub(cmd, spec, egl=False, timeout=5400):
    env = dict(os.environ, MUJOCO_GL='egl') if egl else os.environ
    p = subprocess.run([PY, '-u', __file__, cmd, str(spec)], timeout=timeout, env=env)
    return p.returncode == 0


def run_gpu(plans, piles, keys, caps, tag, extra=None, keep=False):
    spec = OUT/f'spec_{os.getpid()}_{int(time.time()*1e3) % 10**8}.npz'
    n = len(plans)
    tfs = [tf_of(k) for k in keys]
    np.savez(spec, plans=np.array(plans + [None], dtype=object)[:-1], piles=np.stack(piles).astype(np.float64),
             kp=np.ones(n), cap=np.array(caps, float), n_beans=NB, R=np.stack([a for a, _ in tfs]),
             t=np.stack([b for _, b in tfs]), **(extra or {}))
    rf = Path(str(spec) + '.res.json')
    res = None
    for attempt in range(2):
        rf.unlink(missing_ok=True)
        t = time.time()
        ok = run_sub('gpu', spec)
        res = json.loads(rf.read_text()) if (ok and rf.exists()) else None
        with (OUT/'gpu_batches.jsonl').open('a') as fh:
            fh.write(json.dumps(dict(t=time.strftime('%H:%M:%S'), tag=tag, worlds=n, secs=round(time.time()-t),
                                     ok=res is not None, attempt=attempt)) + '\n')
        if res is not None:
            break
    if not keep:
        spec.unlink(missing_ok=True); rf.unlink(missing_ok=True)
    return res, spec


# ------------------------------------------------------------------ scenes
def cmd_scenes():
    """Near-empty bowls: 40 / 80 / 150 beans scattered uniformly over the floor (transic 'scatter' layout), 3 seeds
    each, settled flat on the GPU (transic settle)."""
    f = OUT/'scenes_ne.npz'
    if f.exists():
        return
    sc, cfg, _ = mk_scene(NB)
    blk = on.bean_qpos_block(sc)
    q_init = sc.data.qpos.copy()
    init, meta = [], []
    for k in (40, 80, 150):
        for s in range(1 if SMOKE else 3):
            rng = np.random.default_rng(7000 + 10*k + s)
            sc.data.qpos[:] = q_init
            T.place(sc, T.layout_xy('scatter', k, rng), rng)
            st = sc.data.qpos[blk].copy()
            st[:k, 0] -= sc.bowl.center[0]; st[:k, 1] -= sc.bowl.center[1]
            init.append(T.park(st, k)); meta.append(dict(kind='ne', n=k, seed=s))
    spec = OUT/'settle_ne.npz'
    np.savez(spec, init=np.stack(init), n_beans=NB, seconds=1.5)
    subprocess.run([PY, '-u', T.__file__, 'settle', str(spec)], check=True)
    piles = np.load(str(spec) + '.out.npy')
    np.savez_compressed(f, piles=piles.astype(np.float32), meta=json.dumps(meta))
    print(f'near-empty scenes: {len(piles)}, beans in bowl {[(p[:, 2] > -1).sum() for p in piles]}', flush=True)


def load_base_scenes():
    """thin 0..15 (transic) + near-empty 40/80/150 x 3 -> list of (name, flat pile)."""
    z = T.load_scenes('thin')
    out = [(f'thin{i}', z['piles'][i].astype(np.float64)) for i in range(2 if SMOKE else 16)]
    ne = np.load(OUT/'scenes_ne.npz')
    meta = json.loads(str(ne['meta']))
    out += [(f"ne{mt['n']}_{mt['seed']}", p.astype(np.float64)) for mt, p in zip(meta, ne['piles'])]
    return out


def jiggle_traj(k):
    """(n, 7) bowl pose per 2 ms step: [t, quat wxyz]; theta + A sin(2 pi f t) about the same hinge for jiggle states,
    constant otherwise. Ends at the nominal pose."""
    _, th, phi, jig = STATES[SKEY.index(k)]
    A, f, T_ = JIG
    n = int(T_/.002)
    tt = np.arange(n)*.002
    ths = th + (A*np.sin(2*np.pi*f*tt) if jig else 0.*tt)
    out = []
    cache = {}
    for x in np.round(ths, 3):
        if x not in cache:
            R, t = tilt_tf(float(x), phi)
            cache[x] = np.r_[t, quat_of(R)]
        out.append(cache[x])
    return np.array(out)


def cmd_settle():
    f = OUT/'settled.npz'
    if f.exists():
        return
    base = load_base_scenes()
    secs = float(os.environ.get('SETTLE_S', 3.0))
    items = [(k, nm, tilt_pile(p, *tf_of(k))) for k in SKEY for nm, p in base]
    st, vm = [], []
    for c in range(0, len(items), WMAX):
        ch = items[c:c+WMAX]
        spec = OUT/f'settle_{c}.npz'
        tfs = [tf_of(k) for k, _, _ in ch]
        extra = {}
        if any(STATES[SKEY.index(k)][3] for k, _, _ in ch):
            extra['mtraj'] = np.stack([jiggle_traj(k) for k, _, _ in ch])
        np.savez(spec, init=np.stack([p for _, _, p in ch]), R=np.stack([a for a, _ in tfs]), t=np.stack([b for _, b in tfs]),
                 seconds=secs, **extra)
        assert run_sub('gsettle', spec)
        st.append(np.load(str(spec) + '.out.npy')); vm.append(np.load(str(spec) + '.vmax.npy'))
        for x in (spec, Path(str(spec) + '.out.npy'), Path(str(spec) + '.vmax.npy')):
            x.unlink(missing_ok=True)
    st, vm = np.concatenate(st), np.concatenate(vm)
    np.savez_compressed(f, piles=st.astype(np.float32), vmax=vm, keys=np.array([k for k, _, _ in items]),
                        names=np.array([nm for _, nm, _ in items]), flat=np.stack([p for _, p in base]).astype(np.float32),
                        base_names=np.array([nm for nm, _ in base]))
    print(f'settled {len(items)} (state, scene) pairs; vmax median {np.median(vm[:, 0]):.4f}, max {vm[:, 0].max():.4f}; '
          f'beans lost {int(vm[:, 1].sum())}', flush=True)
    gap_check(load_settled()[0])


def gap_check(P):
    """Settled beans vs the planner's tilted inner surface: median gap should be ~ a bean radius (3.5-4 mm) in every
    state if the GPU bowl pose matches the planning geometry."""
    c0 = T.geo()['bowl'].center
    out = {}
    for (k, nm), p in P.items():
        q = p[p[:, 2] > -1]
        if len(q):
            out.setdefault(k, []).append(np.nanmedian(q[:, 2] - tbowl(k).inner_z(q[:, :2] + c0[:2])))
    for k, v in out.items():
        print(f'gap check {k}: median bean-to-inner-surface gap {np.median(v)*1e3:.1f} mm', flush=True)
        assert 2e-3 < np.median(v) < 6e-3, f'tilt mismatch in {k}'


def load_settled():
    z = np.load(OUT/'settled.npz')
    keys, names = list(z['keys']), list(z['names'])
    return {(k, nm): z['piles'][i].astype(np.float64) for i, (k, nm) in enumerate(zip(keys, names))}, list(z['base_names'])


# ------------------------------------------------------------------ wrist heightmaps (EGL subprocess)
def _rend_init():
    _C = T._C
    sc, cfg, _ = mk_scene(NB)
    _C['rsc'] = mocap_scene(sc)
    _C['rq'] = np.array(json.loads((T.OUT/'look.json').read_text())['q'])


def _rend_one(a):
    st, R, t = a
    sc = T._C['rsc']
    set_bowl_cpu(sc, R, t)
    cam = sc.model.camera('wrist_cam').id
    return T.render_fine(sc, cam, T._C['rq'], st)


def grender(spec):
    from multiprocessing import get_context
    z = np.load(spec)
    args = list(zip(z['states'], z['R'], z['t']))
    _rend_init()                                 # build once before forking (parallel builds race on the STL cache)
    with get_context('fork').Pool(NREND) as pl:
        fine = pl.map(_rend_one, args, chunksize=4)
    np.save(spec + '.fine.npy', np.stack(fine).astype(np.float32))


def render_states(states, keys, tag):
    spec = OUT/f'rstates_{tag}_{os.getpid()}.npz'
    tfs = [tf_of(k) for k in keys]
    np.savez(spec, states=np.stack(states).astype(np.float64), R=np.stack([a for a, _ in tfs]), t=np.stack([b for _, b in tfs]))
    assert run_sub('grender', spec, egl=True)
    fine = np.load(str(spec) + '.fine.npy')
    spec.unlink(); Path(str(spec) + '.fine.npy').unlink()
    return fine


def cmd_render():
    f = OUT/'fine.npz'
    if f.exists():
        return
    P, base = load_settled()
    items = list(P.items())
    fine = render_states([v for _, v in items], [k for (k, _), _ in items], 'all')
    np.savez_compressed(f, fine=fine, keys=np.array([k for (k, _), _ in items]), names=np.array([n for (_, n), _ in items]))
    print(f'rendered {len(fine)} heightmaps', flush=True)


def load_fine():
    z = np.load(OUT/'fine.npz')
    return {(k, n): z['fine'][i] for i, (k, n) in enumerate(zip(z['keys'], z['names']))}


def bean_heights(fine, key):
    """Rendered fine grid -> (h, X, Y): height of the seen surface above the tilted inner surface (bean heights;
    NaN unseen / outside the bowl / spoon in view)."""
    tb = tbowl(key)
    xs = T.X0 + T.FG*(np.arange(T.NF) + .5); ys = T.Y0 + T.FG*(np.arange(T.NF) + .5)
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    fl = tb.inner_z(np.column_stack([X.ravel(), Y.ravel()])).reshape(X.shape)
    h = fine - fl
    h[~np.isfinite(h) | (h > .045)] = np.nan
    return h, X, Y


def path_score(h, X, Y, dish, r=.015):
    """Summed bean height (above 2 mm) within r of the drag's dish-centre path."""
    hh = np.where(np.isfinite(h) & (h > .002), np.minimum(h, .04), 0.)
    k = hh > 0
    if not k.any() or dish is None or len(dish) == 0:
        return 0.
    P = np.column_stack([X[k], Y[k]])
    d = np.min(np.linalg.norm(P[:, None] - np.asarray(dish)[None, :, :2], axis=2), axis=1)
    return float(hh[k][d < r].sum())


def surf_near(h, X, Y, fine, dish, key):
    """Believed bean-surface z along a dish path (for the normal scoop): 90th pct of the seen surface over bean cells
    within 20 mm of the path; floor + 7 mm if there are none."""
    k = np.isfinite(h) & (h > .002)
    if k.any() and dish is not None:
        P = np.column_stack([X[k], Y[k]])
        d = np.min(np.linalg.norm(P[:, None] - np.asarray(dish)[None, :, :2], axis=2), axis=1)
        z = fine[k][d < .02]
        if len(z) >= 3:
            return float(np.percentile(z, 90))
    tb = tbowl(key)
    c = np.asarray(dish)[len(dish)//2, :2] if dish is not None and len(dish) else tb.floor_c[:2]
    zz = tb.inner_z(c)[0]
    return float((zz if np.isfinite(zz) else tb.floor_c[2]) + .007)


# ------------------------------------------------------------------ plan library
def cmd_lib():
    f = OUT/'lib_scrape.pkl'
    lib = pickle.loads(f.read_bytes()) if f.exists() else {}
    for k in SKEY:
        if k in lib:
            continue
        if 'J' in k and k.replace('J', '') in lib:          # jiggle only changes the settle: same bowl, same plans
            lib[k] = lib[k.replace('J', '')]
            continue
        t = time.time()
        ps = pmap(plan_scrape, [dict(state=k, entry=c) for c in CANDS])
        lib[k] = {c: p for c, p in zip(CANDS, ps) if p is not None}
        f.write_bytes(pickle.dumps(lib))
        print(f'[{time.strftime("%H:%M")}] lib {k}: {len(lib[k])}/{len(CANDS)} feasible ({time.time()-t:.0f} s)', flush=True)
    return lib


def default_entry(lib, key):
    """The planner's default (no bean knowledge): feasible entry whose drag dish midpoint is closest to the tilted
    bowl's floor centre."""
    tb = tbowl(key)
    best = min(lib[key].items(), key=lambda kv: np.linalg.norm(kv[1]['dish'][:, :2].mean(0) - tb.floor_c[:2]), default=None)
    return best[0] if best else None


def pool_entry(lib, key, h, X, Y):
    """'Entry at the pool': feasible entry whose drag dish path covers the most bean height in the wrist heightmap."""
    best, bc = -1., None
    for c, p in lib[key].items():
        s = path_score(h, X, Y, p['dish'])
        if s > best + 1e-9:
            best, bc = s, c
    return bc, best


# ------------------------------------------------------------------ exp 1: single scoops
def cmd_single():
    out = OUT/'single.jsonl'
    if out.exists():
        print('single.jsonl exists; delete to re-run', flush=True); return
    lib = cmd_lib()
    P, base = load_settled()
    F = load_fine()
    rows, sims = [], []                      # sims: (row, plan, pile, key, cap)
    njobs = []
    for (k, nm), pile in P.items():
        h, X, Y = bean_heights(F[(k, nm)], k)
        n_in = int((pile[:, 2] > -1).sum())
        de = default_entry(lib, k)
        pe, psc = pool_entry(lib, k, h, X, Y)
        meta = dict(state=k, theta=STATES[SKEY.index(k)][1], dir=dir_of(k), scene=nm, n_in=n_in)
        for cond, e in (('default', de), ('pool', pe)):
            r = dict(meta, kind='scrape', cond=cond, entry=e)
            if e is None:
                rows.append(dict(r, planned=False, grams=0.))
            else:
                sims.append((dict(r, frac_press=lib[k][e]['frac_press'], clear_med=lib[k][e]['clear_med']), lib[k][e], pile, k, CAP))
        # normal scoop: same two entry rules over the normal planner's own feasibility (first of the top-6 that plans)
        tb = tbowl(k)
        order_d = sorted(lib[k], key=lambda c: np.linalg.norm(lib[k][c]['dish'][:, :2].mean(0) - tb.floor_c[:2]))[:6]
        order_p = sorted(lib[k], key=lambda c: -path_score(h, X, Y, lib[k][c]['dish']))[:6]
        for cond, order in (('default', order_d), ('pool', order_p)):
            for c in order:
                njobs.append((dict(meta, kind='normal', cond=cond), pile, k,
                              dict(state=k, entry=c, surf=surf_near(h, X, Y, F[(k, nm)], lib[k][c]['dish'], k))))
    t = time.time()
    nplans = pmap(plan_normal, [j[3] for j in njobs])
    print(f'normal-scoop plans: {sum(p is not None for p in nplans)}/{len(nplans)} ({time.time()-t:.0f} s)', flush=True)
    got = {}
    for (r, pile, k, job), p in zip(njobs, nplans):
        key = (r['state'], r['scene'], r['cond'])
        if p is not None and key not in got:
            got[key] = 1
            sims.append((dict(r, entry=job['entry'], surf=job['surf'], ins=p['ins']), p, pile, k, 1.))
    for (r, pile, k, job) in njobs:
        key = (r['state'], r['scene'], r['cond'])
        if key not in got:
            got[key] = 0
            rows.append(dict(r, entry=None, planned=False, grams=0.))
    with out.open('a') as fh:
        fh.writelines(json.dumps(r) + '\n' for r in rows)
    for c in range(0, len(sims), WMAX):
        ch = sims[c:c+WMAX]
        res, _ = run_gpu([s[1] for s in ch], [s[2] for s in ch], [s[3] for s in ch], [s[4] for s in ch], f'single {c}')
        with out.open('a') as fh:
            for j, (r, p, pile, k, cap) in enumerate(ch):
                o = dict(r, planned=True, cap=cap)
                if res is None:
                    o.update(gpu_fail=True, grams=0.)
                else:
                    o.update({f: res[f][j] for f in ('grams', 'spill', 'n_lift', 'f_ema', 'f_scrape', 'f_lift', 'f_arm', 'finite', 'tq_s')})
                    if not o['finite']:
                        o['grams'] = 0.
                fh.write(json.dumps(o) + '\n')
        print(f'[{time.strftime("%H:%M")}] single {min(c+WMAX, len(sims))}/{len(sims)}', flush=True)
    print('SINGLE_DONE', flush=True)


# ------------------------------------------------------------------ exp 1: emptying sequences
SEQ_CONDS = ['default', 'pool']


def cmd_seq():
    lib = cmd_lib()
    P, base = load_settled()
    R = 2 if SMOKE else int(os.environ.get('ROUNDS', 10))
    keys = json.loads(os.environ['SEQ_STATES']) if os.environ.get('SEQ_STATES') else SKEY
    out = OUT/'seq.jsonl'
    stf = OUT/'seq_state.pkl'
    if stf.exists():
        z = pickle.loads(stf.read_bytes())
        state, r0 = z['state'], z['round'] + 1
    else:
        state = {(c, k, nm): P[(k, nm)].copy() for c in SEQ_CONDS for k in keys for nm in base}
        r0 = 0
    n0 = {(k, nm): int((P[(k, nm)][:, 2] > -1).sum()) for k in keys for nm in base}
    defaults = {k: default_entry(lib, k) for k in keys}
    for rd in range(r0, R):
        t0 = time.time()
        ids = list(state)
        need = [i for i in ids if i[0] == 'pool']
        fine = render_states([state[i] for i in need], [i[1] for i in need], f'r{rd}') if need else []
        fmap = dict(zip(need, fine))
        sims, rows = [], []
        for i in ids:
            c, k, nm = i
            n_before = int((state[i][:, 2] > -1).sum())
            if c == 'default':
                e = defaults[k]
            else:
                h, X, Y = bean_heights(fmap[i], k)
                e = pool_entry(lib, k, h, X, Y)[0]
            r = dict(round=rd, cond=c, state=k, theta=STATES[SKEY.index(k)][1], dir=dir_of(k), scene=nm,
                     entry=e, n0=n0[(k, nm)], n_before=n_before)
            if e is None or n_before == 0:
                rows.append(dict(r, planned=False, grams=0., n_after=n_before))
            else:
                sims.append((i, r, lib[k][e]))
        for c in range(0, len(sims), WMAX):
            ch = sims[c:c+WMAX]
            res, spec = run_gpu([s[2] for s in ch], [state[s[0]] for s in ch], [s[0][1] for s in ch], [CAP]*len(ch),
                                f'seq r{rd} {c}', extra=dict(save_state=1), keep=True)
            stp = Path(str(spec) + '.state.npy')
            st = np.load(stp) if (res is not None and stp.exists()) else None
            for x in (spec, stp, Path(str(spec) + '.res.json')):
                x.unlink(missing_ok=True)
            for j, (i, r, p) in enumerate(ch):
                o = dict(r, planned=True)
                if res is None:
                    o.update(gpu_fail=True, grams=0.)
                else:
                    o.update({f: res[f][j] for f in ('grams', 'spill', 'n_lift', 'f_ema', 'finite')})
                    if st is not None and res['finite'][j]:
                        state[i] = st[j].astype(np.float64)
                    else:
                        o['grams'] = 0.
                o['n_after'] = int((state[i][:, 2] > -1).sum())
                rows.append(o)
        with out.open('a') as fh:
            fh.writelines(json.dumps(r) + '\n' for r in rows)
        stf.write_bytes(pickle.dumps(dict(state=state, round=rd)))
        summ = []
        for c in SEQ_CONDS:
            for k in (['flat', 'away15', 'away25', 'toward15', 'sidep15'] if not SMOKE else keys):
                rr = [r for r in rows if r['cond'] == c and r['state'] == k]
                if rr:
                    summ.append(f"{c}/{k} {np.mean([r['grams'] for r in rr]):.2f} g, left {sum(r['n_after'] for r in rr)}")
        print(f'[{time.strftime("%H:%M")}] seq round {rd} ({time.time()-t0:.0f} s): ' + '; '.join(summ), flush=True)
    print('SEQ_DONE', flush=True)


# ------------------------------------------------------------------ keyframes
def cmd_key():
    """KEY='[[state, scene, entry dx, dy], ...]': record the scrape (GPU) and render side-camera tiles (EGL process):
    settled bowl, insert end, mid-drag, lift."""
    sel = json.loads(os.environ['KEY'])
    lib = pickle.loads((OUT/'lib_scrape.pkl').read_bytes())
    P, base = load_settled()
    plans = [lib[k][tuple(e)] for k, nm, *e in sel]
    res, spec = run_gpu(plans, [P[(k, nm)] for k, nm, *e in sel], [k for k, *_ in sel], [CAP]*len(sel), 'key',
                        extra=dict(record=np.arange(len(sel)), record_every=25), keep=True)
    print('key grams', res and res['grams'], 'f_ema', res and res['f_ema'], flush=True)
    assert run_sub('keyimg', spec, egl=True)


def cmd_keyimg(spec):
    import mujoco
    from PIL import Image
    sel = json.loads(os.environ['KEY'])
    lib = pickle.loads((OUT/'lib_scrape.pkl').read_bytes())
    rec = np.load(spec + '.rec.npy')
    res = json.loads(Path(spec + '.res.json').read_text())
    sc, cfg, _ = mk_scene(NB)
    sc = mocap_scene(sc)
    m, d = sc.model, sc.data
    m.vis.global_.offwidth, m.vis.global_.offheight = 960, 720
    r = mujoco.Renderer(m, 480, 640)
    dt = m.opt.timestep
    for w, (k, nm, *e) in enumerate(sel):
        R, t = tf_of(k)
        set_bowl_cpu(sc, R, t)
        _, ph = S.ctrl_rows(lib[k][tuple(e)], dt, cfg['closed_jaw'], 2.)
        steps = np.arange(rec.shape[1])*25
        pick = [0] + [np.where(ph == c)[0][int(len(np.where(ph == c)[0])*fr)] for c, fr in ((1, .98), (2, .6), (3, .7))]
        tiles = []
        for st in pick:
            f = min(int(np.argmin(np.abs(steps - st))), rec.shape[1] - 1)
            d.qpos[:] = rec[w, f]
            mujoco.mj_forward(m, d)
            r.update_scene(d, camera='side_cam')
            tiles.append(r.render().copy())
        img = np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)], 0)
        name = f'key_{k}_{nm}_{e[0]*1e3:+.0f}_{e[1]*1e3:+.0f}.png'
        Image.fromarray(img).save(OUT/name)
        print('wrote', name, 'grams', res['grams'][w], 'F', res['f_ema'][w], flush=True)


# ------------------------------------------------------------------ checks
def cmd_check():
    """(1) flat TiltedBowl.floor vs Bowl.floor; (2) tilt transform sanity; (3) one scrape + one normal plan per state."""
    b0 = T.geo()['bowl']
    tb = TiltedBowl(0., 0.)
    rng = np.random.default_rng(0)
    xy = b0.center[:2] + rng.uniform(-.11, .11, (20000, 2))
    d = tb.floor(xy) - b0.floor(xy)
    rho = np.hypot(*(xy - b0.center[:2]).T)
    for lo, hi in ((0, .04), (.04, .07), (.07, .08), (.08, .095), (.095, .2)):
        k = (rho >= lo) & (rho < hi)
        print(f'flat floor diff rho {lo*1e3:.0f}-{hi*1e3:.0f} mm: median {np.median(d[k])*1e3:+.2f} mm, '
              f'p5/p95 {np.percentile(d[k], 5)*1e3:+.2f}/{np.percentile(d[k], 95)*1e3:+.2f} mm', flush=True)
    for k, th, phi, _ in STATES[:6] + [s for s in STATES if s[0] in ('away25', 'toward25', 'sidep25')]:
        tb = tbowl(k)
        print(f'{k:9s} rim z min/max above table {(tb.rim_min - tb.tz)*1e3:5.1f}/{(tb.rim_max - tb.tz)*1e3:5.1f} mm, floor '
              f'centre ({(tb.floor_c[0]-.3)*1e3:+.1f}, {tb.floor_c[1]*1e3:+.1f}, {(tb.floor_c[2]-tb.tz)*1e3:.1f}) mm, t {np.round(tb.t*1e3, 1)}',
              flush=True)
    t = time.time()
    p = plan_scrape(dict(state='flat', entry=(.0075, 0.)))
    print(f'flat scrape plan (+7.5, 0): {"ok" if p else "none"} in {time.time()-t:.1f} s', flush=True)
    t = time.time()
    p = plan_scrape(dict(state='away20' if 'away20' in SKEY else SKEY[-1], entry=(.03, 0.)))
    print(f'away20 scrape plan (+30, 0): {"ok" if p else "none"} in {time.time()-t:.1f} s', flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd in ('gpu', 'gsettle', 'grender', 'keyimg'):
        dict(gpu=gpu, gsettle=gsettle, grender=grender, keyimg=cmd_keyimg)[cmd](sys.argv[2])
    else:
        dict(key=cmd_key, check=cmd_check, scenes=cmd_scenes, settle=cmd_settle, render=cmd_render, lib=cmd_lib, single=cmd_single,
             seq=cmd_seq)[cmd]()
    if 'p' in _POOL:
        _POOL['p'].close()
