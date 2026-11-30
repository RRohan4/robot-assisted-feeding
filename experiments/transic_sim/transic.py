"""TRANSIC-style correction pilot, sim only (run on Macchiato in ~/transic_sim with ~/scoop_sim/.venv-gpu2).

Base plan = the existing classical scoop (chosen sideways spoon, bowl 0.30 m, real margins 15/20 mm, axis entry
picked by plans2d.evaluate as overnight.plan_job does). A correction = a bounded edit of the plan parameters
(entry dx/dy, insert, sweep, alpha, extra pitch, pitch timing, margin level). The oracle searches edits with
privileged sim access (it scores each edit by actually running it): random feasible edits, one CEM round, then
two jittered re-runs of the best edit. GPU physics = overnight.batch (MuJoCo Warp, contact aborts).

  python -u transic.py scenes            settle thin/medium piles on the GPU, take full piles, render wrist heightmaps
  python -u transic.py search E1|E2      oracle search; E2 adds unknown tip/surface/bowl errors (resumable)
  python -u transic.py e3eval            sim-evaluate the residual predictions written by train_e3.py
  python -u transic.py e4                few-shot BO adaptation under held-out domain shifts (uses gp_e4.py)
  python -u transic.py settle|gpu SPEC   internal GPU subprocesses
SMOKE=1 -> tiny counts, outputs in out_smoke/.
"""
import json, os, sys, time, subprocess, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import numpy as np

HERE = Path(__file__).resolve().parent
AN = Path.home()/'scoop_gpu/outputs/scoop_real_check/analysis'
sys.path.insert(0, str(AN))
import overnight as on                                      # noqa: E402  (also puts scoop_gpu/src on the path)

SMOKE = bool(int(os.environ.get('SMOKE', '0')))
OUT = Path(os.environ['OUTDIR']) if os.environ.get('OUTDIR') else HERE/('out_smoke' if SMOKE else 'out')
PY = sys.executable
TPY = str(Path.home()/'molmo_exp/.venv/bin/python')        # torch venv (train_e3.py, gp_e4.py)

DES = (0.01, 20.0, 0.031, -90.0, -0.0215)                    # overnight/simple/choice.json (sideways, drop 10, bend 20, neck 31)
MOT = (39.30317612528498, 0.02521711302248422, 0.21001232526895458, 2.4566636589982145)
BOWL = np.array([.30, 0.])
LEVELS = os.environ.get('LEVELS', 'thin,medium,full').split(',')
NB = dict(thin=150, medium=450, full=1050)                  # beans in the GPU model per level
N_SCENES = dict(thin=2, medium=2, full=2) if SMOKE else dict(thin=36, medium=36, full=16)
E2_DRAWS = dict(thin=1, medium=1, full=1) if SMOKE else dict(thin=2, medium=2, full=1)
N_A = dict(thin=4, medium=4, full=4) if SMOKE else dict(thin=20, medium=20, full=16)     # random feasible edits
N_B = dict(thin=3, medium=3, full=3) if SMOKE else dict(thin=16, medium=16, full=12)     # CEM edits
W = dict(thin=320, medium=160, full=128)                     # max worlds per GPU batch
NAMES = ['dx', 'dy', 'insert', 'sweep', 'alpha', 'extra_pitch', 'timing', 'margin']
SCALE = np.array([.02, .02, .012, .02, 10., 8., .4, 1.])    # normalised edit units -> plan units (margin: level 0..1)
LO = np.array([-np.inf, -np.inf, -.010, .03, 25., 0., 0., 0.])   # insert < 0: tip above the believed surface (thin layers)
HI = np.array([np.inf, np.inf, .035, .07, 60., 20., 1., 1.])
LOCK = threading.Lock()


def is_test(scene):
    return scene == 1 if SMOKE else scene % 4 == 3


def margins(m):
    """margin level 0 = real (wall 15, claw 20, lift 25 mm) ... 1 = sim (4, 6, 15 mm)."""
    return .015 - .011*m, .02 - .014*m, .025 - .010*m


# ------------------------------------------------------------------ planning (CPU pool)
_C = {}


def geo():
    if 'pts' not in _C:
        from feeding.scoop.solver import SpoonIK
        from feeding.scoop.bowl import Bowl
        G = on._geo()
        _C['G'] = G
        _C['pts'] = G.points(*DES)
        _C['ik'] = SpoonIK(_C['pts'][3], G.cfg['closed_jaw'])
        _C['bowl'] = Bowl.from_json(on.ROOT/G.cfg['bowl_profile'], list(BOWL), G.cfg['table_top_z'])
    return _C


def make_planner(bowl_xy, m):
    from feeding.scoop.bowl import Bowl
    from feeding.scoop.controller import Planner
    C = geo()
    G = C['G']
    cfg = json.loads(json.dumps(G.cfg))
    cfg['scoop'].update(G.rc['scoop_overrides'])
    w, c, l = margins(m)
    cfg['scoop'].update(wall_margin=w, claw_margin=c, claw_margin_lift=l)
    bowl = Bowl.from_json(on.ROOT/cfg['bowl_profile'], [float(bowl_xy[0]), float(bowl_xy[1])], cfg['table_top_z'])
    pts, is_claw, grp, spoon = C['pts']
    ns = SimpleNamespace(bowl=bowl, spoon=spoon, cfg=cfg)
    pl = Planner(ns)
    pl.under, pl.is_claw, pl.group = pts - spoon.tip, is_claw, grp
    return pl, ns


def apply_edit(vb, d):
    d = np.asarray(d, float).copy()
    d[:7] = np.clip(d[:7], -1, 1)
    v = np.asarray(vb, float).copy()
    v[:7] = v[:7] + d[:7]*SCALE[:7]
    v[7] = np.clip(d[7], 0, 1)
    return np.clip(v, LO, HI)


def plan_abs(job):
    """job: dict(bowl (believed xy), surf (believed z), v (absolute 8-vector), tip (radial, down err)) -> plan|None"""
    from feeding.scoop.controller import ScoopParams, plan_and_solve
    try:
        v = np.asarray(job['v'], float)
        pl, ns = make_planner(job['bowl'], v[7])
        P = ScoopParams(v[4], v[2], v[3], v[6], v[4] + v[5])
        p = v[:2].copy()
        entry = SimpleNamespace(p=p, u=p/np.linalg.norm(p), surface_z=float(job['surf']), score=0., n_valid=0)
        if pl.insert_length(entry, P) is None:
            return None
        ik = geo()['ik']
        ik.correction = tuple(job.get('tip') or (0., 0.))
        wps, phases, dts, info, Q, ok, pe, ae = plan_and_solve(pl, ik, entry, P)
        ik.correction = (0., 0.)
        if not ok:
            return None
        return dict(Q=np.asarray(Q), dts=np.asarray(dts), phases=list(phases))
    except Exception as e:
        print('plan error', repr(e), flush=True)
        return None


def base_job(job):
    """The classical base plan as overnight.plan_job picks it: axis entries, deepest feasible insert, best fill proxy.
    Returns (v_base, planned)."""
    from plans2d import evaluate
    from feeding.scoop.controller import ScoopParams
    al, ins0, tim, extra = MOT
    bel = np.asarray(job['bowl'], float)
    try:
        pl, ns = make_planner(bel, 0.)
        for ins in np.arange(ins0, .0049, -.003):
            P = ScoopParams(al, ins, .05, tim, al + extra)
            cands = sorted([r for s in np.arange(-.035, .0251, .0025) if (r := evaluate(pl, ns, P, s, job['surf']))],
                           key=lambda r: -r['sub_drag'])
            if cands:
                break
        for r in cands[:6]:
            v = np.array([bel[0] + r['s_I'], bel[1], ins, .05, al, extra, tim, 0.])
            if plan_abs(dict(job, v=v)) is not None:
                return v.tolist(), True
    except Exception as e:
        print('base error', repr(e), flush=True)
    return [bel[0] - .025, bel[1], 0., .05, al, extra, tim, 0.], False     # unplannable: edits centred on insert 0 (tip at the surface)


# ------------------------------------------------------------------ scenes (pilot generator, copied from
# experiments/molmo_thin_layer/gen_scenes.py so this runs in the GPU venv)
LAYOUTS = ['center', 'off_center', 'wall', 'wall', 'two', 'two', 'sparse_cluster', 'sparse_cluster',
           'off_center', 'wall', 'scatter', 'two', 'wall', 'off_center', 'sparse_cluster', 'wall', 'two',
           'center', 'wall', 'scatter']


def layout_xy(kind, n, rng):
    def blob(k, rho_rng, sigma):
        rho, phi = rng.uniform(*rho_rng), rng.uniform(0, 2*np.pi)
        c = rho*np.array([np.cos(phi), np.sin(phi)])
        return c, c + rng.normal(0, sigma, (k, 2))

    def scatter(k):
        r, phi = .062*np.sqrt(rng.uniform(0, 1, k)), rng.uniform(0, 2*np.pi, k)
        return np.column_stack([r*np.cos(phi), r*np.sin(phi)])
    if kind == 'center':
        c, p = blob(n, (0, .012), rng.uniform(.012, .018))
    elif kind == 'off_center':
        c, p = blob(n, (.025, .045), rng.uniform(.010, .016))
    elif kind == 'wall':
        c, p = blob(n, (.058, .066), rng.uniform(.010, .015))
    elif kind == 'two':
        k1 = int(n*rng.uniform(.6, .75))
        c1, p1 = blob(k1, (.02, .06), .012)
        while True:
            c2, p2 = blob(n-k1, (.02, .06), .010)
            if np.linalg.norm(c2-c1) > .06:
                break
        p = np.vstack([p1, p2])
    elif kind == 'sparse_cluster':
        k1 = int(n*.55)
        c, p1 = blob(k1, (.015, .055), .011)
        p = np.vstack([p1, scatter(n-k1)])
    else:
        p = scatter(n)
    rho = np.linalg.norm(p, axis=1, keepdims=True)
    return np.where(rho > .072, p/rho*.072, p)


def place(scene, xy, rng):
    import mujoco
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
        ang = rng.uniform(0, np.pi)
        d.qpos[a:a+3] = [c[0]+q[0], c[1]+q[1], z]
        d.qpos[a+3:a+7] = [np.cos(np.pi/4), np.sin(np.pi/4)*np.cos(ang), np.sin(np.pi/4)*np.sin(ang), 0]
    mujoco.mj_forward(scene.model, d)


def park(st, n_in):
    ids = np.arange(n_in, len(st))
    st[n_in:, :3] = np.c_[2. + .03*(ids % 40), .03*(ids // 40), np.full(len(ids), -3.)]
    st[n_in:, 3:7] = [1, 0, 0, 0]
    return st


def settle_gpu(spec_path):
    """GPU subprocess: settle given bowl-relative starts (nw, n, 7); like overnight.settle_piles."""
    import mujoco
    spec = np.load(spec_path)
    init, n, secs = spec['init'], int(spec['n_beans']), float(spec['seconds'])
    sc, cfg, sim_beans = on.make_scene(DES, .30, n)
    m = sc.model
    nw = len(init)
    blk = on.bean_qpos_block(sc)
    q0 = np.tile(sc.data.qpos, (nw, 1))
    pl = init.copy()
    far = pl[:, :, 2] < -1
    pl[:, :, 0] += np.where(far, 0., sc.bowl.center[0])
    pl[:, :, 1] += np.where(far, 0., sc.bowl.center[1])
    q0[:, blk] = pl
    park_j = np.array(cfg['park_joints'])
    q0[:, sc.arm_qadr] = np.r_[park_j[:5], cfg['closed_jaw']]
    mujoco.mj_forward(m, sc.data)
    mjm, mjd = on.gpu_data(m, sc.data, nw, n)
    mjd.qpos.assign(q0.astype(np.float32)); mjd.qvel.zero_()
    ctrl = np.zeros((nw, m.nu), np.float32); ctrl[:, sc.act] = np.r_[park_j[:5], cfg['closed_jaw']]
    mjd.ctrl.assign(ctrl)
    t = time.time()
    on.run_graph(mjm, mjd, int(secs/m.opt.timestep))
    q = mjd.qpos.numpy()
    st = q[:, blk].copy()
    st[:, :, 0] -= np.where(st[:, :, 2] < -1, 0., sc.bowl.center[0])
    st[:, :, 1] -= np.where(st[:, :, 2] < -1, 0., sc.bowl.center[1])
    st[:, :, 3:7] /= np.linalg.norm(st[:, :, 3:7], axis=2, keepdims=True)
    np.save(str(spec_path) + '.out.npy', st)
    print(f'settled {nw} piles of {n} beans in {time.time()-t:.0f} s; finite {np.isfinite(st).all()}', flush=True)


def surface_of(st, tz, rb=.0035):
    inb = (st[:, 2] > tz - .005) & (np.hypot(st[:, 0], st[:, 1]) < .085)
    rho = np.hypot(st[inb, 0], st[inb, 1])
    z = st[inb, 2]
    zz = z[rho < .05] if (rho < .05).sum() > 5 else z
    return float(np.percentile(zz, 90) + rb), int(inb.sum())


def solve_look(scene, cam, offset=np.array([-.10, 0., .17]), aim=(0., 0.), nfev=None):
    from scipy.optimize import least_squares
    m, b, d = scene.model, scene.bowl, scene.data
    target = b.center + offset
    floor = np.r_[b.center[:2] + np.asarray(aim), b.z_inner(0.)]
    want = (floor-target)/np.linalg.norm(floor-target)
    lo = np.array([m.jnt_range[m.joint(j).id][0] for j in range(5)]) + .05
    hi = np.array([m.jnt_range[m.joint(j).id][1] for j in range(5)]) - .05

    def res(q):
        scene.set_arm(q)
        R = d.cam_xmat[cam].reshape(3, 3) @ np.diag([1., -1., -1.])
        return np.r_[d.cam_xpos[cam]-target, .1*(R[:, 2]-want)]
    best = None
    for q0 in ([0, -.5, .5, 1.2, 0], [0, 0, 0, 1.5, 0], [0, -1, 1, 1, 1.5], [0, -.3, .3, 1.4, -1.5]):
        r = least_squares(res, np.clip(q0, lo, hi), bounds=(lo, hi), max_nfev=nfev)
        if best is None or r.cost < best.cost:
            best = r
    scene.set_arm(best.x)
    return best.x, float(np.linalg.norm(d.cam_xpos[cam]-target))


def _look_eval(args):
    """(offset, aim) -> (in-bowl seen fraction, pose error, q). The spoon is rigid with the wrist camera and hides
    the image centre, so the look pose is searched for bowl coverage instead of pointing straight at the floor."""
    off, aim = args
    sc = _C.get('look_sc')
    if sc is None:
        sc = _C['look_sc'] = on.make_scene(DES, .30, NB['medium'])[0]
        _C['look_pile'] = load_scenes('medium')['piles'][0] if (OUT/'scenes_medium.npz').exists() else None
    cam = sc.model.camera('wrist_cam').id
    blk = on.bean_qpos_block(sc)
    ids = np.arange(len(blk))
    sc.data.qpos[blk[:, :3]] = np.c_[2. + .03*(ids % 40), .03*(ids // 40), np.full(len(ids), -3.)]   # no bean contacts while solving
    q, err = solve_look(sc, cam, np.asarray(off), aim, nfev=60)
    st = _C['look_pile'] if _C['look_pile'] is not None else np.zeros((NB['medium'], 7)) + [0, 0, -3, 1, 0, 0, 0]
    return seen_fraction(render_fine(sc, cam, q, st)), err, q.tolist()


def seen_fraction(fine):
    b = geo()['bowl']
    xs = X0 + FG*(np.arange(NF) + .5); ys = Y0 + FG*(np.arange(NF) + .5)
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    inside = np.hypot(X - BOWL[0], Y - BOWL[1]) < b.rim_radius - .008
    ok = np.isfinite(fine) & (fine < b.center[2])          # seen and below the rim (not the spoon/claw)
    return float((ok & inside).sum()/inside.sum())


def look_pose(pool):
    f = OUT/'look.json'
    if f.exists():
        return np.array(json.loads(f.read_text())['q'])
    rng = np.random.default_rng(5)
    cands = [((-.10, 0., .17), (0., 0.))] + [((float(rng.uniform(-.16, .02)), float(rng.uniform(-.10, .10)), float(rng.uniform(.14, .32))),
                                              (float(rng.uniform(-.10, .10)), float(rng.uniform(-.10, .10)))) for _ in range(80)]
    res = []
    for k, c in enumerate(cands):                   # serial: the fork pool was pathologically slow with EGL renders
        t = time.time()
        res.append(_look_eval(c))
        if k % 10 == 0:
            print(f'look candidate {k}/{len(cands)}: seen {res[-1][0]:.2f}, err {res[-1][1]*1e3:.1f} mm ({time.time()-t:.1f} s)', flush=True)
    best = max(range(len(res)), key=lambda k: res[k][0] - (10 if res[k][1] > .005 else 0))
    info = dict(q=res[best][2], seen=res[best][0], err=res[best][1], offset=cands[best][0], aim=cands[best][1],
                seen_pilot_pose=res[0][0])
    f.write_text(json.dumps(info))
    print(f'look pose: {info}', flush=True)
    return np.array(info['q'])


FG, NF = .002, 120                    # fine height grid: 2 mm cells, 0.24 m square on the true bowl centre
X0 = BOWL[0] - NF*FG/2
Y0 = BOWL[1] - NF*FG/2


def render_fine(sc, cam, q_look, st):
    """Wrist depth render from the look pose -> max surface z per fine cell (NaN where unseen)."""
    import mujoco
    m, d = sc.model, sc.data
    blk = on.bean_qpos_block(sc)
    q = st.copy()
    far = q[:, 2] < -1
    q[:, 0] += np.where(far, 0., sc.bowl.center[0]); q[:, 1] += np.where(far, 0., sc.bowl.center[1])
    q[far, 2] = -3.
    d.qpos[blk] = q
    sc.set_arm(q_look)
    H, Wd = 480, 640
    m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, Wd), max(m.vis.global_.offheight, H)
    r = mujoco.Renderer(m, H, Wd)
    r.update_scene(d, camera=cam)
    r.enable_depth_rendering()
    depth = r.render().copy()
    r.close()
    R = d.cam_xmat[cam].reshape(3, 3) @ np.diag([1., -1., -1.])
    p = d.cam_xpos[cam].copy()
    f = H/(2*np.tan(np.deg2rad(m.cam_fovy[cam])/2))
    v, u = np.mgrid[0:H, 0:Wd]
    ok = (depth > 0) & (depth < 1.5)
    z = depth[ok]
    pc = np.column_stack([(u[ok]-Wd/2)/f*z, (v[ok]-H/2)/f*z, z])
    P = pc @ R.T + p
    i = np.floor((P[:, 0]-X0)/FG).astype(int); j = np.floor((P[:, 1]-Y0)/FG).astype(int)
    k = (i >= 0) & (i < NF) & (j >= 0) & (j < NF)
    g = np.full((NF, NF), -np.inf)
    np.maximum.at(g, (i[k], j[k]), P[k, 2])
    g[~np.isfinite(g)] = np.nan
    return g.astype(np.float32)


def heights(fine, bowl_bel, rng, noise=.0015):
    """Fine grid -> height above the *believed* bowl floor (NaN unseen), with depth noise."""
    b = geo()['bowl']
    xs = X0 + FG*(np.arange(NF) + .5); ys = Y0 + FG*(np.arange(NF) + .5)
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    rho = np.hypot(X - bowl_bel[0], Y - bowl_bel[1])
    h = fine + rng.normal(0, noise, fine.shape) - b.z_inner(np.minimum(rho, b.rim_radius))
    h[~(fine < b.center[2])] = np.nan                 # above the rim = spoon/claw in the view, not food
    return h, X, Y


def observation(fine, bowl_bel, rng):
    """(2, 32, 32): height above believed floor (cm, clipped -2..6) and seen-mask, 5 mm cells, +-80 mm around the
    believed bowl centre."""
    h, X, Y = heights(fine, bowl_bel, rng)
    ci = np.floor((X - bowl_bel[0] + .08)/.005).astype(int); cj = np.floor((Y - bowl_bel[1] + .08)/.005).astype(int)
    k = (ci >= 0) & (ci < 32) & (cj >= 0) & (cj < 32) & np.isfinite(h)
    o = np.full((32, 32), -np.inf)
    np.maximum.at(o, (ci[k], cj[k]), h[k])
    mask = np.isfinite(o)
    o = np.where(mask, np.clip(o*100, -2, 6), 0.)
    return np.stack([o, mask]).astype(np.float32)


def swept_centre(v):
    """Dish-centre midpoint of the drag (xy) for absolute plan v."""
    sp = geo()['pts'][3]
    dref = sp.bowl_center - sp.tip
    a = np.deg2rad(v[4])
    u = v[:2]/np.linalg.norm(v[:2])
    return v[:2] + (dref[0]*np.cos(a) + dref[2]*np.sin(a))*u + v[3]/2*u


def heuristic_edit(fine, bowl_bel, v_base, rng):
    """Pilot's wrist depth heuristic, restricted to the edit box: 60 x 40 mm footprint (long axis radial) with the
    most summed bean height, centre within +-20 mm of the base drag centre. Returns the normalised edit."""
    h, X, Y = heights(fine, bowl_bel, rng)
    b = geo()['bowl']
    h = np.clip(np.nan_to_num(h, nan=0.), 0, .05)
    h[np.hypot(X - bowl_bel[0], Y - bowl_bel[1]) > b.rim_radius - .005] = 0.     # beans only, not the wall/rim
    c0 = swept_centre(np.asarray(v_base))
    best, bd = -1, (0., 0.)
    for dx in np.arange(-.02, .0201, .002):
        for dy in np.arange(-.02, .0201, .002):
            s = h[(np.abs(X - c0[0] - dx) < .03) & (np.abs(Y - c0[1] - dy) < .02)].sum()
            if s > best:
                best, bd = s, (dx, dy)
    return [bd[0]/.02, bd[1]/.02, 0, 0, 0, 0, 0, 0]


def cmd_scenes():
    from multiprocessing import get_context
    OUT.mkdir(parents=True, exist_ok=True)
    G = on._geo()
    tz = G.cfg['table_top_z']
    for lev in LEVELS:
        f = OUT/f'piles_{lev}.npz'
        if f.exists():
            continue
        n, N = NB[lev], N_SCENES[lev]
        meta = []
        if lev == 'full':
            piles = np.load(on.OUT/'piles.npz')['full'][:N]        # the validated full piles (1050 beans)
            meta = [dict(kind='full', n=1050)]*N
        else:
            sc, cfg, _ = on.make_scene(DES, .30, n)
            blk = on.bean_qpos_block(sc)
            q_init = sc.data.qpos.copy()
            init = []
            for i in range(N):
                if lev == 'thin':
                    rng = np.random.default_rng(1000 + i)
                    kind = LAYOUTS[i % len(LAYOUTS)]
                    k = int(rng.integers(40, 151))
                    sc.data.qpos[:] = q_init
                    place(sc, layout_xy(kind, k, rng), rng)
                    st = sc.data.qpos[blk].copy()
                else:
                    from feeding.scoop.scene import _spawn_points
                    rng = np.random.default_rng(300 + i)
                    kind, k = 'medium', 450
                    st = np.zeros((n, 7))
                    st[:, :3] = _spawn_points(sc.bowl, n, cfg['beans']['radius'], rng)
                    qq = rng.normal(size=(n, 4)); st[:, 3:] = qq/np.linalg.norm(qq, axis=1, keepdims=True)
                st[:k, 0] -= sc.bowl.center[0]; st[:k, 1] -= sc.bowl.center[1]
                init.append(park(st, k))
                meta.append(dict(kind=kind, n=k))
            spec = OUT/f'settle_{lev}.npz'
            np.savez(spec, init=np.stack(init), n_beans=n, seconds=1.5 if lev == 'thin' else 2.0)
            subprocess.run([PY, '-u', __file__, 'settle', str(spec)], check=True)
            piles = np.load(str(spec) + '.out.npy')
        surf, nin = zip(*[surface_of(p, tz) for p in piles])
        np.savez_compressed(OUT/f'piles_{lev}.npz', piles=piles.astype(np.float32), surf=np.array(surf), n_in=np.array(nin),
                            meta=json.dumps(meta))
        print(f'[{lev}] {N} scenes: surface {np.mean(surf)-tz:.4f} m above table (floor {geo()["bowl"].z_inner(0.)-tz:.4f}), '
              f'beans in bowl {np.mean(nin):.0f}', flush=True)
    pool = get_context('fork').Pool(10, initializer=geo)
    q_look = look_pose(pool)
    pool.close()
    for lev in LEVELS:                         # wrist heightmaps (CPU render, EGL) from the searched look pose
        f = OUT/f'scenes_{lev}.npz'
        if f.exists():
            continue
        z = np.load(OUT/f'piles_{lev}.npz')
        sc, cfg, _ = on.make_scene(DES, .30, NB[lev])
        cam = sc.model.camera('wrist_cam').id
        fine = np.stack([render_fine(sc, cam, q_look, p) for p in z['piles']])
        np.savez_compressed(f, piles=z['piles'], surf=z['surf'], n_in=z['n_in'], fine=fine, q_look=q_look, meta=z['meta'])
        print(f'[{lev}] rendered; in-bowl seen fraction {np.mean([seen_fraction(x) for x in fine]):.2f}', flush=True)


def load_scenes(lev):
    if not (OUT/f'scenes_{lev}.npz').exists():
        z = np.load(OUT/f'piles_{lev}.npz')
        return dict(piles=z['piles'], surf=z['surf'], n_in=z['n_in'])
    z = np.load(OUT/f'scenes_{lev}.npz')
    return dict(piles=z['piles'], surf=z['surf'], fine=z['fine'], n_in=z['n_in'])


# ------------------------------------------------------------------ GPU trials
def run_gpu(lev, plans, piles, beans=None, tag=''):
    """One overnight.batch subprocess. Returns the result dict or None."""
    spec = OUT/f'spec_{lev}_{os.getpid()}_{threading.get_ident()}.npz'
    extra = dict(beans=json.dumps(beans)) if beans else {}
    np.savez(spec, design=np.array(DES), bowl_x=.30, plans=np.array(plans + [None], dtype=object)[:-1],
             piles=np.stack(piles).astype(np.float64), n_beans=NB[lev], **extra)
    rf = Path(str(spec) + '.res.json'); rf.unlink(missing_ok=True)
    t = time.time()
    p = subprocess.run([PY, '-u', on.__file__, 'batch', str(spec)], timeout=5400)
    res = json.loads(rf.read_text()) if (p.returncode == 0 and rf.exists()) else None
    spec.unlink(missing_ok=True); rf.unlink(missing_ok=True)
    with LOCK:
        with (OUT/'gpu_batches.jsonl').open('a') as fh:
            fh.write(json.dumps(dict(t=time.strftime('%H:%M:%S'), lev=lev, tag=tag, worlds=len(plans), secs=time.time()-t,
                                     ok=res is not None)) + '\n')
    return res


def outcome(res, k):
    if res is None:
        return dict(planned=True, grams=0., spill=0., abort=-2, score=0.)
    ok = res['abort_step'][k] < 0 and res['finite'][k]
    g, s = (res['grams'][k], res['spill'][k]) if ok else (0., 0.)
    return dict(planned=True, grams=round(float(g), 3), spill=round(float(s), 3), abort=int(res['abort_step'][k]),
                score=round(float(g - 2*s), 3))


class Search:
    def __init__(self, exp, pool):
        self.exp, self.pool = exp, pool
        self.gpu = ThreadPoolExecutor(1)
        self.tf = OUT/f'{exp}_trials.jsonl'
        self.trials = {}
        if self.tf.exists():
            for l in self.tf.read_text().splitlines():
                r = json.loads(l)
                self.trials.setdefault(r['ep'], []).append(r)

    def write(self, recs):
        with LOCK:
            with self.tf.open('a') as fh:
                for r in recs:
                    fh.write(json.dumps(r) + '\n')
                    self.trials.setdefault(r['ep'], []).append(r)

    def run_trials(self, lev, items, scenes, beans=None, tag=''):
        """items: list of (ep, stage, tag, d, plan|None). Unplanned items are recorded without simulation."""
        sim = [it for it in items if it[4] is not None]
        res = run_gpu(lev, [it[4] for it in sim], [scenes['piles'][it[0]['scene']] for it in sim], beans, tag) if sim else None
        recs, k = [], 0
        for ep, stage, tg, d, plan in items:
            r = dict(ep=ep['id'], stage=stage, tag=tg, d=np.round(d, 4).tolist())
            if plan is None:
                r.update(planned=False, grams=0., spill=0., abort=-1, score=0.)
            else:
                r.update(outcome(res, k)); k += 1
            recs.append(r)
        self.write(recs)
        return recs

    def plan_many(self, jobs):
        return self.pool.map(plan_abs, jobs, chunksize=1)

    def job(self, ep, d):
        return dict(bowl=ep['bowl_bel'], surf=ep['surf_bel'], v=apply_edit(ep['v_base'], d).tolist(), tip=ep['tip'])

    def sample_feasible(self, eps, sampler, n_need, rng):
        """Draw candidate edits per episode, plan them in the pool, keep the first n_need feasible ones."""
        got = {e['id']: [] for e in eps}
        tried = {e['id']: 0 for e in eps}
        for rnd in range(3):
            todo = [e for e in eps if len(got[e['id']]) < n_need]
            if not todo:
                break
            mult = 6 if eps[0]['level'] == 'thin' else 2              # thin: few edits are feasible, rejects are cheap
            cand = [(e, sampler(e, rng)) for e in todo for _ in range(mult*(n_need - len(got[e['id']])))]
            plans = self.plan_many([self.job(e, d) for e, d in cand])
            for (e, d), p in zip(cand, plans):
                tried[e['id']] += 1
                if p is not None and len(got[e['id']]) < n_need:
                    got[e['id']].append((d, p))
        with LOCK:
            with (OUT/f'{self.exp}_feasible.jsonl').open('a') as fh:
                for e in eps:
                    fh.write(json.dumps(dict(ep=e['id'], tried=tried[e['id']], feasible=len(got[e['id']]))) + '\n')
        return got

    def stage_items(self, eps, stage, rng):
        items = []
        if stage == 'A':
            # heuristic entry: shrink towards the base until feasible (same fallback as the learned residual)
            hs = [(e, f) for e in eps for f in (1., .66, .33)]
            hp = self.plan_many([self.job(e, np.array(e['heur_d'])*f) for e, f in hs])
            hscale = {}
            for (e, f), p in zip(hs, hp):
                if p is not None and e['id'] not in hscale:
                    hscale[e['id']] = f
            fixed = []
            for e in eps:
                z = np.zeros(8)
                j = z.copy(); j[:2] = rng.uniform(-.05, .05, 2)
                h = np.array(e['heur_d'])*hscale.get(e['id'], 1.); hj = h.copy(); hj[:2] += rng.uniform(-.05, .05, 2)
                fixed += [(e, 'base', z), (e, 'base_j', j), (e, 'heur', h), (e, 'heur_j', hj)]
            plans = self.plan_many([self.job(e, d) for e, t, d in fixed])
            items = [(e, 'A', t, d, p) for (e, t, d), p in zip(fixed, plans)]

            def rand(e, rng):
                d = rng.uniform(-1, 1, 8); d[7] = rng.uniform(0, 1)
                return d
            got = self.sample_feasible(eps, rand, N_A[eps[0]['level']], rng)
            for e in eps:
                items += [(e, 'A', 'rand', d, p) for d, p in got[e['id']]]
        elif stage == 'B':
            mus = {}
            for e in eps:
                rs = [r for r in self.trials[e['id']] if r['tag'] in ('base', 'heur', 'rand') and r['planned']]
                rs.sort(key=lambda r: -r['score'])
                el = np.array([r['d'] for r in rs[:5]]) if rs else np.zeros((1, 8))
                mus[e['id']] = (el.mean(0), np.clip(el.std(0) if len(el) > 1 else np.full(8, .5), .15, .6))

            def cem(e, rng):
                mu, sd = mus[e['id']]
                d = mu + sd*rng.normal(size=8)
                d[:7] = np.clip(d[:7], -1, 1); d[7] = np.clip(d[7], 0, 1)
                return d
            got = self.sample_feasible(eps, cem, N_B[eps[0]['level']], rng)
            for e in eps:
                items += [(e, 'B', 'cem', d, p) for d, p in got[e['id']]]
        else:  # C: confirm the best edit twice with +-1 mm entry jitter
            jobs = []
            for e in eps:
                rs = [r for r in self.trials[e['id']] if r['tag'] in ('base', 'heur', 'rand', 'cem')]
                b = max(rs, key=lambda r: r['score'])
                for _ in range(2):
                    d = np.array(b['d']); d[:2] += rng.uniform(-.05, .05, 2)
                    jobs.append((e, d))
            plans = self.plan_many([self.job(e, d) for e, d in jobs])
            items = [(e, 'C', 'conf', d, p) for (e, d), p in zip(jobs, plans)]
        return items

    def done(self, e, stage):
        return any(r['stage'] == stage for r in self.trials.get(e['id'], []))

    def run(self, eps_by_level):
        rng = np.random.default_rng(hash(self.exp) % 2**32)
        for lev in LEVELS:
            eps = eps_by_level.get(lev, [])
            if not eps:
                continue
            scenes = load_scenes(lev)
            per = 4 + N_A[lev]
            g = max(1, W[lev]//per)
            groups = [eps[i:i+g] for i in range(0, len(eps), g)]
            futs = {}
            t0 = time.time()
            for stage in 'AB':
                for gi, grp in enumerate(groups):
                    if stage == 'B' and ('A', gi) in futs:
                        futs[('A', gi)].result()
                    todo = [e for e in grp if not self.done(e, stage)]
                    if not todo:
                        continue
                    items = self.stage_items(todo, stage, rng)
                    futs[(stage, gi)] = self.gpu.submit(self.run_trials, lev, items, scenes, None, f'{self.exp} {stage}{gi}')
            for f in futs.values():
                f.result()
            todo = [e for e in eps if not self.done(e, 'C')]
            if todo:
                self.run_trials(lev, self.stage_items(todo, 'C', rng), scenes, None, f'{self.exp} C')
            print(f'[{time.strftime("%H:%M")}] {self.exp} {lev}: {len(eps)} episodes done in {(time.time()-t0)/60:.0f} min', flush=True)
            summarise(self.exp, lev)


def summarise(exp, lev):
    tr = [json.loads(l) for l in (OUT/f'{exp}_trials.jsonl').read_text().splitlines()]
    by = {}
    for r in tr:
        if f'_{lev}_' in r['ep']:
            by.setdefault(r['ep'], []).append(r)
    base, best, conf, med = [], [], [], []
    for ep, rs in by.items():
        g = {t: [r['grams'] for r in rs if r['tag'] == t] for t in ('base', 'base_j', 'rand', 'cem', 'conf', 'heur')}
        base.append(np.mean(g['base'] + g['base_j']))
        sel = [r for r in rs if r['tag'] in ('base', 'heur', 'rand', 'cem')]
        b = max(sel, key=lambda r: r['score'])
        best.append(b['grams'])
        conf.append(np.mean([b['grams']] + g['conf']))
        med.append(np.median(g['rand']) if g['rand'] else 0.)
    print(f'   {exp} {lev}: base {np.mean(base):.2f} g | median random edit {np.mean(med):.2f} | best edit {np.mean(best):.2f} '
          f'(confirmed {np.mean(conf):.2f}) over {len(by)} episodes', flush=True)


def build_episodes(exp):
    """Episodes = (scene, error draw). Prepared once (base plan, observation, heuristic edit) and cached."""
    from multiprocessing import get_context
    f = OUT/f'{exp}_episodes.json'
    if f.exists():
        return json.loads(f.read_text())
    eps, obs = [], {}
    pool = get_context('fork').Pool(10, initializer=geo)
    for li, lev in enumerate(LEVELS):
        S = load_scenes(lev)
        for i in range(len(S['surf'])):
            draws = [None] if exp == 'E1' else [k for k in range(E2_DRAWS[lev])]
            for k in draws:
                rng = np.random.default_rng(7000 + 1000*li + 10*i + (k or 0) + (500 if exp == 'E2' else 0))
                if k is None:
                    err = dict(tip=[0., 0.], surf=0., bowl=[0., 0.])
                else:
                    err = dict(tip=[float(rng.uniform(-.004, .004)), float(rng.uniform(-.01, .01))],
                               surf=float(rng.uniform(-.005, .005)), bowl=rng.uniform(-.01, .01, 2).tolist())
                bel = (BOWL - np.array(err['bowl'])).tolist()      # robot believes the bowl is here (true: BOWL)
                eps.append(dict(id=f'{exp}_{lev}_{i:02d}' + ('' if k is None else f'_{k}'), exp=exp, level=lev, scene=i,
                                test=bool(is_test(i)), err=err, bowl_bel=bel, surf_true=float(S['surf'][i]),
                                surf_bel=float(S['surf'][i] + err['surf']), tip=err['tip']))
                obs[eps[-1]['id']] = observation(S['fine'][i], bel, rng)
                eps[-1]['heur_d'] = None
                eps[-1]['_rng'] = int(rng.integers(1 << 30))
    base = pool.map(base_job, [dict(bowl=e['bowl_bel'], surf=e['surf_bel'], tip=e['tip']) for e in eps], chunksize=1)
    pool.close()
    for e, (v, ok) in zip(eps, base):
        S = load_scenes(e['level'])
        e['v_base'], e['base_planned'] = v, ok
        e['heur_d'] = heuristic_edit(S['fine'][e['scene']], e['bowl_bel'], v, np.random.default_rng(e.pop('_rng')))
        b = geo()['bowl']
        e['scal'] = [(e['surf_bel'] - b.z_inner(0.))*100, v[2]*100, (v[0] - e['bowl_bel'][0])*100, float(ok)]
    np.savez_compressed(OUT/f'{exp}_obs.npz', **obs)
    f.write_text(json.dumps(eps))
    for lev in LEVELS:
        L = [e for e in eps if e['level'] == lev]
        print(f'{exp} {lev}: {len(L)} episodes, base plannable {sum(e["base_planned"] for e in L)}', flush=True)
    return eps


def cmd_search(exp):
    from multiprocessing import get_context
    eps = build_episodes(exp)
    pool = get_context('fork').Pool(10, initializer=geo)
    S = Search(exp, pool)
    S.run({lev: [e for e in eps if e['level'] == lev] for lev in LEVELS})
    print(f'{exp}_DONE', flush=True)


# ------------------------------------------------------------------ E3: sim evaluation of learned corrections
def cmd_e3eval():
    from multiprocessing import get_context
    preds = json.loads((OUT/'e3_preds.json').read_text())
    eps = {e['id']: e for x in ('E1', 'E2') for e in build_episodes(x)}
    pool = get_context('fork').Pool(10, initializer=geo)
    S = Search('E3', pool)
    rng = np.random.default_rng(3)
    for lev in LEVELS:
        scenes = load_scenes(lev)
        todo = [(eps[i], v, d) for i, p in preds['residual'].items() if eps[i]['level'] == lev
                for v, d in p.items() if not any(r['tag'] == v for r in S.trials.get(i, []))]
        if not todo:
            continue
        items = []
        for e, v, d in todo:                                       # shrink the edit towards the base if infeasible
            for j in range(2):
                dd = np.array(d, float)
                if j:
                    dd[:2] += rng.uniform(-.05, .05, 2)
                items.append((e, dd, v + ('_j' if j else '')))
        # plan in the pool: try each shrink level, keep the first feasible
        out = []
        for s in (1., .66, .33, 0.):
            need = [k for k in range(len(items)) if k not in dict(out)]
            if not need:
                break
            plans = S.plan_many([S.job(items[k][0], items[k][1]*s) for k in need])
            for k, p in zip(need, plans):
                if p is not None:
                    out.append((k, (s, p)))
        got = dict(out)
        its = [(items[k][0], 'E3', items[k][2], items[k][1]*got[k][0] if k in got else items[k][1],
                got[k][1] if k in got else None) for k in range(len(items))]
        for i in range(0, len(its), W[lev]):
            S.run_trials(lev, its[i:i+W[lev]], scenes, None, f'E3 {lev}')
        print(f'[{time.strftime("%H:%M")}] E3 eval {lev}: {len(its)} trials', flush=True)
    print('E3_DONE', flush=True)


# ------------------------------------------------------------------ E4: few-shot BO adaptation under domain shift
E4_DOMAINS = {'friction 0.3': dict(beans=dict(friction=.3), tip=[0., 0.]),
              'tip 8 mm low (sag)': dict(beans=None, tip=[0., -.008])}
E4_SEQ, E4_STEPS, E4_CANDS = (2, 2, 6) if SMOKE else (6, 10, 32)
E4_CONDS = ['base', 'bo_scratch', 'pre_noadapt', 'pre_adapt']


def cmd_e4():
    from multiprocessing import get_context
    e1 = {e['id']: e for e in build_episodes('E1')}
    obs1 = np.load(OUT/'E1_obs.npz')
    levels = [l for l in ('medium', 'full') if l in LEVELS]
    thin = rescued('thin')
    if thin:
        levels = ['thin'] + levels
    print(f'E4 levels {levels} (thin rescued in E1: {thin})', flush=True)
    pool = get_context('fork').Pool(10, initializer=geo)
    S = Search('E4', pool)
    rng = np.random.default_rng(4)
    state = OUT/'E4_state.json'
    hist = json.loads(state.read_text()) if state.exists() else {}
    if not (OUT/'gp_e4.pt').exists():
        subprocess.run([TPY, '-u', str(HERE/'gp_e4.py'), 'pretrain', str(OUT)], check=True)
    # shifted-domain oracle: random feasible search on 6 scenes per (domain, level)
    for dname, dom in E4_DOMAINS.items():
        for lev in levels:
            key = f'E4o|{dname}|{lev}'
            if any(k.startswith(key) for k in S.trials):
                continue
            scenes = load_scenes(lev)
            eps = [dict(e1[f'E1_{lev}_{i:02d}'], id=f'{key}|{i}', tip=dom['tip']) for i in range(0, min(6, len(scenes['surf'])))]

            def rand(e, rng):
                d = rng.uniform(-1, 1, 8); d[7] = rng.uniform(0, 1)
                return d
            got = S.sample_feasible(eps, rand, 24 if not SMOKE else 3, rng)
            items = []
            for e in eps:
                for t, d in (('base', np.zeros(8)), ('heur', np.array(e['heur_d']))):
                    items.append((e, 'O', t, d, plan_abs(S.job(e, d))))
                items += [(e, 'O', 'rand', d, p) for d, p in got[e['id']]]
            S.run_trials(lev, items, scenes, dom['beans'], f'E4 oracle {dname} {lev}')
    # sequential adaptation: E4_SEQ sequences x E4_CONDS per (domain, level); one scoop per sequence per step
    for t in range(E4_STEPS):
        if hist.get('step', -1) >= t:
            continue
        cands = {}
        for dname, dom in E4_DOMAINS.items():
            for lev in levels:
                ns = len(load_scenes(lev)['surf'])
                for s in range(E4_SEQ):
                    i = (s*(ns//max(E4_SEQ, 1)) + t) % ns
                    e = dict(e1[f'E1_{lev}_{i:02d}'], tip=dom['tip'])
                    cands[(dname, lev, s)] = (e, i)
        eps = [dict(e, id=f'E4|{d}|{l}|{s}|{t}') for (d, l, s), (e, i) in cands.items()]

        def rand(e, rng):
            d = rng.uniform(-1, 1, 8); d[7] = rng.uniform(0, 1)
            return d
        got = S.sample_feasible(eps, rand, E4_CANDS, rng)
        C = {}
        zp = S.plan_many([S.job(e, np.zeros(8)) for e in eps])
        hp = S.plan_many([S.job(e, e['heur_d']) for e in eps])
        for e, z, h in zip(eps, zp, hp):
            lst = [(np.zeros(8), z)] + ([(np.array(e['heur_d']), h)] if h is not None else []) + got[e['id']]
            C[e['id']] = [(d, p) for d, p in lst if p is not None] or [(np.zeros(8), None)]
        req = dict(step=t, history=hist.get('history', []), cands=[])
        for e in eps:
            req['cands'].append(dict(id=e['id'], obs_key=f'E1_{e["level"]}_{e["scene"]:02d}', scal=e['scal'],
                                     d=[np.round(d, 4).tolist() for d, p in C[e['id']]]))
        (OUT/'e4_req.json').write_text(json.dumps(req))
        subprocess.run([TPY, '-u', str(HERE/'gp_e4.py'), 'choose', str(OUT)], check=True)
        choice = json.loads((OUT/'e4_choice.json').read_text())
        new_hist = []
        for dname, dom in E4_DOMAINS.items():
            for lev in levels:
                items = []
                for s in range(E4_SEQ):
                    e = next(x for x in eps if x['id'] == f'E4|{dname}|{lev}|{s}|{t}')
                    for c in E4_CONDS:
                        k = 0 if c == 'base' else int(choice[e['id']][c])
                        d, p = C[e['id']][k]
                        items.append((dict(e, id=f'{e["id"]}|{c}'), 'E4', c, d, p))
                recs = S.run_trials(lev, items, load_scenes(lev), dom['beans'], f'E4 step {t} {dname} {lev}')
                for (e, _, c, d, p), r in zip(items, recs):
                    new_hist.append(dict(domain=dname, level=lev, seq=e['id'].split('|')[3], cond=c, step=t,
                                         obs_key=f'E1_{lev}_{e["scene"]:02d}', scal=e['scal'], d=r['d'], grams=r['grams']))
        hist = dict(step=t, history=hist.get('history', []) + new_hist)
        state.write_text(json.dumps(hist))
        g = {c: np.mean([h['grams'] for h in new_hist if h['cond'] == c]) for c in E4_CONDS}
        print(f'[{time.strftime("%H:%M")}] E4 step {t}: ' + ', '.join(f'{c} {v:.1f} g' for c, v in g.items()), flush=True)
    print('E4_DONE', flush=True)


def rescued(lev):
    """E1 says the thin layer is rescuable if the confirmed best edit averages >= 2 g and beats the base by >= 1 g."""
    f = OUT/'E1_trials.jsonl'
    if not f.exists():
        return False
    by = {}
    for l in f.read_text().splitlines():
        r = json.loads(l)
        if f'_{lev}_' in r['ep']:
            by.setdefault(r['ep'], []).append(r)
    conf, base = [], []
    for rs in by.values():
        sel = [r for r in rs if r['tag'] in ('base', 'heur', 'rand', 'cem')]
        if not sel:
            continue
        b = max(sel, key=lambda r: r['score'])
        conf.append(np.mean([b['grams']] + [r['grams'] for r in rs if r['tag'] == 'conf']))
        base.append(np.mean([r['grams'] for r in rs if r['tag'] in ('base', 'base_j')]))
    return bool(conf) and np.mean(conf) >= 2 and np.mean(conf) - np.mean(base) >= 1


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'settle':
        settle_gpu(sys.argv[2])
    elif cmd == 'scenes':
        cmd_scenes()
    elif cmd == 'search':
        cmd_search(sys.argv[2])
    elif cmd == 'e3eval':
        cmd_e3eval()
    elif cmd == 'e4':
        cmd_e4()
