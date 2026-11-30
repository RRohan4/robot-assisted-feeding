"""Scrape + TRANSIC (sim only; run on Macchiato in ~/scrape_transic with ~/scoop_sim/.venv-gpu2).

Question: on thin layers, does a TRANSIC-style learned correction (CNN residual + gate on the 32x32 wrist heightmap,
trained on oracle corrections) on top of the floor-following scrape with the 20% torque cap, plus a touch-off, clear
the last layer better than the scrape alone?

Base primitive everywhere: soft.py PressPlanner floor scrape (spoon margin -press, real claw/camera margins 20/25 mm),
kp x1 with the thin.py torque cap at 20% on shoulder lift / elbow / wrist flex (insert -> 0.4 s into the lift, ramped out
over 0.6 s), printed spoon (sideways, drop 10, bend 20, neck 31 = transic.DES). GPU physics = thin.py gpu (unchanged).

Edit vector (normalised, +-1): entry dx, dy (+-30 mm), scrape direction (+-3 deg about vertical from radial; with
this 5-DoF arm drags more than ~6 deg off radial have no IK solution),
sweep (+-20 mm), press (+-4 mm about 3 mm), alpha (+-10 deg), extra pitch (+-8 deg), pitch timing (+-0.4).

Errors (E2-style, unknown to the planner): tip (radial +-4 mm, vertical +-10 mm) -> SpoonIK.correction; floor belief
+-5 mm (the planner's bowl is built at table z + err: for a floor scrape the "surface" is the floor); bowl xy +-1 cm.
Touch-off (MODELLED, see cmd_tchk for the rendered check): measures e = floor err + tip dz with Gaussian noise
(sd TOUCH_SD, bias calibrated away) and shifts the believed floor by -e_hat, so the residual vertical error is the noise.

  python -u st.py base            nominal default-entry order -> out/base_order.json
  python -u st.py scenes          extra thin scenes (transic generator, seeds 1036..) -> out/scenes_thin_extra.npz
  python -u st.py tchk            rendered wrist touch-off check on thin layers -> out/tchk.jsonl
  python -u st.py search          oracle search on all episodes (E1, E1T, E2, E2T) -> out/trials.jsonl
  python -u st.py eval            sim-evaluate train_st.py predictions on the test episodes
  python -u st.py seq             emptying sequences -> out/seq.jsonl
  python -u st.py medium          medium-pile secondary check
ST_SMOKE=1 -> tiny counts, outputs in out_smoke/.
"""
import json, os, sys, time, subprocess, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import numpy as np

HOME = Path.home()
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME/'thin_layer_fixes'))
import thin as TH                                        # noqa: E402  (imports soft.py and transic.py)
T, S = TH.T, TH.S
on = T.on
SMOKE = bool(int(os.environ.get('ST_SMOKE', '0')))
OUT = Path(os.environ.get('ST_OUT', HERE/('out_smoke' if SMOKE else 'out')))
OUT.mkdir(parents=True, exist_ok=True)
TH.OUT = OUT
PY = sys.executable
TPY = T.TPY
KP, CAP = 1., .2
NPROC = int(os.environ.get('NPROC', 7))
NAMES = ['dx', 'dy', 'dir', 'sweep', 'press', 'alpha', 'extra', 'timing']
SCALE = np.array([.03, .03, 3., .02, .004, 10., 8., .4])     # dir: off-radial drags are IK-infeasible beyond ~-6/0 deg
LO = np.array([-np.inf, -np.inf, -30., .03, -.002, 25., 0., 0.])
HI = np.array([np.inf, np.inf, 30., .07, .008, 60., 20., 1.])
TOUCH_SD = float(os.environ.get('TOUCH_SD', .003))
N_A, N_B = (4, 3) if SMOKE else (int(os.environ.get('N_A', 20)), int(os.environ.get('N_B', 14)))
N_EXTRA = 2 if SMOKE else int(os.environ.get('N_EXTRA', 64))
WMAX = 320
TYPES = ['E1', 'E1T', 'E2', 'E2T']
LOCK = threading.Lock()


def base_vec(entry):
    return np.array([entry[0], entry[1], 0., .05, .003, T.MOT[0], T.MOT[3], T.MOT[2]])


def apply_edit(vb, d):
    d = np.clip(np.asarray(d, float), -1, 1)
    return np.clip(np.asarray(vb, float) + d*SCALE, LO, HI)


def is_test(scene):
    return scene % 4 == 3


# ------------------------------------------------------------------ planning
def make_pl(bowl_xy, floor_dz, press):
    pl = S.press_planner(bowl_xy, press)
    if floor_dz:
        from feeding.scoop.bowl import Bowl
        G = T.geo()['G']
        b = Bowl.from_json(on.ROOT/G.cfg['bowl_profile'], [float(bowl_xy[0]), float(bowl_xy[1])],
                           G.cfg['table_top_z'] + float(floor_dz))
        pl.bowl = b
        pl.scene.bowl = b
    return pl


def plan_scrape(job):
    """job: bowl (believed xy), floor (believed floor - true, m), tip (radial, dz) = SpoonIK.correction (truth
    injection), v (absolute 8-vector; v[:2] = entry offset from the believed bowl centre), surf (optional, insert
    speed only). -> plan dict | None"""
    from feeding.scoop.controller import ScoopParams, plan_and_solve
    ik = T.geo()['ik']
    try:
        v = np.asarray(job['v'], float)
        pl = make_pl(job['bowl'], job.get('floor', 0.), float(v[4]))
        bowl = np.asarray(job['bowl'], float)
        p = bowl + v[:2]
        ur = p/np.linalg.norm(p)
        th = np.deg2rad(v[2])
        u = np.array([ur[0]*np.cos(th) - ur[1]*np.sin(th), ur[0]*np.sin(th) + ur[1]*np.cos(th)])
        e0 = -np.deg2rad(v[5])
        z_I = pl.clamp_z(p, -1., u, e0) + 1e-5
        surf = float(job['surf']) + float(job.get('floor', 0.)) if job.get('surf') else pl.bowl.z_inner(0.) + .007
        # the nominal "surface" (floor + 7 mm, insert speed only) is soft.py's; Planner.insert_length samples only 6
        # insertion lengths, so feasibility is spotty near the claw limit. If none clears, retry with the surface
        # lowered (= a shorter straight insertion into the same insert end point I).
        for ds in (0., .003, .006, .009, .012):
            P = ScoopParams(float(v[5]), surf - ds - z_I, float(v[3]), float(v[7]), float(v[5] + v[6]))
            entry = SimpleNamespace(p=p, u=u, surface_z=surf - ds, score=0., n_valid=0)
            if pl.insert_length(entry, P) is not None:
                break
        else:
            return None
        ik.correction = tuple(float(x) for x in (job.get('tip') or (0., 0.)))
        wps, phases, dts, info, Q, ok, pe, ae = plan_and_solve(pl, ik, entry, P)
        if not ok:
            return None
        dref = pl.spoon.bowl_center - pl.spoon.tip
        dish = [tip + np.column_stack([a, np.cross(n, a), n]) @ dref for (tip, a, n), ph in zip(wps, phases) if ph == 'drag']
        return dict(Q=np.asarray(Q), dts=np.asarray(dts), phases=list(phases), dish_xy=np.array(dish)[:, :2])
    except Exception as e:
        print('plan error', repr(e), flush=True)
        return None
    finally:
        ik.correction = (0., 0.)


_POOL = {}


def pool():
    if 'p' not in _POOL:
        from multiprocessing import get_context
        _POOL['p'] = get_context('fork').Pool(NPROC, initializer=T.geo)
    return _POOL['p']


def plan_many(jobs):
    return pool().map(plan_scrape, jobs, chunksize=1) if jobs else []


# ------------------------------------------------------------------ scenes
def load_thin():
    """transic thin scenes 0..35 + extra scenes (same generator, seeds 1036..)."""
    z = T.load_scenes('thin')
    piles, fine, surf = list(z['piles']), list(z['fine']), list(z['surf'])
    f = OUT/'scenes_thin_extra.npz'
    if f.exists():
        x = np.load(f)
        piles += list(x['piles']); fine += list(x['fine']); surf += list(x['surf'])
    if SMOKE:
        piles, fine, surf = piles[:4], fine[:4], surf[:4]
    return dict(piles=np.stack(piles), fine=np.stack(fine), surf=np.array(surf))


def cmd_scenes():
    """Extra thin scenes with the transic_sim generator (layout_xy/place/park, GPU settle, wrist render from the
    transic look pose). The render runs in a separate EGL process (render_extra)."""
    f = OUT/'piles_thin_extra.npz'
    if not f.exists():
        n = T.NB['thin']
        sc, cfg, _ = on.make_scene(T.DES, .30, n)
        blk = on.bean_qpos_block(sc)
        q_init = sc.data.qpos.copy()
        init, meta = [], []
        for i in range(36, 36 + N_EXTRA):
            rng = np.random.default_rng(1000 + i)
            kind = T.LAYOUTS[i % len(T.LAYOUTS)]
            k = int(rng.integers(40, 151))
            sc.data.qpos[:] = q_init
            T.place(sc, T.layout_xy(kind, k, rng), rng)
            st = sc.data.qpos[blk].copy()
            st[:k, 0] -= sc.bowl.center[0]; st[:k, 1] -= sc.bowl.center[1]
            init.append(T.park(st, k)); meta.append(dict(kind=kind, n=k, seed=1000 + i))
        spec = OUT/'settle_thin_extra.npz'
        np.savez(spec, init=np.stack(init), n_beans=n, seconds=1.5)
        subprocess.run([PY, '-u', T.__file__, 'settle', str(spec)], check=True)
        piles = np.load(str(spec) + '.out.npy')
        tz = T.geo()['G'].cfg['table_top_z']
        surf, nin = zip(*[T.surface_of(p, tz) for p in piles])
        np.savez_compressed(f, piles=piles.astype(np.float32), surf=np.array(surf), n_in=np.array(nin), meta=json.dumps(meta))
        print(f'settled {len(piles)} extra thin scenes, beans in bowl {np.mean(nin):.0f}', flush=True)
    subprocess.run([PY, '-u', __file__, 'render_extra'], check=True, env=dict(os.environ, MUJOCO_GL='egl'))


def cmd_render_extra():
    z = np.load(OUT/'piles_thin_extra.npz')
    q_look = np.array(json.loads((T.OUT/'look.json').read_text())['q'])
    sc, cfg, _ = on.make_scene(T.DES, .30, T.NB['thin'])
    cam = sc.model.camera('wrist_cam').id
    fine = np.stack([T.render_fine(sc, cam, q_look, p) for p in z['piles']])
    np.savez_compressed(OUT/'scenes_thin_extra.npz', piles=z['piles'], surf=z['surf'], n_in=z['n_in'], fine=fine,
                        meta=z['meta'])
    print(f'rendered {len(fine)} extra scenes; seen {np.mean([T.seen_fraction(x) for x in fine]):.2f}', flush=True)


def cmd_render_states(spec):
    """EGL process: wrist heightmaps (fine grids) of bean states (n, nb, 7) for the sequences."""
    st = np.load(spec)
    q_look = np.array(json.loads((T.OUT/'look.json').read_text())['q'])
    sc, cfg, _ = on.make_scene(T.DES, .30, st.shape[1])
    cam = sc.model.camera('wrist_cam').id
    np.save(spec + '.fine.npy', np.stack([T.render_fine(sc, cam, q_look, p) for p in st]))


def render_states(states, tag):
    spec = OUT/f'states_{tag}.npy'
    np.save(spec, np.stack(states).astype(np.float64))
    subprocess.run([PY, '-u', __file__, 'render_states', str(spec)], check=True, env=dict(os.environ, MUJOCO_GL='egl'))
    fine = np.load(str(spec) + '.fine.npy')
    spec.unlink(); Path(str(spec) + '.fine.npy').unlink()
    return fine


# ------------------------------------------------------------------ default entry (no bean knowledge)
CANDS = [(float(dx), float(dy)) for dx in np.arange(-.045, .0301, .0075) for dy in np.arange(-.03, .0301, .015)]


def cmd_base():
    """The planner's default entry: feasible entries (nominal belief) ordered by how close the drag's dish midpoint
    is to the bowl centre. Per episode the first one that is feasible under its belief/error is the base."""
    plans = plan_many([dict(bowl=T.BOWL.tolist(), v=base_vec(c).tolist()) for c in CANDS])
    rows = []
    for c, p in zip(CANDS, plans):
        if p is not None:
            mid = p['dish_xy'].mean(0)
            rows.append(dict(entry=c, mid=mid.tolist(), dist=float(np.linalg.norm(mid - T.BOWL))))
    rows.sort(key=lambda r: r['dist'])
    (OUT/'base_order.json').write_text(json.dumps(rows, indent=0))
    print(f'{len(rows)}/{len(CANDS)} entries feasible; default {rows[0] if rows else None}', flush=True)


def base_order():
    return [tuple(r['entry']) for r in json.loads((OUT/'base_order.json').read_text())]


def find_base(job, order):
    """First feasible default entry under this belief. Returns (v_base, plan|None)."""
    for k in range(0, len(order), NPROC):
        chunk = order[k:k+NPROC]
        ps = [plan_scrape(dict(job, v=base_vec(c).tolist())) for c in chunk] if len(chunk) == 1 else \
            plan_many([dict(job, v=base_vec(c).tolist()) for c in chunk])
        for c, p in zip(chunk, ps):
            if p is not None:
                return base_vec(c), p
    return base_vec(order[0]), None


def find_base_batch(jobs, order):
    """find_base for many jobs at once (pool-parallel over jobs, first 3 entries tried together)."""
    out = [None]*len(jobs)
    todo = list(range(len(jobs)))
    k = 0
    while todo and k < len(order):
        step = 3
        items = [(j, c) for j in todo for c in order[k:k+step]]
        ps = plan_many([dict(jobs[j], v=base_vec(c).tolist()) for j, c in items])
        for (j, c), p in zip(items, ps):
            if p is not None and out[j] is None:
                out[j] = (base_vec(c), p)
        todo = [j for j in todo if out[j] is None]
        k += step
    return [o if o is not None else (base_vec(order[0]), None) for o in out]


# ------------------------------------------------------------------ depth-rule entry (wrist heightmap)
def heur_edit(fine, bowl_bel, base_plan, rng):
    """Pilot depth rule restricted to the edit box: 60 x 40 mm footprint (long axis along the drag) with the most
    summed bean height, centre within +-30 mm of the base drag's dish midpoint. -> normalised edit (dx, dy only)."""
    if base_plan is None:
        return np.zeros(8)
    h, X, Y = T.heights(fine, bowl_bel, rng)
    b = T.geo()['bowl']
    h = np.clip(np.nan_to_num(h, nan=0.), 0, .05)
    h[np.hypot(X - bowl_bel[0], Y - bowl_bel[1]) > b.rim_radius - .005] = 0.
    D = np.asarray(base_plan['dish_xy'])
    c0 = D.mean(0)
    u = D[-1] - D[0]; u = u/max(np.linalg.norm(u), 1e-9)
    vv = np.array([-u[1], u[0]])
    k = h > 0
    px, py, w = X[k], Y[k], h[k]
    best, bd = -1., (0., 0.)
    for dx in np.arange(-.03, .0301, .002):
        for dy in np.arange(-.03, .0301, .002):
            rx, ry = px - c0[0] - dx, py - c0[1] - dy
            s = w[(np.abs(rx*u[0] + ry*u[1]) < .03) & (np.abs(rx*vv[0] + ry*vv[1]) < .02)].sum()
            if s > best + 1e-9:
                best, bd = s, (dx, dy)
    d = np.zeros(8); d[0], d[1] = bd[0]/.03, bd[1]/.03
    return d


# ------------------------------------------------------------------ episodes
def err_draw(i):
    rng = np.random.default_rng(9000 + i)
    return dict(tip=[float(rng.uniform(-.004, .004)), float(rng.uniform(-.01, .01))], floor=float(rng.uniform(-.005, .005)),
                bowl=rng.uniform(-.01, .01, 2).tolist())


def touch(err, rng):
    """Modelled touch-off: measures e = floor err + tip dz (the vertical offset of the real tip relative to the
    believed floor) with N(0, TOUCH_SD) noise, bias calibrated away. Returns the measured e_hat."""
    return float(err['floor'] + err['tip'][1] + rng.normal(0, TOUCH_SD))


def ep_job(e):
    return dict(bowl=e['bowl_bel'], floor=e['floor_bel'], tip=e['tip'])


def build_episodes():
    f = OUT/'episodes.json'
    if f.exists():
        return json.loads(f.read_text())
    Sc = load_thin()
    order = base_order()
    eps, obs = [], {}
    for i in range(len(Sc['piles'])):
        E = err_draw(i)
        Z = dict(tip=[0., 0.], floor=0., bowl=[0., 0.])
        for typ in TYPES:
            err = E if typ.startswith('E2') else Z
            rng = np.random.default_rng(50000 + 10*i + TYPES.index(typ))
            th = touch(err, rng) if typ.endswith('T') else None
            bel = (T.BOWL - np.array(err['bowl'])).tolist()
            e = dict(id=f'{typ}_{i:03d}', typ=typ, scene=i, test=bool(is_test(i)), err=err, bowl_bel=bel,
                     floor_bel=float(err['floor'] - (th or 0.)), tip=err['tip'], touch=th is not None, e_hat=th)
            obs[e['id']] = T.observation(Sc['fine'][i], bel, rng)
            e['_seed'] = int(rng.integers(1 << 30))
            eps.append(e)
    bases = find_base_batch([ep_job(e) for e in eps], order)
    for e, (v, p) in zip(eps, bases):
        e['v_base'], e['base_planned'] = v.tolist(), p is not None
        e['heur_d'] = heur_edit(Sc['fine'][e['scene']], e['bowl_bel'], p, np.random.default_rng(e.pop('_seed'))).tolist()
        e['scal'] = [(v[0])*100, v[1]*100, (e['e_hat'] or 0.)*100, float(p is not None)]
    np.savez_compressed(OUT/'obs.npz', **obs)
    f.write_text(json.dumps(eps))
    for typ in TYPES:
        L = [e for e in eps if e['typ'] == typ]
        print(f'{typ}: {len(L)} episodes, base plannable {sum(e["base_planned"] for e in L)}', flush=True)
    return eps


# ------------------------------------------------------------------ GPU
def run_gpu(plans, piles, tag, lev='thin', extra=None, keep=False):
    spec = OUT/f'spec_{lev}_{os.getpid()}_{threading.get_ident()}_{int(time.time()*1e3) % 10**8}.npz'
    n = len(plans)
    np.savez(spec, plans=np.array(plans + [None], dtype=object)[:-1], piles=np.stack(piles).astype(np.float64),
             kp=np.full(n, KP), cap=np.full(n, CAP), n_beans=T.NB[lev], design=np.array(T.DES), **(extra or {}))
    rf = Path(str(spec) + '.res.json')
    res = None
    for attempt in range(2):
        rf.unlink(missing_ok=True)
        t = time.time()
        p = subprocess.run([PY, '-u', TH.__file__, 'gpu', str(spec)], timeout=5400)
        res = json.loads(rf.read_text()) if (p.returncode == 0 and rf.exists()) else None
        with LOCK:
            with (OUT/'gpu_batches.jsonl').open('a') as fh:
                fh.write(json.dumps(dict(t=time.strftime('%H:%M:%S'), tag=tag, lev=lev, worlds=n, secs=round(time.time()-t),
                                         ok=res is not None, attempt=attempt)) + '\n')
        if res is not None:
            break
    if not keep:
        spec.unlink(missing_ok=True); rf.unlink(missing_ok=True)
    return res, spec


def outcome(res, k):
    if res is None:
        return dict(planned=True, gpu_fail=True, grams=0., spill=0., f_ema=None, score=0.)
    ok = bool(res['finite'][k])
    g, s = (float(res['grams'][k]), float(res['spill'][k])) if ok else (0., 0.)
    return dict(planned=True, finite=ok, grams=round(g, 3), spill=round(s, 3), f_ema=res['f_ema'][k],
                f_scrape=res['f_scrape'][k], score=round(g - 2*s, 3))


# ------------------------------------------------------------------ oracle search
class Search:
    def __init__(self, name, scenes):
        self.sc = scenes
        self.tf = OUT/f'{name}.jsonl'
        self.gpu = ThreadPoolExecutor(1)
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

    def run_trials(self, items, tag, lev='thin'):
        """items: (ep, stage, tag, d, plan|None)"""
        recs = []
        sim = [it for it in items if it[4] is not None]
        for c in range(0, max(len(sim), 1), WMAX):
            ch = sim[c:c+WMAX]
            res = run_gpu([it[4] for it in ch], [self.sc['piles'][it[0]['scene']] for it in ch], tag, lev)[0] if ch else None
            for k, (ep, stage, tg, d, plan) in enumerate(ch):
                recs.append(dict(ep=ep['id'], stage=stage, tag=tg, d=np.round(d, 4).tolist(), **outcome(res, k)))
        for ep, stage, tg, d, plan in items:
            if plan is None:
                recs.append(dict(ep=ep['id'], stage=stage, tag=tg, d=np.round(d, 4).tolist(), planned=False, grams=0.,
                                 spill=0., f_ema=None, score=0.))
        self.write(recs)
        return recs

    def sample_feasible(self, eps, sampler, n_need, rng):
        got = {e['id']: [] for e in eps}
        for rnd in range(3):
            todo = [e for e in eps if len(got[e['id']]) < n_need]
            if not todo:
                break
            cand = [(e, sampler(e, rng)) for e in todo for _ in range(3*(n_need - len(got[e['id']])))]
            plans = plan_many([dict(ep_job(e), v=apply_edit(e['v_base'], d).tolist()) for e, d in cand])
            for (e, d), p in zip(cand, plans):
                if p is not None and len(got[e['id']]) < n_need:
                    got[e['id']].append((d, p))
        return got

    def stage_items(self, eps, stage, rng):
        items = []
        if stage == 'A':
            hs = [(e, f) for e in eps for f in (1., .66, .33)]
            hp = plan_many([dict(ep_job(e), v=apply_edit(e['v_base'], np.array(e['heur_d'])*f).tolist()) for e, f in hs])
            hsc = {}
            for (e, f), p in zip(hs, hp):
                if p is not None and e['id'] not in hsc:
                    hsc[e['id']] = f
            fixed = []
            for e in eps:
                z = np.zeros(8)
                j = z.copy(); j[:2] = rng.uniform(-.05, .05, 2)
                h = np.array(e['heur_d'])*hsc.get(e['id'], 0.)
                hj = h.copy(); hj[:2] += rng.uniform(-.05, .05, 2)
                fixed += [(e, 'base', z), (e, 'base_j', j), (e, 'heur', h), (e, 'heur_j', hj)]
            plans = plan_many([dict(ep_job(e), v=apply_edit(e['v_base'], d).tolist()) for e, t, d in fixed])
            items = [(e, 'A', t, d, p) for (e, t, d), p in zip(fixed, plans)]
            got = self.sample_feasible(eps, lambda e, r: r.uniform(-1, 1, 8), N_A, rng)
            for e in eps:
                items += [(e, 'A', 'rand', d, p) for d, p in got[e['id']]]
        elif stage == 'B':
            mus = {}
            for e in eps:
                rs = sorted([r for r in self.trials[e['id']] if r['tag'] in ('base', 'heur', 'rand') and r['planned']],
                            key=lambda r: -r['score'])
                el = np.array([r['d'] for r in rs[:5]]) if rs else np.zeros((1, 8))
                mus[e['id']] = (el.mean(0), np.clip(el.std(0) if len(el) > 1 else np.full(8, .5), .15, .6))
            got = self.sample_feasible(eps, lambda e, r: np.clip(mus[e['id']][0] + mus[e['id']][1]*r.normal(size=8), -1, 1),
                                       N_B, rng)
            for e in eps:
                items += [(e, 'B', 'cem', d, p) for d, p in got[e['id']]]
        else:
            jobs = []
            for e in eps:
                b = max([r for r in self.trials[e['id']] if r['tag'] in ('base', 'heur', 'rand', 'cem')], key=lambda r: r['score'])
                for _ in range(2):
                    d = np.array(b['d']); d[:2] += rng.uniform(-.05, .05, 2)
                    jobs.append((e, d))
            plans = plan_many([dict(ep_job(e), v=apply_edit(e['v_base'], d).tolist()) for e, d in jobs])
            items = [(e, 'C', 'conf', d, p) for (e, d), p in zip(jobs, plans)]
        return items

    def done(self, e, stage):
        return any(r['stage'] == stage for r in self.trials.get(e['id'], []))

    def run(self, eps, label):
        rng = np.random.default_rng(int(time.time()) % 2**31)
        g = max(1, WMAX//(4 + N_A))
        groups = [eps[i:i+g] for i in range(0, len(eps), g)]
        t0 = time.time()
        futs = {}
        for gi, grp in enumerate(groups):          # stage A of group gi+1 plans while group gi simulates
            todo = [e for e in grp if not self.done(e, 'A')]
            if todo:
                futs[('A', gi)] = self.gpu.submit(self.run_trials, self.stage_items(todo, 'A', rng), f'{label} A{gi}')
        for f in futs.values():
            f.result()
        print(f'[{time.strftime("%H:%M")}] {label} stage A done ({(time.time()-t0)/60:.0f} min)', flush=True)
        gB = max(1, WMAX//N_B)
        futs = {}
        for gi in range(0, len(eps), gB):
            todo = [e for e in eps[gi:gi+gB] if not self.done(e, 'B')]
            if todo:
                futs[gi] = self.gpu.submit(self.run_trials, self.stage_items(todo, 'B', rng), f'{label} B{gi}')
        for f in futs.values():
            f.result()
        print(f'[{time.strftime("%H:%M")}] {label} stage B done ({(time.time()-t0)/60:.0f} min)', flush=True)
        todo = [e for e in eps if not self.done(e, 'C')]
        its = self.stage_items(todo, 'C', rng) if todo else []
        for c in range(0, len(its), WMAX):
            self.run_trials(its[c:c+WMAX], f'{label} C')
        print(f'[{time.strftime("%H:%M")}] {label} search done ({(time.time()-t0)/60:.0f} min)', flush=True)


def summarise(trials, eps):
    for typ in TYPES:
        b, h, c = [], [], []
        for e in eps:
            if e['typ'] != typ or e['id'] not in trials:
                continue
            rs = trials[e['id']]
            if not any(r['tag'] == 'conf' for r in rs):
                continue
            b.append(np.mean([r['grams'] for r in rs if r['tag'] in ('base', 'base_j')]))
            h.append(np.mean([r['grams'] for r in rs if r['tag'] in ('heur', 'heur_j')]))
            best = max([r for r in rs if r['tag'] in ('base', 'heur', 'rand', 'cem')], key=lambda r: r['score'])
            c.append(np.mean([best['grams']] + [r['grams'] for r in rs if r['tag'] == 'conf']))
        if b:
            print(f'  {typ}: n {len(b)} base {np.mean(b):.2f} g, depth rule {np.mean(h):.2f}, oracle confirmed {np.mean(c):.2f}',
                  flush=True)


def cmd_search():
    eps = build_episodes()
    Sc = load_thin()
    S_ = Search('trials', Sc)
    # order: test episodes first within each type block so the eval set is complete early
    order = sorted(eps, key=lambda e: (not e['test'], e['scene'], TYPES.index(e['typ'])))
    S_.run(order, 'search')
    summarise(S_.trials, eps)
    print('SEARCH_DONE', flush=True)


# ------------------------------------------------------------------ evaluation of learned corrections
def cmd_eval():
    preds = json.loads((OUT/'preds.json').read_text())
    eps = {e['id']: e for e in build_episodes()}
    Sc = load_thin()
    S_ = Search('eval', Sc)
    rng = np.random.default_rng(3)
    todo = [(eps[i], v, d) for i, p in preds['residual'].items() for v, d in p.items()
            if not any(r['tag'] == v for r in S_.trials.get(i, []))]
    items = []
    for e, v, d in todo:
        for j in range(2):
            dd = np.array(d, float)
            if j:
                dd[:2] += rng.uniform(-.05, .05, 2)
            items.append([e, dd, v + ('_j' if j else ''), None, None])
    for s in (1., .66, .33, 0.):                               # shrink towards the base until feasible
        need = [it for it in items if it[4] is None]
        if not need:
            break
        ps = plan_many([dict(ep_job(it[0]), v=apply_edit(it[0]['v_base'], it[1]*s).tolist()) for it in need])
        for it, p in zip(need, ps):
            if p is not None:
                it[3], it[4] = s, p
    its = [(it[0], 'E', it[2], it[1]*(it[3] if it[3] is not None else 1.), it[4]) for it in items]
    for c in range(0, len(its), WMAX):
        S_.run_trials(its[c:c+WMAX], 'eval')
        print(f'[{time.strftime("%H:%M")}] eval {min(c+WMAX, len(its))}/{len(its)}', flush=True)
    print('EVAL_DONE', flush=True)


# ------------------------------------------------------------------ emptying sequences
SEQ_CONDS = ['base_none', 'base_err', 'base_touch', 'res_touch', 'oracle_touch']


def predict(model, obs, scal):
    f = OUT/f'pred_req_{os.getpid()}.npz'
    np.savez(f, obs=np.stack(obs), scal=np.array(scal, np.float32))
    subprocess.run([TPY, '-u', str(HERE/'train_st.py'), 'predict', str(OUT), model, str(f)], check=True)
    d = np.load(str(f) + '.out.npy')
    f.unlink(); Path(str(f) + '.out.npy').unlink()
    return d


def cmd_seq():
    Sc = load_thin()
    order = base_order()
    R = 2 if SMOKE else int(os.environ.get('ROUNDS', 10))
    n_or = 3 if SMOKE else int(os.environ.get('SEQ_ORACLE', 12))
    scenes = [i for i in range(len(Sc['piles'])) if is_test(i)][:2 if SMOKE else 16]
    out = OUT/'seq.jsonl'
    stf = OUT/'seq_state.npz'
    if stf.exists():
        z = np.load(stf, allow_pickle=True)
        state = z['state'].item(); r0 = int(z['round']) + 1
    else:
        state = {(c, i): Sc['piles'][i].astype(np.float64).copy() for c in SEQ_CONDS for i in scenes}
        state = {f'{c}|{i}': v for (c, i), v in state.items()}
        r0 = 0
    n0 = {i: int((Sc['piles'][i][:, 2] > -1).sum()) for i in scenes}
    rng = np.random.default_rng(77)
    for rd in range(r0, R):
        t0 = time.time()
        rng = np.random.default_rng(1000 + rd)
        jobs, meta = [], []
        # residual observations of the res_touch states (EGL subprocess) + torch predictions
        res_d = {}
        if 'res_touch' in SEQ_CONDS:
            fine = render_states([state[f'res_touch|{i}'] for i in scenes], f'r{rd}')
        for c in SEQ_CONDS:
            for k, i in enumerate(scenes):
                E = err_draw(i) if c != 'base_none' else dict(tip=[0., 0.], floor=0., bowl=[0., 0.])
                th = touch(E, rng) if c.endswith('touch') else 0.
                bel = (T.BOWL - np.array(E['bowl'])).tolist()
                e = dict(id=f'{c}|{i}', scene=i, bowl_bel=bel, floor_bel=E['floor'] - th, tip=E['tip'], e_hat=th, cond=c)
                meta.append(e)
        bases = find_base_batch([ep_job(e) for e in meta], order)
        for e, (v, p) in zip(meta, bases):
            e['v_base'], e['base_plan'] = v.tolist(), p
        rm = [e for e in meta if e['cond'] == 'res_touch']
        if rm:
            obs = [T.observation(fine[scenes.index(e['scene'])], e['bowl_bel'], rng) for e in rm]
            scal = [[e['v_base'][0]*100, e['v_base'][1]*100, e['e_hat']*100, float(e['base_plan'] is not None)] for e in rm]
            D = predict('res_t', obs, scal)
            for e, d in zip(rm, D):
                res_d[e['id']] = d
        # candidate plans per (cond, scene)
        items = []                       # (e, tag, d, plan)
        shr = []
        for e in meta:
            if e['cond'] == 'res_touch':
                shr.append(e)
            else:
                items.append((e, 'base', np.zeros(8), e['base_plan']))
        for s in (1., .66, .33, 0.):
            if not shr:
                break
            ps = plan_many([dict(ep_job(e), v=apply_edit(e['v_base'], res_d[e['id']]*s).tolist()) for e in shr])
            nxt = []
            for e, p in zip(shr, ps):
                if p is not None:
                    items.append((e, f'res{s:.2f}', res_d[e['id']]*s, p))
                else:
                    nxt.append(e)
            shr = nxt
        items += [(e, 'res', np.zeros(8), None) for e in shr]
        orc = [e for e in meta if e['cond'] == 'oracle_touch']
        cand = [(e, rng.uniform(-1, 1, 8)) for e in orc for _ in range(3*n_or)]
        ps = plan_many([dict(ep_job(e), v=apply_edit(e['v_base'], d).tolist()) for e, d in cand])
        cnt = {}
        for (e, d), p in zip(cand, ps):
            if p is not None and cnt.get(e['id'], 0) < n_or:
                items.append((e, 'rand', d, p)); cnt[e['id']] = cnt.get(e['id'], 0) + 1
        sim = [it for it in items if it[3] is not None]
        res, spec = run_gpu([it[3] for it in sim], [state[it[0]['id']] for it in sim], f'seq r{rd}',
                            extra=dict(save_state=1), keep=True) if sim else (None, None)
        st = np.load(str(spec) + '.state.npy') if (res is not None and Path(str(spec) + '.state.npy').exists()) else None
        for f in ([spec, Path(str(spec) + '.state.npy'), Path(str(spec) + '.res.json')] if spec else []):
            f.unlink(missing_ok=True)
        by = {}
        for k, it in enumerate(sim):
            o = outcome(res, k)
            by.setdefault(it[0]['id'], []).append((o, k, it))
        rows = []
        for e in meta:
            cands = by.get(e['id'], [])
            if cands:
                o, k, it = max(cands, key=lambda x: x[0]['score'])
                if st is not None and o.get('finite'):
                    state[e['id']] = st[k].astype(np.float64)
                tag, fe = it[1], o['f_ema']
                g = o['grams']
            else:
                tag, fe, g = 'unplanned', None, 0.
            n_left = int((state[e['id']][:, 2] > -1).sum())
            rows.append(dict(round=rd, cond=e['cond'], scene=e['scene'], tag=tag, grams=g, f_ema=fe, n0=n0[e['scene']],
                             n_after=n_left, n_cands=len(cands), e_hat=e['e_hat']))
        with out.open('a') as fh:
            fh.writelines(json.dumps(r) + '\n' for r in rows)
        np.savez(stf, state=np.array(state, dtype=object), round=rd)
        summ = ', '.join(f'{c} {np.mean([r["grams"] for r in rows if r["cond"] == c]):.2f} g / '
                         f'{sum(r["n_after"] for r in rows if r["cond"] == c)} left' for c in SEQ_CONDS)
        print(f'[{time.strftime("%H:%M")}] seq round {rd} ({time.time()-t0:.0f} s): {summ}', flush=True)
    print('SEQ_DONE', flush=True)


# ------------------------------------------------------------------ medium (secondary)
def cmd_medium():
    Sm = T.load_scenes('medium')
    order = base_order()
    n = 2 if SMOKE else int(os.environ.get('NMED', 8))
    eps = []
    for i in range(n):
        E = err_draw(500 + i)
        Z = dict(tip=[0., 0.], floor=0., bowl=[0., 0.])
        for typ in TYPES:
            err = E if typ.startswith('E2') else Z
            rng = np.random.default_rng(60000 + 10*i + TYPES.index(typ))
            th = touch(err, rng) if typ.endswith('T') else None
            bel = (T.BOWL - np.array(err['bowl'])).tolist()
            eps.append(dict(id=f'M{typ}_{i:02d}', typ=typ, scene=i, err=err, bowl_bel=bel, floor_bel=err['floor'] - (th or 0.),
                            tip=err['tip'], surf=float(Sm['surf'][i]), _rng=rng))
    jobs = [dict(ep_job(e), surf=e['surf']) for e in eps]
    bases = find_base_batch(jobs, order)
    S_ = Search('medium', Sm)
    items = []
    for e, (v, p) in zip(eps, bases):
        e['v_base'] = v.tolist()
        h = heur_edit(Sm['fine'][e['scene']], e['bowl_bel'], p, e.pop('_rng'))
        items.append((e, 'M', 'base', np.zeros(8), p))
        for f in (1., .66, .33):
            ph = plan_scrape(dict(ep_job(e), surf=e['surf'], v=apply_edit(v, h*f).tolist()))
            if ph is not None:
                items.append((e, 'M', 'heur', h*f, ph)); break
        else:
            items.append((e, 'M', 'heur', h, None))
    for c in range(0, len(items), 150):
        S_.run_trials(items[c:c+150], 'medium', lev='medium')
    print('MEDIUM_DONE', flush=True)


# ------------------------------------------------------------------ rendered touch-off check on thin layers
def cmd_tchk():
    """Does the wrist-camera touch-off (first frame where the dish-tip band of the spoon footprint is < 0.9 / 0.95
    visible) fire on a one-bean layer? GPU: the base scrape (capped, press 3 mm) with qpos recorded every 25 steps,
    tip error none / 10 mm low / 10 mm high; EGL process: wrist renders of the insert frames (wd.py footprint +
    tip-band visibility)."""
    Sc = load_thin()
    order = base_order()
    scenes = list(range(2 if SMOKE else 16))
    conds = {'none': [0., 0.], 'low10': [0., -.010], 'high10': [0., .010]}
    meta, plans = [], []
    tag = os.environ.get('TCHK_TAG', '')
    press = os.environ.get('TCHK_PRESS')          # probe variant: commanded press past the floor (capped arm stalls)
    for i in scenes:
        for c, tip in conds.items():
            v, p = find_base(dict(bowl=T.BOWL.tolist(), tip=tip), order)
            if p is not None and press:
                v = v.copy(); v[4] = float(press)
                p = plan_scrape(dict(bowl=T.BOWL.tolist(), tip=tip, v=v.tolist()))
            if p is not None:
                meta.append(dict(scene=i, cond=c, tip=tip)); plans.append(p)
    res, spec = run_gpu(plans, [Sc['piles'][m['scene']] for m in meta], 'tchk' + tag,
                        extra=dict(record=np.arange(len(plans)), record_every=25), keep=True)
    np.save(OUT/f'tchk{tag}_rec.npy', np.load(str(spec) + '.rec.npy'))
    ts = .002
    for k, (m, p) in enumerate(zip(meta, plans)):
        _, ph = S.ctrl_rows(p, ts, 0., 2.)
        m['ins'] = [int(np.where(ph == 1)[0][0]), int(np.where(ph == 3)[0][0])]      # insert start .. lift start
        m['drag0'] = int(np.where(ph == 2)[0][0])
        m['win0'] = 0 if tag else m['ins'][0] - 10              # probe: whole descent (approach + insert + drag)
        m['grams'] = res['grams'][k] if res else None
        m['f_ema'] = res['f_ema'][k] if res else None
    (OUT/f'tchk{tag}_meta.json').write_text(json.dumps(meta))
    for f in (spec, Path(str(spec) + '.rec.npy'), Path(str(spec) + '.res.json')):
        f.unlink(missing_ok=True)
    subprocess.run([PY, '-u', __file__, 'tchkimg'], check=True, env=dict(os.environ, MUJOCO_GL='egl'))


def _tchk_one(a):
    import mujoco
    sys.path.insert(0, str(HOME/'wrist_depth'))
    import wd
    m_, frames, pile0 = a
    sc, r, cam = wd.scene_for('thin')
    d, m = sc.data, sc.model
    sp = T.geo()['pts'][3]
    fp = None
    rows = []
    b = sc.bowl
    p0 = pile0[pile0[:, 2] > -1]
    for j, q in enumerate(frames):
        step = j*25
        if step < m_.get('win0', m_['ins'][0] - 10) or step > m_['ins'][1]:
            continue
        if fp is None:
            fp = wd.footprint(sc, r, cam, q[sc.arm_qadr])
        d.qpos[:] = q; d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        pb, Rb = sc.spoon_pose()
        tip = pb + Rb @ sp.tip
        rho = np.hypot(tip[0] - b.center[0], tip[1] - b.center[1])
        floor = float(b.z_inner(min(rho, b.rim_radius)))
        dxy = np.hypot(p0[:, 0] + b.center[0] - tip[0], p0[:, 1] + b.center[1] - tip[1])
        near = dxy < .010
        layer = float(p0[near, 2].max() + wd.RB) if near.any() else None
        cb = cf = False
        for c in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if sc.spoon_body in (b1, b2):
                other = c.geom2 if b1 == sc.spoon_body else c.geom1
                if sc.geom_is_bean[other]:
                    cb = True
                elif m.geom_bodyid[other] == sc.bowl_body:
                    cf = True
        # lowest spoon point above the floor (spoon geometry, not only the tip)
        o = wd.render(sc, r, cam, ('rgb', 'seg'))
        pc, Rc = wd.cam_pose(d, cam)
        hpix = (Rc @ (fp['Pc'] - fp['tip_c']).T)[2]
        vis_seg = wd.spoon_geom_mask(sc, o['seg'])[fp['v'], fp['u']]
        rgb = o['rgb'][fp['v'], fp['u']].astype(int)
        vis_rgb = ~((rgb[:, 0] > rgb[:, 2] + 25) & (rgb[:, 0] > rgb[:, 1] + 15))
        _, _, tip_s, _ = wd.estimate(hpix, vis_seg)
        _, _, tip_r, _ = wd.estimate(hpix, vis_rgb)
        rows.append(dict(step=step, tip_floor_mm=(tip[2] - floor)*1e3, tip_layer_mm=None if layer is None else (tip[2] - layer)*1e3,
                         c_bean=cb, c_floor=cf, tipvis_seg=tip_s, tipvis_rgb=tip_r))
    return dict(m_, frames=rows)


def cmd_tchkimg():
    from multiprocessing import get_context
    tag = os.environ.get('TCHK_TAG', '')
    meta = json.loads((OUT/f'tchk{tag}_meta.json').read_text())
    rec = np.load(OUT/f'tchk{tag}_rec.npy', mmap_mode='r')
    Sc = load_thin()
    args = [(m, np.array(rec[w]), Sc['piles'][m['scene']]) for w, m in enumerate(meta)]
    with get_context('fork').Pool(int(os.environ.get('NREND', 6))) as pl, (OUT/f'tchk{tag}.jsonl').open('w') as fh:
        for k, r in enumerate(pl.imap_unordered(_tchk_one, args)):
            fh.write(json.dumps(r) + '\n'); fh.flush()
            print(f'tchk {k+1}/{len(args)}', flush=True)
    print('TCHK_DONE', flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    fn = dict(base=cmd_base, scenes=cmd_scenes, render_extra=cmd_render_extra, search=cmd_search, eval=cmd_eval,
              seq=cmd_seq, medium=cmd_medium, tchk=cmd_tchk, tchkimg=cmd_tchkimg)
    if cmd == 'render_states':
        cmd_render_states(sys.argv[2])
    else:
        fn[cmd]()
    if 'p' in _POOL:
        _POOL['p'].close()
