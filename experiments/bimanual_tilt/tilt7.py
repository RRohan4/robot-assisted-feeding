"""Exp 5b: breadth-first search over scoop PRIMITIVES for a tilted near-empty bowl (sim only; Macchiato ~/bimanual_tilt,
BT_SET=exp7, BT_OUT=out7). Margin 3-8 mm, 20% torque cap, printed spoon (side mount, drop 10, bend 20), IK: position +
dish normal (tol IK_NORMAL_TOL = 12 deg) + axis elevation, axis yaw free; actual pose re-checked against the bowl.

  python -u tilt7.py map            feasibility map: tilt azimuth x angle -> can the hand-rule roll-scoop be planned,
                                    and does the dish reach the floor (frac press) -> out7/featmap.json, out7/states.json
  python -u tilt7.py key            hand-rule keyframes of variants 1, 2, 6, 7 -> out7/keyframes_v*.png (+ out5/keyframes.png)
  python -u tilt7.py rank           per state x variant: hand rule + local random perturbations on 6 training scenes,
                                    then the hand rule and the best perturbation confirmed on 12 scenes x 2 -> out7/rank.jsonl
  python -u tilt7.py cem            CEM refinement of the top-2 (state, variant) -> out7/cem.jsonl, out7/best7.json
  python -u tilt7.py seq            10-scoop emptying: top-2 + flat -> out7/seq7.jsonl

Variants (V#): see VARIANTS below; V4 (bulldoze) not implemented (two-pass herding needs a second primitive planner).
"""
import json, os, sys, time, pickle
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault('IK_NORMAL_TOL', '12')
import bt                                                  # noqa: E402
if os.environ.get('BOWL_XY'):                              # feasibility map only: bowl elsewhere on the table
    bt.T.BOWL = np.array(json.loads(os.environ['BOWL_XY']), float)
    bt.T._C.clear()
import tilt5 as T5                                         # noqa: E402
import tilt6 as T6                                         # noqa: E402
T, S, TH, on = bt.T, bt.S, bt.TH, bt.on
OUT = bt.OUT
SM = bt.SMOKE
TS = .002
AZ = [45., 67.5, 90., 112.5, 135., 157.5, 180., -157.5, -135., -112.5, -90., -67.5, -45.]     # low-side direction; 0 = away
THS = [10., 15., 20., 25.]
TRAIN = ['thin0', 'thin6', 'thin12', 'ne80_0', 'ne150_0', 'thin3'][:2 if SM else 6]
CONF = ['thin0', 'thin2', 'thin4', 'thin6', 'thin8', 'thin10', 'thin12', 'thin14', 'ne40_1', 'ne80_1', 'ne150_1', 'ne150_2'][:3 if SM else 12]
N_LOCAL = 3 if SM else int(os.environ.get('N_LOCAL', 12))


# ------------------------------------------------------------------ geometry helpers
def geo_pool(tb, d2):
    """Where beans pool in a tilted bowl (no beans needed): centroid of the inner-surface cells within 3 mm of the
    lowest point."""
    F = tb.Fin
    k = np.isfinite(F) & (F < np.nanmin(F) + .003)
    i, j = np.where(k)
    return np.array([tb.x0 + (i.mean() + .5)*tb.CELL, tb.y0 + (j.mean() + .5)*tb.CELL])


def downhill_sdir(pool, phi):
    """sdir for a sweep that moves the dish down the slope (tangential component of the low-side direction)."""
    ur = pool/np.linalg.norm(pool)
    ut = np.array([-ur[1], ur[0]])
    d = np.array([np.cos(np.deg2rad(phi)), np.sin(np.deg2rad(phi))])
    return bool(d @ ut > 0), float(d @ ut)


def hand_rule(theta, sd, **kw):
    """Rohan's rule (V1): roll flat on the slope, 40 mm compliant pan sweep down into the corner (ends 10 mm past the
    pool), press 4 mm, steady roll lifting the leading lip by tilt + 30 deg over 0.5 s, level lift, margin 4 mm."""
    p = dict(dr=0., dt=.010*(1 if sd else -1), L=.04, sdir=sd, press=.004, r0=0., d0=0., droll=min(theta + 30., 70.),
             t_roll=.5, L2=0., margin=.004, lift_el=5., rmatch=1.)
    p.update(kw)
    return p


# ------------------------------------------------------------------ feasibility map
def _map_one(args):
    th, phi = args
    key = json.dumps([th, phi])
    tb = bt.tbowl(key)
    pool = geo_pool(tb, None)
    sd, tang = downhill_sdir(pool, phi)
    out = []
    for d0 in (0., -20.):
        for rm in (1., .5):
            for sdir in ((sd, not sd) if d0 < 0 else (sd,)):
                p = hand_rule(th, sdir, d0=d0, rmatch=rm, dt=.010*(1 if sdir else -1))
                pl = T6.plan6(dict(state=key, pool=pool.tolist(), p=p))
                out.append(dict(d0=d0, rmatch=rm, downhill=sdir == sd, ok=pl is not None,
                                frac=None if pl is None else pl['frac_press'], clear=None if pl is None else pl['clear_med'],
                                roll=None if pl is None else [pl['roll_start'], pl['roll_mid'], pl['roll_end']]))
    return dict(theta=th, phi=phi, pool=(pool - T.BOWL).tolist(), tang=tang, variants=out)


MAPTAG = os.environ.get('MAPTAG', '')


def cmd_map():
    f = OUT/f'featmap{MAPTAG}.json'
    if not f.exists():
        jobs = [(th, phi) for th in (THS[:1] if SM else THS) for phi in (AZ[:3] if SM else AZ)]
        res = bt.pmap(_map_one, jobs)
        f.write_text(json.dumps(res, indent=0))
    res = json.loads(f.read_text())
    print('feasibility map: rows = tilt, cols = low-side azimuth (0 = away, 90 = sidep, -90 = sidem, 180 = toward)')
    print('cell = n plannable hand-rule variants of 6 / best frac press (dish at the floor)')
    print('theta | ' + ' | '.join(f'{a:+.0f}' for a in AZ))
    for th in THS:
        cells = []
        for a in AZ:
            r = next((r for r in res if r['theta'] == th and r['phi'] == a), None)
            if r is None:
                cells.append('-'); continue
            ok = [v for v in r['variants'] if v['ok']]
            cells.append(f"{len(ok)}/{max([v['frac'] for v in ok], default=0):.2f}")
        print(f'{th:.0f} | ' + ' | '.join(cells), flush=True)
    # states for the ranking: sidem20, sidep20 (asked for) + the two best other cells (distinct azimuth >= 45 deg)
    score = {(r['theta'], r['phi']): max([v['frac'] for v in r['variants'] if v['ok']], default=-1) +
             .02*sum(v['ok'] for v in r['variants']) for r in res}
    pick = [(20., -90.), (20., 90.)]
    for (th, a), sc in sorted(score.items(), key=lambda kv: -kv[1]):
        if len(pick) >= 4:
            break
        if sc > 0 and all(abs(((a - b + 180) % 360) - 180) >= 45 for _, b in pick):
            pick.append((th, a))
    states = [[f'az{a:+.0f}t{th:.0f}'.replace('+', 'p').replace('-', 'm'), th, a] for th, a in pick]
    if os.environ.get('WRITE_STATES', '1') == '1':
        (OUT/'states.json').write_text(json.dumps(states))
    print('ranking states:', states, flush=True)


# ------------------------------------------------------------------ variants
def th_phi(key):
    if key in bt.SKEY:
        return bt.STATES[bt.SKEY.index(key)][1:3]
    th, phi = json.loads(key)
    return float(th), float(phi)


def bowl_traj(key, rows_len, events):
    """(T, 7) mocap trajectory: piecewise tilt theta(t) about the state's hinge. events: list of (row0, row1, th0, th1)
    linear ramps, or ('jig', row0, row1, amp, hz)."""
    th0, phi = th_phi(key)
    th = np.full(rows_len, th0)
    for e in events:
        if e[0] == 'jig':
            _, r0, r1, amp, hz = e
            tt = np.arange(r1 - r0)*TS
            th[r0:r1] += amp*np.sin(2*np.pi*hz*tt)
        else:
            r0, r1, a, b = e
            th[r0:r1] = np.linspace(a, b, r1 - r0)
            th[r1:] = b
    cache, out = {}, np.zeros((rows_len, 7))
    for i, x in enumerate(np.round(th, 2)):
        if x not in cache:
            R, t = bt.tilt_tf(float(x), phi)
            cache[x] = np.r_[t, bt.quat_of(R)]
        out[i] = cache[x]
    return out


def row_of(plan, k):
    """ctrl-row index of waypoint k (soft.py ctrl_rows: 0.3 s hold, then round(dt/ts) rows per waypoint)."""
    return int(.3/TS) + int(sum(max(int(round(d/TS)), 1) for d in plan['dts'][1:k+1]))


def insert_hold(plan, r, secs):
    n = int(secs/TS)
    plan['rows'] = np.vstack([plan['rows'][:r], np.repeat(plan['rows'][r:r+1], n, 0), plan['rows'][r:]])
    plan['ph'] = np.r_[plan['ph'][:r], np.full(n, 2, np.int32), plan['ph'][r:]].astype(np.int32)
    return plan


def apply_variant(v, plan, key, extra):
    """Post-process a plan6 plan for variants that add joint-space or bowl motion."""
    if plan is None:
        return None
    rs = row_of(plan, plan['k_sweep_end'])
    if v == 'V5':                                         # rock / shimmy: +-amp deg wrist roll at hz during the sweep
        amp, hz = np.deg2rad(extra.get('amp', 7.)), extra.get('hz', 4.)
        r0 = int(np.where(plan['ph'] == 2)[0][0])
        tt = np.arange(rs - r0)*TS
        env = np.minimum(1., np.minimum(tt, tt[-1] - tt)/.1) if len(tt) else tt
        plan['rows'][r0:rs, 4] += (amp*np.sin(2*np.pi*hz*tt)*env).astype(np.float32)
    elif v == 'V6':                                       # dustpan: dish parked as a dam, arm 2 steepens +dth, then roll
        hold = extra.get('hold', 1.5)
        plan = insert_hold(plan, rs, hold)
        th = th_phi(key)[0]
        plan['mtraj'] = bowl_traj(key, len(plan['rows']), [(rs, rs + int(1./TS), th, th + extra.get('dth', 12.))])
    elif v == 'V7':                                       # arm 2 eases the tilt back while the spoon rolls
        th = th_phi(key)[0]
        r1 = int(np.where(plan['ph'] == 2)[0][-1])
        plan['mtraj'] = bowl_traj(key, len(plan['rows']), [(rs, max(r1, rs + 2), th, th - extra.get('dth', 10.))])
    elif v == 'V8':                                       # arm 2 jiggles the bowl during the sweep
        r0 = int(np.where(plan['ph'] == 1)[0][0])
        plan['mtraj'] = bowl_traj(key, len(plan['rows']), [('jig', r0, rs, extra.get('amp', 2.5), extra.get('hz', 4.))])
    return plan


VARIANTS = {
    'V1': 'roll-scoop as drawn: sweep down the slope into the corner, then roll up',
    'V2': 'corner-only roll: dish placed in the corner under the pool, roll, no drag',
    'V3': 'wall scrape: sweep the lip past the pool into/up the low wall (pan continues 15 mm during the roll)',
    'V5': 'rock/shimmy: V1 + wrist-roll oscillation +-7 deg at 4 Hz during the sweep',
    'V6': 'dustpan: dish parked flat in the corner as a dam, arm 2 steepens the tilt +12 deg (1 s), then roll up + lift',
    'V7': 'tilt-during-roll: V1 while arm 2 eases the tilt back 10 deg during the roll',
    'V8': 'tap/jiggle: V1 while arm 2 jiggles the bowl +-2.5 deg at 4 Hz during the sweep',
    'V10': 'radial steep scrape at the pool (the exp-1 floor scrape primitive, alpha 43 deg, press 3 mm) under the new '
           '3-8 mm margin: the only primitive known to work on flat; checks whether any roll primitive beats it',
}


def variant_params(v, theta, sd):
    """Hand-rule parameters per variant (plan6 parameter dict + post-processing extras)."""
    if v == 'V2':
        return hand_rule(theta, sd, L=.006, dt=.012*(1 if sd else -1)), {}
    if v == 'V3':
        return hand_rule(theta, sd, L=.03, dt=.022*(1 if sd else -1), L2=.015, t_roll=.7), {}
    if v == 'V6':
        return hand_rule(theta, sd, L=.006, dt=.012*(1 if sd else -1)), dict(dth=12., hold=1.5)
    if v == 'V7':
        return hand_rule(theta, sd, t_roll=.8), dict(dth=10.)
    if v == 'V5':
        return hand_rule(theta, sd), dict(amp=7., hz=4.)
    if v == 'V8':
        return hand_rule(theta, sd), dict(amp=2.5, hz=4.)
    return hand_rule(theta, sd), {}


def perturb(p, rng, scale=1.):
    q = dict(p)
    sig = dict(dr=.008, dt=.008, L=.01, press=.002, r0=6., d0=8., droll=12., t_roll=.2, margin=.0015, rmatch=.25)
    lo = dict(dr=-.03, dt=-.035, L=.004, press=0., r0=-20., d0=-30., droll=15., t_roll=.15, margin=.003, rmatch=.3)
    hi = dict(dr=.03, dt=.035, L=.07, press=.008, r0=20., d0=10., droll=75., t_roll=1., margin=.008, rmatch=1.)
    for k, s_ in sig.items():
        q[k] = float(np.clip(q[k] + rng.normal(0, s_*scale), lo[k], hi[k]))
    if q.get('L2', 0) > 0:
        q['L2'] = float(np.clip(q['L2'] + rng.normal(0, .005*scale), 0., .025))
    return q


def plan_v(job):
    """job: state, pool, v, p, extra -> plan (post-processed) | None. V10 uses the exp-4 radial planner."""
    v = job['v']
    if v == 'V10':
        import tilt4 as T4
        p4 = dict(dr=job['p'].get('dr', 0.), dt=job['p'].get('dt', 0.), spoon_in=False, pull=False, L=.05,
                  press=job['p'].get('press', .003), d0=-43. + job['p'].get('d0', 0.), d1=-30. + job['p'].get('d0', 0.),
                  lift_el=5., lift_t=.3, flick=False, f_amp=0., f_dur=.1, f_t=0., sweep=False, roll=0.)
        T4.S.press_planner.__defaults__ = ((job['p'].get('margin', .004), job['p'].get('margin', .004) + .004),)
        return T4.plan4(dict(state=job['state'], pool=job['pool'], p=p4, jitter=job.get('jitter', (0., 0.))))
    pl = T6.plan6(dict(state=job['state'], pool=job['pool'], p=job['p'], jitter=job.get('jitter', (0., 0.))))
    return apply_variant(v, pl, job['state'], job.get('extra', {}))


def run_items(items, P, tag):
    """items: list of (meta, job). Plans in the pool, simulates, returns rows."""
    plans = bt.pmap(plan_v, [j for _, j in items])
    rows, sims = [], []
    for (meta, job), pl in zip(items, plans):
        if pl is None:
            rows.append(dict(meta, planned=False, grams=0., spill=0., n_lift=0, n_in=int((P[(job['state'], meta['scene'])][:, 2] > -1).sum())))
        else:
            sims.append((meta, job, pl))
    for c in range(0, len(sims), bt.WMAX):
        ch = sims[c:c+bt.WMAX]
        res, _ = bt.run_gpu([pl for _, _, pl in ch], [P[(j['state'], m['scene'])] for m, j, _ in ch], [j['state'] for _, j, _ in ch],
                            [bt.CAP]*len(ch), f'{tag} {c}')
        for k, (m, j, pl) in enumerate(ch):
            n_in = int((P[(j['state'], m['scene'])][:, 2] > -1).sum())
            r = dict(m, planned=True, n_in=n_in, frac_press=pl.get('frac_press'), roll=[pl.get('roll_start'), pl.get('roll_mid'), pl.get('roll_end')])
            if res is None:
                r.update(grams=0., spill=0., n_lift=0, gpu_fail=True)
            else:
                ok = bool(res['finite'][k])
                r.update(grams=res['grams'][k] if ok else 0., spill=res['spill'][k] if ok else 0., n_lift=res['n_lift'][k] if ok else 0,
                         f_ema=res['f_ema'][k], f_arm=res['f_arm'][k], finite=ok)
            rows.append(r)
    return rows


def summarize(rows):
    g = np.mean([r['grams'] for r in rows]); sp = np.mean([r['spill'] for r in rows])
    frac = np.sum([r['n_lift'] for r in rows])/max(np.sum([r['n_in'] for r in rows]), 1)
    fe = [r['f_ema'] for r in rows if r.get('f_ema') is not None]
    fa = [r['f_arm'] for r in rows if r.get('f_arm') is not None]
    fp = [r['frac_press'] for r in rows if r.get('frac_press') is not None]
    return dict(grams=float(g), spill=float(sp), frac_removed=float(frac), feas=sum(r['planned'] for r in rows), n=len(rows),
                f_med=float(np.median(fe)) if fe else None, f_max=float(np.max(fe)) if fe else None,
                f_arm_max=float(np.max(fa)) if fa else None, frac_press=float(np.mean(fp)) if fp else None)


def cmd_rank():
    P, base = bt.load_settled()
    F = bt.load_fine()
    out = OUT/'rank.jsonl'
    done = {(r['state'], r['v'], r['stage']) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    states = [k for k in bt.SKEY]
    rng = np.random.default_rng(7)
    for key in states:
        th, phi = bt.STATES[bt.SKEY.index(key)][1:3]
        pools = {nm: T5.pool_xy(F[(key, nm)], key) for nm in set(TRAIN + CONF)}
        sd = downhill_sdir(pools[TRAIN[0]], phi if key != 'flat' else 90.)[0]
        for v in [x for x in VARIANTS if not os.environ.get('VARS') or x in os.environ['VARS'].split(',')]:
            if (key, v, 'C') in done:
                continue
            t0 = time.time()
            p0, ex = variant_params(v, th, sd)
            cands = [('rule', p0)] + [(f'loc{i}', perturb(p0, rng)) for i in range(N_LOCAL)]
            items = [(dict(state=key, v=v, cand=cn, scene=nm, stage='A', p=p), dict(state=key, pool=pools[nm].tolist(), v=v, p=p, extra=ex))
                     for cn, p in cands for nm in TRAIN]
            rowsA = run_items(items, P, f'{key} {v} A')
            byc = {cn: summarize([r for r in rowsA if r['cand'] == cn]) for cn, _ in cands}
            best = max([cn for cn, _ in cands if cn != 'rule'], key=lambda cn: byc[cn]['grams'] - byc[cn]['spill'])
            conf = [('rule', p0), (best, dict(cands)[best])]
            items = [(dict(state=key, v=v, cand=cn, scene=nm, stage='C', p=p, rep=rep),
                      dict(state=key, pool=pools[nm].tolist(), v=v, p=p, extra=ex,
                           jitter=(0., 0.) if rep == 0 else tuple(rng.uniform(-.0015, .0015, 2))))
                     for cn, p in conf for nm in CONF for rep in (0, 1)]
            rowsC = run_items(items, P, f'{key} {v} C')
            with out.open('a') as fh:
                fh.write(json.dumps(dict(state=key, v=v, stage='A', cands={cn: byc[cn] for cn in byc},
                                         params={cn: p for cn, p in cands})) + '\n')
                for cn, p in conf:
                    fh.write(json.dumps(dict(state=key, v=v, stage='C', cand=cn, p=p, extra=ex,
                                             **summarize([r for r in rowsC if r['cand'] == cn]))) + '\n')
            sr, sb = summarize([r for r in rowsC if r['cand'] == 'rule']), summarize([r for r in rowsC if r['cand'] == best])
            print(f'[{time.strftime("%H:%M")}] {key} {v}: rule {sr["grams"]:.2f} g ({sr["frac_removed"]*100:.1f}%, feas {sr["feas"]}/{sr["n"]}), '
                  f'best local {sb["grams"]:.2f} g ({sb["frac_removed"]*100:.1f}%, feas {sb["feas"]}/{sb["n"]}), train feas '
                  f'{byc["rule"]["feas"]}/{byc["rule"]["n"]} ({time.time()-t0:.0f} s)', flush=True)
    print('RANK_DONE', flush=True)


# ------------------------------------------------------------------ keyframes
def cmd_key():
    """Hand rule of V1, V2, V6, V7 on the first side state (sidem20 if present), one scene; GPU record + EGL render."""
    import subprocess
    P, base = bt.load_settled()
    F = bt.load_fine()
    key = os.environ.get('KEYSTATE', next((k for k in bt.SKEY if k.startswith('azm90')), bt.SKEY[-1]))
    nm = os.environ.get('KEYSCENE', 'thin12')
    th, phi = bt.STATES[bt.SKEY.index(key)][1:3]
    pool = T5.pool_xy(F[(key, nm)], key)
    sd = downhill_sdir(pool, phi)[0]
    out = {}
    for v in ('V1', 'V2', 'V6', 'V7'):
        p, ex = variant_params(v, th, sd)
        pl = None
        for d0 in (p['d0'], -15., -25.):                 # first plannable of the rule / steeper-pitch fallbacks
            for rm in (1., .5):
                pl = plan_v(dict(state=key, pool=pool.tolist(), v=v, p=dict(p, d0=d0, rmatch=rm), extra=ex))
                if pl is not None:
                    out[v] = dict(d0=d0, rmatch=rm); break
            if pl is not None:
                break
        if pl is None:
            print(f'{v}: hand rule not plannable on {key}/{nm}', flush=True); continue
        res, spec = bt.run_gpu([pl], [P[(key, nm)]], [key], [bt.CAP], f'key7 {v}', extra=dict(record=np.arange(1), record_every=25), keep=True)
        (OUT/f'key7_{v}.pkl').write_bytes(pickle.dumps(pl))
        print(f'{v} on {key}/{nm} (d0 {out[v]["d0"]}, rmatch {out[v]["rmatch"]}): grams {res and res["grams"]}, F {res and res["f_ema"]}, '
              f'roll {pl["roll_start"]:.0f} -> {pl["roll_mid"]:.0f} -> {pl["roll_end"]:.0f} deg, frac press {pl["frac_press"]:.2f}', flush=True)
        subprocess.run([bt.PY, '-u', __file__, 'keyimg7', str(spec)], check=True,
                       env=dict(os.environ, MUJOCO_GL='egl', KEY7=json.dumps([key, nm, v])))
    (OUT/'key7_meta.json').write_text(json.dumps(dict(state=key, scene=nm, used=out)))


def keyimg7(spec):
    import mujoco
    from PIL import Image, ImageDraw
    key, nm, v = json.loads(os.environ['KEY7'])
    pl = pickle.loads((OUT/f'key7_{v}.pkl').read_bytes())
    rec = np.load(spec + '.rec.npy')
    res = json.loads(Path(spec + '.res.json').read_text())
    sc, cfg, _ = on.make_scene(T.DES, .30, bt.NB)
    sc = bt.mocap_scene(sc)
    m, d = sc.model, sc.data
    m.vis.global_.offwidth, m.vis.global_.offheight = 960, 720
    r = mujoco.Renderer(m, 300, 400)
    R_, t_ = bt.tf_of(key)
    ph = pl['ph']
    steps = np.arange(rec.shape[1])*25
    d2 = np.where(ph == 2)[0]; l3 = np.where(ph == 3)[0]
    rs = row_of(pl, pl['k_sweep_end']) if v not in ('V6',) else int(d2[len(d2)//2])
    pick = [int(np.where(ph == 1)[0][-1]), min(rs, int(d2[-1])), int(d2[-1]), int(l3[int(len(l3)*.6)])]
    names = ['dish on the slope', 'end of sweep / dam', 'end of roll', 'lift']
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = np.r_[pl['end'], sc.bowl.center[2] - .04]
    cam.distance, cam.azimuth, cam.elevation = .40, 180., -15.
    tiles_all = []
    for view in ('side_cam', 'handle'):
        tiles = []
        for name, st in zip(names, pick):
            f = min(int(np.argmin(np.abs(steps - st))), rec.shape[1] - 1)
            if 'mtraj' in pl:
                mt = pl['mtraj'][min(st, len(pl['mtraj']) - 1)]
                d.mocap_pos[0], d.mocap_quat[0] = mt[:3], mt[3:]
            else:
                bt.set_bowl_cpu(sc, R_, t_)
            d.qpos[:] = rec[0, f]
            mujoco.mj_forward(m, d)
            r.update_scene(d, camera='side_cam' if view == 'side_cam' else cam)
            im = Image.fromarray(r.render().copy())
            ImageDraw.Draw(im).text((6, 6), f'{v} {name} ({view})', fill=(255, 255, 255))
            tiles.append(np.asarray(im))
        tiles_all.append(np.concatenate(tiles, 1))
    img = np.concatenate(tiles_all, 0)
    Image.fromarray(img).save(OUT/f'keyframes_{v}.png')
    print('wrote', f'keyframes_{v}.png', 'grams', res['grams'], flush=True)


def cmd_selftest():
    tb = bt.tbowl(json.dumps([20., -90.]))
    pool = geo_pool(tb, None)
    for v in ('V1', 'V2', 'V6', 'V10'):
        p, ex = variant_params(v, 20., downhill_sdir(pool, -90.)[0])
        for d0 in (0., -20.):
            pl = plan_v(dict(state=json.dumps([20., -90.]), pool=pool.tolist(), v=v, p=dict(p, d0=d0), extra=ex)) if v not in ('V6',) else None
            print('selftest', v, d0, 'ok' if pl else 'none', flush=True)
    print('SELFTEST_DONE', flush=True)


def ranked():
    rows = [json.loads(l) for l in (OUT/'rank.jsonl').read_text().splitlines()] if (OUT/'rank.jsonl').exists() else []
    return [r for r in rows if r['stage'] == 'C']


def cmd_cem():
    """CEM (2 rounds x 16) around the best confirmed candidate of the top-2 tilted (state, variant) pairs and the best
    flat pair; then confirm on all 25 scenes x 2."""
    P, base = bt.load_settled()
    F = bt.load_fine()
    C = ranked()
    bestf = OUT/'best7.json'
    best = json.loads(bestf.read_text()) if bestf.exists() else {}
    tilted = sorted([r for r in C if r['state'] != 'flat'], key=lambda r: -(r['grams'] - r['spill']))
    picks, seen = [], set()
    for r in tilted:
        if (r['state'], r['v']) not in seen:
            picks.append(r); seen.add((r['state'], r['v']))
        if len(picks) == int(os.environ.get('CEM_TOP', 2)):
            break
    fl = sorted([r for r in C if r['state'] == 'flat'], key=lambda r: -(r['grams'] - r['spill']))
    if fl:
        picks.append(fl[0])
    rng = np.random.default_rng(3)
    for r0 in picks:
        tag = f"{r0['state']}|{r0['v']}"
        if tag in best:
            continue
        key, v, ex = r0['state'], r0['v'], r0.get('extra', {})
        pools = ({nm: T5.pool_xy(F[(key, nm)], key) for nm in base} if key == 'flat' or os.environ.get('POOL_RULE') != 'geo'
                 else {nm: geo_pool(bt.tbowl(key), None) for nm in base})
        mu = dict(r0['p'])
        hist = [(mu, r0['grams'] - r0['spill'])]
        for it in range(1 if SM else int(os.environ.get('CEM_ROUNDS', 2))):
            cands = [perturb(mu, rng, scale=.7 if it else 1.) for _ in range(4 if SM else int(os.environ.get('CEM_N', 16)))]
            items = [(dict(state=key, v=v, cand=i, scene=nm, stage='cem'), dict(state=key, pool=pools[nm].tolist(), v=v, p=p, extra=ex))
                     for i, p in enumerate(cands) for nm in TRAIN]
            rows = run_items(items, P, f'cem {tag} {it}')
            for i, p in enumerate(cands):
                sm = summarize([x for x in rows if x['cand'] == i])
                hist.append((p, sm['grams'] - sm['spill']))
            el = sorted(hist, key=lambda h: -h[1])[:4]
            mu = {k: (float(np.mean([e[0][k] for e in el])) if isinstance(el[0][0][k], float) else el[0][0][k]) for k in el[0][0]}
        conf = [('cem_mean', mu), ('cem_best', sorted(hist, key=lambda h: -h[1])[0][0]), ('ranked', dict(r0['p']))]
        items = [(dict(state=key, v=v, cand=cn, scene=nm, stage='C2', rep=rep),
                  dict(state=key, pool=pools[nm].tolist(), v=v, p=p, extra=ex,
                       jitter=(0., 0.) if rep == 0 else tuple(rng.uniform(-.0015, .0015, 2))))
                 for cn, p in conf for nm in (base[:3] if SM else base) for rep in (0, 1)]
        rows = run_items(items, P, f'cem {tag} conf')
        sums = {cn: summarize([x for x in rows if x['cand'] == cn]) for cn, _ in conf}
        bc = max(sums, key=lambda cn: sums[cn]['grams'] - sums[cn]['spill'])
        best[tag] = dict(state=key, v=v, extra=ex, p=dict(conf)[bc], which=bc, **sums[bc], all=sums)
        bestf.write_text(json.dumps(best, indent=1))
        with (OUT/'cem.jsonl').open('a') as fh:
            fh.write(json.dumps(dict(tag=tag, sums=sums)) + '\n')
        print(f'[{time.strftime("%H:%M")}] CEM {tag}: {sums[bc]["grams"]:.2f} g ({sums[bc]["frac_removed"]*100:.1f}% removed) [{bc}]', flush=True)
    print('CEM_DONE', flush=True)


def cmd_seq():
    best = json.loads((OUT/'best7.json').read_text())
    P, base = bt.load_settled()
    R = 2 if SM else int(os.environ.get('ROUNDS', 10))
    sc = base[:3] if SM else base
    out = OUT/'seq7.jsonl'
    stf = OUT/'seq7_state.pkl'
    if stf.exists():
        z = pickle.loads(stf.read_bytes()); state, r0 = z['state'], z['round'] + 1
    else:
        state = {(tag, nm): P[(b['state'], nm)].copy() for tag, b in best.items() for nm in sc}; r0 = 0
    n0 = {i: int((state[i][:, 2] > -1).sum()) for i in state} if r0 == 0 else pickle.loads(stf.read_bytes())['n0']
    for rd in range(r0, R):
        t0 = time.time()
        ids = list(state)
        fine = bt.render_states([state[i] for i in ids], [best[i[0]]['state'] for i in ids], f's7r{rd}')
        items = []
        for i, f in zip(ids, fine):
            b = best[i[0]]
            pool = geo_pool(bt.tbowl(b['state']), None) if (os.environ.get('POOL_RULE') == 'geo' and b['state'] != 'flat') else T5.pool_xy(f, b['state'])
            items.append((dict(tag=i[0], scene=i[1]), dict(state=b['state'], pool=pool.tolist(), v=b['v'], p=b['p'], extra=b['extra'])))
        plans = bt.pmap(plan_v, [j for _, j in items])
        sims = [(m, j, pl) for (m, j), pl in zip(items, plans) if pl is not None and (state[(m['tag'], m['scene'])][:, 2] > -1).any()]
        rows = {(m['tag'], m['scene']): dict(round=rd, tag=m['tag'], scene=m['scene'], n0=n0[(m['tag'], m['scene'])],
                                             n_before=int((state[(m['tag'], m['scene'])][:, 2] > -1).sum()), grams=0., n_lift=0, planned=False)
                for m, _ in items}
        for c in range(0, len(sims), bt.WMAX):
            ch = sims[c:c+bt.WMAX]
            res, spec = bt.run_gpu([pl for _, _, pl in ch], [state[(m['tag'], m['scene'])] for m, _, _ in ch], [j['state'] for _, j, _ in ch],
                                   [bt.CAP]*len(ch), f'seq7 r{rd}', extra=dict(save_state=1), keep=True)
            stp = Path(str(spec) + '.state.npy')
            st = np.load(stp) if (res is not None and stp.exists()) else None
            for x in (spec, stp, Path(str(spec) + '.res.json')):
                x.unlink(missing_ok=True)
            for k, (m, j, pl) in enumerate(ch):
                i = (m['tag'], m['scene'])
                rows[i]['planned'] = True
                if res is not None and res['finite'][k] and st is not None:
                    state[i] = st[k].astype(np.float64)
                    rows[i].update(grams=res['grams'][k], spill=res['spill'][k], n_lift=res['n_lift'][k], f_ema=res['f_ema'][k])
        for i in ids:
            rows[i]['n_after'] = int((state[i][:, 2] > -1).sum())
        with out.open('a') as fh:
            fh.writelines(json.dumps(r) + '\n' for r in rows.values())
        stf.write_bytes(pickle.dumps(dict(state=state, round=rd, n0=n0)))
        print(f'[{time.strftime("%H:%M")}] seq7 round {rd} ({time.time()-t0:.0f} s): ' +
              '; '.join(f"{t} {np.mean([r['grams'] for r in rows.values() if r['tag'] == t]):.2f} g" for t in best), flush=True)
    print('SEQ7_DONE', flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'keyimg7':
        keyimg7(sys.argv[2])
    else:
        dict(map=cmd_map, rank=cmd_rank, key=cmd_key, selftest=cmd_selftest, cem=cmd_cem, seq=cmd_seq)[cmd]()
    if 'p' in bt._POOL:
        bt._POOL['p'].close()
