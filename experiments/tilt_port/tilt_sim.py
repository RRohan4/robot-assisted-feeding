"""Sim check of the PORTED tilted-bowl code (src/feeding/scoop/tilt.py) in the bimanual_tilt GPU harness (MuJoCo Warp,
capsule beans, per-world tilted static bowl, exact torque clamp). Sim only, Macchiato; run from ~/feeding_tilt:

  BT_SET=exp7 IK_NORMAL_TOL=12 DESIGN="[0.01, 20.0, 0.031, -90.0, -0.0215]" BT_OUT=~/feeding_tilt/experiments/tilt_port/out \
      ~/scoop_sim/.venv-gpu2/bin/python -u experiments/tilt_port/tilt_sim.py [port|seq]

port: (1) my TiltedBowl.hinged vs bt.TiltedBowl floor fields, (2) my plan_v10 vs tilt4.plan4 joint paths for the final
      wedge recipe (15 deg, sim az -45).
seq:  N_ROUNDS scoops per condition on N_SCENES of the 25 last-layer scenes (settled flat in ~/bimanual_tilt/out11,
      carried into each tilt and re-settled): V10 (20% cap) and the plain stiff scoop (side_base, real margins
      5/15/20 mm, entry from the bean map relative to the tilted floor), tilt 0 / 15 / 25 / 35 deg, low side at sim az -45
      (the sim's recommendation) and 180 (toward the spoon arm). Sim world: bowl at (0.30, 0), so sim az = rel az.
"""
import importlib.util
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.home()/'bimanual_tilt'))
import bt                                                   # noqa: E402  (puts scoop_gpu/src's `feeding` on the path)
import tilt9 as T9                                          # noqa: E402
T, S = bt.T, bt.S
import feeding.scoop                                        # noqa: E402,F401
_spec = importlib.util.spec_from_file_location('feeding.scoop.tilt', HERE.parents[1]/'src/feeding/scoop/tilt.py')
TL = importlib.util.module_from_spec(_spec)
sys.modules['feeding.scoop.tilt'] = TL
_spec.loader.exec_module(TL)

OUT = bt.OUT
N_ROUNDS = int(os.environ.get('N_ROUNDS', 3))
N_SCENES = int(os.environ.get('N_SCENES', 7))
RECIPE = dict(TL.V10)
SIDE_BASE = [39.3, .025, .05, .21, 41.8]
_TB = {}


def mytb(theta, phi):
    k = (round(float(theta), 2), round(float(phi), 2))
    if k not in _TB:
        _TB[k] = TL.TiltedBowl.hinged(T.geo()['bowl'], bt.profile(), theta, phi, bt.table_z(), foot_r=bt.RF)
    return _TB[k]


def plan_job(job):
    """job: mode, theta, phi, pile (bowl-relative bean states) -> dict(Q, dts, phases, info) | None"""
    from feeding.scoop.controller import ScoopParams
    try:
        tb = mytb(job['theta'], job['phi'])
        ik = T.geo()['ik']
        ik.correction = (0., 0.)
        if job['mode'] in ('v10', 'hover'):
            rec = RECIPE if job['mode'] == 'v10' else dict(RECIPE, press=-.005, margin=.015, lift_wall=.005)
            m = rec['margin']
            pl = S.press_planner(T.BOWL, rec['press'], (m, m + .004 if job['mode'] == 'v10' else .02))
            pl.bowl = pl.scene.bowl = tb
            pl.cfg['wall_margin_lift'] = rec['lift_wall']
            pool = tb.low_point() if job['theta'] > 0 else T.BOWL + np.array([0., -.01])
            plan, why = TL.plan_tilt_scrape(pl, ik, pool, rec)
            if plan is None:
                return dict(fail=why)
        else:
            pl, ns = T.make_planner(T.BOWL, 0.)
            pl.cfg.update(wall_margin=.005, claw_margin=.015, claw_margin_lift=.02)
            pl.bowl = ns.bowl = tb
            c0 = T.geo()['bowl'].center
            p = np.asarray(job['pile'])
            p = p[p[:, 2] > -1]
            pts = p[:, :3] + [c0[0], c0[1], .0035]
            dmap, _ = TL.bean_depth_map_tilted(pts, tb)
            pool = TL.bean_pool(dmap, tb)
            P = ScoopParams(*SIDE_BASE)
            e, Pu, plan = TL.plan_tilt_scoop(pl, ik, dmap, tb, P, pl.cfg, pool=pool,
                                             depths=[.025, .022, .019, .016, .013, .01, .007],
                                             sweeps=[.05, .035, .02])
            if plan is None:
                return dict(fail='no entry / IK')
        wps, phases, dts, info, Q, ok, pe, ae = plan
        info = {k: v for k, v in info.items() if isinstance(v, (int, float, bool, str, list))}
        return dict(Q=np.asarray(Q), dts=np.asarray(dts), phases=list(phases), info=info)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return dict(fail=repr(e))


def gpu_run(plans, piles, poses, caps):
    spec = OUT/f'specP_{os.getpid()}_{int(time.time()*1e3) % 10**8}.npz'
    n = len(plans)
    np.savez(spec, plans=np.array(plans + [None], dtype=object)[:-1], piles=np.stack(piles).astype(np.float64),
             kp=np.ones(n), cap=np.asarray(caps, float), n_beans=bt.NB, R=np.stack([p[0] for p in poses]),
             t=np.stack([p[1] for p in poses]), save_state=1)
    rf = Path(str(spec) + '.res.json')
    res = st = None
    for _ in range(2):
        rf.unlink(missing_ok=True)
        if bt.run_sub('gpu', spec) and rf.exists():
            res = json.loads(rf.read_text())
            sp = Path(str(spec) + '.state.npy')
            st = np.load(sp) if sp.exists() else None
            break
    for x in (spec, rf, Path(str(spec) + '.state.npy')):
        x.unlink(missing_ok=True)
    return res, st


def cmd_port():
    import tilt4 as T4
    import tilt7 as T7
    out = {}
    rng = np.random.default_rng(0)
    for th, phi in ((15., -45.), (25., 180.)):
        key = json.dumps([th, phi])
        a, b = mytb(th, phi), bt.tbowl(key)
        xy = T.BOWL + rng.uniform(-.12, .12, (20000, 2))
        d = a.floor(xy) - b.floor(xy)
        out[key] = dict(floor_diff_mm_median=float(np.median(np.abs(d))*1e3), floor_diff_mm_p99=float(np.percentile(np.abs(d), 99)*1e3),
                        pool_diff_mm=float(np.hypot(*(a.low_point() - T7.geo_pool(b, None)))*1e3))
    # joint paths: final recipe (tilt15.py: robust candidate 9, dt + 8 mm, margin 10 mm) on the sim's own TiltedBowl
    key = json.dumps([15., -45.])
    tb = bt.tbowl(key)
    pool = T7.geo_pool(tb, None)
    q = dict(dr=RECIPE['dr'], dt=RECIPE['dt'], press=RECIPE['press'], d0=RECIPE['d0'] + 43., margin=RECIPE['margin'])
    pl4 = T7.plan_v(dict(state=key, pool=pool.tolist(), v='V10', p=q))
    m = RECIPE['margin']
    pl = S.press_planner(T.BOWL, RECIPE['press'], (m, m + .004))
    pl.bowl = pl.scene.bowl = tb
    ik = T.geo()['ik']
    ik.correction = (0., 0.)
    mine = TL.plan_v10(pl, ik, pool, RECIPE)
    n = min(i for i, ph in enumerate(mine[1]) if ph == 'lift')
    Q4, Qm = np.asarray(pl4['Q']), np.asarray(mine[4])
    out['paths'] = dict(plan4_ok=pl4 is not None, mine_ok=bool(mine[5]), n_to_lift=n, n4=len(Q4), n_mine=len(Qm),
                        max_joint_diff_deg_to_lift=float(np.degrees(np.abs(Q4[:n] - Qm[:n]).max())),
                        frac_press=(pl4['frac_press'], mine[3]['frac_press']))
    print(json.dumps(out, indent=1))
    (OUT/'port.json').write_text(json.dumps(out, indent=1))


CONDS = [(m, th, phi) for m in os.environ.get('MODES', 'v10,plain').split(',') for th, phi in
         json.loads(os.environ.get('TILTS', '[[0,0],[15,-45],[25,-45],[35,-45],[15,180],[25,180],[35,180]]'))]


def cmd_seq():
    P, base = bt.load_settled()
    scenes = base[::max(len(base)//N_SCENES, 1)][:N_SCENES]
    st = {}
    need = []
    for c in CONDS:
        pose = T9.tf('flat' if c[1] == 0 else T9.keyof(c[1], c[2]))
        for nm in scenes:
            st[(c, nm)] = dict(pile=P[('flat', nm)].copy(), pose=pose)
            if c[1] > 0:
                need.append((c, nm))
    if need:
        piles = [T9.retilt(st[i]['pile'], (np.eye(3), np.zeros(3)), st[i]['pose']) for i in need]
        for i, pl in zip(need, T9.settle(piles, [st[i]['pose'] for i in need])):
            st[i]['pile'] = np.asarray(pl, np.float64)
    n0 = {i: int((st[i]['pile'][:, 2] > -1).sum()) for i in st}
    rows = []
    for rd in range(N_ROUNDS):
        t0 = time.time()
        ids = list(st)
        jobs = [dict(mode=i[0][0], theta=i[0][1], phi=i[0][2], pile=st[i]['pile']) for i in ids]
        with Pool(int(os.environ.get('NPROC', 6))) as pool:
            plans = pool.map(plan_job, jobs, chunksize=1)
        sims = [(i, p) for i, p in zip(ids, plans) if 'Q' in p]
        res, sv = gpu_run([dict(Q=p['Q'], dts=p['dts'], phases=p['phases']) for _, p in sims],
                          [st[i]['pile'] for i, _ in sims], [st[i]['pose'] for i, _ in sims],
                          [bt.CAP if i[0][0] == 'v10' else 1. for i, _ in sims])
        done = {}
        for k, (i, p) in enumerate(sims):
            r = dict(planned=True, info=p['info'])
            if res is not None and res['finite'][k] and sv is not None:
                st[i]['pile'] = sv[k].astype(np.float64)
                r.update(grams=res['grams'][k], spill=res['spill'][k], n_lift=res['n_lift'][k], f_ema=res['f_ema'][k],
                         f_arm=res['f_arm'][k])
            done[i] = r
        for i, p in zip(ids, plans):
            r = done.get(i, dict(planned=False, fail=p.get('fail'), grams=0., n_lift=0, spill=0.))
            rows.append(dict(round=rd, mode=i[0][0], theta=i[0][1], phi=i[0][2], scene=i[1], n0=n0[i], **r))
        with (OUT/os.environ.get('SEQ_NAME', 'seq.jsonl')).open('w') as fh:
            fh.writelines(json.dumps(r, default=float) + '\n' for r in rows)
        print(f'[{time.strftime("%H:%M")}] round {rd} ({time.time()-t0:.0f} s, {len(sims)}/{len(ids)} planned)', flush=True)
    summary()


def summary():
    rows = [json.loads(l) for l in (OUT/os.environ.get('SEQ_NAME', 'seq.jsonl')).read_text().splitlines()]
    print(f"{'mode':6s} {'tilt':>4s} {'az':>5s} {'planned':>8s} {'g/scoop':>8s} {'lifted %':>9s} {'spill g':>8s} "
          f"{'F med N':>8s} {'F max N':>8s} {'arm N':>6s}  why not")
    for c in CONDS:
        rr = [r for r in rows if (r['mode'], r['theta'], r['phi']) == c]
        if not rr:
            continue
        sc = {r['scene'] for r in rr}
        n0 = sum(next(r['n0'] for r in rr if r['scene'] == s) for s in sc)
        f = [r['f_ema'] for r in rr if r.get('f_ema') is not None]
        fa = [r['f_arm'] for r in rr if r.get('f_arm') is not None]
        why = sorted({str(r.get('fail'))[:70] for r in rr if not r['planned']})
        print(f"{c[0]:6s} {c[1]:4.0f} {c[2]:5.0f} {sum(r['planned'] for r in rr):4d}/{len(rr):<3d} "
              f"{np.mean([r['grams'] for r in rr]):8.2f} {100*sum(r['n_lift'] for r in rr)/max(n0, 1):9.1f} "
              f"{np.mean([r['spill'] for r in rr]):8.2f} {np.median(f) if f else float('nan'):8.1f} "
              f"{max(f) if f else float('nan'):8.1f} {max(fa) if fa else float('nan'):6.1f}  {'; '.join(why)}")


if __name__ == '__main__':
    {'port': cmd_port, 'seq': cmd_seq, 'summary': summary}[sys.argv[1] if len(sys.argv) > 1 else 'port']()
