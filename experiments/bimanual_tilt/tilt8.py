"""Exp 5c: diagnose the exp-5b roll-scoop zeros, then the LIP-DOWN roll-scoop (sim only; Macchiato ~/bimanual_tilt,
BT_SET=exp7 BT_OUT=out8 DESIGN=drop-25).

  python -u tilt8.py diag     V1 hand rule as ranked in exp 5b (sign bug, pitch-matched dish) and the new lip-down rule,
                              flat + azp90t20, 4 scenes: beans resting on the dish at end of sweep / end of roll /
                              mid-lift / end; plus the map-vs-rank feasibility check -> out8/diag.json
  python -u tilt8.py rank     lip-down V1, V2, V5, V6, V7 (+ V10 reference) on flat, azm90t20, azp90t20, azp45t10,
                              azm45t10: grid over lip roll R x roll-back extra E x pitch d0 on 4 training scenes; best and
                              the lip rule confirmed on 12 scenes x 2 -> out8/rank.jsonl (tilt7 format)
  python -u tilt8.py key      keyframes, camera inside the bowl looking at the leading lip -> out8/keyframes_lipdown.png
CEM / seq reuse tilt7 (cem, seq) on out8.

Lip-down roll-scoop (how a person scoops): pre-roll the dish so the LEADING side lip is pressed onto the floor
(r0 = R deg toward the lip), compliant pan sweep so the beans ride over the lip into the dish, roll back by R + E deg
(E = 0-15: level + E relative to the floor), lift level.
"""
import json, os, sys, time, pickle
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault('IK_NORMAL_TOL', '12')
import bt                                                  # noqa: E402
import tilt5 as T5                                         # noqa: E402
import tilt6 as T6                                         # noqa: E402
import tilt7 as T7                                         # noqa: E402
T, S, on = bt.T, bt.S, bt.on
OUT = bt.OUT
SM = bt.SMOKE
TS = .002
DIAG_SCENES = ['thin0', 'thin6', 'ne80_0', 'ne150_0']
TRAIN = ['thin0', 'thin6', 'ne80_0', 'ne150_0'][:2 if SM else 4]
VARS8 = os.environ.get('VARS8', 'V1,V2,V5,V6,V7,V10').split(',')
GRID_R = [10., 20., 30.]
GRID_E = [0., 8., 15.]
GRID_D0 = [-12., -24.]


def lipdown(theta, sd, R=20., E=8., d0=-20., **kw):
    """Lip-down rule: leading lip pressed down by R deg (relative to the floor), roll back R + E deg, nose-down d0 so
    the drop-25 dish reaches the floor."""
    sg = 1. if sd else -1.
    p = T7.hand_rule(theta, sd, r0=-sg*R, droll=R + E, d0=d0, slift_fix=True)
    p.update(lipR=R, lipE=E)
    p.update(kw)
    return p


def variant_params8(v, theta, sd, R=20., E=8., d0=-20.):
    p0, ex = T7.variant_params(v, theta, sd)
    keep = {k: p0[k] for k in ('L', 'dt', 'L2', 't_roll') if k in p0}
    return lipdown(theta, sd, R, E, d0, **keep), ex


# ------------------------------------------------------------------ beans on the dish
def on_dish(sc, m, d, qpos, spoon_body):
    """Number of beans whose centre lies over the dish (inside the dish ellipse, x 1.05) and between the dish surface
    - 2 mm and + 15 mm (spoon frame)."""
    import mujoco
    d.qpos[:] = qpos
    mujoco.mj_kinematics(m, d)
    p0, R = d.xpos[spoon_body], d.xmat[spoon_body].reshape(3, 3)
    sp = sc.spoon
    b = d.xpos[sc.bean_bodies]
    loc = (b - p0) @ R
    q = ((loc[:, 0] - sp.xc)/sp.a)**2 + (loc[:, 1]/sp.b)**2
    zs = sp.surface_z(loc[:, 0], loc[:, 1])
    k = (q < 1.05**2) & (loc[:, 2] > zs - .002) & (loc[:, 2] < zs + .015) & (b[:, 2] > -1)
    return int(k.sum())


def phase_rows(pl):
    ph = pl['ph']
    rs = T7.row_of(pl, pl['k_sweep_end'])
    d2 = np.where(ph == 2)[0]; l3 = np.where(ph == 3)[0]
    return dict(end_sweep=min(rs, int(d2[-1])), end_roll=int(d2[-1]), mid_lift=int(l3[len(l3)//2]), end=len(ph) - 1)


def cmd_diag():
    import subprocess
    f = OUT/'diag.json'
    P, base = bt.load_settled()
    F = bt.load_fine()
    items = []
    for key in ('flat', 'azp90t20'):
        th, phi = bt.STATES[bt.SKEY.index(key)][1:3]
        for nm in DIAG_SCENES[:2 if SM else 4]:
            pool = T5.pool_xy(F[(key, nm)], key)
            sd = T7.downhill_sdir(pool, phi if key != 'flat' else 90.)[0]
            for tag, p in (('5b_rule', T7.hand_rule(th, sd)), ('5b_rule_rmatch.5', T7.hand_rule(th, sd, rmatch=.5)),
                           ('lipdown_rule', lipdown(th, sd))):
                items.append(dict(state=key, scene=nm, tag=tag, job=dict(state=key, pool=pool.tolist(), v='V1', p=p, extra={})))
    plans = bt.pmap(T7.plan_v, [it['job'] for it in items])
    sims = [(it, pl) for it, pl in zip(items, plans) if pl is not None]
    res, spec = bt.run_gpu([pl for _, pl in sims], [P[(it['state'], it['scene'])] for it, _ in sims], [it['state'] for it, _ in sims],
                           [bt.CAP]*len(sims), 'diag8', extra=dict(record=np.arange(len(sims)), record_every=25), keep=True)
    rec = np.load(str(spec) + '.rec.npy')
    # bean counts per phase on CPU
    sc, cfg, _ = on.make_scene(T.DES, .30, bt.NB)
    sc = bt.mocap_scene(sc)
    m, d = sc.model, sc.data
    rows = []
    for w, (it, pl) in enumerate(sims):
        R_, t_ = bt.tf_of(it['state'])
        bt.set_bowl_cpu(sc, R_, t_)
        pr = phase_rows(pl)
        cnt = {}
        for name, st in pr.items():
            fidx = min(st//25, rec.shape[1] - 1)
            cnt[name] = on_dish(sc, m, d, rec[w, fidx], sc.spoon_body)
        rows.append(dict(state=it['state'], scene=it['scene'], tag=it['tag'], grams=res['grams'][w] if res else None,
                         n_lift=res['n_lift'][w] if res else None, f_ema=res['f_ema'][w] if res else None,
                         frac_press=pl['frac_press'], clear_med_mm=None if pl['clear_med'] is None else pl['clear_med']*1e3,
                         roll=[pl['roll_start'], pl['roll_mid'], pl['roll_end']], on_dish=cnt))
    for it, pl in zip(items, plans):
        if pl is None:
            rows.append(dict(state=it['state'], scene=it['scene'], tag=it['tag'], planned=False))
    for x in (spec, Path(str(spec) + '.rec.npy'), Path(str(spec) + '.res.json')):
        x.unlink(missing_ok=True)
    # map vs rank feasibility: same rule at the map's geometric low point vs the heightmap bean centroid
    mm = []
    for key in ('azm90t20', 'azp90t20'):
        th, phi = bt.STATES[bt.SKEY.index(key)][1:3]
        tb = bt.tbowl(key)
        gp = T7.geo_pool(tb, None)
        for nm in DIAG_SCENES[:2]:
            hp = T5.pool_xy(F[(key, nm)], key)
            for where, pool in (('geometric low point (map)', gp), ('heightmap centroid (rank)', hp)):
                sd = T7.downhill_sdir(pool, phi)[0]
                for rm in (1., .5):
                    pl = T7.plan_v(dict(state=key, pool=pool.tolist(), v='V1', p=T7.hand_rule(th, sd, rmatch=rm), extra={}))
                    mm.append(dict(state=key, scene=nm, where=where, pool_mm=((pool - T.BOWL)*1e3).round(1).tolist(), rmatch=rm,
                                   ok=pl is not None))
    f.write_text(json.dumps(dict(rows=rows, map_vs_rank=mm), indent=1))
    print('DIAG (beans on dish: end_sweep / end_roll / mid_lift / end)')
    for r in rows:
        if r.get('on_dish'):
            o = r['on_dish']
            print(f"  {r['state']:9s} {r['scene']:8s} {r['tag']:17s} grams {r['grams']:.2f} frac_press {r['frac_press']:.2f} "
                  f"clear {r['clear_med_mm']:.0f} mm roll {np.round(r['roll']).tolist()} | on dish {o['end_sweep']}/{o['end_roll']}/{o['mid_lift']}/{o['end']}",
                  flush=True)
        else:
            print(f"  {r['state']:9s} {r['scene']:8s} {r['tag']:17s} NOT PLANNABLE", flush=True)
    for x in mm:
        print('  map-vs-rank', x, flush=True)
    print('DIAG_DONE', flush=True)


# ------------------------------------------------------------------ ranking
def pools_for(key, F, names):
    """Pool estimate per scene. Tilted: the geometric low point of the tilted floor (the tilt is deterministic, and the
    wrist-heightmap centroid misses the beans pooled against the low wall: at azp90t20 it lands ~ (7, 7) mm from the
    centre vs the low point at +52 mm). Flat: the heightmap bean centroid."""
    if key == 'flat':
        return {nm: T5.pool_xy(F[(key, nm)], key) for nm in names}
    gp = T7.geo_pool(bt.tbowl(key), None)
    return {nm: gp for nm in names}


def cmd_rank():
    P, base = bt.load_settled()
    F = bt.load_fine()
    out = OUT/'rank.jsonl'
    done = {(r['state'], r['v']) for r in map(json.loads, out.read_text().splitlines()) if r['stage'] == 'C'} if out.exists() else set()
    rng = np.random.default_rng(8)
    for key in bt.SKEY:
        th, phi = bt.STATES[bt.SKEY.index(key)][1:3]
        pools = pools_for(key, F, set(TRAIN + T7.CONF))
        sd = T7.downhill_sdir(pools[TRAIN[0]], phi if key != 'flat' else 90.)[0]
        for v in VARS8:
            if (key, v) in done:
                continue
            t0 = time.time()
            try:
                if v == 'V10':
                    p_rule, ex = T7.variant_params('V10', th, sd)
                    p_rule = dict(p_rule, margin=.004, press=.003)
                    mgs = [float(x) for x in os.environ.get('V10_MARGINS', '0.004').split(',')]
                    grid = [(a, b, mg) for a in (-6., 0., 6.) for b in (-.01, 0., .01) for mg in mgs]
                    if os.environ.get('V10_SMALL'):
                        grid = [(a, b, mg) for a in (-6., 0., 6.) for b in (-.01, .01) for mg in mgs][:int(os.environ['V10_SMALL'])]
                    cands = [('rule', p_rule)] + [(f'g{i}', dict(p_rule, d0=dd, dr=dr, margin=mg)) for i, (dd, dr, mg) in enumerate(grid)]
                else:
                    p_rule, ex = variant_params8(v, th, sd)
                    cands = [('rule', p_rule)] + [(f'g{i}', variant_params8(v, th, sd, R, E, D)[0]) for i, (R, E, D) in
                                                  enumerate([(R, E, D) for R in GRID_R for E in GRID_E for D in GRID_D0])]
                items = [(dict(state=key, v=v, cand=cn, scene=nm, stage='A', p=p), dict(state=key, pool=pools[nm].tolist(), v=v, p=p, extra=ex))
                         for cn, p in cands for nm in TRAIN]
                rowsA = T7.run_items(items, P, f'{key} {v} A')
                byc = {cn: T7.summarize([r for r in rowsA if r['cand'] == cn]) for cn, _ in cands}
                best = max([cn for cn, _ in cands if cn != 'rule'], key=lambda cn: byc[cn]['grams'] - byc[cn]['spill'])
                conf = [('rule', p_rule), (best, dict(cands)[best])]
                items = [(dict(state=key, v=v, cand=cn, scene=nm, stage='C', p=p, rep=rep),
                          dict(state=key, pool=pools[nm].tolist(), v=v, p=p, extra=ex,
                               jitter=(0., 0.) if rep == 0 else tuple(rng.uniform(-.0015, .0015, 2))))
                         for cn, p in conf for nm in T7.CONF for rep in (0, 1)]
                rowsC = T7.run_items(items, P, f'{key} {v} C')
            except Exception as e:                        # one variant must not kill the queue
                print(f'{key} {v} FAILED {e!r}', flush=True)
                continue
            with out.open('a') as fh:
                fh.write(json.dumps(dict(state=key, v=v, stage='A', cands=byc, params={cn: p for cn, p in cands})) + '\n')
                for cn, p in conf:
                    fh.write(json.dumps(dict(state=key, v=v, stage='C', cand=cn, p=p, extra=ex,
                                             **T7.summarize([r for r in rowsC if r['cand'] == cn]))) + '\n')
            sr, sb = (T7.summarize([r for r in rowsC if r['cand'] == c]) for c in ('rule', best))
            bp = dict(cands)[best]
            print(f'[{time.strftime("%H:%M")}] {key} {v}: rule {sr["grams"]:.2f} g ({sr["frac_removed"]*100:.1f}%, feas {sr["feas"]}/{sr["n"]}), '
                  f'best grid {sb["grams"]:.2f} g ({sb["frac_removed"]*100:.1f}%, feas {sb["feas"]}/{sb["n"]}, R {bp.get("lipR")}, E {bp.get("lipE")}, '
                  f'd0 {bp.get("d0")}, frac press {sb["frac_press"]}) ({time.time()-t0:.0f} s)', flush=True)
    print('RANK8_DONE', flush=True)


# ------------------------------------------------------------------ keyframes (camera in the bowl, at the leading lip)
def cmd_key():
    import subprocess
    P, base = bt.load_settled()
    F = bt.load_fine()
    rows = [json.loads(l) for l in (OUT/'rank.jsonl').read_text().splitlines()] if (OUT/'rank.jsonl').exists() else []
    C = [r for r in rows if r['stage'] == 'C' and r['v'] != 'V10' and r['state'] != 'flat']
    pick = max(C, key=lambda r: r['grams']) if C else None
    key = pick['state'] if pick else 'azp90t20'
    p = pick['p'] if pick else None
    v = pick['v'] if pick else 'V1'
    nm = 'thin12'
    th, phi = bt.STATES[bt.SKEY.index(key)][1:3]
    pool = pools_for(key, F, [nm])[nm]
    if p is None:
        p = lipdown(th, T7.downhill_sdir(pool, phi)[0])
    ex = pick['extra'] if pick else {}
    pl = T7.plan_v(dict(state=key, pool=pool.tolist(), v=v, p=p, extra=ex))
    if pl is None:
        for alt in ('thin0', 'thin6', 'ne150_0'):
            pool = pools_for(key, F, [alt])[alt]
            pl = T7.plan_v(dict(state=key, pool=pool.tolist(), v=v, p=p, extra=ex))
            if pl is not None:
                nm = alt; break
    assert pl is not None, 'nothing plannable for keyframes'
    (OUT/'key8.pkl').write_bytes(pickle.dumps(dict(pl=pl, key=key, nm=nm, v=v)))
    res, spec = bt.run_gpu([pl], [P[(key, nm)]], [key], [bt.CAP], 'key8', extra=dict(record=np.arange(1), record_every=25), keep=True)
    print('key8', key, nm, v, 'grams', res and res['grams'], flush=True)
    subprocess.run([bt.PY, '-u', __file__, 'keyimg8', str(spec)], check=True, env=dict(os.environ, MUJOCO_GL='egl'))


def keyimg8(spec):
    import mujoco
    from PIL import Image, ImageDraw
    z = pickle.loads((OUT/'key8.pkl').read_bytes())
    pl, key, nm, v = z['pl'], z['key'], z['nm'], z['v']
    rec = np.load(spec + '.rec.npy')
    res = json.loads(Path(spec + '.res.json').read_text())
    sc, cfg, _ = on.make_scene(T.DES, .30, bt.NB)
    sc = bt.mocap_scene(sc)
    m, d = sc.model, sc.data
    m.vis.global_.offwidth, m.vis.global_.offheight = 960, 720
    m.vis.map.znear = .002
    r = mujoco.Renderer(m, 300, 400)
    R_, t_ = bt.tf_of(key)
    pr = phase_rows(pl)
    end = np.asarray(pl['end'])
    ur = end/np.linalg.norm(end); vlat = np.array([-ur[1], ur[0]])
    lead = pl.get('lead_v', 1.)*vlat
    names = [('insert end', int(np.where(pl['ph'] == 1)[0][-1])), ('end of sweep', pr['end_sweep']), ('end of roll', pr['end_roll']),
             ('mid lift', pr['mid_lift'])]
    cams = []
    c1 = mujoco.MjvCamera(); c1.type = mujoco.mjtCamera.mjCAMERA_FREE        # in the bowl, facing the leading lip
    c1.lookat[:] = np.r_[end, sc.bowl.center[2] - .055]
    c1.azimuth = float(np.degrees(np.arctan2(-lead[1], -lead[0]))); c1.elevation, c1.distance = -8., .07
    c2 = mujoco.MjvCamera(); c2.type = mujoco.mjtCamera.mjCAMERA_FREE        # down the handle
    c2.lookat[:] = c1.lookat; c2.azimuth = float(np.degrees(np.arctan2(ur[1], ur[0]))); c2.elevation, c2.distance = -20., .18
    rows = []
    for cam, lab in ((c1, 'in-bowl, at the leading lip'), (c2, 'along the handle'), ('side_cam', 'side')):
        tiles = []
        for name, st in names:
            f = min(st//25, rec.shape[1] - 1)
            bt.set_bowl_cpu(sc, R_, t_)
            d.qpos[:] = rec[0, f]
            mujoco.mj_forward(m, d)
            n_on = on_dish(sc, m, d, rec[0, f], sc.spoon_body)
            r.update_scene(d, camera=cam)
            im = Image.fromarray(r.render().copy())
            ImageDraw.Draw(im).text((6, 6), f'{v} {key} {name} ({lab}); beans on dish {n_on}', fill=(255, 255, 255))
            tiles.append(np.asarray(im))
        rows.append(np.concatenate(tiles, 1))
    Image.fromarray(np.concatenate(rows, 0)).save(OUT/'keyframes_lipdown.png')
    print('wrote keyframes_lipdown.png', key, nm, v, 'grams', res['grams'], flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'keyimg8':
        keyimg8(sys.argv[2])
    else:
        dict(diag=cmd_diag, rank=cmd_rank, key=cmd_key)[cmd]()
    if 'p' in bt._POOL:
        bt._POOL['p'].close()
