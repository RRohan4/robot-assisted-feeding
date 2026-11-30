"""Overnight (exp 6): tilt-assisted last-layer emptying. Sequence engine for recipes whose bowl tilt changes between
scoops (progressive tilt, jiggle), whose sim differs from the plan (bowl offset, tilt error, bean friction), or whose
primitive changes mid-sequence (roll-scoop finisher). Sim only; Macchiato ~/bimanual_tilt, BT_SET=exp7.

  python -u tilt9.py prog         item 4: fixed vs progressive tilt (+3 deg / 2 scoops from 5, max 20) vs progressive + jiggle, 15 scoops
  python -u tilt9.py robust       item 6: best recipe with tilt +-2 deg, bowl +-1 cm (planner uses nominal); BEAN_FRICTION env for friction
  python -u tilt9.py finisher     item 7: V10 x 6 then lip-down V7 / V1 for scoops 7-10, vs V10 x 10
  python -u tilt9.py keyimg       side-camera keyframes of the best recipe at scoops 1, 5, 10 (from the prog fixed condition)
Every scoop: plan on the NOMINAL tilted bowl (pool = its geometric low point), simulate in the actual bowl pose; lifted /
spilled / out-of-bowl beans removed; when the tilt changes the beans are carried rigidly into the new pose and re-settled
3 s (with a +-2.5 deg 3 Hz 1 s jiggle for jiggle conditions).
"""
import json, os, sys, time, pickle
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault('IK_NORMAL_TOL', '12')
import bt                                                  # noqa: E402
import tilt5 as T5                                         # noqa: E402
import tilt7 as T7                                         # noqa: E402
import tilt8 as T8                                         # noqa: E402
T, S, on = bt.T, bt.S, bt.on
OUT = bt.OUT
SM = bt.SMOKE
HOME = Path(__file__).resolve().parent


def keyof(th, phi):
    return 'flat' if th <= 0 else json.dumps([round(float(th), 2), float(phi)])


def best_recipe():
    """Best tilted recipe by 10-scoop lifted fraction in the tilt-map emptying (out9_3), fallback exp-5c (out8)."""
    for d in ('out9_3', 'out8'):
        bf, sf = HOME/d/'best7.json', HOME/d/'seq7.jsonl'
        if not (bf.exists() and sf.exists()):
            continue
        B = json.loads(bf.read_text())
        Q = [json.loads(l) for l in sf.read_text().splitlines()]
        sc = {}
        for t in B:
            rr = [r for r in Q if r['tag'] == t]
            if not rr or B[t]['state'] == 'flat':
                continue
            R = max(r['round'] for r in rr) + 1
            n0 = sum(r['n0'] for r in rr if r['round'] == R - 1)
            sc[t] = sum(r.get('n_lift', 0) for r in rr)/max(n0, 1)
        if sc:
            t = max(sc, key=sc.get)
            b = B[t]
            st = json.loads((HOME/d/'states.json').read_text())
            th, phi = next((x[1], x[2]) for x in st if x[0] == b['state'])
            return dict(src=d, tag=t, theta=th, phi=phi, v=b['v'], p=b['p'], extra=b.get('extra', {}), lifted=sc[t])
    return dict(src='default', tag='az45t10|V10', theta=10., phi=45., v='V10', extra={},
                p=dict(dr=-.011, dt=.009, press=.008, d0=0., margin=.004))


# ------------------------------------------------------------------ physics helpers
def tf(simkey, dxy=(0., 0.)):
    R, t = (np.eye(3), np.zeros(3)) if simkey == 'flat' else bt.tf_of(simkey)
    return R, t + np.r_[dxy, 0.]


def retilt(pile, A, B):
    """Bean states carried rigidly from bowl pose A=(R,t) to pose B (bowl-relative xy about the nominal centre)."""
    c0 = T.geo()['bowl'].center
    p = np.array(pile, np.float64).copy()
    k = p[:, 2] > -1
    w = p[k, :3] + [c0[0], c0[1], 0.]
    fl = (w - A[1]) @ A[0]
    nw = fl @ B[0].T + B[1]
    p[k, :3] = nw - [c0[0], c0[1], 0.]
    qd = bt.qmul(bt.quat_of(B[0])[None], bt.quat_of(A[0].T)[None])[0]
    p[k, 3:7] = bt.qmul(np.broadcast_to(qd, (k.sum(), 4)), p[k, 3:7])
    return p


def jig_traj(th, phi, dxy, amp=2.5, hz=3., secs=1.):
    n = int(secs/.002)
    out, cache = [], {}
    for x in np.round(th + amp*np.sin(2*np.pi*hz*np.arange(n)*.002), 2):
        if x not in cache:
            R, t = bt.tilt_tf(float(x), phi)
            cache[x] = np.r_[t + np.r_[dxy, 0.], bt.quat_of(R)]
        out.append(cache[x])
    return np.array(out)


def settle(piles, poses, jig=None, secs=3.):
    """GPU settle of bowl-relative piles in poses [(R, t)], optional per-world mocap jiggle trajectories."""
    out = []
    for c in range(0, len(piles), bt.WMAX):
        spec = OUT/f'settle9_{os.getpid()}_{c}.npz'
        ex = {}
        if jig is not None and any(j is not None for j in jig[c:c+bt.WMAX]):
            L = max(len(j) for j in jig[c:c+bt.WMAX] if j is not None)
            mt = []
            for j, (R, t) in zip(jig[c:c+bt.WMAX], poses[c:c+bt.WMAX]):
                base = np.r_[t, bt.quat_of(R)]
                arr = np.tile(base, (L, 1)) if j is None else np.vstack([j, np.tile(base, (L - len(j), 1))])
                arr[-1] = base
                mt.append(arr)
            ex['mtraj'] = np.stack(mt)
        np.savez(spec, init=np.stack(piles[c:c+bt.WMAX]), R=np.stack([p[0] for p in poses[c:c+bt.WMAX]]),
                 t=np.stack([p[1] for p in poses[c:c+bt.WMAX]]), seconds=secs, **ex)
        assert bt.run_sub('gsettle', spec)
        out += list(np.load(str(spec) + '.out.npy'))
        for x in (spec, Path(str(spec) + '.out.npy'), Path(str(spec) + '.vmax.npy')):
            x.unlink(missing_ok=True)
    return out


def gpu_run(plans, piles, poses, save=True, record=None):
    spec = OUT/f'spec9_{os.getpid()}_{int(time.time()*1e3) % 10**8}.npz'
    n = len(plans)
    ex = dict(save_state=1) if save else {}
    if record is not None:
        ex.update(record=np.array(record), record_every=25)
    np.savez(spec, plans=np.array(plans + [None], dtype=object)[:-1], piles=np.stack(piles).astype(np.float64), kp=np.ones(n),
             cap=np.full(n, bt.CAP), n_beans=bt.NB, R=np.stack([p[0] for p in poses]), t=np.stack([p[1] for p in poses]), **ex)
    rf = Path(str(spec) + '.res.json')
    res = None
    for attempt in range(2):
        rf.unlink(missing_ok=True)
        if bt.run_sub('gpu', spec) and rf.exists():
            res = json.loads(rf.read_text()); break
    st = np.load(str(spec) + '.state.npy') if (res is not None and save and Path(str(spec) + '.state.npy').exists()) else None
    rec = np.load(str(spec) + '.rec.npy') if (res is not None and record is not None) else None
    for x in (spec, rf, Path(str(spec) + '.state.npy'), Path(str(spec) + '.rec.npy')):
        x.unlink(missing_ok=True)
    return res, st, rec


# ------------------------------------------------------------------ sequence engine
def run_seq(name, conds, scenes, R, rec_cond=None, rec_rounds=()):
    """conds: list of dict(tag, sched(rd) -> (th, phi, v, p, extra), jiggle (bool), dth (sim tilt error), dxy (sim
    bowl offset)). Resumable per round (OUT/{name}_state.pkl)."""
    P, base = bt.load_settled()
    out = OUT/f'{name}.jsonl'
    stf = OUT/f'{name}_state.pkl'
    if stf.exists():
        z = pickle.loads(stf.read_bytes()); st, r0 = z['st'], z['round'] + 1
    else:
        st = {(c['tag'], nm): dict(pile=P[('flat', nm)].copy(), pose=(np.eye(3), np.zeros(3)), simkey='flat') for c in conds for nm in scenes}
        r0 = 0
    n0 = {i: int((P[('flat', i[1])][:, 2] > -1).sum()) for i in st}
    for rd in range(r0, R):
        t0 = time.time()
        # 1. (re)tilt + settle where the sim pose changes, or jiggle
        need = []
        for c in conds:
            th, phi, v, p, ex = c['sched'](rd)
            simkey = keyof(th + c.get('dth', 0.), phi)
            for nm in scenes:
                i = (c['tag'], nm)
                if st[i]['simkey'] != simkey or (c.get('jiggle') and rd > 0):
                    need.append((i, simkey, th + c.get('dth', 0.), phi, c.get('dxy', (0., 0.)), c.get('jiggle') and rd > 0))
        if need:
            piles, poses, jig = [], [], []
            for i, sk, th, phi, dxy, jg in need:
                B = tf(sk, dxy)
                piles.append(retilt(st[i]['pile'], st[i]['pose'], B)); poses.append(B)
                jig.append(jig_traj(th, phi, dxy) if jg else None)
            for (i, sk, *_), pl, B in zip(need, settle(piles, poses, jig), poses):
                st[i].update(pile=np.asarray(pl, np.float64), pose=B, simkey=sk)
        # 2. plan on the nominal tilted bowl
        items = []
        for c in conds:
            th, phi, v, p, ex = c['sched'](rd)
            pk = keyof(th, phi)
            pool = T7.geo_pool(bt.tbowl(pk), None) if pk != 'flat' else T.BOWL + np.array([.0, -.01])
            for nm in scenes:
                items.append(((c['tag'], nm), dict(state=pk, pool=pool.tolist(), v=v, p=p, extra=ex), th))
        plans = bt.pmap(T7.plan_v, [j for _, j, _ in items])
        sims = [(i, j, pl, th) for (i, j, th), pl in zip(items, plans) if pl is not None and (st[i]['pile'][:, 2] > -1).any()]
        rows = {i: dict(name=name, round=rd, tag=i[0], scene=i[1], n0=n0[i], n_before=int((st[i]['pile'][:, 2] > -1).sum()),
                        theta=th, v=j['v'], grams=0., n_lift=0, spill=0., planned=False) for i, j, th in items}
        for cc in range(0, len(sims), bt.WMAX):
            ch = sims[cc:cc+bt.WMAX]
            rec_idx = [k for k, (i, *_ ) in enumerate(ch) if rec_cond and i == rec_cond and rd in rec_rounds]
            res, sv, rec = gpu_run([pl for _, _, pl, _ in ch], [st[i]['pile'] for i, *_ in ch], [st[i]['pose'] for i, *_ in ch],
                                   record=rec_idx or None)
            for k, (i, j, pl, th) in enumerate(ch):
                rows[i]['planned'] = True
                if res is not None and sv is not None and res['finite'][k]:
                    st[i]['pile'] = sv[k].astype(np.float64)
                    rows[i].update(grams=res['grams'][k], spill=res['spill'][k], n_lift=res['n_lift'][k], f_ema=res['f_ema'][k],
                                   f_arm=res['f_arm'][k], frac_press=pl.get('frac_press'))
            if rec is not None:
                k = rec_idx[0]
                np.savez(OUT/f'{name}_rec_r{rd}.npz', rec=rec[0], pose_R=st[ch[k][0]]['pose'][0], pose_t=st[ch[k][0]]['pose'][1],
                         ph=ch[k][2]['ph'] if 'ph' in ch[k][2] else np.zeros(1))
        for i in rows:
            rows[i]['n_after'] = int((st[i]['pile'][:, 2] > -1).sum())
        with out.open('a') as fh:
            fh.writelines(json.dumps(r) + '\n' for r in rows.values())
        stf.write_bytes(pickle.dumps(dict(st=st, round=rd)))
        print(f'[{time.strftime("%H:%M")}] {name} round {rd} ({time.time()-t0:.0f} s): ' +
              '; '.join(f"{c['tag']} {np.mean([r['grams'] for r in rows.values() if r['tag'] == c['tag']]):.2f} g" for c in conds), flush=True)
    print(f'{name.upper()}_DONE', flush=True)


SC25 = None


def scenes_all():
    P, base = bt.load_settled()
    return base[:3] if SM else base


def cmd_prog():
    b = best_recipe()
    phi = b['phi']
    print('best recipe', json.dumps(b), flush=True)
    fixed = lambda rd: (b['theta'], phi, b['v'], b['p'], b['extra'])
    prog = lambda rd: (min(5. + 3.*(rd//2), 20.), phi, b['v'], b['p'], b['extra'])
    conds = [dict(tag=f"fixed{b['theta']:.0f}", sched=fixed), dict(tag='prog5+3/2', sched=prog),
             dict(tag='prog5+3/2+jiggle', sched=prog, jiggle=True)]
    sc = scenes_all()
    run_seq('prog', conds, sc, 3 if SM else 15, rec_cond=(conds[0]['tag'], sc[min(12, len(sc)-1)]), rec_rounds=(0, 4, 9))


def cmd_robust():
    b = best_recipe()
    th, phi = b['theta'], b['phi']
    s = lambda rd: (th, phi, b['v'], b['p'], b['extra'])
    fr = os.environ.get('BEAN_FRICTION')
    if fr:
        conds = [dict(tag=f'friction{fr}', sched=s)]
        name = f'robust_mu{fr}'
    else:
        conds = [dict(tag='nominal', sched=s), dict(tag='tilt+2', sched=s, dth=2.), dict(tag='tilt-2', sched=s, dth=-2.),
                 dict(tag='bowl x+1cm', sched=s, dxy=(.01, 0.)), dict(tag='bowl x-1cm', sched=s, dxy=(-.01, 0.)),
                 dict(tag='bowl y+1cm', sched=s, dxy=(0., .01)), dict(tag='bowl y-1cm', sched=s, dxy=(0., -.01))]
        name = 'robust'
    sc = scenes_all()[::2]
    run_seq(name, conds, sc, 3 if SM else 10)


def cmd_finisher():
    b = best_recipe()
    th, phi = b['theta'], b['phi']
    pool = T7.geo_pool(bt.tbowl(keyof(th, phi)), None)
    sd = T7.downhill_sdir(pool, phi)[0]
    v7 = json.loads((HOME/'out8/best7.json').read_text()).get('flat|V7', {}).get('p')
    p7 = dict(v7) if v7 else T8.lipdown(th, sd)
    sg = 1. if sd else -1.
    R7 = abs(p7.get('r0', -20.))
    p7.update(sdir=sd, r0=-sg*R7, slift_fix=True, dt=abs(p7.get('dt', .01))*sg)
    p1 = T8.lipdown(th, sd, R=20., E=8., d0=-24.)
    base = lambda rd: (th, phi, b['v'], b['p'], b['extra'])
    fin7 = lambda rd: (th, phi, b['v'], b['p'], b['extra']) if rd < 6 else (th, phi, 'V7', p7, dict(dth=10.))
    fin1 = lambda rd: (th, phi, b['v'], b['p'], b['extra']) if rd < 6 else (th, phi, 'V1', p1, {})
    conds = [dict(tag='V10x10', sched=base), dict(tag='V10x6+V7', sched=fin7), dict(tag='V10x6+V1', sched=fin1)]
    run_seq('finisher', conds, scenes_all(), 3 if SM else 10)


def cmd_keyimg():
    """Side-camera keyframes of the best recipe (prog 'fixed' condition) at scoops 1, 5, 10 (EGL process)."""
    import mujoco
    from PIL import Image, ImageDraw
    sc, cfg, _ = bt.mk_scene(bt.NB)
    sc = bt.mocap_scene(sc)
    m, d = sc.model, sc.data
    r = mujoco.Renderer(m, 360, 480)
    rows = []
    for rd in (0, 4, 9):
        f = OUT/f'prog_rec_r{rd}.npz'
        if not f.exists():
            continue
        z = np.load(f)
        rec, ph = z['rec'], z['ph']
        bt.set_bowl_cpu(sc, z['pose_R'], z['pose_t'])
        picks = [0, int(np.where(ph == 2)[0][-1]) if (ph == 2).any() else len(ph)//2, int(np.where(ph == 3)[0][len(np.where(ph == 3)[0])//2]) if (ph == 3).any() else len(ph)*3//4, len(ph) - 1]
        tiles = []
        for name, s_ in zip(('before', 'end of drag', 'lift', 'hold'), picks):
            d.qpos[:] = rec[min(s_//25, len(rec) - 1)]
            mujoco.mj_forward(m, d)
            r.update_scene(d, camera='side_cam')
            im = Image.fromarray(r.render().copy())
            ImageDraw.Draw(im).text((6, 6), f'scoop {rd+1}: {name}', fill=(255, 255, 255))
            tiles.append(np.asarray(im))
        rows.append(np.concatenate(tiles, 1))
    if rows:
        Image.fromarray(np.concatenate(rows, 0)).save(HOME/'keyframes_overnight.png')
        print('wrote keyframes_overnight.png', flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    dict(prog=cmd_prog, robust=cmd_robust, finisher=cmd_finisher, keyimg=cmd_keyimg,
         best=lambda: print(json.dumps(best_recipe())))[cmd]()
    if 'p' in bt._POOL:
        bt._POOL['p'].close()
