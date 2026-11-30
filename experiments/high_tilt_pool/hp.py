"""High-tilt pooling study (SIM ONLY, no robot, no serial ports), 2026-11-28.

Question: if the bowl arm tilts the bowl about its foot edge to 30-70 deg (no shake), do the beans pool in the low
corner (wall/floor junction on the low side), when do they spill over the low rim, does a slow ramp (5 deg/s) vs a
fast raise (90 deg/s) matter, and does lowering back to 30 deg keep the pile in the corner?

Reuses ~/bimanual_tilt/bt.py: real scanned bowl (profile/revolve), tilt_tf(theta, phi) = rotation about a hinge on
the foot rim of the low side (then lifted so no outer point goes under the table: past ~55 deg the low rim lands on
the table and becomes the pivot), mocap bowl on MuJoCo Warp, capsule beans r 3.5 mm / half-length 4 mm, 0.5 g,
friction 0.5 (config/scoop_sim.json). The bowl pose follows a per-step trajectory theta(t) (kinematic mocap).

  python -u hp.py geom                 wall angle / rim-lip height vs tilt (CPU, no sim)
  python -u hp.py run FILL SCHED       one GPU batch (all tilts x seeds of one fill + schedule) -> out/FILL_SCHED.npz
  python -u hp.py report               metrics + RESULTS tables -> out/metrics.json, out/tables.md
  python -u hp.py render               side-view keyframes (EGL) -> out/*.png
HP_SMOKE=1 -> one tilt, one seed.
"""
import json, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SMOKE = bool(int(os.environ.get('HP_SMOKE', '0')))
OUT = Path(os.environ.get('HP_OUT', HERE/('out_smoke' if SMOKE else 'out')))
OUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('BT_OUT', str(OUT/'bt'))
sys.path.insert(0, str(Path.home()/'bimanual_tilt'))
import bt                                                    # noqa: E402
T = bt.T

PHI = 0.                     # low side at +x (bowl frame); the bowl is axisymmetric so the direction does not matter here
DT = .002
FLAT_S = 1.0                 # flat hold first (also settles the freshly placed 20-bean scenes)
FAST, SLOW, DOWN = 1e9, 5., 5.     # deg/s, average rate of a cosine (smooth start/stop) ramp. 'fast' = instant raise
# with the beans carried rigidly (the limit of a raise too fast for any bean to slip). A kinematic (mocap) bowl driven
# at 60-90 deg/s pushes beans THROUGH its shell (MuJoCo gives a mocap body zero contact velocity), so a finite fast
# ramp is not trustworthy here; see RESULTS.md.
HOLD = 3.0                   # hold at the final angle before measuring
HOLD_TOP = 1.0               # hold at the max before lowering
LOWER_TO = 30.
TILTS = [40.] if SMOKE else [20., 30., 40., 45., 50., 55., 60., 70.]
NSEED = 1 if SMOKE else 3
FILLS = ['n20', 'n150', 'n450', 'n1050']
SCHEDS = ['fast', 'slow', 'fast_lower', 'slow_lower']
SNAP_S = .5


def ramp(a, b, rate):
    n = max(2, int(abs(b - a)/rate/DT))
    return a + (b - a)*(1 - np.cos(np.linspace(0, np.pi, n)))/2


def sched_theta(sched, th):
    """theta(t) per 2 ms step, ends with the measuring hold."""
    up = FAST if sched.startswith('fast') else SLOW
    seg = [np.zeros(int(FLAT_S/DT)), np.full(1, th) if sched.startswith('fast') else ramp(0., th, up)]
    if sched.endswith('lower'):
        seg += [np.full(int(HOLD_TOP/DT), th), ramp(th, LOWER_TO, DOWN)]
        th = LOWER_TO
    seg.append(np.full(int(HOLD/DT), th))
    return np.concatenate(seg)


def tilts_for(sched):
    return [t for t in TILTS if t > LOWER_TO] if sched.endswith('lower') else TILTS


_TF = {}


def pose(th):
    k = round(float(th)*50)/50                 # 0.02 deg grid
    if k not in _TF:
        R, t = bt.tilt_tf(k, PHI)
        _TF[k] = (R, t)
    return _TF[k]


def traj_of(thetas):
    out = np.empty((len(thetas), 7))
    for i, th in enumerate(thetas):
        R, t = pose(th)
        out[i] = np.r_[t, bt.quat_of(R)]
    return out


def fill_piles(fill):
    """(seeds, nslots, 7) bowl-relative-xy bean states and the bean-slot count."""
    if fill == 'n20':
        sc, cfg, _ = bt.mk_scene(20)
        blk = bt.on.bean_qpos_block(sc)
        q0 = sc.data.qpos.copy()
        out = []
        for s in range(NSEED):
            rng = np.random.default_rng(9100 + s)
            sc.data.qpos[:] = q0
            T.place(sc, T.layout_xy('scatter', 20, rng), rng)
            st = sc.data.qpos[blk].copy()
            st[:, 0] -= sc.bowl.center[0]; st[:, 1] -= sc.bowl.center[1]
            out.append(st)
        return np.stack(out)
    if fill == 'n150':
        z = np.load(Path.home()/'bimanual_tilt/out/scenes_ne.npz')
        return z['piles'][6:6+NSEED].astype(np.float64)
    lev = dict(n450='medium', n1050='full')[fill]
    return np.load(T.OUT/f'piles_{lev}.npz')['piles'][:NSEED].astype(np.float64)


# ------------------------------------------------------------------ GPU batch
def cmd_run(fill, sched):
    import mujoco, warp as wp
    f = OUT/f'{fill}_{sched}.npz'
    if f.exists():
        return
    piles = fill_piles(fill)
    n = piles.shape[1]
    worlds = [(th, s) for th in tilts_for(sched) for s in range(len(piles))]
    thetas = [sched_theta(sched, th) for th, _ in worlds]
    L = max(len(x) for x in thetas)
    thetas = np.stack([np.r_[x, np.full(L - len(x), x[-1])] for x in thetas])      # pad with the final hold
    trajs = np.stack([traj_of(x) for x in thetas])
    nw = len(worlds)
    sc, cfg, _ = bt.mk_scene(n)
    sc = bt.mocap_scene(sc)
    m = sc.model
    assert abs(m.opt.timestep - DT) < 1e-9
    blk = bt.on.bean_qpos_block(sc)
    q0 = np.tile(sc.data.qpos, (nw, 1))
    q0[:, blk] = bt.world_piles(sc, np.stack([piles[s] for _, s in worlds]))
    park_j = np.array(cfg['park_joints'])
    q0[:, sc.arm_qadr] = np.r_[park_j[:5], cfg['closed_jaw']]
    mujoco.mj_forward(m, sc.data)
    R0 = np.stack([pose(0.)[0]]*nw); t0 = np.stack([pose(0.)[1]]*nw)
    mjm, mjd = bt.gpu_data_tilt(m, sc.data, nw, n, sc.bowl_body, R0, t0)
    mjd.qpos.assign(q0.astype(np.float32)); mjd.qvel.zero_()
    ctrl = np.zeros((nw, m.nu), np.float32); ctrl[:, sc.act] = np.r_[park_j[:5], cfg['closed_jaw']]
    mjd.ctrl.assign(ctrl)
    mt = wp.array(trajs.astype(np.float32), dtype=float)
    stp = wp.zeros(1, dtype=int)
    K0 = bt.on.gpu_kernels()

    @wp.kernel
    def set_mocap(traj: wp.array3d(dtype=float), step: wp.array(dtype=int), mp: wp.array2d(dtype=wp.vec3),
                  mq: wp.array2d(dtype=wp.quat)):
        w = wp.tid()
        s = wp.min(step[0], traj.shape[1] - 1)
        mp[w, 0] = wp.vec3(traj[w, s, 0], traj[w, s, 1], traj[w, s, 2])
        mq[w, 0] = wp.quat(traj[w, s, 3], traj[w, s, 4], traj[w, s, 5], traj[w, s, 6])

    every = int(SNAP_S/DT)
    snaps, snap_t = [], []

    def cb():
        q = mjd.qpos.numpy()
        snaps.append(q[:, blk].astype(np.float32)); snap_t.append(len(snap_t)*SNAP_S)
    tic = time.time()
    pre = lambda: wp.launch(set_mocap, dim=nw, inputs=[mt, stp, mjd.mocap_pos, mjd.mocap_quat])
    post = lambda: wp.launch(K0.inc, dim=1, inputs=[stp])
    if sched.startswith('fast'):                  # flat settle, then carry the beans rigidly into the tilt
        n0 = int(FLAT_S/DT)
        bt.on.run_graph(mjm, mjd, n0, pre, post, every=every, cb=cb)
        q = mjd.qpos.numpy().astype(np.float64)
        R0, t0 = pose(0.)
        for w, (th, _) in enumerate(worlds):
            R1, t1 = pose(th)
            Rr = R1 @ R0.T
            bq = q[w, blk]
            k = bq[:, 2] > -1
            bq[k, :3] = (bq[k, :3] - t0) @ Rr.T + t1
            bq[k, 3:7] = bt.qmul(np.broadcast_to(bt.quat_of(Rr), (k.sum(), 4)), bq[k, 3:7])
            q[w, blk] = bq
        mjd.qpos.assign(q.astype(np.float32)); mjd.qvel.zero_()
        bt.on.run_graph(mjm, mjd, L - n0, pre, post, every=every, cb=cb)
    else:
        bt.on.run_graph(mjm, mjd, L, pre, post, every=every, cb=cb)
    q = mjd.qpos.numpy()
    v = mjd.qvel.numpy()
    snaps.append(q[:, blk].astype(np.float32)); snap_t.append(L*DT)
    vb = np.linalg.norm(v[:, sc.bean_dofadr[:, None] + np.arange(3)], axis=2)
    np.savez_compressed(f, snaps=np.stack(snaps, 1), snap_t=np.array(snap_t), theta_t=thetas[:, ::every],
                        worlds=np.array(worlds), vend=vb.astype(np.float32), n_slots=n,
                        init_in=(piles[:, :, 2] > -1))
    print(f'{fill} {sched}: {nw} worlds x {L*DT:.1f} s sim in {time.time()-tic:.0f} s; '
          f'finite {np.isfinite(q).all()}', flush=True)


# ------------------------------------------------------------------ geometry + metrics
_G = {}


def geom():
    if 'g' in _G:
        return _G['g']
    b = T.geo()['bowl']
    rh = bt.resample(b.inner_rh, .0005)
    a = np.degrees(np.arctan2(np.gradient(rh[:, 1]), np.gradient(rh[:, 0])))
    a = np.convolve(a, np.ones(9)/9, 'same')
    i = int(np.argmax((a > 45.) & (rh[:, 0] > .03)))
    corner = np.array([rh[i, 0], 0., rh[i, 1]])          # bowl frame (rim-top centre origin, +x = low side)
    _G['g'] = (b, rh, a, corner)
    return _G['g']


def lip_height(th):
    """Low-side rim lip above the lowest inner-surface point, and that lowest point (world z), at tilt th."""
    b, rh, _, _ = geom()
    R, t = pose(th)
    c0 = b.center
    mer = np.column_stack([rh[:, 0], np.zeros(len(rh)), rh[:, 1]])
    mer = np.vstack([mer, mer*[-1, 1, 1]]) + c0
    zw = (mer @ R.T + t)[:, 2]
    lip = (np.r_[c0[0] + b.rim_radius, c0[1], c0[2]] @ R.T + t)[2]
    return lip - zw.min(), zw.min()


def cmd_geom():
    b, rh, a, corner = geom()
    lines = ['| r (mm) | depth below rim (mm) | inner wall angle vs horizontal (deg) |', '|---|---|---|']
    for r in (40, 50, 55, 60, 65, 70, 75, 80, 83, 85, 86.5):
        i = int(np.argmin(np.abs(rh[:, 0] - r/1e3)))
        lines.append(f'| {r:g} | {-rh[i, 1]*1e3:.1f} | {a[i]:.0f} |')
    lines += ['', f'corner point (low-side wall/floor junction, first point steeper than 45 deg): r = {corner[0]*1e3:.1f} mm, '
              f'{-corner[2]*1e3:.1f} mm below the rim top', '',
              '| tilt (deg) | rim lip above pool bottom (mm) | bowl lift off hinge (mm) |', '|---|---|---|']
    tz = bt.table_z()
    for th in (0, 20, 30, 40, 45, 50, 55, 60, 65, 70, 75, 80):
        lh, _ = lip_height(th)
        R, t = pose(th)
        hz = (np.r_[b.center[0] + bt.RF, 0, tz] @ R.T + t)[2] - tz
        lines.append(f'| {th} | {lh*1e3:.1f} | {hz*1e3:.1f} |')
    txt = '\n'.join(lines)
    (OUT/'geom.md').write_text(txt)
    print(txt)


def metrics_of(qb, th, init_in):
    """qb (nslots, 7) world bean states of one world at bowl tilt th; init_in = slots that started in the bowl."""
    R, t = pose(th)
    b, _, _, corner = geom()
    rb = .0035
    x = qb[:, :3].astype(np.float64)
    loc = (x - t) @ R - b.center                          # bowl frame
    rho = np.hypot(loc[:, 0], loc[:, 1])
    inside = (rho < b.rim_radius + b.wall/2) & (loc[:, 2] > -.08) & (loc[:, 2] < .05)
    n = init_in.sum()
    act = init_in
    d = np.linalg.norm(loc - corner, axis=1)
    inb = act & inside
    p2, p3 = (inb & (d < .02)).sum()/n, (inb & (d < .03)).sum()/n
    spill = (act & ~inside).sum()/n
    spill_hi = (act & ~inside & (loc[:, 0] < 0)).sum()/n         # out on the HIGH side: shell leak (sim artifact)
    p4 = (inb & (d < .04)).sum()/n
    high = (inb & (loc[:, 0] < 0)).sum()/n                         # stranded on the high half
    _, zlow = lip_height(th)
    pool = inb & (d < .03)
    depth = (x[pool, 2].max() + rb - zlow) if pool.any() else 0.
    cen = loc[inb].mean(0) if inb.any() else np.full(3, np.nan)
    return dict(pool2=p2, pool3=p3, pool4=p4, high=high, spill=spill, spill_hi=spill_hi, depth_mm=depth*1e3, cen_mm=(cen*1e3).round(1).tolist())


def cmd_report():
    rows = []
    for fill in FILLS:
        for sched in SCHEDS:
            f = OUT/f'{fill}_{sched}.npz'
            if not f.exists():
                continue
            z = np.load(f)
            snaps, st, tht = z['snaps'], z['snap_t'], z['theta_t']
            for w, (th, s) in enumerate(z['worlds']):
                ii = z['init_in'][int(s)]
                th_end = float(tht[w, -1])
                m = metrics_of(snaps[w, -1], th_end, ii)
                vend = float(np.median(z['vend'][w][ii])) if ii.any() else 0.
                rec = dict(fill=fill, sched=sched, tilt=float(th), seed=int(s), final_tilt=th_end, vmed_end=vend, **m)
                if sched.endswith('lower'):          # also the state at the top, just before lowering
                    up = FAST if sched.startswith('fast') else SLOW
                    t_top = FLAT_S + th/up + HOLD_TOP - .01
                    k = int(np.searchsorted(st, t_top)) - 1
                    mt = metrics_of(snaps[w, k], float(th), ii)
                    rec.update({f'top_{a}': b for a, b in mt.items()})
                    # spill during the lowering: in-bowl at top but out at the end is already in 'spill'
                rows.append(rec)
    (OUT/'metrics.json').write_text(json.dumps(rows, indent=1))
    agg = {}
    for r in rows:
        agg.setdefault((r['fill'], r['sched'], r['tilt']), []).append(r)
    L = []
    for sched in SCHEDS:
        lower = sched.endswith('lower')
        L += [f'\n### {sched}' + (f' (raise to tilt, hold {HOLD_TOP:g} s, lower to {LOWER_TO:g} deg at {DOWN:g} deg/s, '
                                  f'hold {HOLD:g} s; "top" = just before lowering)' if lower else
                                  (' (instant raise, beans carried rigidly, hold %g s)' % HOLD if sched == 'fast' else f' (raise at {SLOW:g} deg/s, hold {HOLD:g} s)')), '']
        hdr = ('| fill | tilt | pooled <2 cm | <3 cm | <4 cm | left on high half | spilled (high-side leak) | '
               'corner pile depth (mm) | centroid x,z (mm) |')
        if lower:
            hdr = ('| fill | max tilt | top: pooled <3 cm | top: spilled | end (30 deg): pooled <2 cm | <3 cm | <4 cm | '
                   'high half | spilled (leak) | depth (mm) | centroid x,z (mm) |')
        L += [hdr, '|' + '---|'*(hdr.count('|') - 1)]
        for fill in FILLS:
            for th in TILTS:
                rs = agg.get((fill, sched, th))
                if not rs:
                    continue
                mn = lambda k: np.mean([r[k] for r in rs])
                cx = np.nanmean([r['cen_mm'][0] for r in rs]); cz = np.nanmean([r['cen_mm'][2] for r in rs])
                if lower:
                    L.append(f'| {fill} | {th:g} | {mn("top_pool3"):.0%} | {mn("top_spill"):.0%} | {mn("pool2"):.0%} | '
                             f'{mn("pool3"):.0%} | {mn("pool4"):.0%} | {mn("high"):.0%} | {mn("spill"):.0%} '
                             f'({mn("spill_hi"):.0%}) | {mn("depth_mm"):.0f} | {cx:+.0f}, {cz:+.0f} |')
                else:
                    L.append(f'| {fill} | {th:g} | {mn("pool2"):.0%} | {mn("pool3"):.0%} | {mn("pool4"):.0%} | '
                             f'{mn("high"):.0%} | {mn("spill"):.0%} ({mn("spill_hi"):.0%}) | '
                             f'{mn("depth_mm"):.0f} | {cx:+.0f}, {cz:+.0f} |')
    txt = '\n'.join(L)
    (OUT/'tables.md').write_text(txt)
    print(txt)


# ------------------------------------------------------------------ side-view keyframes (EGL)
def cmd_render():
    import mujoco
    from PIL import Image
    sel = json.loads(os.environ["HP_KEYS"])         # one key per process (see run.sh)
    for fill, sched, th, seed in sel:
        z = np.load(OUT/f'{fill}_{sched}.npz')
        w = [i for i, (a, s) in enumerate(z['worlds']) if a == th and s == seed][0]
        snaps, st, tht = z['snaps'], z['snap_t'], z['theta_t']
        n = int(z['n_slots'])
        sc, cfg, _ = bt.mk_scene(n)
        sc = bt.mocap_scene(sc)
        m, d = sc.model, sc.data
        m.vis.global_.offwidth, m.vis.global_.offheight = 1280, 960
        r = mujoco.Renderer(m, 480, 640)
        blk = bt.on.bean_qpos_block(sc)
        up = FAST if sched.startswith('fast') else SLOW
        times = [FLAT_S - .01, FLAT_S + th/up/2, FLAT_S + th/up + HOLD_TOP - .01, st[-1]]
        labels = ['flat', f'{th/2:.0f} deg (ramping)', f'{th:g} deg, top', f'lowered to {LOWER_TO:g} deg, end']
        if not sched.endswith('lower'):
            times, labels = times[:2] + [st[-1]], labels[:2] + [f'{th:g} deg, end']
        tiles = []
        for tm in times:
            k = min(int(np.searchsorted(st, tm)), len(st) - 1)
            a = float(tht[w, min(k, tht.shape[1] - 1)])
            R, t = pose(a)
            bt.set_bowl_cpu(sc, R, t)
            d.qpos[blk] = snaps[w, k]
            mujoco.mj_forward(m, d)
            row = []
            for az, el, dist in ((90., -8., .36), (180., -35., .30)):
                cam = mujoco.MjvCamera()
                cam.lookat[:] = sc.bowl.center + [.02, 0, -.04]
                cam.distance, cam.azimuth, cam.elevation = dist, az, el
                r.update_scene(d, camera=cam)
                row.append(r.render().copy())
            tiles.append(np.concatenate(row, 0))
        img = np.concatenate(tiles, 1)
        name = f'key_{fill}_{sched}_{th:g}_s{seed}.png'
        Image.fromarray(img).save(OUT/name)
        print('wrote', name, 'columns:', labels, '; top row: side view (low side = RIGHT); bottom row: looking into the bowl opening from the low side (low corner = bottom of the image)',
              flush=True)


if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'run':
        cmd_run(sys.argv[2], sys.argv[3])
    else:
        dict(geom=cmd_geom, report=cmd_report, render=cmd_render)[c]()
