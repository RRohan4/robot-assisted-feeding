"""Wrist-camera immersion pilot (sim only). Run on Macchiato in ~/wrist_depth with ~/scoop_sim/.venv-gpu2, MUJOCO_GL=egl.

Question: can the wrist camera (rigid with the spoon) measure how deep the dish tip is in the beans during insertion,
and does a visual touch-off rescue scoops when the tip / surface belief is wrong?

  python -u wd.py prep      episodes (scene x error condition), base / deep / probe plans  -> out/episodes.pkl
  python -u wd.py record    GPU: open-loop probe descents (approach + extended insert), qpos frames recorded
  python -u wd.py render    CPU pool: wrist renders per frame -> estimates vs ground truth  -> out/frames.jsonl
  python -u wd.py closed    touch-off -> replanned scoops; GPU: open loop vs camera-stopped  -> out/closed.json
  python -u wd.py figs      annotated wrist frames
Uses ~/transic_sim/transic.py (plans, scenes) and overnight.batch (GPU physics) unchanged.

Error injection = transic E2: tip=(radial, dz) goes into SpoonIK.correction (the robot's wrong belief about where its
tip is); dz > 0 -> the real (sim) tip ends up dz HIGHER than planned. surf = believed surface - true surface.
"""
import json, os, pickle, subprocess, sys, time
from pathlib import Path
import numpy as np

HOME = Path.home()
sys.path.insert(0, str(HOME/'transic_sim'))
os.environ.setdefault('OUTDIR', str(HOME/'wrist_depth/out'))
import transic as T                                              # noqa: E402
on = T.on
OUT = Path(os.environ['OUTDIR']); OUT.mkdir(parents=True, exist_ok=True)
SCN = HOME/'transic_sim/out'
SMOKE = bool(int(os.environ.get('SMOKE', '0')))
NSC = dict(medium=2, full=1) if SMOKE else dict(medium=10, full=6)
CONDS = {'none': ([0., 0.], 0.), 'tip_high': ([0., .010], 0.), 'tip_low': ([0., -.010], 0.),
         'surf_high': ([0., 0.], .005), 'surf_low': ([0., 0.], -.005)}
DEEP_EDIT = [0, 0, .55, 0, .34, 0, 0, .8]        # E1 mean best edit (medium): deeper, steeper, tighter margins
REC_EVERY = 25                                    # GPU steps (2 ms) between recorded frames = 50 ms
H, W = 480, 640
RB = .0035


# ------------------------------------------------------------------ prep
def scenes(lev):
    z = np.load(SCN/f'scenes_{lev}.npz')
    return dict(piles=z['piles'], surf=z['surf'])


def truncate(plan):
    k = max(i for i, p in enumerate(plan['phases']) if p == 'insert') + 1
    return dict(Q=plan['Q'][:k], dts=plan['dts'][:k], phases=plan['phases'][:k])


def prep_one(a):
    lev, i, cname, surf_true = a
    tip, ds = CONDS[cname]
    job = dict(bowl=T.BOWL.tolist(), surf=surf_true + ds, tip=tip)
    v_base, ok = T.base_job(job)
    v_pr = v_base
    if not ok:      # wrong belief makes the base unplannable: probe from the nominal entry instead (noted)
        v_pr, _ = T.base_job(dict(job, surf=surf_true))
    e = dict(id=f'{lev}_{i:02d}_{cname}', level=lev, scene=i, cond=cname, tip=tip, surf_true=surf_true,
             surf_bel=surf_true + ds, v_base=v_base, base_ok=ok)
    e['plan_base'] = T.plan_abs(dict(job, v=v_base)) if ok else None
    vd, pd = None, None
    for f in (1., .75, .5, .25):
        vd = T.apply_edit(v_base, np.array(DEEP_EDIT)*f).tolist()
        pd = T.plan_abs(dict(job, v=vd))
        if pd is not None:
            e['deep_f'] = f
            break
    e['v_deep'], e['plan_deep'] = vd, pd
    # probe = same entry/angle, insert extended up to 20 mm (sim margins if needed), cut after the insert phase
    e['plan_probe'] = None
    for extra in (.020, .016, .012, .009, .006):
        for mg in (0., 1.):
            v = np.array(v_pr); v[2] += extra; v[7] = mg
            p = T.plan_abs(dict(job, v=v.tolist()))
            if p is not None:
                e['plan_probe'], e['probe_extra'], e['v_probe'] = truncate(p), extra, v.tolist()
                break
        if e['plan_probe'] is not None:
            break
    return e


def cmd_prep():
    from multiprocessing import get_context
    args = []
    for lev in ('medium', 'full'):
        S = scenes(lev)
        for i in range(NSC[lev]):
            for c in CONDS:
                args.append((lev, i, c, float(S['surf'][i])))
    with get_context('fork').Pool(6, initializer=T.geo) as pool:
        eps = pool.map(prep_one, args, chunksize=1)
    pickle.dump(eps, open(OUT/'episodes.pkl', 'wb'))
    for k in ('plan_base', 'plan_deep', 'plan_probe'):
        print(k, 'planned', sum(e[k] is not None for e in eps), '/', len(eps))
    print('base inserts mm', sorted({round(e['v_base'][2]*1e3, 1) for e in eps}))


# ------------------------------------------------------------------ GPU
def gpu(lev, plans, piles, tag, record=False):
    spec = OUT/f'spec_{lev}_{tag}.npz'
    extra = dict(record=np.arange(len(plans)), record_every=REC_EVERY) if record else {}
    np.savez(spec, design=np.array(T.DES), bowl_x=.30, plans=np.array(plans + [None], dtype=object)[:-1],
             piles=np.stack(piles).astype(np.float64), n_beans=T.NB[lev], **extra)
    rf = Path(str(spec) + '.res.json'); rf.unlink(missing_ok=True)
    t = time.time()
    p = subprocess.run([sys.executable, '-u', on.__file__, 'batch', str(spec)], timeout=5400)
    print(f'gpu {lev} {tag}: {len(plans)} worlds, {time.time()-t:.0f} s, rc {p.returncode}', flush=True)
    return json.loads(rf.read_text()) if rf.exists() else None


def cmd_record():
    eps = pickle.load(open(OUT/'episodes.pkl', 'rb'))
    for lev in ('medium', 'full'):
        S = scenes(lev)
        E = [e for e in eps if e['level'] == lev and e['plan_probe'] is not None]
        res = gpu(lev, [e['plan_probe'] for e in E], [S['piles'][e['scene']] for e in E], 'probe', record=True)
        rec = np.load(OUT/f'spec_{lev}_probe.npz.rec.npy')
        np.save(OUT/f'probe_{lev}.npy', rec)
        json.dump(dict(ids=[e['id'] for e in E], res=res), open(OUT/f'probe_{lev}.json', 'w'))


# ------------------------------------------------------------------ CPU render + estimate
_S = {}


def scene_for(lev):
    if lev not in _S:
        import mujoco, fcntl
        with open(OUT/'.scene.lock', 'w') as lk:          # make_scene writes shared STL files: serialise
            fcntl.flock(lk, fcntl.LOCK_EX)
            sc = on.make_scene(T.DES, .30, T.NB[lev])[0]
            fcntl.flock(lk, fcntl.LOCK_UN)
        m = sc.model
        m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, W), max(m.vis.global_.offheight, H)
        _S[lev] = (sc, mujoco.Renderer(m, H, W), m.camera('wrist_cam').id)
    return _S[lev]


def cam_pose(d, cam):
    return d.cam_xpos[cam].copy(), d.cam_xmat[cam].reshape(3, 3) @ np.diag([1., -1., -1.])   # OpenCV axes


def render(sc, r, cam, kinds):
    out = {}
    r.update_scene(sc.data, camera=cam)
    if 'rgb' in kinds:
        out['rgb'] = r.render().copy()
    if 'seg' in kinds:      # flat-colour pass (MuJoCo's segmentation renderer indexes out of range here)
        m = sc.model
        rgba, mat = m.geom_rgba.copy(), m.geom_matid.copy()
        sp = m.geom_bodyid == sc.spoon_body
        m.geom_matid[:] = -1
        m.geom_rgba[:] = [1, 0, 0, 1]; m.geom_rgba[sp] = [0, 1, 0, 1]
        m.geom_rgba[:, 3] = rgba[:, 3]
        r.update_scene(sc.data, camera=cam)
        out['seg'] = r.render().copy()
        m.geom_rgba[:], m.geom_matid[:] = rgba, mat
    if 'depth' in kinds:
        r.enable_depth_rendering(); out['depth'] = r.render().copy(); r.disable_depth_rendering()
    return out


def spoon_geom_mask(sc, seg):
    s = seg.astype(int)
    return (s[..., 1] > s[..., 0] + 10) & (s[..., 1] > 20)


def local_surface(pile0, xy, bowl_c):
    """Undisturbed bean surface at xy: p90 of bean-top z within 10 mm (15 mm if sparse)."""
    p = pile0[pile0[:, 2] > -1]
    dxy = np.hypot(p[:, 0] + bowl_c[0] - xy[0], p[:, 1] + bowl_c[1] - xy[1])
    for rad in (.010, .015, .025):
        k = dxy < rad
        if k.sum() >= 3:
            return float(np.percentile(p[k, 2], 90) + RB)
    return float('nan')


def footprint(sc, r, cam, q_arm):
    """Spoon pixels and their camera-frame 3D points with no beans in the scene (the CAD footprint; fixed in the
    image because the camera is rigid with the spoon)."""
    import mujoco
    d = sc.data
    blk = on.bean_qpos_block(sc)
    ids = np.arange(len(blk))
    d.qpos[blk[:, :3]] = np.c_[2. + .03*(ids % 40), .03*(ids // 40), np.full(len(ids), -3.)]
    d.qpos[sc.arm_qadr] = q_arm
    mujoco.mj_forward(sc.model, d)
    o = render(sc, r, cam, ('seg', 'depth'))
    M = spoon_geom_mask(sc, o['seg'])
    v, u = np.nonzero(M)
    z = o['depth'][v, u]
    f = H/(2*np.tan(np.deg2rad(sc.model.cam_fovy[cam])/2))
    Pc = np.c_[(u - W/2)/f*z, (v - H/2)/f*z, z]
    pc, Rc = cam_pose(d, cam)
    sp = T.geo()['pts'][3]
    pb, Rb = sc.spoon_pose()
    tip_w = pb + Rb @ sp.tip
    tip_c = Rc.T @ (tip_w - pc)
    tu = int(round(tip_c[0]/tip_c[2]*f + W/2)); tv = int(round(tip_c[1]/tip_c[2]*f + H/2))
    return dict(M=M, u=u, v=v, Pc=Pc, tip_c=tip_c, tip_px=(tu, tv), f=f)


def estimate(hpix, vis, bin_mm=2.):
    """hpix: height of each footprint pixel above the dish tip (m); vis: visible (bool).
    stripe/boundary: scan graduation bands (bin_mm tall) from the top down; immersion = top of the first band
    that is mostly covered (<50% visible).  area: covered fraction mapped through the footprint's height CDF.
    tip: visible fraction of the lowest band (h < 3 mm)."""
    hb = hpix*1e3
    nb = int(np.ceil(max(hb.max(), 1)/bin_mm))
    k = np.clip((hb/bin_mm).astype(int), 0, nb - 1)
    cnt = np.bincount(k, minlength=nb); vc = np.bincount(k, weights=vis, minlength=nb)
    frac = np.where(cnt > 20, vc/np.maximum(cnt, 1), np.nan)
    est = 0.
    for b in range(nb - 1, -1, -1):
        if np.isfinite(frac[b]) and frac[b] < .5:
            est = (b + 1)*bin_mm
            break
    cov = 1 - vis.mean()
    area = float(np.percentile(hb, 100*cov)) if cov > 0 else 0.
    tipv = float(vis[hb < 3].mean()) if (hb < 3).any() else float('nan')
    return est, area, tipv, frac


def render_episode(a):
    """One probe episode: per recorded frame in the insert phase, truth and estimates."""
    import mujoco
    e, frames, abort_step, rows_ins = a
    lev = e['level']
    sc, r, cam = scene_for(lev)
    d, m = sc.data, sc.model
    sp = T.geo()['pts'][3]
    ik = T.geo()['ik']
    pile0 = scenes(lev)['piles'][e['scene']]
    fp = None
    out = []
    first_contact = None
    for j, q in enumerate(frames):
        step = j*REC_EVERY
        if step < rows_ins[0] - 10 or step > rows_ins[1] + 25 or (abort_step >= 0 and step > abort_step):
            continue
        if fp is None:
            fp = footprint(sc, r, cam, q[sc.arm_qadr])
        d.qpos[:] = q
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        pb, Rb = sc.spoon_pose()
        tip = pb + Rb @ sp.tip
        surf = local_surface(pile0, tip[:2], sc.bowl.center)
        contact = False
        for c in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if (b1 == sc.spoon_body and sc.geom_is_bean[c.geom2]) or (b2 == sc.spoon_body and sc.geom_is_bean[c.geom1]):
                contact = True; break
        o = render(sc, r, cam, ('rgb', 'seg'))
        pc, Rc = cam_pose(d, cam)
        hpix = (Rc @ (fp['Pc'] - fp['tip_c']).T)[2]                  # height above the tip, world z
        vis_seg = spoon_geom_mask(sc, o['seg'])[fp['v'], fp['u']]
        rgb = o['rgb'][fp['v'], fp['u']].astype(int)
        vis_rgb = ~((rgb[:, 0] > rgb[:, 2] + 25) & (rgb[:, 0] > rgb[:, 1] + 15))   # beans are red, spoon blue
        est_s, area_s, tip_s, frac = estimate(hpix, vis_seg)
        est_r, area_r, tip_r, _ = estimate(hpix, vis_rgb)
        ik.correction = tuple(e['tip'])
        bel_tip_z = float(ik.fk(q[sc.arm_qadr][:5])[0][2])
        ik.correction = (0., 0.)
        out.append(dict(step=step, tip_z=float(tip[2]), surf_local=surf, depth_true=(surf - tip[2])*1e3, contact=contact,
                        est_seg=est_s, area_seg=area_s, tipvis_seg=tip_s, est_rgb=est_r, area_rgb=area_r, tipvis_rgb=tip_r,
                        bel_tip_z=bel_tip_z, cov_frac=float(1 - vis_seg.mean())))
        if os.environ.get('SAVE_IMG') and e['id'] in os.environ['SAVE_IMG'].split(','):
            np.savez_compressed(OUT/f'img_{e["id"]}_{step}.npz', rgb=o['rgb'], M=fp['M'], vis=vis_seg, u=fp['u'], v=fp['v'],
                                hpix=hpix, tip_px=fp['tip_px'], **{k: out[-1][k] for k in ('depth_true', 'est_seg', 'area_seg')})
    return dict(id=e['id'], frames=out, n_fp=int(fp['M'].sum()) if fp else 0,
                hmax=float(hpix.max()*1e3) if fp else 0, tip_px=fp['tip_px'] if fp else None)


def ins_rows(plan):
    """Step range of the insert phase in overnight.ctrl_rows."""
    ts = .002
    s = int(.3/ts); lo = hi = None
    for k in range(1, len(plan['Q'])):
        n = max(int(round(plan['dts'][k]/ts)), 1)
        if plan['phases'][k] == 'insert' and lo is None:
            lo = s
        s += n
    return lo, s


def cmd_render():
    from multiprocessing import get_context
    eps = {e['id']: e for e in pickle.load(open(OUT/'episodes.pkl', 'rb'))}
    only = os.environ.get('ONLY')
    args = []
    for lev in ('medium', 'full'):
        meta = json.load(open(OUT/f'probe_{lev}.json'))
        rec = np.load(OUT/f'probe_{lev}.npy', mmap_mode='r')
        for w, eid in enumerate(meta['ids']):
            if only and eid not in only.split(','):
                continue
            e = eps[eid]
            args.append((e, np.array(rec[w]), meta['res']['abort_step'][w], ins_rows(e['plan_probe'])))
    fn = OUT/('frames_sel.jsonl' if only else 'frames.jsonl')
    with get_context('fork').Pool(int(os.environ.get('NPROC', 6))) as pool, fn.open('w') as fh:
        for k, res in enumerate(pool.imap_unordered(render_episode, args)):
            fh.write(json.dumps(res) + '\n'); fh.flush()
            print(f'rendered {k+1}/{len(args)} {res["id"]}: {len(res["frames"])} frames', flush=True)


# ------------------------------------------------------------------ closed loop
TH = float(os.environ.get('TOUCH_TH', .9))      # touch-off: tip band (lowest 3 mm of the footprint) < TH visible
ATTR = os.environ.get('ATTR', 'surf')           # what the touch-off discrepancy is attributed to: surf | tip


def touchoff(fr, key='tipvis_rgb', th=None):
    th = TH if th is None else th
    for f in fr:
        if np.isfinite(f[key]) and f[key] < th:
            return f
    return None


def cmd_closed():
    eps = {e['id']: e for e in pickle.load(open(OUT/'episodes.pkl', 'rb'))}
    R = {json.loads(l)['id']: json.loads(l) for l in (OUT/'frames.jsonl').read_text().splitlines()}
    from multiprocessing import get_context
    # calibration (the one constant the method needs): on the no-error episodes, true planner surface minus the
    # believed tip height at the touch-off frame. Applied unchanged to the error episodes.
    cal = [eps[i]['surf_true'] - touchoff(r['frames'])['bel_tip_z'] for i, r in R.items()
           if eps[i]['cond'] == 'none' and touchoff(r['frames'])]
    bias = float(np.median(cal))
    print(f'touch-off bias {bias*1e3:.1f} mm (sd {np.std(cal)*1e3:.1f}, n {len(cal)})', flush=True)
    json.dump(dict(bias=bias, sd=float(np.std(cal)), n=len(cal), th=TH), open(OUT/'touchoff_cal.json', 'w'))
    jobs, meta = [], []
    for eid, e in eps.items():
        rr = R.get(eid)
        to = touchoff(rr['frames']) if rr else None
        s_new = to['bel_tip_z'] + bias if to else None
        job = dict(bowl=T.BOWL.tolist(), surf=e['surf_bel'], tip=e['tip'])
        for tgt in ('base', 'deep'):
            if ATTR != 'tip':          # the tip-attribution run reuses the open-loop rows of closed.json
                meta.append((eid, tgt, 'open')); jobs.append(dict(job, tgt=tgt))
            if s_new is not None and ATTR == 'tip':   # discrepancy = tip error: update the tip model, keep the surface
                meta.append((eid, tgt, 'camera')); jobs.append(dict(job, tgt=tgt, tip=[e['tip'][0], e['tip'][1] + s_new - e['surf_bel']]))
            elif s_new is not None:
                meta.append((eid, tgt, 'camera')); jobs.append(dict(job, tgt=tgt, surf=s_new))
            else:           # tip never covered before the robot's own depth limit: no correction (camera = open loop)
                meta.append((eid, tgt, 'camera', 'no touch-off: fallback to open loop')); jobs.append(dict(job, tgt=tgt))
    with get_context('fork').Pool(6, initializer=T.geo) as pool:
        plans = pool.map(_plan_or_none, jobs, chunksize=1)
    for k, p in enumerate(plans):
        if p is not None:
            jobs[k]['v'] = p.pop('v')
    out = []
    for lev in ('medium', 'full'):
        S = scenes(lev)
        idx = [k for k, mm in enumerate(meta) if eps[mm[0]]['level'] == lev]
        res = None
        for c0 in range(0, len(idx), 100):          # <= 100 worlds per GPU batch
            ch = idx[c0:c0+100]
            r_ = gpu(lev, [plans[k] for k in ch], [S['piles'][eps[meta[k][0]]['scene']] for k in ch], f'closed{ATTR}{c0}')
            if res is None:
                res = r_
            else:
                for key in ('grams', 'abort_step', 'finite', 'max_spoon_bowl', 'max_arm_bowl'):
                    res[key] += r_[key]
        for j, k in enumerate(idx):
            mm = meta[k]
            ok = plans[k] is not None and res is not None and res['abort_step'][j] < 0 and res['finite'][j]
            out.append(dict(id=mm[0], level=lev, cond=eps[mm[0]]['cond'], target=mm[1], mode=mm[2],
                            note=mm[3] if len(mm) > 3 else '', planned=plans[k] is not None,
                            grams=float(res['grams'][j]) if ok else 0., abort=int(res['abort_step'][j]) if res else -2,
                            spoon_bowl_N=float(res['max_spoon_bowl'][j]) if res else 0.,
                            arm_bowl_N=float(res['max_arm_bowl'][j]) if res else 0.,
                            surf_used=(jobs[k] or {}).get('surf'), v=(jobs[k] or {}).get('v')))
    json.dump(out, open(OUT/('closed_tip.json' if ATTR == 'tip' else 'closed.json'), 'w'), indent=0)
    print('closed loop done', len(out))


def _plan_or_none(job):
    """Full classical planning from the given surface belief: base_job, then (deep) the E1 edit, shrunk until feasible."""
    if job is None:
        return None
    v, ok = T.base_job(job)
    if not ok:
        return None
    if job['tgt'] == 'base':
        p = T.plan_abs(dict(job, v=v))
        return dict(p, v=v) if p else None
    for f in (1., .75, .5, .25, 0.):
        vd = T.apply_edit(v, np.array(DEEP_EDIT)*f).tolist()
        p = T.plan_abs(dict(job, v=vd))
        if p is not None:
            return dict(p, v=vd)
    return None


def cmd_figs():
    """Annotated wrist frames from img_*.npz: spoon footprint (CAD, no beans) outline, covered footprint pixels red,
    true waterline (footprint pixels at the true immersion height) yellow, estimated stripe boundary cyan."""
    import cv2
    pick = sys.argv[2].split(',')                 # id@step,...
    tiles = []
    for p in pick:
        eid, step = p.split('@')
        z = np.load(OUT/f'img_{eid}_{step}.npz')
        img = z['rgb'].copy()
        M = z['M'].astype(np.uint8)
        cs, _ = cv2.findContours(M, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        u, v, vis, h = z['u'], z['v'], z['vis'], z['hpix']*1e3
        ov = img.copy()
        ov[v[~vis], u[~vis]] = (255, 60, 60)
        img = cv2.addWeighted(img, .55, ov, .45, 0)
        cv2.drawContours(img, cs, -1, (255, 255, 255), 1)
        dt, es = float(z['depth_true']), float(z['est_seg'])
        for val, col in ((dt, (255, 230, 0)), (es, (0, 255, 255))):
            k = np.abs(h - val) < .4
            img[v[k], u[k]] = col
        tu, tv = [int(x) for x in z['tip_px']]
        cv2.circle(img, (tu, tv), 6, (255, 0, 255), 2)
        top = np.full((54, W, 3), 255, np.uint8)
        cv2.putText(top, f'{eid} t={int(step)*.002:.2f}s', (6, 20), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 1)
        cv2.putText(top, f'true depth {dt:.1f} mm (yellow)  stripe est {es:.0f} mm (cyan)  area est {float(z["area_seg"]):.1f}',
                    (6, 44), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 1)
        tiles.append(np.vstack([top, img]))
    out = np.hstack([np.pad(t, ((0, 0), (3, 3), (0, 0)), constant_values=255) for t in tiles])
    cv2.imwrite(str(OUT/sys.argv[3]), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    print(OUT/sys.argv[3])


if __name__ == '__main__':
    dict(prep=cmd_prep, record=cmd_record, render=cmd_render, closed=cmd_closed, figs=cmd_figs)[sys.argv[1]]()
