"""Thin-layer fixes (sim only; run on Macchiato in ~/thin_layer_fixes with ~/scoop_sim/.venv-gpu2).

Reuses ~/soft_scrape/soft.py (floor-following PressPlanner, privileged entries, transic scenes). New here:

* Torque cap: per world and per step, the actuator force on the softened joints (shoulder lift, elbow, wrist flex) is
  clamped to cap*limit during insert + drag + the first LIFT_SOFT s of the lift, then restored over RAMP_OUT s. Done in
  the ctrl kernel: u = kp*s*(target-q) - kv*qd, clamped to +-cap*lim, ctrl = q + (u + kv*qd)/kp, so the position
  actuator outputs exactly u (same trick as the soft.py kp scaling). This is a *total* output cap, like the STS3215
  torque-limit register: gravity must fit under it.
* Tip deflection: actual spoon-tip position (GPU, every REC steps) vs FK of the commanded joints (CPU).
* Spoon designs (exp 2): DESIGN env / spec field replaces transic.DES for planning and the GPU scene.

  python -u thin.py grav                 static gravity check: capped arm holding the scrape pose in free air
  python -u thin.py grid [SMOKE]         exp 1 grid -> out/cap_grid.jsonl
  python -u thin.py geo [SMOKE]          exp 2 spoon-geometry sweep -> out/geo_*.jsonl
  python -u thin.py gpu SPEC             internal GPU subprocess
"""
import json, os, sys, time, subprocess
from pathlib import Path
from types import SimpleNamespace
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.home()/'soft_scrape'))
sys.path.insert(0, str(Path.home()/'transic_sim'))
import transic as T                                     # noqa: E402
if os.environ.get('DESIGN'):
    T.DES = tuple(json.loads(os.environ['DESIGN']))
import soft as S                                         # noqa: E402
on = T.on
OUT = HERE/'out'
PY = sys.executable
SOFT_J = S.SOFT_J
RAMP_IN = .15
RAMP_OUT = float(os.environ.get('RAMP_OUT', .6))
LIFT_SOFT = .4
REC = 10
TIPERR = S.TIPERR
PRESS = [0., .003, .006]
# (kp scale, torque cap) on shoulder lift + elbow + wrist flex during insert + drag
# cap < 0: hypothetical gravity-compensated cap, actuator force clamped to gravity torque +- |cap|*lim (not what an
# STS3215 torque limit does; it caps the total output)
CONFIGS = [(1., 1.), (1., .5), (1., .3), (1., .2), (1., .1), (1/8, .3), (1/8, .2), (1/32, .3), (1/32, .2), (1., -.1), (1., -.05)]


def set_design(des):
    T.DES = tuple(des)
    T._C.clear()


# ------------------------------------------------------------------ GPU
def profiles(ph, kp, cap, ts):
    """(T, 6) kp scale and (T, 6) torque-cap fraction. Ramp in over RAMP_IN at the insert start, hold through the drag
    and LIFT_SOFT s of the lift, ramp out over RAMP_OUT."""
    soft = np.zeros(len(ph))
    ins, lift = np.where(ph == 1)[0], np.where(ph == 3)[0]
    if len(ins) and len(lift):
        a, b = ins[0], lift[0] + int(LIFT_SOFT/ts)
        ni, no = max(int(RAMP_IN/ts), 1), max(int(RAMP_OUT/ts), 1)
        soft[a:b] = 1.
        soft[a:a+ni] = np.linspace(0, 1, len(soft[a:a+ni]))
        soft[b:b+no] = np.linspace(1, 0, len(soft[b:b+no]))
    Sk, Cp = np.ones((len(ph), 6)), np.ones((len(ph), 6))
    for j in SOFT_J:
        Sk[:, j] = 1 - (1 - kp)*soft
        Cp[:, j] = 1 - (1 - abs(cap))*soft
    return Sk, Cp


def gpu_kernels():
    import warp as wp

    @wp.kernel
    def set_ctrl(traj: wp.array3d(dtype=float), Sk: wp.array3d(dtype=float), Cp: wp.array3d(dtype=float),
                 step: wp.array(dtype=int), act: wp.array(dtype=int), qadr: wp.array(dtype=int),
                 dadr: wp.array(dtype=int), qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float),
                 kp: wp.array(dtype=float), kv: wp.array(dtype=float), lim: wp.array(dtype=float),
                 ctrl: wp.array2d(dtype=float), ph: wp.array2d(dtype=int), pe_s: wp.array2d(dtype=float),
                 sat: wp.array2d(dtype=float), bias: wp.array2d(dtype=float), gff: wp.array(dtype=float)):
        w, j = wp.tid()
        s = wp.min(step[0], traj.shape[1] - 1)
        q = qpos[w, qadr[j]]
        qd = qvel[w, dadr[j]]
        e = traj[w, s, j] - q
        g = gff[w]*bias[w, dadr[j]]
        u = kp[j]*Sk[w, s, j]*e - kv[j]*qd + g
        c = Cp[w, s, j]*lim[j]
        uc = wp.clamp(u, wp.max(g - c, -lim[j]), wp.min(g + c, lim[j]))
        ctrl[w, act[j]] = q + (uc + kv[j]*qd)/kp[j]
        if ph[w, s] == 1 or ph[w, s] == 2:
            pe_s[w, j] = wp.max(pe_s[w, j], wp.abs(e))
            if wp.abs(u - g) > c:
                sat[w, j] = sat[w, j] + 1.0

    @wp.kernel
    def torque(af: wp.array2d(dtype=float), act: wp.array(dtype=int), lim: wp.array(dtype=float),
               ph: wp.array2d(dtype=int), step: wp.array(dtype=int), tq_s: wp.array2d(dtype=float)):
        w, j = wp.tid()
        s = wp.min(step[0], ph.shape[1] - 1)
        if ph[w, s] == 1 or ph[w, s] == 2:
            tq_s[w, j] = wp.max(tq_s[w, j], wp.abs(af[w, act[j]])/lim[j])

    @wp.kernel
    def rec_tip(xpos: wp.array2d(dtype=wp.vec3), xmat: wp.array2d(dtype=wp.mat33), body: int, tl: wp.vec3,
                step: wp.array(dtype=int), every: int, buf: wp.array3d(dtype=float)):
        w = wp.tid()
        s = step[0]
        if s % every == 0:
            f = s/every
            if f < buf.shape[1]:
                p = xpos[w, body] + xmat[w, body]*tl
                buf[w, f, 0] = p[0]
                buf[w, f, 1] = p[1]
                buf[w, f, 2] = p[2]
    @wp.kernel
    def phase_peak(fsb: wp.array(dtype=float), ph: wp.array2d(dtype=int), step: wp.array(dtype=int), ts: float,
                   ema: wp.array(dtype=float), pk: wp.array2d(dtype=float)):
        w = wp.tid()
        s = wp.min(step[0], ph.shape[1] - 1)
        ema[w] = ema[w] + (fsb[w] - ema[w])*ts/0.05
        p = ph[w, s]
        if p <= 4:
            pk[w, p] = wp.max(pk[w, p], ema[w])
    return SimpleNamespace(set_ctrl=set_ctrl, torque=torque, rec_tip=rec_tip, phase_peak=phase_peak)


def cmd_tips(sc, traj, ph, every):
    """FK spoon tip of the commanded joints at the recorded frames of phases 1..3 (CPU)."""
    import mujoco
    m, d = sc.model, __import__('mujoco').MjData(sc.model)
    tl = np.asarray(sc.spoon.tip, float)
    out = np.full((traj.shape[0], traj.shape[1]//every + 1, 3), np.nan)
    for w in range(traj.shape[0]):
        for f in range(out.shape[1]):
            s = f*every
            if s >= traj.shape[1] or not (1 <= ph[w, s] <= 3):
                continue
            d.qpos[sc.arm_qadr] = traj[w, s]
            mujoco.mj_kinematics(m, d)
            out[w, f] = d.xpos[sc.spoon_body] + d.xmat[sc.spoon_body].reshape(3, 3) @ tl
    return out


def gpu(spec_path):
    import mujoco, warp as wp
    import mujoco_warp as mjw
    spec = np.load(spec_path, allow_pickle=True)
    if 'design' in spec.files:
        set_design(spec['design'].tolist())
    plans, piles, kps, caps = list(spec['plans']), spec['piles'], spec['kp'], spec['cap']
    n_beans = int(spec['n_beans'])
    nw = len(plans)
    t0 = time.time()
    sc, cfg, _ = on.make_scene(T.DES, .30, n_beans)
    m = sc.model
    ts = m.opt.timestep
    A = sc.act.astype(int)
    kp = m.actuator_gainprm[A, 0].astype(np.float32)
    kv = (-m.actuator_biasprm[A, 2]).astype(np.float32)
    lim = m.actuator_forcerange[A, 1].astype(np.float32)
    jid = [int(np.where(m.jnt_qposadr == a)[0][0]) for a in sc.arm_qadr]
    dadr = np.array([m.jnt_dofadr[j] for j in jid], np.int32)
    hold = cfg['scoop'].get('hold', 2.)
    tr = [S.ctrl_rows(p, ts, cfg['closed_jaw'], hold) for p in plans]
    Tn = max(len(t[0]) for t in tr)
    traj = np.stack([np.vstack([t[0], np.repeat(t[0][-1:], Tn - len(t[0]), 0)]) for t in tr]).astype(np.float32)
    ph = np.stack([np.r_[t[1], np.full(Tn - len(t[1]), 4)] for t in tr]).astype(np.int32)
    prof = [profiles(ph[w], float(kps[w]), float(caps[w]), ts) for w in range(nw)]
    Sk = np.stack([p[0] for p in prof]).astype(np.float32)
    Cp = np.stack([p[1] for p in prof]).astype(np.float32)
    gff_wp = wp.array((np.asarray(caps) < 0).astype(np.float32), dtype=float)
    q0 = np.tile(sc.data.qpos, (nw, 1))
    blk = on.bean_qpos_block(sc)
    pl = piles.copy()
    far = pl[:, :, 2] < -1
    pl[:, :, 0] += np.where(far, 0., sc.bowl.center[0]); pl[:, :, 1] += np.where(far, 0., sc.bowl.center[1])
    q0[:, blk] = pl
    q0[:, sc.arm_qadr] = traj[:, 0]
    mujoco.mj_forward(m, sc.data)
    mjm, mjd = on.gpu_data(m, sc.data, nw, sc.n_beans)
    mjd.qpos.assign(q0.astype(np.float32)); mjd.qvel.zero_()
    mjd.ctrl.assign(np.zeros((nw, m.nu), np.float32))
    K, K0, KS = gpu_kernels(), on.gpu_kernels(), S.gpu_kernels()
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
    tipbuf = wp.zeros((nw, Tn//REC + 1, 3), dtype=float)
    tl = wp.vec3(*[float(x) for x in sc.spoon.tip])
    sb = int(sc.spoon_body)

    def pre():
        wp.launch(K.set_ctrl, dim=(nw, 6), inputs=[traj_wp, Sk_wp, Cp_wp, step, act, qadr, dadr_wp, mjd.qpos, mjd.qvel,
                                                   kp_wp, kv_wp, lim_wp, mjd.ctrl, ph_wp, pe_s, sat, mjd.qfrc_bias, gff_wp])

    def post():
        mjw.contact_force(mjm, mjd, ids, False, force)
        wp.launch(K0.watch, dim=nac, inputs=[mjd.nacon, mjd.contact.geom, mjd.contact.worldid, force, gclass_wp, fsb, fab])
        wp.launch(K.torque, dim=(nw, 6), inputs=[mjd.actuator_force, act, lim_wp, ph_wp, step, tq_s])
        wp.launch(K.rec_tip, dim=nw, inputs=[mjd.xpos, mjd.xmat, sb, tl, step, REC, tipbuf])
        wp.launch(K.phase_peak, dim=nw, inputs=[fsb, ph_wp, step, ts, ema2, pk])
        wp.launch(KS.judge, dim=nw, inputs=[fsb, fab, ph_wp, step, m_scr, m_lift, mab, imp, ts, ema, m_ema])
        wp.launch(K0.inc, dim=1, inputs=[step])
    rec_w = list(spec['record']) if 'record' in spec.files else []
    frames = []
    t = time.time()
    on.run_graph(mjm, mjd, Tn, pre, post, every=int(spec['record_every']) if rec_w else 0,
                 cb=(lambda: frames.append(mjd.qpos.numpy()[rec_w].copy())) if rec_w else None)
    t_gpu = time.time() - t
    if rec_w:
        np.save(str(spec_path) + '.rec.npy', np.stack(frames, 1).astype(np.float32))
    xpos = mjd.xpos.numpy()[:, sc.bean_bodies]
    b = sc.bowl
    rho = np.hypot(xpos[..., 0]-b.center[0], xpos[..., 1]-b.center[1])
    lifted = xpos[..., 2] > b.center[2] + .02
    table_z = b.center[2] - b.height
    spill = (rho > b.rim_radius + b.wall + .003) & (xpos[..., 2] < table_z + .03) & (xpos[..., 2] > table_z - .05)
    g = (lifted*sc.bean_mass).sum(-1)*1e3
    s_ = (spill*sc.bean_mass).sum(-1)*1e3
    qf = mjd.qpos.numpy()
    # tip deflection: actual - FK(commanded), frames in insert+drag (dz) and in the capped part of the lift
    act_tip = tipbuf.numpy()
    cmd_tip = cmd_tips(sc, traj, ph, REC)
    phf = ph[:, ::REC]
    F = min(act_tip.shape[1], cmd_tip.shape[1], phf.shape[1])
    dev = act_tip[:, :F] - cmd_tip[:, :F]
    phf = phf[:, :F]
    sd = (phf == 1) | (phf == 2)
    dz_lo, dz_hi, dxy, dz_lift = [], [], [], []
    for w in range(nw):
        v = dev[w][sd[w] & np.isfinite(dev[w, :, 2])]
        vl = dev[w][(phf[w] == 3) & np.isfinite(dev[w, :, 2])]
        dz_lo.append(float(v[:, 2].min()) if len(v) else 0.); dz_hi.append(float(v[:, 2].max()) if len(v) else 0.)
        dxy.append(float(np.hypot(v[:, 0], v[:, 1]).max()) if len(v) else 0.)
        dz_lift.append(float(vl[:, 2].min()) if len(vl) else 0.)
    nsd = np.maximum((ph == 1).sum(1) + (ph == 2).sum(1), 1)
    res = dict(grams=g.round(3).tolist(), spill=s_.round(3).tolist(), f_scrape=m_scr.numpy().round(2).tolist(),
               f_lift=m_lift.numpy().round(2).tolist(), f_ema=m_ema.numpy().round(2).tolist(), f_arm=mab.numpy().round(2).tolist(),
               impulse=imp.numpy().round(3).tolist(), pe_s=pe_s.numpy().round(4).tolist(), tq_s=tq_s.numpy().round(3).tolist(),
               sat=(sat.numpy()/nsd[:, None]).round(3).tolist(), f_phase=pk.numpy().round(2).tolist(),
               dz_lo=np.round(dz_lo, 4).tolist(), dz_hi=np.round(dz_hi, 4).tolist(), dxy=np.round(dxy, 4).tolist(),
               dz_lift=np.round(dz_lift, 4).tolist(),
               finite=(np.isfinite(xpos).all(axis=(1, 2)) & np.isfinite(qf).all(1)).tolist(), gpu_s=t_gpu,
               total_s=time.time()-t0, sim_s=Tn*ts)
    if 'save_state' in spec.files:                 # bean states for the next scoop: lifted/spilled/out-of-bowl parked
        st = qf[:, blk].copy()
        farf = st[:, :, 2] < -1
        st[:, :, 0] -= np.where(farf, 0., b.center[0]); st[:, :, 1] -= np.where(farf, 0., b.center[1])
        rm = (lifted | spill | (rho > b.rim_radius + b.wall)) & ~farf
        for w in range(nw):
            ids = np.where(rm[w])[0]
            st[w, ids, :3] = np.c_[2. + .03*(ids % 40), .03*(ids // 40), np.full(len(ids), -3.)]
            st[w, ids, 3:7] = [1, 0, 0, 0]
        np.save(str(spec_path) + '.state.npy', st)
        res['n_in'] = (st[:, :, 2] > -1).sum(1).tolist()
    print(f'gpu: {nw} worlds, {Tn*ts:.1f} s sim in {t_gpu:.0f} s; grams {g.mean():.2f}', flush=True)
    Path(str(spec_path) + '.res.json').write_text(json.dumps(res))


FIELDS = ('grams', 'spill', 'f_scrape', 'f_ema', 'f_lift', 'f_arm', 'impulse', 'pe_s', 'tq_s', 'sat', 'dz_lo', 'dz_hi',
          'dxy', 'dz_lift', 'finite', 'f_phase')


def run_gpu(lev, plans, piles, kps, caps, tag, extra=None):
    OUT.mkdir(exist_ok=True)
    spec = OUT/f'spec_{lev}_{os.getpid()}.npz'
    np.savez(spec, plans=np.array(plans + [None], dtype=object)[:-1], piles=np.stack(piles).astype(np.float64),
             kp=np.array(kps), cap=np.array(caps), n_beans=T.NB[lev], design=np.array(T.DES), **(extra or {}))
    rf = Path(str(spec) + '.res.json'); rf.unlink(missing_ok=True)
    t = time.time()
    p = subprocess.run([PY, '-u', __file__, 'gpu', str(spec)], timeout=3600)
    res = json.loads(rf.read_text()) if (p.returncode == 0 and rf.exists()) else None
    print(f'[{time.strftime("%H:%M:%S")}] {tag}: {len(plans)} worlds in {time.time()-t:.0f} s, ok {res is not None}', flush=True)
    if not ({'record', 'save_state'} & set(extra or {})):
        spec.unlink(missing_ok=True); rf.unlink(missing_ok=True)
    return res, spec


class Batcher:
    def __init__(self, lev, out, cap):
        self.lev, self.out, self.cap, self.items = lev, out, cap, []

    def add(self, plan, pile, kp, capf, meta):
        self.items.append((plan, pile, kp, capf, meta))
        if len(self.items) >= self.cap:
            self.flush()

    def flush(self):
        if not self.items:
            return
        it = self.items
        res, _ = run_gpu(self.lev, [i[0] for i in it], [i[1] for i in it], [i[2] for i in it], [i[3] for i in it],
                         f'{self.lev} {len(it)}')
        with self.out.open('a') as fh:
            for k, i in enumerate(it):
                r = dict(i[4])
                if res is None:
                    r.update(gpu_fail=True)
                else:
                    r.update({f: res[f][k] for f in FIELDS if f in res})
                fh.write(json.dumps(r) + '\n')
        self.items = []


def soft_entries():
    E = {}
    for r in map(json.loads, (Path.home()/'soft_scrape/out/grid.jsonl').read_text().splitlines()):
        if r['variant'] == 'drag' and r.get('entry') is not None:
            E[(r['lev'], r['scene'])] = r['entry']
    return E


# ------------------------------------------------------------------ exp 1
def cmd_grid(smoke):
    from multiprocessing import get_context
    OUT.mkdir(exist_ok=True)
    nth, nmed = (2, 1) if smoke else (int(os.environ.get('NTHIN', 16)), int(os.environ.get('NMED', 8)))
    configs = [(1., 1.), (1., .2), (1/32, .3)] if smoke else CONFIGS
    presses = [.003] if smoke else PRESS
    errs = ['none', 'low10'] if smoke else list(TIPERR)
    out = OUT/('cap_smoke.jsonl' if smoke else 'cap_grid.jsonl')
    done = {(r['lev'], r['scene']) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    E = soft_entries()
    pool = get_context('fork').Pool(int(os.environ.get('NPROC', 5)), initializer=T.geo)
    for lev, ns in (('thin', nth), ('medium', nmed)):
        Sc = T.load_scenes(lev)
        B = Batcher(lev, out, 324 if lev == 'thin' else 162)
        for i in range(ns):
            if (lev, i) in done:
                continue
            ent = E.get((lev, i))
            cells = [(pr, e) for pr in presses for e in errs]
            plans = pool.map(S.plan_press, [dict(entry=ent, press=pr, variant='drag', tip=TIPERR[e]) for pr, e in cells]) \
                if ent is not None else [None]*len(cells)
            print(f'{lev} scene {i}: entry {ent}, {sum(p is not None for p in plans)}/{len(cells)} planned', flush=True)
            for (pr, e), p in zip(cells, plans):
                base = dict(lev=lev, scene=i, press=pr, err=e, entry=ent)
                if p is None:
                    with out.open('a') as fh:
                        fh.writelines(json.dumps(dict(base, kp=k, cap=c, planned=False)) + '\n' for k, c in configs)
                    continue
                for k, c in configs:
                    B.add(p, Sc['piles'][i], k, c, dict(base, kp=k, cap=c, planned=True, frac_press=p['frac_press'],
                                                         clear_min=p['drag_clear_min']))
        B.flush()
    pool.close()


# ------------------------------------------------------------------ gravity check (CPU)
def cmd_grav():
    import mujoco
    caps = [1., .5, .3, .2, .15, .1]
    out = {}
    sc, cfg, _ = on.make_scene(T.DES, .30, 150)
    m = sc.model
    A = sc.act.astype(int)
    kp, kv, lim = m.actuator_gainprm[A, 0], -m.actuator_biasprm[A, 2], m.actuator_forcerange[A, 1]
    jid = [int(np.where(m.jnt_qposadr == a)[0][0]) for a in sc.arm_qadr]
    dadr = np.array([m.jnt_dofadr[j] for j in jid])
    tl = np.asarray(sc.spoon.tip)
    E = soft_entries()
    for tag, tipdz in (('air +30 mm', .03),):
        p = S.plan_press(dict(entry=E[('thin', 0)], press=0., variant='drag', tip=tipdz))
        k = [i for i, ph in enumerate(p['phases']) if ph == 'drag']
        for which, qi in (('drag start', k[0]), ('mid drag', k[len(k)//2]), ('drag end', k[-1])):
            qc = np.r_[p['Q'][qi], cfg['closed_jaw']]
            for kps in (1., 1/32):
                for c in caps:
                    d = mujoco.MjData(m)
                    blk = on.bean_qpos_block(sc)
                    for r in blk:
                        d.qpos[r[0]:r[0]+3] = [5., 5., -5.]; d.qpos[r[3]] = 1.
                    d.qpos[sc.arm_qadr] = qc
                    mujoco.mj_forward(m, d)
                    tip0 = d.xpos[sc.spoon_body] + d.xmat[sc.spoon_body].reshape(3, 3) @ tl
                    gtq = d.qfrc_bias[dadr].copy()
                    sat = np.zeros(6)
                    for it in range(int(2./m.opt.timestep)):
                        q, qd = d.qpos[sc.arm_qadr], d.qvel[dadr]
                        sk = np.ones(6); cp = np.ones(6)
                        sk[SOFT_J] = kps; cp[SOFT_J] = c
                        u = kp*sk*(qc - q) - kv*qd
                        cc = cp*lim
                        sat = np.maximum(sat, np.abs(u) > cc)
                        d.ctrl[A] = q + (np.clip(u, -cc, cc) + kv*qd)/kp
                        mujoco.mj_step(m, d)
                    tip = d.xpos[sc.spoon_body] + d.xmat[sc.spoon_body].reshape(3, 3) @ tl
                    r = dict(pose=which, kp=kps, cap=c, sag_mm=float((tip0 - tip)[2]*1e3),
                             dxyz_mm=float(np.linalg.norm(tip - tip0)*1e3), gravity_Nm=np.round(gtq[:5], 3).tolist(),
                             gravity_frac=np.round(np.abs(gtq[:5])/lim[:5], 3).tolist(), sat_joints=np.where(sat)[0].tolist(),
                             q_err=np.round(qc[:5] - d.qpos[sc.arm_qadr][:5], 4).tolist())
                    print(json.dumps(r), flush=True)
                    out.setdefault('rows', []).append(r)
    (OUT/'grav.json').write_text(json.dumps(out, indent=1))


# ------------------------------------------------------------------ exp 2: spoon geometry
DESIGNS = [(d, b, .031, -90., -.0215) for b in (20., 30., 40., 50.) for d in (.010, .025, .040)]
FACE_R = .05


def feed_check(des):
    """Feeding pose with the IK: dish centre at a mouth target (x .25-.35 m, z .25-.35 m above the table, y 0), spoon
    axis radial, pitched elev in [-20, 20] deg, dish normal in the vertical plane (spoon_axes). Face = 5 cm sphere whose
    surface touches the target, centred 5 cm beyond it along the approach. Per target: feasible elevs, the claw angle
    (site x-axis below horizontal) and the claw points' clearance to the face sphere for the best feasible elev."""
    from feeding.scoop.controller import spoon_axes, _initial_guess
    from feeding.scoop.solver import SpoonIK
    G = on._geo()
    pts, is_claw, grp, spoon = G.points(*des)
    ik = SpoonIK(spoon, G.cfg['closed_jaw'])
    tz = G.cfg['table_top_z']
    d_ref = spoon.bowl_center - spoon.tip
    rows = []
    u2 = np.array([1., 0.])
    for x in (.25, .30, .35):
        for zt in (.25, .30, .35):
            M = np.array([x, 0., tz + zt])
            C = M + np.r_[u2, 0.]*FACE_R
            res = []
            for el in (0., -5., 5., -10., 10., -15., 15., -20., 20.):
                a, n, _ = spoon_axes(u2, np.deg2rad(el))
                tip = M - (d_ref[0]*a + d_ref[2]*n)
                q0 = _initial_guess(ik, tip, a, n, u2)
                q, pe, ae = ik.solve(tip, a, n, q0)
                if pe > .002 or ae > 3.:
                    continue
                T_ = ik.k.T_base_gripper(np.r_[q, ik.jaw])
                Rs = T_[:3, :3] @ spoon.R_mount
                org = T_[:3, 3] + T_[:3, :3] @ spoon.mount_offset
                W = org + pts @ Rs.T
                cw = W[is_claw]
                clear = float((np.linalg.norm(cw - C, axis=1) - FACE_R).min())
                nk = W[~is_claw & (grp == 'neck/keel')]
                claw_ang = float(np.degrees(np.arcsin(np.clip(T_[:3, 0] @ [0, 0, 1], -1, 1))))
                res.append(dict(elev=el, clear=clear, claw_deg=claw_ang, claw_low=float(cw[:, 2].min() - M[2]),
                                q=np.round(q, 3).tolist()))
            best = max(res, key=lambda r: r['clear']) if res else None
            lvl = next((r for r in res if r['elev'] == 0.), None)
            rows.append(dict(x=x, z=zt, n_feas=len(res), best=best, level=lvl, all=res))
    return rows


def cmd_feed():
    out = {}
    for des in DESIGNS:
        rows = feed_check(des)
        out[json.dumps(des)] = rows
        ok = [r for r in rows if r['best']]
        lv = [r for r in rows if r['level']]
        print(f'drop {des[0]*1e3:.0f} bend {des[1]:.0f}: reachable {len(ok)}/9 targets (level {len(lv)}/9); '
              f'claw deg (best) {np.median([r["best"]["claw_deg"] for r in ok]) if ok else np.nan:.0f}, '
              f'clear min/med {min([r["best"]["clear"] for r in ok], default=np.nan)*1e3:.0f}/'
              f'{np.median([r["best"]["clear"] for r in ok]) * 1e3 if ok else np.nan:.0f} mm; '
              f'level: claw deg {np.median([r["level"]["claw_deg"] for r in lv]) if lv else np.nan:.0f}, '
              f'clear min {min([r["level"]["clear"] for r in lv], default=np.nan)*1e3:.0f} mm', flush=True)
    (OUT/'feed.json').write_text(json.dumps(out, indent=1))


WIN = (37.3, .0318, .42, 4.6)          # 0.30 m upright winner motion (overnight_results.md), second motion for (b)


def plan_full(job):
    """Normal scoop on a full pile for the current T.DES: transic base_job with a given motion -> plan | None."""
    from plans2d import evaluate
    from feeding.scoop.controller import ScoopParams
    al, ins0, tim, extra = job['mot']
    bel = np.asarray(T.BOWL, float)
    try:
        pl, ns = T.make_planner(bel, 0.)
        cands = []
        for ins in np.arange(ins0, .0049, -.003):
            P = ScoopParams(al, ins, .05, tim, al + extra)
            cands = sorted([r for s in np.arange(-.035, .0251, .0025) if (r := evaluate(pl, ns, P, s, job['surf']))],
                           key=lambda r: -r['sub_drag'])
            if cands:
                break
        for r in cands[:6]:
            v = np.array([bel[0] + r['s_I'], bel[1], ins, .05, al, extra, tim, 0.])
            p = T.plan_abs(dict(bowl=bel, surf=job['surf'], v=v))
            if p is not None:
                return p
    except Exception as e:
        print('full plan error', repr(e), flush=True)
    return None


def cmd_geo(smoke):
    from multiprocessing import get_context
    OUT.mkdir(exist_ok=True)
    cfgs = [tuple(c) for c in json.loads(os.environ.get('GEO_CFGS', '[[1, 1], [1, 0.2]]'))]
    press = float(os.environ.get('GEO_PRESS', .003))
    designs = [tuple(d) for d in json.loads(os.environ['GEO_DESIGNS'])] if os.environ.get('GEO_DESIGNS') else DESIGNS
    nth, nfull = (2, 2) if smoke else (int(os.environ.get('NTHIN', 16)), int(os.environ.get('NFULL', 8)))
    errs = list(TIPERR)
    oa, ob = (OUT/'geo_smoke_thin.jsonl', OUT/'geo_smoke_full.jsonl') if smoke else (OUT/'geo_thin.jsonl', OUT/'geo_full.jsonl')
    done = {tuple(r['design']) for r in map(json.loads, ob.read_text().splitlines())} if ob.exists() else set()
    St, Sf = T.load_scenes('thin'), T.load_scenes('full')
    for des in designs:
        if tuple(des) in done:
            continue
        set_design(des)
        t0 = time.time()
        pool = get_context('fork').Pool(int(os.environ.get('NPROC', 5)), initializer=T.geo)
        B = Batcher('thin', oa, 324)
        for i in range(nth):
            ent, nb, nfeas = S.entry_choice(St['piles'][i], 'drag', pool)
            plans = pool.map(S.plan_press, [dict(entry=ent, press=press, variant='drag', tip=TIPERR[e]) for e in errs]) \
                if ent is not None else [None]*len(errs)
            for e, p in zip(errs, plans):
                base = dict(design=list(des), lev='thin', scene=i, err=e, press=press, entry=ent, nfeas=nfeas, path_beans=nb)
                if p is None:
                    with oa.open('a') as fh:
                        fh.writelines(json.dumps(dict(base, kp=k, cap=c, planned=False)) + '\n' for k, c in cfgs)
                    continue
                for k, c in cfgs:
                    B.add(p, St['piles'][i], k, c, dict(base, kp=k, cap=c, planned=True, frac_press=p['frac_press'],
                                                        clear_min=p['drag_clear_min'], clear_max=p['drag_clear_max']))
        B.flush()
        print(f'[{time.strftime("%H:%M:%S")}] design {des} thin done in {time.time()-t0:.0f} s', flush=True)
        B = Batcher('full', ob, 128)
        jobs = [dict(mot=mot, surf=float(Sf['surf'][i]), i=i, mname=mn) for i in range(nfull)
                for mn, mot in (('transic', T.MOT), ('win30', WIN))]
        plans = pool.map(plan_full, jobs)
        unpl = []
        for j, p in zip(jobs, plans):
            base = dict(design=list(des), lev='full', scene=j['i'], motion=j['mname'], kp=1., cap=1.)
            if p is None:
                unpl.append(dict(base, planned=False))
            else:
                B.add(p, Sf['piles'][j['i']], 1., 1., dict(base, planned=True))
        B.flush()
        with ob.open('a') as fh:
            fh.writelines(json.dumps(r) + '\n' for r in unpl)
        pool.close()
        print(f'[{time.strftime("%H:%M:%S")}] design {des} done in {time.time()-t0:.0f} s', flush=True)


def cmd_seq():
    """Exp 3: repeated floor-following scrapes on the thin scenes. Each round: privileged entry on the current beans,
    plan, scrape, park lifted / spilled beans, next round from the resulting state."""
    from multiprocessing import get_context
    if os.environ.get('SEQ_DES'):
        set_design(json.loads(os.environ['SEQ_DES']))
    k, c = json.loads(os.environ.get('SEQ_CFG', '[1, 0.2]'))
    press = float(os.environ.get('SEQ_PRESS', .003))
    err = os.environ.get('SEQ_ERR', 'none')
    R, ns = int(os.environ.get('ROUNDS', 10)), int(os.environ.get('NTHIN', 16))
    tag = os.environ.get('SEQ_TAG', 'seq')
    out = OUT/f'{tag}.jsonl'
    St = T.load_scenes('thin')
    piles = [St['piles'][i].astype(np.float64).copy() for i in range(ns)]
    n0 = [int((p[:, 2] > -1).sum()) for p in piles]
    pool = get_context('fork').Pool(int(os.environ.get('NPROC', 4)), initializer=T.geo)
    for rd in range(R):
        t = time.time()
        ents = [S.entry_choice(piles[i], 'drag', pool) for i in range(ns)]
        plans = pool.map(S.plan_press, [dict(entry=e[0], press=press, variant='drag', tip=TIPERR[err]) for e in ents])
        idx = [i for i in range(ns) if plans[i] is not None and ents[i][1] > 0]
        rows = {i: dict(round=rd, scene=i, design=list(T.DES), kp=k, cap=c, press=press, err=err, n0=n0[i],
                        n_before=int((piles[i][:, 2] > -1).sum()), planned=i in idx, grams=0.) for i in range(ns)}
        if idx:
            res, spec = run_gpu('thin', [plans[i] for i in idx], [piles[i] for i in idx], [k]*len(idx), [c]*len(idx),
                                f'{tag} round {rd}', dict(save_state=1))
            st_f = Path(str(spec) + '.state.npy')
            if res is not None and st_f.exists():
                st = np.load(st_f)
                for n, i in enumerate(idx):
                    if res['finite'][n]:
                        piles[i] = st[n].astype(np.float64)
                    rows[i].update({f: res[f][n] for f in ('grams', 'f_ema', 'f_scrape', 'f_lift', 'f_arm', 'finite')})
            for f in (spec, st_f, Path(str(spec) + '.res.json')):
                f.unlink(missing_ok=True)
        with out.open('a') as fh:
            for i in range(ns):
                rows[i]['n_after'] = int((piles[i][:, 2] > -1).sum())
                fh.write(json.dumps(rows[i]) + '\n')
        left = sum(int((p[:, 2] > -1).sum()) for p in piles)
        print(f'[{time.strftime("%H:%M:%S")}] {tag} round {rd}: {len(idx)}/{ns} scooped, '
              f'{np.mean([rows[i]["grams"] for i in range(ns)]):.2f} g/scene, beans left {left}/{sum(n0)} '
              f'({time.time()-t:.0f} s)', flush=True)
    pool.close()


def cmd_render():
    """SEL = list of dict(scene, entry, press, err, kp, cap[, design]); one design per call. Records the GPU run, then
    renders side-view keyframes in a separate (warp-free, EGL) process."""
    sel = json.loads(os.environ['SEL'])
    if sel[0].get('design'):
        set_design(sel[0]['design'])
    St = T.load_scenes('thin')
    plans = [S.plan_press(dict(entry=c['entry'], press=c['press'], variant='drag', tip=TIPERR[c['err']])) for c in sel]
    res, spec = run_gpu('thin', plans, [St['piles'][c['scene']] for c in sel], [c['kp'] for c in sel],
                        [c['cap'] for c in sel], 'render', dict(record=np.arange(len(sel)), record_every=25))
    print('res', res and {k: res[k] for k in ('grams', 'f_ema', 'f_phase')}, flush=True)
    subprocess.run([PY, '-u', __file__, 'renderimg', str(spec)], env=dict(os.environ, MUJOCO_GL='egl',
                                                                         DESIGN=json.dumps(list(T.DES))))


def cmd_renderimg(spec):
    import mujoco
    from PIL import Image
    sel = json.loads(os.environ['SEL'])
    rec = np.load(spec + '.rec.npy')
    res = json.loads(Path(spec + '.res.json').read_text())
    sc, cfg, _ = on.make_scene(T.DES, .30, T.NB['thin'])
    m, d = sc.model, mujoco.MjData(sc.model)
    r = mujoco.Renderer(m, 480, 640)
    ts = m.opt.timestep
    for w, c in enumerate(sel):
        p = S.plan_press(dict(entry=c['entry'], press=c['press'], variant='drag', tip=TIPERR[c['err']]))
        _, ph = S.ctrl_rows(p, ts, cfg['closed_jaw'], 2.)
        steps = np.arange(rec.shape[1])*25
        pick = []
        for code, fr in ((1, .95), (2, .5), (3, .5)):
            idx = np.where(ph == code)[0]
            pick.append(idx[int(len(idx)*fr)])
        pick.append(len(ph) - 1)
        tiles = []
        for st in pick:
            f = min(int(np.argmin(np.abs(steps - st))), rec.shape[1]-1)
            d.qpos[:] = rec[w, f]
            mujoco.mj_forward(m, d)
            r.update_scene(d, camera='side_cam')
            tiles.append(r.render().copy())
        img = np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)], 0)
        name = (f"key_d{T.DES[0]*1e3:.0f}_b{T.DES[1]:.0f}_thin{c['scene']}_cap{abs(c['cap'])*100:.0f}"
                f"_p{int(c['press']*1e3)}_{c['err']}.png")
        Image.fromarray(img).save(OUT/name)
        print('wrote', name, 'grams', res['grams'][w], 'F_ema', res['f_ema'][w], flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'gpu':
        gpu(sys.argv[2])
    elif cmd == 'grid':
        cmd_grid(len(sys.argv) > 2 and sys.argv[2] == 'SMOKE')
    elif cmd == 'geo':
        cmd_geo(len(sys.argv) > 2 and sys.argv[2] == 'SMOKE')
    elif cmd == 'render':
        cmd_render()
    elif cmd == 'renderimg':
        cmd_renderimg(sys.argv[2])
    elif cmd == 'seq':
        cmd_seq()
    elif cmd == 'feed':
        OUT.mkdir(exist_ok=True)
        cmd_feed()
    elif cmd == 'grav':
        OUT.mkdir(exist_ok=True)
        cmd_grav()
