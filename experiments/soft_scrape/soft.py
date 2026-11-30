"""Soft-servo floor scrape pilot (sim only; run on Macchiato in ~/soft_scrape with ~/scoop_sim/.venv-gpu2).

Current scoop (insert -> drag -> lift) with the dish target `press` mm *below* the true bowl floor during insert and
drag (spoon-to-bowl margin = -press; claw/camera margins stay at the real 20/25 mm), arm position servos softened by
`kp` on chosen joints during insert+drag (ramped back to full stiffness over 0.15 s at the lift, lift waypoints use a
+4 mm spoon margin). The 8 N abort is off; peak spoon-bowl force, |actuator force|/limit and |cmd - q| are recorded.

Softening is done in the ctrl kernel: ctrl = q + s*(target - q) gives exactly kp*s*(target - q) - kv*qdot for a
MuJoCo position actuator (gain kp, bias -kp*q - kv*qdot), same as scaling gainprm/biasprm (overnight kp_scale),
but per world and per time step.

  python -u soft.py probe            joint compliance at a scrape pose (which joints to soften)
  python -u soft.py grid [SMOKE]     plan + GPU grid -> out/grid.jsonl
  python -u soft.py gpu SPEC         internal GPU subprocess
  python -u soft.py render           record + render keyframes of the best thin soft scrape
"""
import json, os, sys, time, subprocess
from pathlib import Path
from types import SimpleNamespace
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.home()/'transic_sim'))
import transic as T                                    # noqa: E402  (scenes, planner helpers, overnight module)
on = T.on
OUT = HERE/'out'
PY = sys.executable
JN = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll']
SOFT_J = [int(x) for x in os.environ.get('SOFT_J', '1,2,3').split(',')]   # shoulder lift + elbow + wrist flex (elbow+wrist alone: no force drop, shoulder lift saturates; out/mini_softJ23.jsonl)
KPS = [1., .5, .25, .125, 1/32, 1/64, 1/128]    # 1/32..1/128: extension, 1/8 barely lowers the force
PRESS = [0., .003, .006, .010]
TIPERR = {'none': 0., 'low10': -.010, 'high10': .010}   # ik.correction dz < 0 -> true tip lower than modelled
VARIANTS = {'drag': dict(sweep=.05, timing=T.MOT[2], claw=(.020, .025)),          # real claw/camera margins
            'simclaw': dict(sweep=.05, timing=T.MOT[2], claw=(.006, .015))}       # side check: sim claw margins
# 'wall' (sweep 70 mm, all pitch during the drag) was tried in the smoke run: the claw margin keeps the spoon >= 21 mm
# above the floor along the whole path -> 0 g, 0 N; dropped.
ALPHA, EXTRA = T.MOT[0], T.MOT[3]
LIFT_WALL = .004
RAMP = .15
LIFT_SOFT = .4


# ------------------------------------------------------------------ planning
def press_planner(bowl_xy, press, claw=(.020, .025)):
    from feeding.scoop.controller import Planner, spoon_axes

    class PressPlanner(Planner):
        """Planner.plan copy: insert end and drag waypoints *follow* the floor at margin -press (instead of a flat drag
        that is only raised); lift uses LIFT_WALL."""
        def plan(self, entry, P, approach=.03):
            c, s = self.cfg, self.cfg['waypoint_step']
            alpha, fp = np.deg2rad(P.alpha_deg), np.deg2rad(P.final_pitch_deg)
            u2, p = entry.u, entry.p
            e0 = -alpha
            a0, n0, _ = spoon_axes(u2, e0)
            z_ins = entry.surface_z - P.insert_depth
            I = np.r_[p, z_ins]
            L = self.insert_length(entry, P)
            H = I - L*a0
            wps, phases, dts = [], [], []

            def add(tip, elev, phase, dt):
                a, n, _ = spoon_axes(u2, elev)
                wps.append((tip, a, n)); phases.append(phase); dts.append(dt)
            for dz in np.arange(approach, 0, -s):
                add(H + [0, 0, dz], e0, 'approach', s/(2.5*c['insert_speed']))
            for t in np.linspace(0, L, max(int(L/s), 2)):
                tip = H + t*a0
                speed = c['insert_speed'] if tip[2] < entry.surface_z + .01 else 2.5*c['insert_speed']
                add(tip, e0, 'insert', s/speed)
            d_ref = self.spoon.bowl_center - self.spoon.tip

            def tip_from_ref(ref, elev):
                a, n, _ = spoon_axes(u2, elev)
                return ref - (d_ref[0]*a + d_ref[2]*n)
            ref0 = I + d_ref[0]*a0 + d_ref[2]*n0
            n_d = max(int(P.sweep_len/s), 2)
            theta_d = P.pitch_timing*fp
            for k in range(1, n_d+1):
                frac = k/n_d
                elev = e0 + theta_d*frac
                tip = tip_from_ref(ref0 + np.r_[P.sweep_len*frac*u2, 0.], elev)
                dt = max(P.sweep_len/n_d/c['drag_speed'], np.rad2deg(theta_d/n_d)/c['pitch_rate_deg'])
                add(np.r_[tip[:2], self.clamp_z(tip[:2], -1., u2, elev)], elev, 'drag', dt)      # follow the floor
            wall = c['wall_margin']
            c['wall_margin'] = LIFT_WALL
            ref1 = np.r_[wps[-1][0][:2], 0.] + 0.                       # lift A from where the drag really ended
            last = wps[-1]
            ref1 = last[0] + d_ref[0]*last[1] + d_ref[2]*last[2]
            rest = fp - theta_d
            n_a = max(int(np.rad2deg(abs(rest))/2), 2)
            for k in range(1, n_a+1):
                elev = e0 + theta_d + rest*k/n_a
                tip = tip_from_ref(ref1 + [0, 0, .015*k/n_a], elev)
                add(np.r_[tip[:2], self.clamp_z(tip[:2], tip[2], u2, elev, lift=True)], elev, 'lift',
                    max(np.rad2deg(abs(rest)/n_a)/c['pitch_rate_deg'], .01))
            tip = wps[-1][0].copy()
            elev_f = e0 + fp
            z_top = self.bowl.center[2] + c['inspect_above_rim']
            n_b = max(int((z_top-tip[2])/s), 1)
            for k in range(1, n_b+1):
                zz = tip[2] + (z_top-tip[2])*k/n_b
                add(np.r_[tip[:2], self.clamp_z(tip[:2], zz, u2, elev_f, lift=True)], elev_f, 'lift', s/c['lift_speed'])
            c['wall_margin'] = wall
            return wps, phases, np.array(dts), dict(hover=H.tolist(), insert_end=I.tolist())

    from feeding.scoop.bowl import Bowl
    C = T.geo()
    G = C['G']
    cfg = json.loads(json.dumps(G.cfg))
    cfg['scoop'].update(G.rc['scoop_overrides'])
    cfg['scoop'].update(wall_margin=-press, claw_margin=claw[0], claw_margin_lift=claw[1])
    bowl = Bowl.from_json(on.ROOT/cfg['bowl_profile'], [float(bowl_xy[0]), float(bowl_xy[1])], cfg['table_top_z'])
    pts, is_claw, grp, spoon = C['pts']
    ns = SimpleNamespace(bowl=bowl, spoon=spoon, cfg=cfg)
    pl = PressPlanner(ns)
    pl.under, pl.is_claw, pl.group = pts - spoon.tip, is_claw, grp
    return pl


def plan_press(job):
    """job: dict(entry (xy offset from the bowl centre), press, variant, tip dz) -> plan dict | None"""
    from feeding.scoop.controller import ScoopParams, plan_and_solve, spoon_axes
    try:
        V = VARIANTS[job['variant']]
        pl = press_planner(T.BOWL, job['press'], V['claw'])
        p = T.BOWL + np.asarray(job['entry'], float)
        u = p/np.linalg.norm(p)
        e0 = -np.deg2rad(ALPHA)
        z_I = pl.clamp_z(p, -1., u, e0) + 1e-5
        spoon_low = (pl.world_points(np.r_[p, z_I], u, e0)[~pl.is_claw][:, 2] - pl.bowl.floor(pl.world_points(np.r_[p, z_I], u, e0)[~pl.is_claw][:, :2])).min()
        surf = pl.bowl.z_inner(0.) + .007                   # thin layer: ~1 bean above the floor (only sets insert speed)
        P = ScoopParams(ALPHA, surf - z_I, V['sweep'], V['timing'], ALPHA + EXTRA)
        entry = SimpleNamespace(p=p, u=u, surface_z=surf, score=0., n_valid=0)
        if pl.insert_length(entry, P) is None:
            return None
        ik = T.geo()['ik']
        ik.correction = (0., float(job.get('tip', 0.)))
        wps, phases, dts, info, Q, ok, pe, ae = plan_and_solve(pl, ik, entry, P)
        ik.correction = (0., 0.)
        if not ok:
            return None
        # planned (model) clearance of the spoon to the floor over insert end + drag: -press means pressing at full depth
        cl = []
        for (tip, a, n), ph in zip(wps, phases):
            if ph == 'drag':
                v = np.cross(n, a)
                w = tip + pl.under @ np.column_stack([a, v, n]).T
                sp_ = w[~pl.is_claw]
                cl.append(float((sp_[:, 2] - pl.bowl.floor(sp_[:, :2])).min()))
        dish = [tip + np.column_stack([a, np.cross(n, a), n]) @ (pl.spoon.bowl_center - pl.spoon.tip)
                for (tip, a, n), ph in zip(wps, phases) if ph == 'drag']
        frac = float(np.mean(np.array(cl) < -job['press'] + .001))      # drag waypoints at full planned press
        return dict(Q=np.asarray(Q), dts=np.asarray(dts), phases=list(phases), ins_low=float(spoon_low), frac_press=frac,
                    drag_clear_min=min(cl), drag_clear_max=max(cl), dish_xy=np.array(dish)[:, :2].tolist())
    except Exception as e:
        print('plan error', job, repr(e), flush=True)
        return None


def entry_choice(pile, variant, pool):
    """Privileged entry per scene: among feasible entries (press 3 mm, no tip error) pick the one whose drag path
    (dish centre +-20 mm) passes the most beans. Same entry for every kp/press/error cell."""
    cands = [(dx, dy) for dx in np.arange(-.045, .0151, .0075) for dy in np.arange(-.03, .0301, .015)]
    plans = pool.map(plan_press, [dict(entry=c, press=.003, variant=variant, tip=0.) for c in cands], chunksize=1)
    inb = pile[:, 2] > -1
    b = pile[inb, :2] + T.BOWL
    best, bc = -1, None
    for c, p in zip(cands, plans):
        if p is None:
            continue
        D = np.array(p['dish_xy'])
        d = np.min(np.linalg.norm(b[:, None] - D[None], axis=2), axis=1)
        n = int((d < .02).sum())
        if n > best:
            best, bc = n, c
    return bc, best, sum(p is not None for p in plans)


# ------------------------------------------------------------------ GPU
PH = {'approach': 0, 'insert': 1, 'drag': 2, 'lift': 3}


def ctrl_rows(plan, ts, jaw, hold):
    Q, dts, phases = plan['Q'], plan['dts'], plan['phases']
    rows, ph = [np.repeat(Q[:1], int(.3/ts), 0)], [np.zeros(int(.3/ts), int)]
    for k in range(1, len(Q)):
        n = max(int(round(dts[k]/ts)), 1)
        f = (np.arange(n) + 1)[:, None]/n
        rows.append(Q[k-1] + (Q[k]-Q[k-1])*f)
        ph.append(np.full(n, PH[phases[k]]))
    rows.append(np.repeat(Q[-1:], int(hold/ts), 0)); ph.append(np.full(int(hold/ts), 4))
    arm = np.vstack(rows)
    return np.c_[arm, np.full(len(arm), jaw)], np.concatenate(ph)


def stiff_profile(ph, kp, ts):
    """(T, 6) servo scale on SOFT_J: ramps to kp over RAMP s at the insert start, stays soft through the drag and the
    first LIFT_SOFT s of the lift (the lift targets are already above the floor, so the arm unloads while still soft),
    then ramps back to full stiffness over RAMP s. (v1 used a centred ramp that re-stiffened *during* the end of the
    drag while still commanded below the floor -> stiff-arm force spikes; see out/grid_v1_rampbug.jsonl.)"""
    n = max(int(RAMP/ts), 1)
    soft = np.zeros(len(ph))
    ins = np.where(ph == 1)[0]
    lift = np.where(ph == 3)[0]
    if len(ins) and len(lift):
        a, b = ins[0], lift[0] + int(LIFT_SOFT/ts)
        soft[a:b] = 1.
        soft[a:a+n] = np.linspace(0, 1, len(soft[a:a+n]))
        soft[b:b+n] = np.linspace(1, 0, len(soft[b:b+n]))
    S = np.ones((len(ph), 6))
    for j in SOFT_J:
        S[:, j] = 1 - (1 - kp)*soft
    return S


def gpu_kernels():
    import warp as wp

    @wp.kernel
    def set_ctrl(traj: wp.array3d(dtype=float), S: wp.array3d(dtype=float), step: wp.array(dtype=int),
                 act: wp.array(dtype=int), qadr: wp.array(dtype=int), qpos: wp.array2d(dtype=float),
                 ctrl: wp.array2d(dtype=float), pe: wp.array2d(dtype=float), ph: wp.array2d(dtype=int),
                 pe_s: wp.array2d(dtype=float)):
        w, j = wp.tid()
        s = wp.min(step[0], traj.shape[1] - 1)
        q = qpos[w, qadr[j]]
        e = traj[w, s, j] - q
        ctrl[w, act[j]] = q + S[w, s, j]*e
        pe[w, j] = wp.max(pe[w, j], wp.abs(e))
        if ph[w, s] == 1 or ph[w, s] == 2:
            pe_s[w, j] = wp.max(pe_s[w, j], wp.abs(e))

    @wp.kernel
    def torque(af: wp.array2d(dtype=float), act: wp.array(dtype=int), lim: float, tq: wp.array2d(dtype=float),
               ph: wp.array2d(dtype=int), step: wp.array(dtype=int), tq_s: wp.array2d(dtype=float)):
        w, j = wp.tid()
        s = wp.min(step[0], ph.shape[1] - 1)
        x = wp.abs(af[w, act[j]])/lim
        if s > 150:                                   # skip the first 0.3 s (initial settling transient)
            tq[w, j] = wp.max(tq[w, j], x)
        if ph[w, s] == 1 or ph[w, s] == 2:
            tq_s[w, j] = wp.max(tq_s[w, j], x)

    @wp.kernel
    def judge(fsb: wp.array(dtype=float), fab: wp.array(dtype=float), ph: wp.array2d(dtype=int),
              step: wp.array(dtype=int), m_scrape: wp.array(dtype=float), m_lift: wp.array(dtype=float),
              mab: wp.array(dtype=float), imp: wp.array(dtype=float), ts: float, ema: wp.array(dtype=float),
              m_ema: wp.array(dtype=float)):
        w = wp.tid()
        s = wp.min(step[0], ph.shape[1] - 1)
        p = ph[w, s]
        ema[w] = ema[w] + (fsb[w] - ema[w])*ts/0.05          # 50 ms low-pass: sustained press, not 1-step spikes
        if p >= 1 and p <= 2:
            m_ema[w] = wp.max(m_ema[w], ema[w])
        if p <= 2:
            m_scrape[w] = wp.max(m_scrape[w], fsb[w])
            imp[w] = imp[w] + fsb[w]*ts
        else:
            m_lift[w] = wp.max(m_lift[w], fsb[w])
        mab[w] = wp.max(mab[w], fab[w])
        fsb[w] = 0.0
        fab[w] = 0.0
    return SimpleNamespace(set_ctrl=set_ctrl, torque=torque, judge=judge)


def gpu(spec_path):
    import mujoco, warp as wp
    import mujoco_warp as mjw
    spec = np.load(spec_path, allow_pickle=True)
    plans, piles, kps = list(spec['plans']), spec['piles'], spec['kp']
    n_beans = int(spec['n_beans'])
    nw = len(plans)
    t0 = time.time()
    sc, cfg, _ = on.make_scene(T.DES, .30, n_beans)
    m = sc.model
    ts = m.opt.timestep
    lim = float(m.actuator_forcerange[sc.act[0], 1])
    hold = cfg['scoop'].get('hold', 2.)
    tr = [ctrl_rows(p, ts, cfg['closed_jaw'], hold) for p in plans]
    Tn = max(len(t[0]) for t in tr)
    traj = np.stack([np.vstack([t[0], np.repeat(t[0][-1:], Tn - len(t[0]), 0)]) for t in tr]).astype(np.float32)
    ph = np.stack([np.r_[t[1], np.full(Tn - len(t[1]), 4)] for t in tr]).astype(np.int32)
    S = np.stack([stiff_profile(ph[w], float(kps[w]), ts) for w in range(nw)]).astype(np.float32)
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
    mjd.ctrl.assign(traj[:, 0].astype(np.float32)[:, :m.nu] if m.nu == 6 else np.zeros((nw, m.nu), np.float32))
    K, K0 = gpu_kernels(), on.gpu_kernels()
    gclass = np.zeros(m.ngeom, np.int32)
    gb = m.geom_bodyid
    gclass[(gb != 0)] = 3
    gclass[gb == sc.spoon_body] = 2
    gclass[gb == sc.bowl_body] = 1
    gclass[np.asarray(sc.geom_is_bean, bool)] = 4
    gclass_wp = wp.array(gclass, dtype=int)
    step = wp.zeros(1, dtype=int)
    traj_wp, S_wp, ph_wp = wp.array(traj, dtype=float), wp.array(S, dtype=float), wp.array(ph, dtype=int)
    act = wp.array(sc.act.astype(np.int32), dtype=int)
    qadr = wp.array(np.asarray(sc.arm_qadr, np.int32), dtype=int)
    nac = mjd.contact.geom.shape[0]
    ids = wp.array(np.arange(nac, dtype=np.int32), dtype=int)
    force = wp.zeros(nac, dtype=wp.spatial_vector)
    fsb, fab = wp.zeros(nw, dtype=float), wp.zeros(nw, dtype=float)
    m_scr, m_lift, mab, imp, ema, m_ema = (wp.zeros(nw, dtype=float) for _ in range(6))
    pe, tq, pe_s, tq_s = (wp.zeros((nw, 6), dtype=float) for _ in range(4))

    def pre():
        wp.launch(K.set_ctrl, dim=(nw, 6), inputs=[traj_wp, S_wp, step, act, qadr, mjd.qpos, mjd.ctrl, pe, ph_wp, pe_s])

    def post():
        mjw.contact_force(mjm, mjd, ids, False, force)
        wp.launch(K0.watch, dim=nac, inputs=[mjd.nacon, mjd.contact.geom, mjd.contact.worldid, force, gclass_wp, fsb, fab])
        wp.launch(K.torque, dim=(nw, 6), inputs=[mjd.actuator_force, act, lim, tq, ph_wp, step, tq_s])
        wp.launch(K.judge, dim=nw, inputs=[fsb, fab, ph_wp, step, m_scr, m_lift, mab, imp, ts, ema, m_ema])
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
    res = dict(grams=g.round(3).tolist(), spill=s_.round(3).tolist(), f_scrape=m_scr.numpy().round(2).tolist(),
               f_lift=m_lift.numpy().round(2).tolist(), f_ema=m_ema.numpy().round(2).tolist(), f_arm=mab.numpy().round(2).tolist(),
               impulse=imp.numpy().round(3).tolist(), pe=pe.numpy().round(4).tolist(), tq=tq.numpy().round(3).tolist(),
               pe_s=pe_s.numpy().round(4).tolist(), tq_s=tq_s.numpy().round(3).tolist(),
               finite=(np.isfinite(xpos).all(axis=(1, 2)) & np.isfinite(qf).all(1)).tolist(), gpu_s=t_gpu,
               total_s=time.time()-t0, sim_s=Tn*ts)
    print(f'gpu: {nw} worlds, {Tn*ts:.1f} s sim in {t_gpu:.0f} s; grams {g.mean():.2f}', flush=True)
    Path(str(spec_path) + '.res.json').write_text(json.dumps(res))


def run_gpu(lev, plans, piles, kps, tag, extra=None):
    spec = OUT/f'spec_{lev}_{os.getpid()}.npz'
    np.savez(spec, plans=np.array(plans + [None], dtype=object)[:-1], piles=np.stack(piles).astype(np.float64),
             kp=np.array(kps), n_beans=T.NB[lev], **(extra or {}))
    rf = Path(str(spec) + '.res.json'); rf.unlink(missing_ok=True)
    t = time.time()
    p = subprocess.run([PY, '-u', __file__, 'gpu', str(spec)], timeout=3600)
    res = json.loads(rf.read_text()) if (p.returncode == 0 and rf.exists()) else None
    print(f'[{time.strftime("%H:%M:%S")}] {tag}: {len(plans)} worlds in {time.time()-t:.0f} s, ok {res is not None}', flush=True)
    return res, spec


# ------------------------------------------------------------------ commands
def cmd_probe():
    """Tip compliance per joint at a mid-drag pose of a thin-layer press plan: vertical tip displacement per N of
    floor force if only that joint yields (kp = 998/scale), and the gravity torque each joint holds."""
    import mujoco
    p = plan_press(dict(entry=(-.025, 0.), press=.003, variant='drag', tip=0.))
    if p is None:
        print('probe plan infeasible'); return
    sc, cfg, _ = on.make_scene(T.DES, .30, 150)
    m, d = sc.model, sc.data
    k = [i for i, ph in enumerate(p['phases']) if ph == 'drag']
    q = p['Q'][k[len(k)//2]]
    sc.set_arm(q)
    mujoco.mj_forward(m, d)
    sid = m.site('gripperframe').id if 'gripperframe' in [m.site(i).name for i in range(m.nsite)] else 0
    jacp = np.zeros((3, m.nv)); mujoco.mj_jacSite(m, d, jacp, None, sid)
    grav = d.qfrc_bias.copy()
    kp = m.actuator_gainprm[sc.act[0], 0]
    print('mid-drag q', np.round(q, 3), 'site', m.site(sid).name)
    for j, n in enumerate(JN):
        dof = m.jnt_dofadr[m.actuator_trnid[sc.act[j], 0]]
        jz = jacp[2, dof]
        print(f'{n:13s} dz/dq {jz*1e3:7.1f} mm/rad  gravity torque {grav[dof]:+.3f} Nm ({abs(grav[dof])/2.94*100:.0f}% of limit) '
              f' tip vertical stiffness if only this joint yields: kp x1 {kp/max(jz**2,1e-9):9.0f} N/m, x1/8 {kp/8/max(jz**2,1e-9):8.0f} N/m'
              f'  force at limit {2.94/max(abs(jz),1e-6):6.1f} N')
    for js in ([3], [3, 4], [2, 3], [2, 3, 4], [1, 2, 3, 4]):
        for s in KPS:
            c = sum(jacp[2, m.jnt_dofadr[m.actuator_trnid[sc.act[j], 0]]]**2/(kp*s) for j in js) + \
                sum(jacp[2, m.jnt_dofadr[m.actuator_trnid[sc.act[j], 0]]]**2/kp for j in range(5) if j not in js)
            print(f'  soft {[JN[j] for j in js]} x{s:.3f}: tip vertical stiffness {1/c:8.0f} N/m -> 3 mm: {3e-3/c:5.1f} N, 13 mm: {13e-3/c:5.1f} N')


def cmd_grid(smoke):
    from multiprocessing import get_context
    OUT.mkdir(exist_ok=True)
    nth, nmed = (2, 1) if smoke else (int(os.environ.get('NTHIN', 16)), int(os.environ.get('NMED', 8)))
    kps = [1., .125] if smoke else KPS
    presses = [0., .006] if smoke else PRESS
    errs = ['none', 'low10'] if smoke else list(TIPERR)
    out = OUT/('smoke.jsonl' if smoke else 'grid.jsonl')
    done = {(r['lev'], r['scene'], r['variant']) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    pool = get_context('fork').Pool(int(os.environ.get('NPROC', 6)), initializer=T.geo)
    for lev, ns, variants in (('thin', nth, ['drag', 'simclaw']), ('medium', nmed, ['drag'])):
        S = T.load_scenes(lev)
        cap = 320 if lev == 'thin' else 160
        batch, meta = [], []

        def flush():
            if not batch:
                return
            res, _ = run_gpu(lev, [b[0] for b in batch], [b[1] for b in batch], [b[2] for b in batch], f'{lev} {len(batch)}')
            with out.open('a') as fh:
                for k, mt in enumerate(meta):
                    r = dict(mt)
                    if res is None:
                        r.update(gpu_fail=True)
                    else:
                        r.update({f: res[f][k] for f in ('grams', 'spill', 'f_scrape', 'f_ema', 'f_lift', 'f_arm', 'impulse', 'pe', 'tq', 'pe_s', 'tq_s', 'finite')})
                    fh.write(json.dumps(r) + '\n')
            batch.clear(); meta.clear()
        for v in variants:
            for i in range(ns if v == 'drag' else int(os.environ.get('NSIMCLAW', 8))):
                if (lev, i, v) in done:
                    continue
                t = time.time()
                ent, nb, nfeas = entry_choice(S['piles'][i], v, pool)
                cells = [(pr, e) for pr in presses for e in errs]
                plans = pool.map(plan_press, [dict(entry=ent, press=pr, variant=v, tip=TIPERR[e]) for pr, e in cells]) \
                    if ent is not None else [None]*len(cells)
                print(f'{lev} {v} scene {i}: entry {ent} ({nb} beans on path, {nfeas} feasible entries), '
                      f'{sum(p is not None for p in plans)}/{len(cells)} cells planned in {time.time()-t:.0f} s', flush=True)
                recs = []
                for (pr, e), p in zip(cells, plans):
                    base = dict(lev=lev, scene=i, variant=v, press=pr, err=e, entry=ent, path_beans=nb)
                    if p is None:
                        recs += [dict(base, kp=k, planned=False) for k in kps]
                        continue
                    for k in kps:
                        batch.append((p, S['piles'][i], k))
                        meta.append(dict(base, kp=k, planned=True, ins_low=p['ins_low'], clear_min=p['drag_clear_min'],
                                         clear_max=p['drag_clear_max'], frac_press=p['frac_press']))
                if recs:
                    with out.open('a') as fh:
                        fh.writelines(json.dumps(r) + '\n' for r in recs)
                if len(batch) + len(kps)*len(cells) > cap:
                    flush()
        flush()
    pool.close()


def cmd_render():
    """Re-run the chosen cell(s) with state recording and render side-view keyframes on Macchiato (EGL)."""
    import mujoco
    from multiprocessing import get_context
    sel = json.loads(os.environ['SEL'])            # list of dicts: scene, variant, press, err, kp, entry
    S = T.load_scenes('thin')
    with get_context('fork').Pool(4, initializer=T.geo) as pool:
        plans = pool.map(plan_press, [dict(entry=c['entry'], press=c['press'], variant=c['variant'], tip=TIPERR[c['err']]) for c in sel])
    res, spec = run_gpu('thin', plans, [S['piles'][c['scene']] for c in sel], [c['kp'] for c in sel], 'render',
                        dict(record=np.arange(len(sel)), record_every=25))
    rec = np.load(str(spec) + '.rec.npy')
    os.environ.setdefault('MUJOCO_GL', 'egl')
    sc, cfg, _ = on.make_scene(T.DES, .30, T.NB['thin'])
    m, d = sc.model, mujoco.MjData(sc.model)
    m.vis.global_.offwidth, m.vis.global_.offheight = 960, 720
    r = mujoco.Renderer(m, 480, 640)
    ts = m.opt.timestep
    import imageio.v2 as iio
    for w, c in enumerate(sel):
        _, ph = ctrl_rows(plans[w], ts, cfg['closed_jaw'], 2.)
        steps = np.arange(rec.shape[1])*25
        pick = []
        for code in (1, 2, 3):
            idx = np.where(ph == code)[0]
            if len(idx):
                pick.append(idx[len(idx)//2] if code != 2 else idx[int(len(idx)*.6)])
        pick.append(len(ph) - 1)
        tiles = []
        for st in pick:
            f = min(int(np.argmin(np.abs(steps - st))), rec.shape[1]-1)
            d.qpos[:] = rec[w, f]
            mujoco.mj_forward(m, d)
            for cam in ('side_cam',):
                r.update_scene(d, camera=cam)
                tiles.append(r.render().copy())
        img = np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:4], 1)], 0)
        name = f"key_thin{c['scene']}_{c['variant']}_kp{c['kp']:.3f}_p{int(c['press']*1e3)}_{c['err']}.png"
        iio.imwrite(OUT/name, img)
        print('wrote', OUT/name, 'grams', res['grams'][w] if res else None, 'f', res['f_scrape'][w] if res else None, flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'gpu':
        gpu(sys.argv[2])
    elif cmd == 'probe':
        cmd_probe()
    elif cmd == 'grid':
        cmd_grid(len(sys.argv) > 2 and sys.argv[2] == 'SMOKE')
    elif cmd == 'render':
        cmd_render()
