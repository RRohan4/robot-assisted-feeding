"""Bimanual tilt, experiment 3: the actual sequence with a second (leader) arm (sim only; GPU, Macchiato ~/bimanual_tilt).

The bowl is now a FREE body (mass 0.312 kg = ceramic estimate, COM 28 mm above the table on its axis) standing on a
foot ring of 16 small spheres at r = 45 mm (the hinge of experiment 1), with a printed tab on its rim (28 mm radial x
24 mm wide x 3 mm, flush with the rim top) on the high side. The second SO-101 is a LEADER arm: position servos with
the actuator force limited to 2.94 N m x gear ratio / 345 (pan 1.63, lift 2.94, elbow 1.63, wrist flex 1.25, roll 1.25),
no claw (its jaw geoms do not collide), and an L-hook (45 mm shaft + 9 mm toe, r 3 mm) at the fingertip. Its joint path
is the reach.py hookL IK along the tilt arc (theta 0 -> target in 2.5 deg steps, toe under the tab).

Timeline per world: 0.5 s still -> arm 2 tilts the bowl over 3 s (scooper moves from park to its first approach pose) ->
2.5 s settle -> K scoops. Each scoop = 1 s move to the plan's approach pose + the exp-1 plan (floor scrape, 20% torque
cap, +4 deg alpha, planned on the NOMINAL tilted bowl) + 2 s hold; then beans above the actual rim + 2 cm are removed
(counted as grams) and the next scoop starts from the resulting state. The scooper does not know where the bowl really
is: plans are the exp-1 library plans for the nominal tilt.

  SEQ3='{"placement": [x, y, yaw], "dir": "toward", "theta": 20, "entries": {"default": [dx, dy], "pool": [dx, dy]}}'
  python -u seq3.py run            -> out/seq3.jsonl, out/seq3_traj.npz
"""
import json, os, sys, time, pickle
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bt                                                  # noqa: E402
import reach as RC                                         # noqa: E402
T, S, TH, on = bt.T, bt.S, bt.TH, bt.on
OUT = bt.OUT
LEADER = np.array([191, 345, 191, 147, 147])/345.*2.94
TAB_OUT, TAB_HALF_W, TAB_T = .028, .012, .003
TOE = .020
SHAFT = .025
K = 2 if bt.SMOKE else int(os.environ.get('K', 8))
TILT_S, SETTLE_S, MOVE_S = 3., 2.5, 1.
REC = 100


def ik_path(base_xy, yaw, phi, theta):
    """Joint path (list of (theta, q)) for arm 2 by re-running the reach.py IK (stored path not returned there)."""
    A = RC.build(base_xy, yaw)
    RC.TAB = TAB_OUT + .006            # shaft 6 mm beyond the tab's end; toe (20 mm) under its outer part
    RC.HOOK_DZ = -(TAB_T + .003)
    RC.TOE_COS = .9                    # toe within 25 deg of radial
    d2 = np.array([np.cos(np.deg2rad(phi)), np.sin(np.deg2rad(phi))])
    path, q_prev = [], None
    ths = list(np.arange(0., theta, RC.STEP)) + [theta]
    for th in ths:
        R, t = bt.tilt_tf(th, phi)
        A.set_bowl(R, t)
        p, inward, up = RC.contact('hookL', d2, R, t)
        r = RC.solve(A, RC.residual_fn(A, 'hookL', p, inward, up),
                     ([q_prev] if q_prev is not None else []) + RC.seeds_for(A, p, base_xy, yaw))
        if not RC.ok_sol('hookL', r):
            return None
        q_prev = r.x
        path.append((float(th), r.x.copy()))
    return path


def cpu_hold(bxy, yaw, phi, path, mu=.5, m_bowl=.312, hold_s=2.):
    """CPU check of the empty bowl: arm 2 follows `path` (3 s) and holds; returns (tilt deg, bowl centre) at the end."""
    import mujoco
    from scipy.spatial.transform import Rotation
    sc, cfg, m, d = build_model(bxy, yaw, phi, mu, m_bowl)
    I = Idx(m, bt.NB)
    for i, qa in enumerate(I.bean_q):
        d.qpos[qa:qa+7] = [2. + .03*(i % 40), .03*(i // 40), -3., 1, 0, 0, 0]
    q2 = np.array([q for _, q in path])
    qw = [1.2, -1.2, 0.6, 1.2, 0.]
    d.qpos[I.q2[:5]] = q2[0]; d.qpos[I.q1[:5]] = qw
    d.ctrl[I.a1[:5]] = qw; d.ctrl[I.a2[:5]] = q2[0]
    dt = m.opt.timestep
    n0, nt = int(.5/dt), int(TILT_S/dt)
    traj = np.vstack([np.repeat(q2[:1], n0, 0)] + [lerp(q2[i], q2[i+1], max(nt//(len(q2)-1), 1)) for i in range(len(q2)-1)]
                     + [np.repeat(q2[-1:], int(hold_s/dt), 0)])
    for s_ in range(len(traj)):
        d.ctrl[I.a2[:5]] = traj[s_]
        mujoco.mj_step(m, d)
    qb = d.qpos[I.bq:I.bq+7]
    R = Rotation.from_quat([*qb[4:7], qb[3]]).as_matrix()
    return float(np.degrees(np.arccos(R[2, 2]))), R @ T.geo()['bowl'].center + qb[:3]


def calibrated_path(bxy, yaw, phi, theta_t):
    """Command angle such that the held (empty-bowl, CPU) tilt is within 1 deg of theta_t (the hook's toe contact
    sits inboard of the IK point, so the bowl over-tilts by ~25%)."""
    cmd = .8*theta_t
    for it in range(4):
        path = ik_path(bxy, yaw, phi, cmd)
        if path is None:
            return None, cmd, None, None
        act, cen = cpu_hold(bxy, yaw, phi, path)
        print(f'calibration: command {cmd:.2f} deg -> held {act:.2f} deg', flush=True)
        if abs(act - theta_t) < 1.:
            break
        cmd = cmd + .8*(theta_t - act)
    return path, cmd, act, cen


def build_model(base_xy, yaw, phi, mu, m_bowl):
    import mujoco
    from scipy.spatial.transform import Rotation
    sc, cfg, _ = on.make_scene(T.DES, .30, bt.NB)
    b0 = T.geo()['bowl']
    tz = bt.table_z()
    sp = mujoco.MjSpec.from_string(sc.xml)
    sp.geom('table').friction = [mu, .005, .0001]
    bb = sp.body('bowl')
    bb.add_freejoint()
    bb.explicitinertial = True
    bb.mass = m_bowl
    bb.ipos = [b0.center[0], b0.center[1], tz + .0279]
    bb.inertia = [1.0e-3, 1.0e-3, 1.4e-3]
    hd = -np.array([np.cos(np.deg2rad(phi)), np.sin(np.deg2rad(phi))])          # high side
    r_o = b0.rim_radius + b0.wall
    c = np.r_[b0.center[:2] + (r_o + TAB_OUT/2)*hd, b0.center[2] - TAB_T/2]
    ang = np.arctan2(hd[1], hd[0])
    bb.add_geom(name='bowl_tab', type=mujoco.mjtGeom.mjGEOM_BOX, size=[TAB_OUT/2 + .002, TAB_HALF_W, TAB_T/2],
                pos=c.tolist(), quat=[np.cos(ang/2), 0, 0, np.sin(ang/2)], rgba=[.9, .7, .1, 1], friction=[.6, .005, .0001])
    foot = bb.add_body(name='bowl_foot')
    for k in range(16):
        a = 2*np.pi*k/16
        foot.add_geom(name=f'foot{k}', type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[.002, 0, 0],
                      pos=[b0.center[0] + bt.RF*np.cos(a), b0.center[1] + bt.RF*np.sin(a), tz + .002], friction=[mu, .005, .0001],
                      rgba=[.3, .3, .3, 1])
    sp.add_exclude(bodyname1='bowl', bodyname2='world')
    s2 = mujoco.MjSpec.from_string(sc.xml)
    for nm in ('spoon', 'camera_mount'):
        s2.delete(s2.body(nm))
    for gname in [g.name for g in s2.geoms]:
        pass
    g = s2.body('gripper')
    for geom in list(g.geoms) + list(s2.body('moving_jaw_so101_v1').geoms):
        geom.contype = 0
        geom.conaffinity = 0
    site = s2.site('gripperframe')
    q = np.array(site.quat, float); q /= np.linalg.norm(q)
    Rs = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    p0 = np.array(site.pos, float)
    g.add_geom(name='hook_shaft', type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=np.r_[p0 - SHAFT*Rs[:, 0], p0].tolist(),
               size=[.003, 0, 0], rgba=[.2, .6, .2, 1], mass=.015, friction=[.6, .005, .0001])
    g.add_geom(name='hook_toe', type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=np.r_[p0, p0 + TOE*Rs[:, 2]].tolist(),
               size=[.003, 0, 0], rgba=[.2, .6, .2, 1], mass=.005, friction=[.6, .005, .0001])
    fr = sp.worldbody.add_frame(pos=[base_xy[0], base_xy[1], 0.], quat=[np.cos(np.deg2rad(yaw)/2), 0, 0, np.sin(np.deg2rad(yaw)/2)])
    fr.attach_body(s2.body('base'), 'b_', '')
    for j, n in enumerate(['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll']):
        sp.actuator('b_' + n).forcerange = [-LEADER[j], LEADER[j]]
    m = sp.compile()
    d = mujoco.MjData(m)
    return sc, cfg, m, d


class Idx:
    def __init__(self, m, nb):
        jn = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']
        self.q1 = np.array([m.jnt_qposadr[m.joint(n).id] for n in jn])
        self.v1 = np.array([m.jnt_dofadr[m.joint(n).id] for n in jn])
        self.a1 = np.array([m.actuator(n).id for n in jn])
        self.q2 = np.array([m.jnt_qposadr[m.joint('b_' + n).id] for n in jn])
        self.a2 = np.array([m.actuator('b_' + n).id for n in jn])
        self.bowl = m.body('bowl').id
        self.bq = m.jnt_qposadr[m.body_jntadr[self.bowl]]
        self.beans = np.array([m.body(f'bean{i}').id for i in range(nb)])
        self.bean_q = np.array([m.jnt_qposadr[m.body_jntadr[b]] for b in self.beans])
        self.spoon = m.body('spoon').id


def kernels():
    import warp as wp

    @wp.kernel
    def ctrl2(traj2: wp.array3d(dtype=float), step: wp.array(dtype=int), act: wp.array(dtype=int),
              ctrl: wp.array2d(dtype=float)):
        w, j = wp.tid()
        s = wp.min(step[0], traj2.shape[1] - 1)
        ctrl[w, act[j]] = traj2[w, s, j]

    @wp.kernel
    def rec_f(fab: wp.array(dtype=float), fsb: wp.array(dtype=float), step: wp.array(dtype=int), every: int,
              buf: wp.array3d(dtype=float)):
        w = wp.tid()
        s = step[0]
        f = s/every
        if f < buf.shape[1]:
            buf[w, f, 0] = wp.max(buf[w, f, 0], fab[w])
            buf[w, f, 1] = wp.max(buf[w, f, 1], fsb[w])
    return ctrl2, rec_f


def pad(rows, n):
    return np.vstack([rows, np.repeat(rows[-1:], n - len(rows), 0)]) if len(rows) < n else rows


def lerp(a, b, n):
    f = (np.arange(n) + 1)[:, None]/n
    return a + (b - a)*f


def cmd_run():
    import mujoco, warp as wp
    import mujoco_warp as mjw
    cfgx = json.loads(os.environ['SEQ3'])
    bxy, yaw = cfgx['placement'][:2], cfgx['placement'][2]
    dname, theta = cfgx['dir'], float(cfgx['theta'])
    phi = bt.DIRS[dname]
    key = f'{dname}{theta:.0f}'
    lib = pickle.loads((OUT/'lib_scrape.pkl').read_bytes())[key]
    path, cmd, act, cen_cal = calibrated_path(bxy, yaw, phi, theta)
    assert path is not None, 'no hook path'
    print(f'hook path: {len(path)} waypoints to command {cmd:.2f} deg (empty-bowl hold {act:.2f} deg)', flush=True)
    P, base = bt.load_settled()
    scenes = base[:3] if bt.SMOKE else base
    variants = [dict(mu=mu, m=m) for mu, m in json.loads(os.environ.get('SEQ3_VARS', '[[0.5, 0.312], [0.3, 0.312]]'))]
    flat = dict(zip(np.load(OUT/'settled.npz')['base_names'], np.load(OUT/'settled.npz')['flat']))
    out = OUT/f"seq3_{cfgx.get('tag', key)}.jsonl"
    for var in variants:
        sc, cfg, m, d0 = build_model(bxy, yaw, phi, var['mu'], var['m'])
        I = Idx(m, bt.NB)
        dt = m.opt.timestep
        worlds = [(nm, en, tuple(cfgx['entries'][en])) for nm in scenes for en in cfgx['entries']]
        nw = len(worlds)
        plans = [lib[e] for _, _, e in worlds]
        park = np.array(cfg['park_joints'])[:5]
        jaw = cfg['closed_jaw']
        # ---- timeline (aligned segments)
        n0, nt, ns = int(.5/dt), int(TILT_S/dt), int(SETTLE_S/dt)
        q2 = np.array([q for _, q in path])
        a2 = np.vstack([np.repeat(q2[:1], n0, 0)] + [lerp(q2[i], q2[i+1], max(nt//(len(q2)-1), 1)) for i in range(len(q2)-1)])
        a2 = np.vstack([a2, np.repeat(a2[-1:], ns, 0)])
        L0 = len(a2)
        segs1, segsP, segsC = [], [], []
        for w, p in enumerate(plans):
            Q0 = np.r_[p['Q'][0][:5], jaw]
            segs1.append(np.repeat(np.r_[p['Q'][-1][:5], jaw][None], L0, 0))     # wait at the plan's lifted end pose
        scoop_rows = []
        for w, p in enumerate(plans):
            r, phs = S.ctrl_rows(p, dt, jaw, 2.)
            mv = lerp(r[-1], r[0], int(MOVE_S/dt))
            scoop_rows.append((np.vstack([mv, r]), np.r_[np.full(len(mv), 4), phs]))
        Ls = max(len(r) for r, _ in scoop_rows)
        # per world: tilt segment (phase 4) + K scoops (first scoop's move starts from the approach pose: harmless)
        TR, PH, CP = [], [], []
        for w in range(nw):
            r, phs = scoop_rows[w]
            rr, pp = pad(r, Ls), np.r_[phs, np.full(Ls - len(phs), 4)]
            _, cp = TH.profiles(pp, 1., bt.CAP, dt)
            TR.append(np.vstack([segs1[w]] + [rr]*K)); PH.append(np.r_[np.full(L0, 4), np.tile(pp, K)])
            CP.append(np.vstack([np.ones((L0, 6))] + [cp]*K))
        TR, PH, CP = np.stack(TR).astype(np.float32), np.stack(PH).astype(np.int32), np.stack(CP).astype(np.float32)
        Tn = TR.shape[1]
        A2 = np.r_[a2.T, np.full((1, len(a2)), 0.)].T              # arm 2 jaw closed at 0
        A2 = np.vstack([A2, np.repeat(A2[-1:], Tn - len(A2), 0)])
        A2 = np.repeat(A2[None], nw, 0).astype(np.float32)
        SK = np.ones_like(CP)
        # ---- initial state: flat settled piles, flat bowl, arm 2 at the theta=0 hook pose
        q0 = np.tile(d0.qpos, (nw, 1))
        for w, (nm, en, e) in enumerate(worlds):
            pl = np.array(flat[nm], np.float64)
            for i, qa in enumerate(I.bean_q):
                x = pl[i].copy()
                if x[2] > -1:
                    x[0] += .30
                q0[w, qa:qa+7] = x
            q0[w, I.q1] = TR[w, 0]
            q0[w, I.q2] = A2[w, 0]
        mujoco.mj_forward(m, d0)
        nc = int(9*bt.NB) + 800
        import inspect
        want = dict(nworld=nw, nconmax=nc, njmax=3*nc, naconmax=nc*nw)
        mjm = mjw.put_model(m)
        mjd = mjw.put_data(m, d0, **{k: v for k, v in want.items() if k in inspect.signature(mjw.put_data).parameters})
        mjd.qpos.assign(q0.astype(np.float32)); mjd.qvel.zero_()
        A = I.a1
        kp = m.actuator_gainprm[A, 0].astype(np.float32); kv = (-m.actuator_biasprm[A, 2]).astype(np.float32)
        lim = m.actuator_forcerange[A, 1].astype(np.float32)
        K1, K0, KS = TH.gpu_kernels(), on.gpu_kernels(), S.gpu_kernels()
        c2k, recf = kernels()
        gclass = np.zeros(m.ngeom, np.int32)
        gb = m.geom_bodyid
        gclass[gb != 0] = 3
        gclass[gb == I.spoon] = 2
        gclass[gb == I.bowl] = 1
        bean_geoms = np.array([m.body_geomadr[b] for b in I.beans])
        gclass[bean_geoms] = 4
        foot = m.body('bowl_foot').id
        gclass[gb == foot] = 0
        step = wp.zeros(1, dtype=int)
        tr_wp, sk_wp, cp_wp, a2_wp = (wp.array(x, dtype=float) for x in (TR, SK, CP, A2))
        ph_wp = wp.array(PH, dtype=int)
        act1 = wp.array(I.a1.astype(np.int32), dtype=int); qad1 = wp.array(I.q1.astype(np.int32), dtype=int)
        dad1 = wp.array(I.v1.astype(np.int32), dtype=int); act2 = wp.array(I.a2.astype(np.int32), dtype=int)
        kp_wp, kv_wp, lim_wp = wp.array(kp, dtype=float), wp.array(kv, dtype=float), wp.array(lim, dtype=float)
        nac = mjd.contact.geom.shape[0]
        ids = wp.array(np.arange(nac, dtype=np.int32), dtype=int)
        force = wp.zeros(nac, dtype=wp.spatial_vector)
        fsb, fab = wp.zeros(nw, dtype=float), wp.zeros(nw, dtype=float)
        m_scr, m_lift, mab, imp, ema, m_ema = (wp.zeros(nw, dtype=float) for _ in range(6))
        pe_s, tq_s, sat = (wp.zeros((nw, 6), dtype=float) for _ in range(3))
        ema2, pk = wp.zeros(nw, dtype=float), wp.zeros((nw, 5), dtype=float)
        gcl = wp.array(gclass, dtype=int)
        gff = wp.zeros(nw, dtype=float)
        fbuf = wp.zeros((nw, Tn//REC + 1, 2), dtype=float)

        def pre():
            wp.launch(K1.set_ctrl, dim=(nw, 6), inputs=[tr_wp, sk_wp, cp_wp, step, act1, qad1, dad1, mjd.qpos, mjd.qvel,
                                                        kp_wp, kv_wp, lim_wp, mjd.ctrl, ph_wp, pe_s, sat, mjd.qfrc_bias, gff])
            wp.launch(c2k, dim=(nw, 6), inputs=[a2_wp, step, act2, mjd.ctrl])

        def post():
            mjw.contact_force(mjm, mjd, ids, False, force)
            wp.launch(K0.watch, dim=nac, inputs=[mjd.nacon, mjd.contact.geom, mjd.contact.worldid, force, gcl, fsb, fab])
            wp.launch(recf, dim=nw, inputs=[fab, fsb, step, REC, fbuf])
            wp.launch(KS.judge, dim=nw, inputs=[fsb, fab, ph_wp, step, m_scr, m_lift, mab, imp, dt, ema, m_ema])
            wp.launch(K0.inc, dim=1, inputs=[step])
        frames = []
        cb = lambda: frames.append(np.c_[mjd.qpos.numpy()[:, I.bq:I.bq+7], mjd.qpos.numpy()[:, I.q2[:5]],
                                         mjd.actuator_force.numpy()[:, I.a2[:5]]])
        t0 = time.time()
        b0 = T.geo()['bowl']
        ring = bt.revolve(np.array([[b0.rim_radius + b0.wall/2, 0.]]), b0.center, .002)
        grams = np.zeros((nw, K)); nleft = np.zeros((nw, K + 1), int)
        bm = m.body_mass[I.beans]

        def bowl_tf(qb):
            from scipy.spatial.transform import Rotation
            Rb = Rotation.from_quat(np.c_[qb[:, 4:7], qb[:, 3:4]]).as_matrix()
            return Rb, qb[:, :3]
        on.run_graph(mjm, mjd, L0, pre, post, every=REC, cb=cb)
        qq = mjd.qpos.numpy()
        nleft[:, 0] = [(qq[w, I.bean_q + 2] > -1).sum() for w in range(nw)]
        for k in range(K):
            on.run_graph(mjm, mjd, Ls, pre, post, every=REC, cb=cb)
            qq = mjd.qpos.numpy().astype(np.float64)
            Rb, tb_ = bowl_tf(qq[:, I.bq:I.bq+7])
            rimz = np.array([(ring @ Rb[w].T + tb_[w])[:, 2].max() for w in range(nw)])
            for w in range(nw):
                z = qq[w, I.bean_q + 2]
                lift = z > rimz[w] + .02
                grams[w, k] = bm[lift].sum()*1e3
                idx = np.where(lift)[0]
                for i in idx:
                    qa = I.bean_q[i]
                    qq[w, qa:qa+7] = [2. + .03*(i % 40), .03*(i // 40), -3., 1, 0, 0, 0]
                nleft[w, k+1] = int((z > -1).sum() - len(idx))
            mjd.qpos.assign(qq.astype(np.float32))
            qv = mjd.qvel.numpy()
            for w in range(nw):
                for i in np.where(qq[w, I.bean_q + 2] < -1)[0]:
                    dv = m.jnt_dofadr[m.body_jntadr[I.beans[i]]]
                    qv[w, dv:dv+6] = 0
            mjd.qvel.assign(qv)
            print(f'[{time.strftime("%H:%M")}] mu {var["mu"]} scoop {k}: {grams[:, k].mean():.2f} g/world '
                  f'({time.time()-t0:.0f} s)', flush=True)
        F = np.stack(frames, 1)                        # (nw, nf, 7 + 5 + 5)
        fb = fbuf.numpy()
        qf = mjd.qpos.numpy()
        np.savez_compressed(OUT/f"seq3_traj_{cfgx.get('tag', key)}_mu{var['mu']}.npz", frames=F, fbuf=fb, every=REC, dt=dt,
                            L0=L0, Ls=Ls, worlds=json.dumps(worlds))
        # holding metrics after the tilt (frames from L0 on)
        f0 = L0//REC + 1
        from scipy.spatial.transform import Rotation
        Rt, tt = bt.tilt_tf(theta, phi)
        lim2 = LEADER
        with out.open('a') as fh:
            for w, (nm, en, e) in enumerate(worlds):
                qb = F[w, :, :7]
                Rb = Rotation.from_quat(np.c_[qb[:, 4:7], qb[:, 3:4]]).as_matrix()
                tilt = np.degrees(np.arccos(np.clip(Rb[:, 2, 2], -1, 1)))
                cen = np.einsum('fij,j->fi', Rb, b0.center) + qb[:, :3]
                cen_nom = Rt @ b0.center + tt
                yawd = np.degrees(np.arctan2(Rb[:, 1, 0], Rb[:, 0, 0]))
                sat2 = (np.abs(F[w, f0:, 12:17]) >= .98*lim2).mean(0)
                o = dict(var=var, theta_cmd=round(cmd, 2), theta_cal=round(act, 2), scene=nm, entry_cond=en, entry=list(e), theta_target=theta, dir=dname,
                         placement=cfgx['placement'], grams=np.round(grams[w], 3).tolist(), n_left=nleft[w].tolist(),
                         tilt_after_ramp=round(float(tilt[f0]), 2), tilt_min_hold=round(float(tilt[f0:].min()), 2),
                         tilt_max_hold=round(float(tilt[f0:].max()), 2),
                         centre_err_mm=round(float(np.linalg.norm(cen[f0:] - cen_nom, axis=1).max()*1e3), 1),
                         slip_mm=round(float(np.linalg.norm(cen[f0:, :2] - cen[f0, :2], axis=1).max()*1e3), 1),
                         yaw_drift_deg=round(float(np.abs(yawd[f0:] - yawd[f0]).max()), 2),
                         arm2_sat_frac=np.round(sat2, 3).tolist(),
                         arm2_tau_max=np.round(np.abs(F[w, f0:, 12:17]).max(0), 3).tolist(),
                         hook_f_med=round(float(np.median(fb[w, f0:, 0])), 2), spoon_f_max=round(float(fb[w, f0:, 1].max()), 2),
                         f_ema=float(m_ema.numpy()[w]), finite=bool(np.isfinite(qf[w]).all()))
                fh.write(json.dumps(o) + '\n')
        print(f'variant {var}: mean grams/scoop {grams.mean(0).round(2).tolist()}; left {nleft[:, -1].sum()}/{nleft[:, 0].sum()}',
              flush=True)
    print('SEQ3_DONE', flush=True)


if __name__ == '__main__':
    {'run': cmd_run}[sys.argv[1]]()
