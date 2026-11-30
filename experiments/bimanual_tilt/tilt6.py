"""Exp 5 (revised, Rohan's wrist-ROLL scoop; sim only; Macchiato ~/bimanual_tilt, BT_SET=exp4, BT_OUT=out6).

Cross-section down the handle, bowl tilted, beans pooled in the low corner:
  1. wrist roll lays the dish flat on the tilted floor (roll = local lateral floor slope + r0; pitch = local slope along
     the handle + d0), uphill of / beside the pool;
  2. compliant base-pan sweep (dish moves sideways = lateral to the handle; the side lip leads) down the slope into the
     pool, press mm into the floor, 20% torque cap;
  3. steady scooping ROLL that lifts the leading lip by droll deg over t_roll s, floor-following (press kept), optionally
     with the pan continuing L2 m;  commanded joint speed <= VMAX;
  4. roll + pitch back to level while rising 15 mm, then lift level to rim + 10 cm.
Claw/camera/rim margin is searched over 3-8 mm (spoon 4 mm in the lift). Rolling the bent, side-mounted dish about its
own axis needs a little yaw on a 5-DoF arm, so IK = position + dish normal + axis elevation (axis yaw free), tolerance
3 mm / 8 deg on the dish normal; the actual (yawed) spoon pose is re-checked against the bowl.
Reuses tilt5.py (axes, clampz, solve_path_relaxed, pool centroid, evaluate/search harness) with this planner swapped in.

  python -u tilt6.py key STATE SCENE OUTPNG   hand-rule keyframes (4 panels x 2 views)
  python -u tilt6.py smoke | search STATES... | seq STATES...
"""
import json, os, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bt                                                  # noqa: E402
import tilt5 as T5                                         # noqa: E402
T, S, TH, on = bt.T, bt.S, bt.TH, bt.on
OUT = bt.OUT
STEP = T5.STEP
VMAX = T5.VMAX
IK_TOL6 = (.003, float(os.environ.get('IK_NORMAL_TOL', 8.)))          # roll scoop: 3 mm, 8 deg on the dish normal (actual pose re-checked against the bowl)
NAMES = ['dr', 'dt', 'L', 'sdir', 'press', 'r0', 'd0', 'droll', 't_roll', 'L2', 'margin', 'lift_el']
LO = np.array([-.03, -.03, .015, 0, 0., -15., -25., 20., .15, 0., .003, -5.])
HI = np.array([.03, .03, .06, 1, .008, 15., 10., 70., 1.0, .02, .008, 15.])
BITS = [3]


def tilt_of(state):
    d = bt.dir_of(state)
    return 0. if state == 'flat' else float(state[len(d):].replace('J', '') or 0)


def rule_candidates(state):
    """Pure hand rule: roll = floor (r0 0), pitch matched (d0 0), sweep 40 mm downhill ending 10 mm past the pool
    centroid, press 4 mm, scoop roll = tilt + 30 deg over 0.5 s, pan stops, margin 4 mm, level lift. sdir: the
    downhill tangential direction (search also tries the other). Variants: steeper pitch (the short-drop spoon's claw
    keeps a pitch-matched dish off a near-level floor)."""
    th = tilt_of(state)
    sd = downhill_sdir(state)
    rule = dict(dr=0., dt=.010*(1 if sd else -1), L=.04, sdir=sd, press=.004, r0=0., d0=0., droll=th + 30., t_roll=.5,
                L2=0., margin=.004, lift_el=5.)
    out = [rule, dict(rule, d0=-15.), dict(rule, d0=-25.), dict(rule, margin=.007), dict(rule, L2=.01, t_roll=.8),
           dict(rule, sdir=not sd, dt=-rule['dt'])]
    return out


def downhill_sdir(state):
    """sdir True = sweep toward +tangential (counter-clockwise about the base). Downhill for sidem (low side -y) is
    -y = clockwise for a bowl on +x; sidep: +y; flat/toward: arbitrary (+)."""
    return not state.startswith('sidem')


def plan6(job):
    from feeding.scoop.controller import _initial_guess
    try:
        p = job['p']
        key = job['state']
        tb = bt.tbowl(key)
        mg = float(p['margin'])
        pl = bt._swap(S.press_planner(T.BOWL, float(p['press']), (mg, mg + .004)), tb)
        ik = T.geo()['ik']
        ik.correction = (0., 0.)
        c = pl.cfg
        c['ik_pos_tol'], c['ik_axis_tol_deg'] = T5.IK_TOL
        pool = np.asarray(job['pool'], float)
        ur0 = pool/np.linalg.norm(pool)
        ut0 = np.array([-ur0[1], ur0[0]])
        end = pool + p['dr']*ur0 + p['dt']*ut0 + np.asarray(job.get('jitter', (0., 0.)))
        rho = float(np.linalg.norm(end)); psi_e = float(np.arctan2(end[1], end[0]))
        sg = 1. if p['sdir'] else -1.
        dref = pl.spoon.bowl_center - pl.spoon.tip
        L, L2 = float(p['L']), float(p['L2'])

        def floor_roll(ref, u):
            v = np.array([-u[1], u[0]])
            z1 = tb.inner_z(ref + .008*v)[0]; z0 = tb.inner_z(ref - .008*v)[0]
            return float(np.degrees(np.arctan2(z1 - z0, .016))) if (np.isfinite(z1) and np.isfinite(z0)) else 0.
        lead_v = sg                                   # leading direction along v (= +tangential) is sign sg
        # roll > 0 tips the dish normal toward -v, i.e. LIFTS the +v side. Exp 5b (rank_d25) used -sign(lead_v), which
        # pressed the leading lip further down (sign bug, found in exp 5c); slift_fix=True lifts the leading lip.
        s_lift = np.sign(lead_v) if p.get('slift_fix') else -np.sign(lead_v)
        wps, phases, dts, rolls = [], [], [], []

        def pose(psi, elev_off, roll_add):
            ref = rho*np.array([np.cos(psi), np.sin(psi)])
            u = ref/rho
            elev = T5.floor_slope(tb, ref, u) + np.deg2rad(elev_off)
            roll = float(np.clip(p.get('rmatch', 1.)*floor_roll(ref, u) + p['r0'] + roll_add, -75., 75.))
            a, n = T5.axes(u, elev, roll)
            txy = ref - (dref[0]*a + dref[2]*n)[:2]
            return txy, a, n, u, elev, roll, ref

        def add(tip, a, n, ph, dt, roll):
            wps.append((np.asarray(tip, float), a, n)); phases.append(ph); dts.append(dt); rolls.append(roll)
        # sweep (2) then scooping roll (2, continuing the pan L2)
        n_s = max(int(L/STEP), 2)
        psi0 = psi_e - sg*L/rho
        seq = []
        for k in range(n_s + 1):
            seq.append(('sweep', psi0 + sg*(L/rho)*k/n_s, 0.))
        dr_ = np.deg2rad(p['droll'])
        t_roll = max(float(p['t_roll']), dr_/VMAX)
        n_r = max(int(p['droll']/2.5), 4)
        for k in range(1, n_r + 1):
            seq.append(('roll', psi_e + sg*(L2/rho)*k/n_r, s_lift*p['droll']*k/n_r))
        drag = []
        for kind, psi, radd in seq:
            txy, a, n, u, elev, roll, ref = pose(psi, p['d0'], radd)
            z = T5.clampz(pl, txy, -1., a, n) + 1e-5
            drag.append((np.r_[txy, z], a, n, u, elev, roll, ref, kind))
        tip0, a0, n0 = drag[0][0], drag[0][1], drag[0][2]
        for dz in np.arange(.04, 0., -STEP):
            add(np.r_[tip0[:2], T5.clampz(pl, tip0[:2], tip0[2] + dz, a0, n0)], a0, n0, 'approach' if dz > .015 else 'insert',
                STEP/(2.5*c['insert_speed']) if dz > .015 else STEP/c['insert_speed'], drag[0][5])
        add(tip0, a0, n0, 'insert', STEP/c['insert_speed'], drag[0][5])
        k_sweep_end = len(wps) - 1 + n_s                 # waypoint index where the scooping roll starts
        for k in range(1, len(drag)):
            tip, a, n, u, elev, roll, ref, kind = drag[k]
            dt = L/n_s/c['drag_speed'] if kind == 'sweep' else t_roll/n_r
            add(tip, a, n, 'drag', dt, roll)
        n_drag_end = len(wps) - 1
        # lift: level (roll 0, pitch lift_el) while rising 15 mm about the dish centre, then up
        wall = c['wall_margin']
        c['wall_margin'] = T5.LIFT_WALL
        tip_e, a_e, n_e, u_e, elev_e, roll_e, ref_e, _ = drag[-1]
        cen = tip_e + dref[0]*a_e + dref[2]*n_e
        el_l = np.deg2rad(p['lift_el'])
        n_a = max(int(max(abs(roll_e), np.rad2deg(abs(el_l - elev_e)))/2.5), 4)
        for k in range(1, n_a + 1):
            f = k/n_a
            elev = elev_e + (el_l - elev_e)*f
            roll = roll_e*(1 - f)
            a, n = T5.axes(u_e, elev, roll)
            tip = cen + [0, 0, .015*f] - (dref[0]*a + dref[2]*n)
            add(np.r_[tip[:2], T5.clampz(pl, tip[:2], tip[2], a, n, lift=True)], a, n, 'lift',
                max(max(abs(roll_e), np.rad2deg(abs(el_l - elev_e)))/n_a/c['pitch_rate_deg'], .01), roll)
        a, n = T5.axes(u_e, el_l, 0.)
        tip = wps[-1][0].copy()
        z_top = tb.center[2] + c['inspect_above_rim']
        n_b = max(int((z_top - tip[2])/STEP), 1)
        for k in range(1, n_b + 1):
            zz = tip[2] + (z_top - tip[2])*k/n_b
            add(np.r_[tip[:2], T5.clampz(pl, tip[:2], zz, a, n, lift=True)], a, n, 'lift', STEP/c['lift_speed'], 0.)
        c['wall_margin'] = wall
        cl = []
        for (tp, a, n), ph in zip(wps, phases):
            if ph == 'drag':
                w = tp + pl.under @ np.column_stack([a, np.cross(n, a), n]).T
                sp_ = w[~pl.is_claw]
                cl.append(float((sp_[:, 2] - tb.floor(sp_[:, :2])).min()))
        q0 = _initial_guess(ik, *wps[0], ur0)
        Q, ok, pe, ae = T5.solve_path_relaxed(ik, wps, q0, *IK_TOL6)
        if not ok:
            if phases[len(Q)-1] == 'lift' and len(Q) > n_drag_end + 3 and ik.fk(Q[-2])[0][2] > tb.rim_max + .05:
                n_ = len(Q) - 1
                Q, phases, dts, rolls = Q[:n_], phases[:n_], dts[:n_], rolls[:n_]
            else:
                if os.environ.get('DBG'):
                    print('IK fail at', len(Q)-1, phases[len(Q)-1], 'pe %.1f ae %.1f' % (pe*1e3, ae), flush=True)
                return None
        Q = np.asarray(Q)
        for (tp, a, n), ph, q in zip(wps, phases, Q):          # actual (yawed) pose vs the bowl
            if ph in ('insert', 'drag'):
                pt, R = ik.fk(q)
                w = pt + pl.under @ R.T
                clr = w[:, 2] - tb.floor(w[:, :2])
                if clr[~pl.is_claw].min() < -float(p['press']) - .003 or clr[pl.is_claw].min() < mg - .003:
                    if os.environ.get('DBG'):
                        print('actual-pose clearance fail', ph, round(clr[~pl.is_claw].min()*1e3, 1), round(clr[pl.is_claw].min()*1e3, 1), flush=True)
                    return None
        dts = np.asarray(dts)
        ts = .002
        jaw = T.geo()['G'].cfg['closed_jaw']
        rows, ph = S.ctrl_rows(dict(Q=Q, dts=dts, phases=phases), ts, jaw, 2.)
        vmax = float(np.abs(np.diff(rows[:, :5], axis=0)).max()/ts)
        dr_rows = rows[ph == 2]
        vroll = float(np.abs(np.diff(dr_rows[:, 4])).max()/ts) if len(dr_rows) > 1 else 0.
        return dict(Q=Q, dts=dts, phases=list(phases), rows=rows.astype(np.float32), ph=ph.astype(np.int32),
                    dish=np.array([d[6] for d in drag]), end=end.tolist(),
                    frac_press=float(np.mean(np.array(cl) < -p['press'] + .001)) if cl else 0.,
                    clear_med=float(np.median(cl)) if cl else None, vmax_cmd=vmax, vroll_drag=vroll,
                    roll_start=float(drag[0][5]), roll_end=float(drag[-1][5]), t_roll=t_roll, k_sweep_end=int(k_sweep_end),
                    roll_mid=float(drag[min(n_s, len(drag)-1)][5]), lead_v=float(sg))
    except Exception as e:
        print('plan6 error', job.get('state'), repr(e), flush=True)
        return None


# swap into the tilt5 harness (evaluate / feasible_samples / search / seq look these up as module globals)
T5.plan4 = plan6
T5.NAMES, T5.LO, T5.HI, T5.BITS = NAMES, LO, HI, BITS
T5.rule_candidates = rule_candidates


def cmd_key(state, scene, outpng):
    """Hand-rule keyframes: GPU run with recording, then an EGL process renders 4 moments x 2 views."""
    import subprocess, pickle
    P, base, F = T5.scenes()
    pl = plan6(dict(state=state, pool=T5.pool_xy(F[(state, scene)], state).tolist(), p=rule_candidates(state)[int(os.environ.get('SEED', 0))]))
    assert pl is not None, 'hand rule not plannable here'
    (OUT/'key6_plan.pkl').write_bytes(pickle.dumps(pl))
    res, spec = bt.run_gpu([pl], [P[(state, scene)]], [state], [bt.CAP], 'key6',
                           extra=dict(record=np.arange(1), record_every=25), keep=True)
    print('key6 grams', res and res['grams'], 'f_ema', res and res['f_ema'], 'frac press', pl['frac_press'],
          'roll', pl['roll_start'], '->', pl['roll_end'], flush=True)
    subprocess.run([bt.PY, '-u', __file__, 'keyimg6', str(spec)], check=True,
                   env=dict(os.environ, MUJOCO_GL='egl', KEY6=json.dumps([state, scene, outpng])))


def keyimg6(spec):
    import mujoco, pickle
    from PIL import Image, ImageDraw
    state, scene, outpng = json.loads(os.environ['KEY6'])
    pl = pickle.loads((OUT/'key6_plan.pkl').read_bytes())
    rec = np.load(spec + '.rec.npy')
    res = json.loads(Path(spec + '.res.json').read_text())
    sc, cfg, _ = on.make_scene(T.DES, .30, bt.NB)
    sc = bt.mocap_scene(sc)
    m, d = sc.model, sc.data
    m.vis.global_.offwidth, m.vis.global_.offheight = 960, 720
    r = mujoco.Renderer(m, 360, 480)
    R_, t_ = bt.tf_of(state)
    bt.set_bowl_cpu(sc, R_, t_)
    ph = pl['ph']
    steps = np.arange(rec.shape[1])*25
    d2 = np.where(ph == 2)[0]
    l3 = np.where(ph == 3)[0]
    n_sweep = int(len(d2)*.45)
    names = ['1 dish rolled onto the slope', '2 sweep into the pool', '3 end of scooping roll', '4 level lift']
    pick = [int(np.where(ph == 1)[0][-1]), int(d2[n_sweep]), int(d2[-1]), int(l3[int(len(l3)*.6)])]
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = np.r_[pl['end'], sc.bowl.center[2] - .04]
    cam.distance, cam.azimuth, cam.elevation = .42, 180., -12.          # looking back down the handle toward the base
    rows = []
    for view in ('side_cam', 'handle'):
        tiles = []
        for name, st in zip(names, pick):
            f = min(int(np.argmin(np.abs(steps - st))), rec.shape[1] - 1)
            d.qpos[:] = rec[0, f]
            mujoco.mj_forward(m, d)
            r.update_scene(d, camera='side_cam' if view == 'side_cam' else cam)
            im = Image.fromarray(r.render().copy())
            ImageDraw.Draw(im).text((8, 8), f'{name} ({view})', fill=(255, 255, 255))
            tiles.append(np.asarray(im))
        rows.append(np.concatenate(tiles, 1))
    Image.fromarray(np.concatenate(rows, 0)).save(outpng)
    print('wrote', outpng, 'grams', res['grams'], 'F', res['f_ema'], flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'keyimg6':
        keyimg6(sys.argv[2])
    elif cmd == 'key':
        cmd_key(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == 'search':
        T5.cmd_search(sys.argv[2:])
    elif cmd == 'seq':
        T5.cmd_seq(sys.argv[2:])
    elif cmd == 'smoke':
        T5.cmd_smoke()
    if 'p' in bt._POOL:
        bt._POOL['p'].close()
