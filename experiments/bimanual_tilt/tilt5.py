"""Exp 5 (copy of tilt4.py with Rohan's changes): small claw/rim margin (searched 3-8 mm), wrist roll +-60 deg with a
floor-matching seed (dish normal = local tilted-floor normal), scoop-under pitch ramp, pitch+roll recovery flick up to
60 deg / 0.08-0.4 s at full torque, arm-bowl contact force logged. DESIGN env = spoon variant.

Exp 4 docstring follows.
Exp 4: a scoop ADAPTED to the tilted bowl, optimised per tilt state (sim only; Macchiato ~/bimanual_tilt, BT_SET=exp4,
BT_OUT=out4).

Motion ("tilt scoop"; all geometry from bt.TiltedBowl, printed spoon, 20% torque cap on shoulder lift/elbow/wrist flex):
  (b) entry at the pool: the drag ENDS at the bean-height-weighted centroid of the rendered wrist heightmap
      (non-privileged) + (dr radial, dt tangential) offsets;
  (c) drag direction push (radially outward) or pull (radially toward the base) -- both radial, so the 5-DoF arm can
      do them; the spoon can point outward (normal) or inward (tip toward the base; usually IK-infeasible);
  (a) dish pitch = local tilted-floor slope along the spoon axis + an offset that goes d0 -> d1 over the drag; every
      drag waypoint's height = the floor-follow clamp (spoon points press mm into the dilated floor, claw/camera
      20/25 mm above it), so the press is normal to the local tilted surface;
      insert = vertical descent onto the first drag pose;
  (d) lift: pitch about the dish centre to an absolute lift pitch (fraction lift_t in place, rest while rising 15 mm),
      then rise to rim + 10 cm holding that pitch (lift margins 4 / 25 mm);
  flick (optional): a fast wrist-flex pitch-up of amp deg over dur s starting at drag end + t0, at FULL torque (the
      cap ramps out over the 50 ms before it), commanded wrist speed clamped to VMAX; the offset is then held.
Search per state: random + 2 CEM rounds on 8 training scenes (privileged sim evaluation, score = grams - spill grams),
then the top 3 (and each one's no-flick twin) confirmed on all 25 scenes x 2 runs (exact + 1.5 mm entry jitter).

  python -u tilt4.py search STATE...    -> out4/search.jsonl, out4/best.json
  python -u tilt4.py seq STATE...       -> out4/seq4.jsonl (10 scoops with the per-state best)
  python -u tilt4.py key STATE SCENE    keyframes of the best motion
"""
import json, os, sys, time, pickle
from pathlib import Path
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bt                                                  # noqa: E402
T, S, TH, on = bt.T, bt.S, bt.TH, bt.on
OUT = bt.OUT
SM = bt.SMOKE
IK_TOL = (.003, 5.)            # exp 5: IK tolerance 3 mm / 5 deg (exp 1-4: 2 mm / 3 deg)
VMAX = 4.0                     # rad/s commanded wrist speed cap (STS3215 7.4 V no-load 0.222 s/60 deg = 4.7 rad/s)
LIFT_WALL = .004
STEP = .0025
NAMES = ['dr', 'dt', 'spoon_in', 'pull', 'L', 'press', 'd0', 'd1', 'lift_el', 'lift_t', 'flick', 'f_amp', 'f_dur', 'f_t',
         'sweep', 'roll', 'margin', 'match', 'f_roll']
LO = np.array([-.035, -.045, 0, 0, .015, 0., -45., -30., -5., 0., 0, 0., .08, -.2, 0, -60., .003, 0, 0.])
HI = np.array([.035, .045, 1, 1, .07, .008, 15., 35., 30., 1., 1, 60., .4, .1, 1, 60., .008, 1, 1.])
BITS = [2, 3, 10, 14, 17]
TRAIN = ['thin0', 'thin3', 'thin6', 'thin9', 'thin12', 'thin15', 'ne80_0', 'ne150_0']
N_A, N_B, N_CEM = (6, 4, 1) if SM else (int(os.environ.get('N_A', 48)), int(os.environ.get('N_B', 32)), 2)


def decode(x):
    """x in [0,1]^14 -> param dict."""
    v = LO + np.clip(x, 0, 1)*(HI - LO)
    p = dict(zip(NAMES, v.tolist()))
    for b in BITS:
        p[NAMES[b]] = bool(x[b] >= .5)
    return p


def encode(p):
    v = np.array([float(p[n]) for n in NAMES])
    return np.clip((v - LO)/(HI - LO), 0, 1)


def rule_candidates(state):
    """Rohan's hand rule: dish matched to the local tilted floor (pitch via the floor slope, roll via the lateral slope),
    press, scoop-under (pitch up during the drag), then a full-torque pitch+roll flick back to level; as a radial
    push/pull into the low wall and as a pan sweep; margins 3 and 6 mm. Plus the exp-1 style steep scrape."""
    pull = state.startswith('toward')
    rule = dict(dr=-.015 if pull else .015, dt=0., spoon_in=False, pull=pull, L=.035, press=.004, d0=0., d1=20., lift_el=5.,
                lift_t=.5, flick=True, f_amp=30., f_dur=.15, f_t=-.03, sweep=False, roll=0., margin=.004, match=True, f_roll=1.)
    out = [rule, dict(rule, flick=False), dict(rule, margin=.006), dict(rule, d0=-10., d1=15.)]
    if state.startswith('side'):
        sg = state.startswith('sidem')
        out += [dict(rule, dt=-.025 if sg else .025, dr=.0), dict(rule, sweep=True, pull=not sg, dr=.005, L=.04)]
    else:
        out += [dict(rule, sweep=True, pull=False, dr=-.005, L=.04), dict(rule, sweep=True, pull=True, dr=-.005, L=.04)]
    out.append(dict(rule, dr=0., pull=False, L=.05, press=.003, d0=-43., d1=-30., match=False, flick=False, margin=.006))
    return out


# ------------------------------------------------------------------ pool centroid (wrist heightmap)
def pool_xy(fine, key):
    h, X, Y = bt.bean_heights(fine, key)
    k = np.isfinite(h) & (h > .002)
    if k.sum() < 3:
        return bt.tbowl(key).floor_c[:2].copy()
    w = np.minimum(h[k], .04)
    return np.array([np.sum(w*X[k]), np.sum(w*Y[k])])/w.sum()


# ------------------------------------------------------------------ planner
def floor_slope(tb, xy, u2):
    a = tb.inner_z(xy + .005*u2)[0]; b = tb.inner_z(xy - .005*u2)[0]
    if not (np.isfinite(a) and np.isfinite(b)):
        a = tb.floor(xy + .005*u2)[0]; b = tb.floor(xy - .005*u2)[0]
    return float(np.arctan2(a - b, .01))


def axes(u2, elev, roll):
    """spoon_axes + roll (deg) about the spoon axis: the dish normal tips sideways so a side lip leads."""
    from feeding.scoop.controller import spoon_axes
    a, n, _ = spoon_axes(u2, elev)
    if roll:
        r = np.deg2rad(roll)
        n = np.cos(r)*n + np.sin(r)*np.cross(a, n)
    return a, n


def clampz(pl, xy, z, a, n, lift=False):
    """Planner.clamp_z for arbitrary (a, n) (rolled dish)."""
    pts = np.r_[xy, 0.] + pl.under @ np.column_stack([a, np.cross(n, a), n]).T
    c = pl.cfg
    wall = c.get('wall_margin_lift', c['wall_margin']) if lift else c['wall_margin']
    margin = np.where(pl.is_claw, c['claw_margin_lift' if lift else 'claw_margin'], wall)
    return max(z, float((pl.bowl.floor(pts[:, :2]) + margin - pts[:, 2]).max()))


def solve_path_relaxed(ik, wps, q0, pos_tol, ang_tol):
    """SpoonIK.solve_path with the spoon axis' horizontal direction left free (a 5-DoF arm cannot roll the bent,
    sideways-mounted dish about its own axis without yawing it): position + full dish normal + axis elevation."""
    from scipy.optimize import minimize
    Q, q = [], np.asarray(q0, float)
    wp = wa = 0.
    for tip, axis, normal in wps:
        def cost(x, tip=tip, axis=axis, normal=normal, q_prev=q):
            p, R = ik.fk(x)
            e = np.r_[(p - tip)/.001, (R[:, 2] - normal)/.02, (R[2, 0] - axis[2])/.02]
            return e @ e + 1e-3*np.sum((x - q_prev)**2)
        best = None
        for k, start in enumerate([q] + [q + np.random.default_rng(k).normal(0, .15, 5) for k in range(3)]):
            r = minimize(cost, start, method='SLSQP', bounds=ik.bounds, options=dict(maxiter=200, ftol=1e-10))
            p, R = ik.fk(r.x)
            pe = float(np.linalg.norm(p - tip)); ae = float(np.degrees(np.arccos(np.clip(R[:, 2] @ normal, -1, 1))))
            if best is None or pe + ae*1e-3 < best[1] + best[2]*1e-3:
                best = (r.x, pe, ae)
            if pe < pos_tol and ae < ang_tol:
                break
        q, pe, ae = best
        wp, wa = max(wp, pe), max(wa, ae)
        Q.append(q.copy())
        if pe > pos_tol or ae > ang_tol:
            return np.array(Q), False, wp, wa
    return np.array(Q), True, wp, wa


def plan4(job):
    """job: state, pool (xy world), p (param dict), jitter (xy, optional). -> plan dict (Q, dts, phases, rows, ph, cp,
    diagnostics) | None"""
    from feeding.scoop.controller import spoon_axes, _initial_guess
    try:
        p = job['p']
        key = job['state']
        tb = bt.tbowl(key)
        mg = float(p.get('margin', .020))
        pl = bt._swap(S.press_planner(T.BOWL, float(p['press']), (mg, mg + .004)), tb)
        ik = T.geo()['ik']
        ik.correction = (0., 0.)
        c = pl.cfg
        pool = np.asarray(job['pool'], float)
        ur = pool/np.linalg.norm(pool)
        ut = np.array([-ur[1], ur[0]])
        end = pool + p['dr']*ur + p['dt']*ut + np.asarray(job.get('jitter', (0., 0.)))
        urad = end/np.linalg.norm(end)
        u2 = -urad if p['spoon_in'] else urad
        dd = -urad if p['pull'] else urad
        L = float(p['L'])
        dref = pl.spoon.bowl_center - pl.spoon.tip
        wps, phases, dts = [], [], []
        roll = float(p.get('roll', 0.))
        if p.get('match'):
            v = np.array([-urad[1], urad[0]])               # z x u: lateral; roll > 0 tips the normal toward -v
            zv1 = tb.inner_z(end + .008*v)[0]; zv0 = tb.inner_z(end - .008*v)[0]
            if np.isfinite(zv1) and np.isfinite(zv0):
                roll += float(np.degrees(np.arctan2(zv1 - zv0, .016)))*(-1 if p['spoon_in'] else 1)
        roll = float(np.clip(roll, -60., 60.))
        if abs(roll) < 3.:
            roll = 0.
        roll_used = roll
        c['ik_pos_tol'], c['ik_axis_tol_deg'] = IK_TOL

        def tip_of(ref_xy, u2_, elev):
            a, n = axes(u2_, elev, roll)
            return ref_xy - (dref[0]*a + dref[2]*n)[:2], a, n

        def add(tip, u2_, elev, ph, dt):
            a, n = axes(u2_, elev, roll)
            wps.append((np.asarray(tip, float), a, n)); phases.append(ph); dts.append(dt)
        # drag poses: radial push/pull along urad, or a pan sweep on the arc |xy| = |end| (spoon stays radial)
        n_d = max(int(L/STEP), 2)
        drag = []
        rho = float(np.linalg.norm(end)); psi_e = float(np.arctan2(end[1], end[0]))
        sg = 1. if p['pull'] else -1.                 # sweep: +1 = moving toward +tangential (counter-clockwise)
        for k in range(n_d + 1):
            f = k/n_d
            if p.get('sweep'):
                psi = psi_e - sg*(L/rho)*(1 - f)
                ref = rho*np.array([np.cos(psi), np.sin(psi)])
                ur_k = ref/rho
            else:
                ref = end - dd*L*(1 - f)
                ur_k = urad
            u2k = -ur_k if p['spoon_in'] else ur_k
            elev = floor_slope(tb, ref, u2k) + np.deg2rad(p['d0'] + (p['d1'] - p['d0'])*f)
            txy, a, n = tip_of(ref, u2k, elev)
            z = clampz(pl, txy, -1., a, n) + 1e-5
            drag.append((np.r_[txy, z], elev, ref, u2k))
        # approach + insert: vertical descent onto the first drag pose
        tip0, e0, _, u20 = drag[0]
        a0_, n0_ = axes(u20, e0, roll)
        for dz in np.arange(.04, 0., -STEP):
            z = clampz(pl, tip0[:2], tip0[2] + dz, a0_, n0_)
            add(np.r_[tip0[:2], z], u20, e0, 'approach' if dz > .015 else 'insert',
                STEP/(2.5*c['insert_speed']) if dz > .015 else STEP/c['insert_speed'])
        add(tip0, u20, e0, 'insert', STEP/c['insert_speed'])
        for k in range(1, len(drag)):
            tip, elev, ref, u2k = drag[k]
            dt = max(L/n_d/c['drag_speed'], np.rad2deg(abs(elev - drag[k-1][1]))/c['pitch_rate_deg'])
            add(tip, u2k, elev, 'drag', dt)
        n_drag_end = len(wps) - 1
        # lift A: pitch about the dish centre to lift_el (lift_t of it in place), rising 15 mm; roll back to 0
        wall = c['wall_margin']
        c['wall_margin'] = LIFT_WALL
        tip_e, elev_e, _, u2e = drag[-1]
        a_e, n_e = axes(u2e, elev_e, roll)
        ref_e = tip_e + dref[0]*a_e + dref[2]*n_e
        el_l = np.deg2rad(p['lift_el'])
        n_a = max(int(np.rad2deg(abs(el_l - elev_e))/2), 3)
        roll0 = roll
        for k in range(1, n_a + 1):
            f = k/n_a
            fp = min(f/max(p['lift_t'], 1e-3), 1.) if p['lift_t'] > 0 else f
            fr = 0. if f <= p['lift_t'] else (f - p['lift_t'])/max(1 - p['lift_t'], 1e-3)
            elev = elev_e + (el_l - elev_e)*fp
            roll = roll0*(1 - fp)
            a, n = axes(u2e, elev, roll)
            tip = ref_e + [0, 0, .015*fr] - (dref[0]*a + dref[2]*n)
            add(np.r_[tip[:2], clampz(pl, tip[:2], tip[2], a, n, lift=True)], u2e, elev, 'lift',
                max(np.rad2deg(abs(el_l - elev_e)/n_a)/c['pitch_rate_deg'], .01))
        roll = 0.
        tip = wps[-1][0].copy()
        z_top = tb.center[2] + c['inspect_above_rim']
        n_b = max(int((z_top - tip[2])/STEP), 1)
        a, n = axes(u2e, el_l, 0.)
        for k in range(1, n_b + 1):
            zz = tip[2] + (z_top - tip[2])*k/n_b
            add(np.r_[tip[:2], clampz(pl, tip[:2], zz, a, n, lift=True)], u2e, el_l, 'lift', STEP/c['lift_speed'])
        c['wall_margin'] = wall
        # planned press along the drag
        cl = []
        for (tp, a, n), ph in zip(wps, phases):
            if ph == 'drag':
                w = tp + pl.under @ np.column_stack([a, np.cross(n, a), n]).T
                sp_ = w[~pl.is_claw]
                cl.append(float((sp_[:, 2] - tb.floor(sp_[:, :2])).min()))
        # IK (as plan_and_solve: a lift that runs out of reach is cut >= 5 cm above the rim)
        q0 = _initial_guess(ik, *wps[0], urad)
        if abs(roll_used) > 3.:
            Q, ok, pe, ae = solve_path_relaxed(ik, wps, q0, c['ik_pos_tol'], c['ik_axis_tol_deg'])
            if ok or len(Q) > n_drag_end:                  # actual (yawed) spoon pose must still clear the bowl
                for (tp, a, n), ph, q in zip(wps, phases, Q):
                    if ph in ('insert', 'drag'):
                        pt, R = ik.fk(q)
                        w = pt + pl.under @ R.T
                        clr = w[:, 2] - tb.floor(w[:, :2])
                        if clr[~pl.is_claw].min() < -float(p['press']) - .003 or clr[pl.is_claw].min() < mg - .003:
                            return None
        else:
            Q, ok, pe, ae = ik.solve_path(wps, q0, c['ik_pos_tol'], c['ik_axis_tol_deg'])
        if not ok:
            if phases[len(Q)-1] == 'lift' and len(Q) > n_drag_end + 3 and ik.fk(Q[-2])[0][2] > tb.rim_max + .05:
                n = len(Q) - 1
                Q, phases, dts = Q[:n], phases[:n], dts[:n]
            else:
                if os.environ.get('DBG'):
                    print('IK fail at', len(Q)-1, phases[len(Q)-1], 'of', len(phases), 'pe %.1f mm ae %.1f deg' % (pe*1e3, ae), 'roll', roll_used, flush=True)
                return None
        Q = np.asarray(Q)
        dts = np.asarray(dts)
        # control rows (soft.py ctrl_rows) + flick + cap profile
        ts = .002
        jaw = T.geo()['G'].cfg['closed_jaw']
        rows, ph = S.ctrl_rows(dict(Q=Q, dts=dts, phases=phases), ts, jaw, 2.)
        ph = ph.copy()
        drag_idx = np.where(ph == 2)[0]
        t_end = int(drag_idx[-1]) if len(drag_idx) else int(np.where(ph == 3)[0][0])
        info = dict(frac_press=float(np.mean(np.array(cl) < -p['press'] + .001)) if cl else 0., clear_med=float(np.median(cl)) if cl else None,
                    n_drag=n_d, flick_dur=None, vmax_cmd=None)
        soft = np.zeros(len(ph))
        ins = np.where(ph == 1)[0]
        a0 = int(ins[0])
        ni = int(TH.RAMP_IN/ts)
        if p['flick'] and p['f_amp'] > .5:
            amp = np.deg2rad(p['f_amp'])
            dur = max(float(p['f_dur']), np.pi*amp/(2*VMAX))            # cosine ramp: peak speed pi*A/(2*D)
            fs = max(t_end + int(p['f_t']/ts), a0 + ni + 30)
            nf = max(int(dur/ts), 2)
            # sign: wrist-flex direction that pitches the dish up at the drag end
            q = Q[min(n_drag_end, len(Q)-1)].copy()
            e_a = np.arcsin(ik.fk(q)[1][2, 0]); q[3] += .05; e_b = np.arcsin(ik.fk(q)[1][2, 0])
            sgn = np.sign(e_b - e_a) or 1.
            prof = np.zeros(len(rows))
            prof[fs:fs+nf] = .5*(1 - np.cos(np.pi*np.arange(1, nf+1)[:len(prof[fs:fs+nf])]/nf))
            prof[fs+nf:] = 1.
            lo, hi = T.geo()['ik'].bounds[3]
            rows[:, 3] = np.clip(rows[:, 3] + sgn*amp*prof, lo, hi)
            fr = float(p.get('f_roll', 0.))*np.deg2rad(roll_used)
            if abs(fr) > 1e-3:                     # roll the dish back to level with wrist roll (sign from FK)
                q = Q[min(n_drag_end, len(Q)-1)].copy()
                Rq = ik.fk(q)[1]; q[4] += .05; Rb = ik.fk(q)[1]
                droll = np.arctan2(Rb[:, 2] @ np.cross(Rq[:, 0], Rq[:, 2]), Rb[:, 2] @ Rq[:, 2])/.05   # d(roll)/d(q4)
                if abs(droll) > .2:
                    dq4 = -fr/droll*np.cos(np.deg2rad(0.))
                    nf2 = max(nf, int(np.pi*abs(dq4)/(2*VMAX)/ts))
                    pr2 = np.zeros(len(rows)); pr2[fs:fs+nf2] = .5*(1 - np.cos(np.pi*np.arange(1, nf2+1)[:len(pr2[fs:fs+nf2])]/nf2)); pr2[fs+nf2:] = 1.
                    lo4, hi4 = T.geo()['ik'].bounds[4]
                    rows[:, 4] = np.clip(rows[:, 4] + dq4*pr2, lo4, hi4)
                    info['flick_roll_deg'] = float(np.degrees(dq4))
            info.update(flick_dur=round(dur, 3), flick_start_rel=round((fs - t_end)*ts, 3), flick_sign=float(sgn))
            soft[a0:max(fs - int(.05/ts), a0 + 1)] = 1.
            r0 = max(fs - int(.05/ts), a0 + 1)
            soft[r0:fs] = np.linspace(1, 0, fs - r0)
            ph_lift = fs
        else:
            lift = np.where(ph == 3)[0]
            b = int(lift[0]) + int(TH.LIFT_SOFT/ts)
            no = int(TH.RAMP_OUT/ts)
            soft[a0:b] = 1.
            soft[b:b+no] = np.linspace(1, 0, len(soft[b:b+no]))
        soft[a0:a0+ni] = np.minimum(soft[a0:a0+ni], np.linspace(0, 1, len(soft[a0:a0+ni])))
        cp = np.ones((len(ph), 6))
        for j in TH.SOFT_J:
            cp[:, j] = 1 - (1 - bt.CAP)*soft
        info['vmax_cmd'] = float(np.abs(np.diff(rows[:, :5], axis=0)).max()/ts)
        dish = np.array([d[2] for d in drag])
        return dict(Q=Q, dts=dts, phases=list(phases), rows=rows.astype(np.float32), ph=ph.astype(np.int32),
                    cp=cp.astype(np.float32), dish=dish, end=end.tolist(), **info)
    except Exception as e:
        print('plan4 error', job.get('state'), repr(e), flush=True)
        return None


# ------------------------------------------------------------------ evaluation
def scenes():
    P, base = bt.load_settled()
    F = bt.load_fine()
    return P, base, F


def evaluate(cands, state, scene_names, P, F, tag, jitter=False, rng=None):
    """cands: list of param dicts. -> list of per-candidate dicts (grams per scene, spill, force, feasible count)."""
    jobs, idx = [], []
    for ci, p in enumerate(cands):
        for nm in scene_names:
            for rep in ((0, 1) if jitter else (0,)):
                j = (0., 0.) if rep == 0 else tuple(rng.uniform(-.0015, .0015, 2))
                jobs.append(dict(state=state, pool=pool_xy(F[(state, nm)], state).tolist(), p=p, jitter=j))
                idx.append((ci, nm, rep))
    plans = bt.pmap(plan4, jobs)
    sims = [(i, pl) for i, pl in zip(idx, plans) if pl is not None]
    res_all = {}
    for c in range(0, len(sims), bt.WMAX):
        ch = sims[c:c+bt.WMAX]
        res, _ = bt.run_gpu([pl for _, pl in ch], [P[(state, i[1])] for i, _ in ch], [state]*len(ch), [bt.CAP]*len(ch),
                            f'{tag} {c}')
        for k, (i, pl) in enumerate(ch):
            if res is None:
                res_all[i] = dict(grams=0., spill=0., f_ema=None, finite=False, gpu_fail=True)
            else:
                ok = bool(res['finite'][k])
                res_all[i] = dict(grams=res['grams'][k] if ok else 0., spill=res['spill'][k] if ok else 0., f_ema=res['f_ema'][k],
                                  f_lift=res['f_lift'][k], f_arm=res['f_arm'][k], finite=ok, frac_press=pl['frac_press'], vmax=pl['vmax_cmd'],
                                  flick_dur=pl.get('flick_dur'))
    out = []
    for ci, p in enumerate(cands):
        rr = [(i, res_all.get(i)) for i in idx if i[0] == ci]
        g = [r['grams'] if r else 0. for _, r in rr]
        sp = [r['spill'] if r else 0. for _, r in rr]
        fe = [r['f_ema'] for _, r in rr if r and r.get('f_ema') is not None]
        fp = [r['frac_press'] for _, r in rr if r and 'frac_press' in r]
        fa = [r['f_arm'] for _, r in rr if r and r.get('f_arm') is not None]
        out.append(dict(p=p, grams=float(np.mean(g)), spill=float(np.mean(sp)), score=float(np.mean(g) - np.mean(sp)),
                        feas=sum(r is not None for _, r in rr), n=len(rr), f_med=float(np.median(fe)) if fe else None,
                        f_max=float(np.max(fe)) if fe else None, frac_press=float(np.mean(fp)) if fp else None,
                        f_arm_max=float(np.max(fa)) if fa else None, f_arm_frac=float(np.mean(np.array(fa) > 1.)) if fa else None,
                        per=[(i[1], i[2], r['grams'] if r else 0., r['spill'] if r else 0.) for i, r in rr]))
    return out


def feasible_samples(state, sampler, n, P, F, rng, need=6):
    """Draw candidates until n are plannable on >= need of the 8 training scenes (planning only)."""
    got = []
    for rnd in range(6):
        if len(got) >= n:
            break
        cand = [sampler(rng) for _ in range(3*(n - len(got)))]
        jobs = [dict(state=state, pool=pool_xy(F[(state, nm)], state).tolist(), p=p) for p in cand for nm in TRAIN_]
        ok = bt.pmap(plan4_ok, jobs)
        k = len(TRAIN_)
        for ci, p in enumerate(cand):
            if sum(ok[ci*k:(ci+1)*k]) >= min(need, k) and len(got) < n:
                got.append(p)
    return got


def plan4_ok(job):
    return plan4(job) is not None


TRAIN_ = TRAIN[:2] if SM else TRAIN


def cmd_search(states):
    P, base, F = scenes()
    out = OUT/'search.jsonl'
    bestf = OUT/'best.json'
    best = json.loads(bestf.read_text()) if bestf.exists() else {}
    allsc = base[:3] if SM else base
    for state in states:
        if state in best:
            continue
        t0 = time.time()
        rng = np.random.default_rng(sum(map(ord, state)) + 4)
        log = lambda stage, rs: open(out, 'a').writelines(json.dumps(dict(state=state, stage=stage, **{k: v for k, v in r.items()})) + '\n' for r in rs)
        # A: rule seeds + random feasible
        rand = lambda r: decode(r.uniform(0, 1, len(NAMES)))
        cands = rule_candidates(state) + feasible_samples(state, rand, N_A, P, F, rng)
        A = evaluate(cands, state, TRAIN_, P, F, f'{state} A')
        log('A', A)
        hist = A
        print(f'[{time.strftime("%H:%M")}] {state} A: {len(cands)} cands, best {max(r["score"] for r in A):.2f} '
              f'(rule {A[0]["score"]:.2f}/{A[1]["score"]:.2f}) ({time.time()-t0:.0f} s)', flush=True)
        for it in range(N_CEM):
            el = sorted(hist, key=lambda r: -r['score'])[:8]
            X = np.array([encode(r['p']) for r in el])
            mu, sd = X.mean(0), np.clip(X.std(0), .05, .3)
            samp = lambda r: decode(np.clip(mu + sd*r.normal(size=len(NAMES)), 0, 1))
            B = evaluate(feasible_samples(state, samp, N_B, P, F, rng), state, TRAIN_, P, F, f'{state} B{it}')
            log(f'B{it}', B)
            hist = hist + B
            print(f'[{time.strftime("%H:%M")}] {state} CEM {it}: best {max(r["score"] for r in hist):.2f} ({time.time()-t0:.0f} s)', flush=True)
        # C: confirm top 3 distinct (+ no-flick twins) on all scenes x 2
        top = []
        for r in sorted(hist, key=lambda r: -r['score']):
            if r['feas'] >= len(TRAIN_) - 2 and all(np.abs(encode(r['p']) - encode(q['p'])).max() > .02 for q in top):
                top.append(r)
            if len(top) == 3:
                break
        conf = []
        for r in top:
            conf.append(dict(r['p']))
            if r['p'].get('flick'):
                conf.append(dict(r['p'], flick=False))
        rule0 = rule_candidates(state)[:2]                 # hand rule with / without the flick, always confirmed
        conf += [dict(r) for r in rule0]
        C = evaluate(conf, state, [nm for nm in allsc], P, F, f'{state} C', jitter=True, rng=rng)
        for c in C[-2:]:
            c['is_rule'] = True
        for c, p in zip(C, conf):
            c['twin_of'] = None
        log('C', C)
        bc = max(C, key=lambda r: r['score'])
        rr = C[-2:]
        best[state] = dict(p=bc['p'], grams=bc['grams'], spill=bc['spill'], f_med=bc['f_med'], f_max=bc['f_max'],
                           f_arm_max=bc.get('f_arm_max'), f_arm_frac=bc.get('f_arm_frac'),
                           rule_grams=rr[0]['grams'], rule_noflick_grams=rr[1]['grams'], rule_spill=rr[0]['spill'],
                           rule_fmax=rr[0]['f_max'], rule_farm=rr[0].get('f_arm_max'), rule_feas=rr[0]['feas'],
                           frac_press=bc['frac_press'], feas=bc['feas'], n=bc['n'],
                           train_best=max(r['score'] for r in hist), n_evals=len(hist))
        bestf.write_text(json.dumps(best, indent=1))
        print(f'[{time.strftime("%H:%M")}] {state} DONE: confirmed best {bc["grams"]:.2f} g (spill {bc["spill"]:.2f}), '
              f'p {json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in bc["p"].items()})}, frac press {bc["frac_press"]}, F {bc["f_med"]}/{bc["f_max"]} '
              f'({(time.time()-t0)/60:.0f} min)', flush=True)
    print('SEARCH_DONE', flush=True)


def cmd_jig():
    """Jiggle states: confirm the base state's best motion (no new search) on all scenes x 2."""
    best = json.loads((OUT/'best.json').read_text())
    P, base, F = scenes()
    rng = np.random.default_rng(11)
    for js in [k for k in bt.SKEY if 'J' in k]:
        b = js.replace('J', '')
        if b not in best or js in best:
            continue
        C = evaluate([best[b]['p']], js, base[:3] if SM else base, P, F, f'{js} jig', jitter=True, rng=rng)[0]
        with (OUT/'search.jsonl').open('a') as fh:
            fh.write(json.dumps(dict(state=js, stage='J', **C)) + '\n')
        best[js] = dict(p=best[b]['p'], grams=C['grams'], spill=C['spill'], f_med=C['f_med'], f_max=C['f_max'],
                        frac_press=C['frac_press'], feas=C['feas'], n=C['n'], from_state=b)
        (OUT/'best.json').write_text(json.dumps(best, indent=1))
        print(f'[{time.strftime("%H:%M")}] {js}: {C["grams"]:.2f} g with the {b} best (that state: {best[b]["grams"]:.2f})', flush=True)
    print('JIG_DONE', flush=True)


def cmd_seq(states):
    """10-scoop emptying with the per-state best (pool centroid re-measured from a fresh wrist render every round)."""
    best = json.loads((OUT/'best.json').read_text())
    P, base, F = scenes()
    R = 2 if SM else int(os.environ.get('ROUNDS', 10))
    out = OUT/'seq4.jsonl'
    stf = OUT/'seq4_state.pkl'
    states = [s for s in states if s in best]
    sc = base[:3] if SM else base
    if stf.exists():
        z = pickle.loads(stf.read_bytes()); state, r0 = z['state'], z['round'] + 1
    else:
        state = {(k, nm): P[(k, nm)].copy() for k in states for nm in sc}; r0 = 0
    n0 = {i: int((P[i][:, 2] > -1).sum()) for i in state}
    for rd in range(r0, R):
        t0 = time.time()
        ids = list(state)
        fine = bt.render_states([state[i] for i in ids], [i[0] for i in ids], f's4r{rd}')
        jobs = [dict(state=i[0], pool=pool_xy(f, i[0]).tolist(), p=best[i[0]]['p']) for i, f in zip(ids, fine)]
        plans = bt.pmap(plan4, jobs)
        sims = [(i, pl) for i, pl in zip(ids, plans) if pl is not None and (state[i][:, 2] > -1).any()]
        rows = {i: dict(round=rd, state=i[0], scene=i[1], n0=n0[i], n_before=int((state[i][:, 2] > -1).sum()), planned=False,
                        grams=0., spill=0.) for i in ids}
        for c in range(0, len(sims), bt.WMAX):
            ch = sims[c:c+bt.WMAX]
            res, spec = bt.run_gpu([pl for _, pl in ch], [state[i] for i, _ in ch], [i[0] for i, _ in ch], [bt.CAP]*len(ch),
                                   f'seq4 r{rd}', extra=dict(save_state=1), keep=True)
            stp = Path(str(spec) + '.state.npy')
            st = np.load(stp) if (res is not None and stp.exists()) else None
            for x in (spec, stp, Path(str(spec) + '.res.json')):
                x.unlink(missing_ok=True)
            for k, (i, pl) in enumerate(ch):
                rows[i]['planned'] = True
                if res is not None and res['finite'][k] and st is not None:
                    state[i] = st[k].astype(np.float64)
                    rows[i].update(grams=res['grams'][k], spill=res['spill'][k], n_lift=res['n_lift'][k], f_ema=res['f_ema'][k])
        for i in ids:
            rows[i]['n_after'] = int((state[i][:, 2] > -1).sum())
        with out.open('a') as fh:
            fh.writelines(json.dumps(r) + '\n' for r in rows.values())
        stf.write_bytes(pickle.dumps(dict(state=state, round=rd)))
        print(f'[{time.strftime("%H:%M")}] seq4 round {rd} ({time.time()-t0:.0f} s): ' +
              '; '.join(f"{k} {np.mean([r['grams'] for r in rows.values() if r['state'] == k]):.2f} g" for k in states), flush=True)
    print('SEQ4_DONE', flush=True)


def cmd_key(state, scene):
    best = json.loads((OUT/'best.json').read_text())
    P, base, F = scenes()
    pl = plan4(dict(state=state, pool=pool_xy(F[(state, scene)], state).tolist(), p=best[state]['p']))
    assert pl is not None
    lib = {state: {('best',): pl}}
    (OUT/'lib_key.pkl').write_bytes(pickle.dumps(lib))
    res, spec = bt.run_gpu([pl], [P[(state, scene)]], [state], [bt.CAP], 'key4',
                           extra=dict(record=np.arange(1), record_every=25), keep=True)
    print('key4 grams', res and res['grams'], 'f', res and res['f_ema'], flush=True)
    import subprocess
    subprocess.run([bt.PY, '-u', __file__, 'keyimg4', str(spec)], check=True,
                   env=dict(os.environ, MUJOCO_GL='egl', KEY4=json.dumps([state, scene])))


def keyimg4(spec):
    import mujoco
    from PIL import Image
    state, scene = json.loads(os.environ['KEY4'])
    pl = pickle.loads((OUT/'lib_key.pkl').read_bytes())[state][('best',)]
    rec = np.load(spec + '.rec.npy')
    res = json.loads(Path(spec + '.res.json').read_text())
    sc, cfg, _ = on.make_scene(T.DES, .30, bt.NB)
    sc = bt.mocap_scene(sc)
    m, d = sc.model, sc.data
    r = mujoco.Renderer(m, 480, 640)
    R_, t_ = bt.tf_of(state)
    bt.set_bowl_cpu(sc, R_, t_)
    ph = pl['ph']
    steps = np.arange(rec.shape[1])*25
    d2 = np.where(ph == 2)[0]
    l3 = np.where(ph == 3)[0]
    pick = [0, int(np.where(ph == 1)[0][-1]), int(d2[-1]) if len(d2) else int(l3[0]), int(l3[len(l3)//3])]
    tiles = []
    for st in pick:
        f = min(int(np.argmin(np.abs(steps - st))), rec.shape[1] - 1)
        d.qpos[:] = rec[0, f]
        mujoco.mj_forward(m, d)
        r.update_scene(d, camera='side_cam')
        tiles.append(r.render().copy())
    img = np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)], 0)
    Image.fromarray(img).save(OUT/f'key4_{state}_{scene}.png')
    print('wrote', f'key4_{state}_{scene}.png', res['grams'], res['f_ema'], flush=True)


def cmd_smoke():
    """Plan the rule candidates in every state on 2 scenes; print feasibility + frac press + timing."""
    P, base, F = scenes()
    for state in bt.SKEY:
        t = time.time()
        jobs = [dict(state=state, pool=pool_xy(F[(state, nm)], state).tolist(), p=p) for p in rule_candidates(state) for nm in TRAIN_[:2]]
        pls = bt.pmap(plan4, jobs)
        print(state, [(None if pl is None else round(pl['frac_press'], 2), None if pl is None else round(pl['vmax_cmd'], 2),
                       None if pl is None else (round(pl.get('roll_start', 0)), round(pl.get('roll_end', 0)))) for pl in pls],
              f'{time.time()-t:.1f} s', flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'keyimg4':
        keyimg4(sys.argv[2])
    elif cmd == 'search':
        cmd_search(sys.argv[2:])
    elif cmd == 'seq':
        cmd_seq(sys.argv[2:])
    elif cmd == 'key':
        cmd_key(sys.argv[2], sys.argv[3])
    elif cmd == 'jig':
        cmd_jig()
    elif cmd == 'smoke':
        cmd_smoke()
    if 'p' in bt._POOL:
        bt._POOL['p'].close()
