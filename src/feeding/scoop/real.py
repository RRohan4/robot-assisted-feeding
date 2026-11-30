"""Hardware side of the scoop: perception from the fixed external depth camera, checked transits, timed
path following. The planner, IK and entry selection are the simulation's (controller.py, solver.py,
perception.select_entry); only the observation and the execution differ.

Perception is geometric (no Molmo / SAM): the bowl is located by fitting its known rim circle to the points at
rim height, and everything inside the rim below the rim is the bean surface (the arm is panned out of view).
"""
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.stats import binned_statistic_2d

from .perception import DepthMap


def backproject(depth, K, T):
    """Depth image (m, 0 = no reading) -> (N, 3) points in the base frame."""
    H, W = depth.shape
    v, u = np.nonzero(depth > 0)
    z = depth[v, u]
    pc = np.column_stack([(u-K[0, 2])*z/K[0, 0], (v-K[1, 2])*z/K[1, 1], z])
    return pc @ T[:3, :3].T + T[:3, 3]


def locate_bowl(P, rim_inner_r, rim_outer_r, rim_z, guess_xy, cfg):
    """Fit the rim circle (known radius) to the points within rim_band of the expected rim height.
    Returns dict(center_xy, rim_z, n, rms, arc_deg, ok, why)."""
    r_mid = (rim_inner_r+rim_outer_r)/2
    d = np.hypot(*(P[:, :2]-guess_xy).T)
    sel = (np.abs(P[:, 2]-rim_z) < cfg['rim_band']) & (np.abs(d-r_mid) < cfg['rim_search'])
    Q = P[sel]
    out = dict(center_xy=np.asarray(guess_xy, float), rim_z=float(rim_z), n=int(len(Q)), rms=np.nan, arc_deg=0.,
               ok=False, why='')
    if len(Q) < cfg['rim_min_points']:
        out['why'] = f'only {len(Q)} points at rim height (need {cfg["rim_min_points"]})'
        return out
    if len(Q) > 6000:
        Q = Q[np.random.default_rng(0).choice(len(Q), 6000, replace=False)]

    # 1) coarse: the centre whose rim-sized disc holds the most rim-height points. Nothing at rim height can be
    #    outside the rim, so this also works when the beans are level with the rim (a filled disc, not a ring).
    g = np.arange(-cfg['rim_search'], cfg['rim_search']+1e-9, .005)
    best_n, c0 = -1, np.asarray(guess_xy, float)
    for dx in g:
        for dy in g:
            c = guess_xy + np.array([dx, dy])
            n_in = int((np.hypot(*(Q[:, :2]-c).T) < rim_outer_r+.002).sum())
            if n_in > best_n:
                best_n, c0 = n_in, c
    # 2) fine: circle of the rim radius through the outermost points only
    edge = Q[np.hypot(*(Q[:, :2]-c0).T) > rim_inner_r-.006]
    Q = edge if len(edge) >= cfg['rim_min_points'] else Q

    def res(c):
        return np.hypot(*(Q[:, :2]-c).T) - r_mid
    best = least_squares(res, c0, loss='soft_l1', f_scale=.003)
    c = best.x
    r = res(c)
    inl = np.abs(r) < .005
    ang = np.sort(np.arctan2(*(Q[inl, :2]-c).T[::-1]))
    gaps = np.diff(np.r_[ang, ang[0]+2*np.pi]) if len(ang) else np.array([2*np.pi])
    out.update(center_xy=c, rim_z=float(np.median(Q[inl, 2])) if inl.any() else float(rim_z), n=int(inl.sum()),
               rms=float(np.sqrt(np.mean(r[inl]**2))) if inl.any() else np.nan,
               arc_deg=float(np.degrees(2*np.pi-gaps.max())))
    shift = float(np.hypot(*(c-guess_xy)))
    if inl.sum() < cfg['rim_min_points']:
        out['why'] = f'only {inl.sum()} rim inliers'
    elif out['arc_deg'] < 100:
        out['why'] = f'rim seen over only {out["arc_deg"]:.0f} deg'
    elif shift > cfg['rim_max_shift']:
        out['why'] = f'fitted centre is {shift*100:.1f} cm from the nominal spot'
    else:
        out['ok'] = True
    return out


def table_height(P, center_xy, rim_outer_r, expected_z, band=.015):
    """Median height of the table in a ring 2-6 cm outside the bowl (None if too few points)."""
    d = np.hypot(*(P[:, :2]-center_xy).T)
    sel = (d > rim_outer_r+.02) & (d < rim_outer_r+.06) & (np.abs(P[:, 2]-expected_z) < band)
    return float(np.median(P[sel, 2])) if sel.sum() > 300 else None


def bean_depth_map(P, bowl, camera_xy, step=.004):
    """Bean surface and depth on the sim's grid from base-frame points. Cells the camera did not see (behind the
    near wall) take the median height of the beans it did see: the pile is assumed levelled there.
    Returns (DepthMap, observed fraction of the cells inside the rim)."""
    c, R = bowl.center, bowl.rim_radius
    n = int(np.ceil(2*R/step)) + 1
    origin = c[:2] - R
    rho = np.hypot(P[:, 0]-c[0], P[:, 1]-c[1])
    z_in = bowl.z_inner(np.minimum(rho, R))
    keep = (rho < R-.004) & (P[:, 2] < c[2]+.005) & (P[:, 2] > z_in-.01)
    # on the camera's side the OUTSIDE of the wall is in view and, lower down, lies inside the rim circle
    near = (P[:, :2]-c[:2]) @ (np.asarray(camera_xy)-c[:2]) > 0
    keep &= ~(near & (rho > bowl.wall_radius(P[:, 2]) - .003))
    Q = P[keep]
    edges = origin[0]-step/2+step*np.arange(n+1), origin[1]-step/2+step*np.arange(n+1)
    if len(Q):
        surface = binned_statistic_2d(Q[:, 0], Q[:, 1], Q[:, 2], 'median', bins=edges).statistic
    else:
        surface = np.full((n, n), np.nan)
    gx, gy = np.meshgrid(origin[0]+step*np.arange(n), origin[1]+step*np.arange(n), indexing='ij')
    grho = np.hypot(gx-c[0], gy-c[1])
    inside = grho < R
    seen = np.isfinite(surface) & inside
    observed = float(seen.sum()/inside.sum())
    gz = bowl.z_inner(np.minimum(grho, R))
    beans = seen & (surface - gz > .005)
    if beans.any():                              # unseen cells: the level of the beans that were seen
        level = float(np.median(surface[beans]))
        surface = np.where(seen, surface, level)
        surface = ndimage.median_filter(surface, 3, mode='nearest')
    surface = np.where(np.isfinite(surface), np.maximum(surface, gz), gz)
    return DepthMap(origin, step, np.where(inside, surface, np.nan), np.where(inside, surface-gz, np.nan)), observed


def clamp_spoon(env, percent=.3, torque_limit=600):
    """Close the jaw all the way onto the spoon handle (motor `percent`, 0 = fully closed) and keep squeezing,
    with the gripper's torque limit raised (the pickup default, 300/1000, lets the handle slide sideways under
    the scooping load). The pickup config's closed_jaw stops about 5 % open (sized for a breadstick), which
    leaves a thin handle loose. Returns the commanded jaw (model rad; may be below the model's joint limit)."""
    if env.execute:
        env.robot.reader.robot.bus.write('Torque_Limit', 'gripper', int(torque_limit), normalize=False)
    jaw = float(env.robot.jaw_to_model(percent))
    env._jaw_to(jaw, allow_stall=True)
    env.robot.wait(1.)
    return jaw


class Clearance:
    """Vertical clearance of the spoon and claw above the bowl / rim / table at arm joints q."""

    def __init__(self, planner, ik):
        self.planner, self.ik = planner, ik

    def __call__(self, q):
        tip, R = self.ik.fk(np.asarray(q)[:5])
        pts = tip + self.planner.under @ R.T
        return float(np.min(pts[:, 2] - self.planner.bowl.floor(pts[:, :2])))


def route(clear, start, goal, limits, margin, model_clear=None, tries=300):
    """Joint-space route start -> goal (5 arm joints) with `clear(q)` >= margin everywhere, except near an end
    that is itself closer than that (then no closer than that end). Straight line first, then one via point.
    Returns the list of points after `start`."""
    start, goal = np.asarray(start, float)[:5], np.asarray(goal, float)[:5]

    def ok(a, b, lo):
        for f in np.linspace(0, 1, 41):
            q = a + f*(b-a)
            if clear(q) < lo - 1e-3 or (model_clear is not None and model_clear(q) < .003):
                return False
        return True
    lo_s, lo_g = min(margin, clear(start)), min(margin, clear(goal))
    if ok(start, goal, min(lo_s, lo_g)):
        return [goal]
    rng = np.random.default_rng(3)
    for k in range(tries):
        via = (goal if k % 2 else (start+goal)/2) + rng.uniform(-.8, .8, 5)*[.3, 1, 1, 1, 0]
        via = np.clip(via, limits[:5, 0], limits[:5, 1])
        if clear(via) >= margin and ok(start, via, lo_s) and ok(via, goal, lo_g):
            return [via, goal]
    raise ValueError('No clear route for the spoon between the two poses')


LOAD_JOINTS = ('shoulder_lift', 'elbow_flex', 'wrist_flex')


def height_ladder(ik, wps, Q, steps, pos_tol, ang_tol_deg):
    """The same scoop raised by each of `steps` (m): one joint path per height, solved waypoint by waypoint
    from the base path Q. Stops at the first height the arm cannot reach. Returns [Q, Q_raised_1, ...]."""
    ladder = [np.asarray(Q, float)]
    for dz in steps:
        rung = []
        for (tip, axis, normal), q0 in zip(wps, ladder[-1]):
            q, pe, ae = ik.solve(tip + np.array([0, 0, dz]), axis, normal, q0)
            if pe > pos_tol or ae > ang_tol_deg:
                return ladder
            rung.append(q)
        ladder.append(np.array(rung))
    return ladder


def follow(env, Q, dts, jaw, log=None, phases=None, ladder=None, feedback=None, cap=None, stop_when=None, info=None,
           sag=None):
    """Follow arm waypoints Q[k] reached dts[k] after Q[k-1] (the sim's timing). The clock slows while the arm
    lags its command and a long stall raises, like ReKepSO101Env.execute_path. Dry run: jumps to the end.

    Depth feedback ("too deep -> come up a little"): `ladder` holds the same scoop at increasing heights
    (height_ladder). While the phase is in feedback['phases'] and the signal (feedback['signal']: 'load' =
    largest |Present_Load| of the lift/elbow/wrist-flex servos, or 'lag' = degrees behind the command) stays
    above feedback['threshold'] for feedback['steps'] control steps, the path moves up one rung, blended over
    feedback['blend_s'], then waits feedback['settle_s'] before judging again; it never comes back down. Returns the number of rungs climbed.

    Torque cap (`cap`, a torque.CapSchedule): the RAM torque limit of the pitch joints is ramped down when the capped
    phases start. When they end (before the lift) the arm is held where it measurably is (goal = present position, so
    re-stiffening cannot jump), the limit ramps back to 100% over ramp_out_s, and the rest of the path is blended
    from that pose back onto the plan over rejoin_s. Every step logs per-joint lag, load and (every temp_period_s)
    temperature; a capped joint lagging more than max_error_deg or a servo above max_temp_c aborts (ValueError).
    On any exception while capped the arm is held and the limit restored before re-raising.

    `stop_when(phase, err_deg) -> reason | None` is checked every step (touch-off): on a reason the arm is held where it
    is, info['stopped'] / info['k'] / info['q'] are set and follow returns.

    Sag correction (`sag`, config sag_correction): the P-only servos sit a steady ~1 deg short of their command under
    gravity / load. During sag['phases'] an integral term per joint in sag['joints'] (rate sag['ki'] 1/s on
    plan - measured) is added to the command, clipped to +-sag['max_deg']; it is frozen while any |load| exceeds
    sag['freeze_load'] (hard contact) and decays to 0 over sag['decay_s'] outside those phases. The trajectory clock
    judges lag against the plan, not the corrected command. Not combined with the torque cap."""
    from .torque import joint_errors_deg, limit_breach, read_status
    from ..pickup.adapters.mujoco_model import JOINT_NAMES
    Q, T = np.asarray(Q, float), np.cumsum(np.r_[0., np.asarray(dts, float)[1:]])
    info = {} if info is None else info
    if not env.execute:
        env.q = np.r_[Q[-1], jaw]
        env.sim_time += float(T[-1])
        return 0
    import time
    ladder = ladder if ladder is not None and feedback else [Q]
    fb = feedback or {}
    bus = env.robot.reader.robot.bus
    step = env.config['step_seconds']
    ccfg = cap.cfg if cap is not None else {}
    t, rate, last, stalled, lag = 0., 1., time.monotonic(), 0., 0.
    level, level_f, over, climbed_at = 0, 0., 0, -1e9
    offset, t_rejoin, temps, t_temp = np.zeros(5), None, None, -1e9
    sag = sag if sag and sag.get('enabled', True) and cap is None else None
    corr, sag_mask = np.zeros(5), np.zeros(5)
    if sag:
        sag_mask[list(sag.get('joints', [1, 2, 3]))] = 1.
    sag_max = np.deg2rad(sag.get('max_deg', 3.)) if sag else 0.
    prev_plan = None

    def hold_here():
        return hold_in_place(env, jaw)

    def restore(reason):
        return stiffen_in_place(env, cap, jaw, log, reason, t)
    try:
        while t < T[-1]:
            now = time.monotonic()
            dt = now - last
            t, stalled = t + rate*dt, (stalled + dt if rate == 0 else 0.)
            last = now
            if stalled > env.config['stall_seconds']:
                raise ValueError(f'Arm stalled during the scoop: {np.rad2deg(lag):.1f} deg behind its command')
            k = int(min(np.searchsorted(T, t), len(T)-1))
            phase = phases[k] if phases else ''
            f_cap = None
            if cap is not None:
                if cap.ending(phase):                      # capped phases over: stiffen in place, then rejoin the plan
                    q_meas = restore('before_lift')
                    last = time.monotonic()
                    arm_plan = np.array([np.interp(t, T, ladder[level][:, j]) for j in range(5)])
                    offset, t_rejoin = q_meas[:5] - arm_plan, t
                f_cap = cap.update(phase, now)
            level_f = min(level, level_f + dt/max(fb.get('blend_s', .3), 1e-3))
            lo = int(min(np.floor(level_f), len(ladder)-1))
            hi, w = min(lo+1, len(ladder)-1), level_f - lo
            arm = np.array([(1-w)*np.interp(t, T, ladder[lo][:, j]) + w*np.interp(t, T, ladder[hi][:, j]) for j in range(5)])
            if t_rejoin is not None:
                arm = arm + offset*max(0., 1. - (t - t_rejoin)/max(ccfg.get('rejoin_s', 1.), 1e-3))
            target = np.r_[arm + corr, jaw]
            rate, lag = env._command_lagging(target)
            err = getattr(env, 'last_error', None)
            if sag:
                meas = np.asarray(env.last_measured, float)[:5]
                if prev_plan is not None:              # clock judged against the plan, not plan + correction
                    lag = float(np.max(np.abs(prev_plan - meas)))
                    free, stop = np.deg2rad(env.config['lag_free_deg']), np.deg2rad(env.config['lag_stop_deg'])
                    rate = float(np.clip((stop - lag)/(stop - free), 0., 1.))
                    err = prev_plan - meas
                prev_plan = arm.copy()
            err_deg = joint_errors_deg(err, np.zeros(5), JOINT_NAMES[:5]) if err is not None else None
            load = None
            try:
                raw = bus.sync_read('Present_Load', list(LOAD_JOINTS), normalize=False, num_retry=1)
                load = [int(raw[n]) for n in LOAD_JOINTS]
            except Exception:
                pass
            if cap is not None and now - t_temp > ccfg.get('temp_period_s', .5):
                temps, t_temp = read_status(bus)['temp'], now
            if cap is not None and (f_cap is not None or t_rejoin is not None):
                why = limit_breach(err_deg if f_cap is not None else None, temps,
                                   ccfg.get('max_error_deg', 4.), ccfg.get('max_temp_c', 55))
                if why:
                    raise ValueError(f'Torque-cap guard: {why}')
            if fb and phase in fb.get('phases', ('insert', 'drag')):
                signal = np.rad2deg(lag) if fb.get('signal', 'load') == 'lag' else (max(map(abs, load)) if load else 0.)
                # judge only once the last raise has been carried out and had settle_s to take effect
                settled = now - climbed_at > fb.get('blend_s', .3) + fb.get('settle_s', .2)
                over = over + 1 if settled and signal > fb['threshold'] else 0
                if over >= fb.get('steps', 3) and level < len(ladder)-1:
                    level, over, climbed_at = level + 1, 0, now
            if sag:
                if phase in sag.get('phases', ('approach', 'insert', 'drag')):
                    try:
                        hard = load is not None and max(map(abs, load)) > sag.get('freeze_load', 400)
                    except ValueError:
                        hard = False
                    if not hard and err is not None:
                        corr = np.clip(corr + sag.get('ki', 2.)*dt*np.asarray(err, float)*sag_mask, -sag_max, sag_max)
                else:
                    corr = corr*max(0., 1. - dt/max(sag.get('decay_s', .5), 1e-3))
            if log is not None:
                meas = getattr(env, 'last_measured', None)
                log.append(dict(t=round(t, 3), phase=phase, cmd=target[:5].round(4).tolist(),
                                meas=None if meas is None else np.asarray(meas, float)[:5].round(4).tolist(),
                                lag_deg=round(float(np.rad2deg(lag)), 2), load=load, level=level,
                                err_deg=None if err_deg is None else {j: round(v, 2) for j, v in err_deg.items()},
                                cap=None if f_cap is None else round(f_cap, 3), temp=temps,
                                corr_deg=np.rad2deg(corr).round(2).tolist() if sag else None))
            if stop_when is not None:
                why = stop_when(phase, err_deg)
                if why:
                    info.update(stopped=why, k=k, t=float(t), q=hold_here()[:5].tolist())
                    return level
            env.robot.wait(step)
        env.robot.command_joints(np.r_[ladder[level][-1], jaw], max_delta_rad=.1)
    except BaseException as e:
        if cap is not None and cap.t_on is not None and not cap.done:
            try:
                env.robot.stop()
                restore(f'abort: {e!r}')
            except Exception as e2:
                print(f'[torque] could not restore the torque limit after the abort ({e2!r}): power-cycle the arm '
                      'before the next run (the RAM limit resets to Max_Torque_Limit)')
        raise
    return level



def hold_in_place(env, jaw):
    """Command the measured arm pose (nothing to push against when the limit comes back up). Returns it."""
    q_meas = env.robot.joint_positions()
    env.robot.command_joints(np.r_[q_meas[:5], jaw], max_delta_rad=.1)
    return q_meas


def stiffen_in_place(env, cap, jaw, log=None, reason='', t=0.):
    """Hold the measured pose, ramp the torque cap back to 100% over ramp_out_s (logged), mark it done.
    Returns the held pose (6 joints)."""
    import time
    from .torque import read_status
    q_meas = hold_in_place(env, jaw)
    bus = env.robot.reader.robot.bus
    t0, ramp_s = time.monotonic(), max(cap.cfg.get('ramp_out_s', .6), 1e-3)
    while True:
        f = cap.fraction + (1. - cap.fraction)*min((time.monotonic() - t0)/ramp_s, 1.)
        cap.cap.set(f)
        if log is not None:
            log.append(dict(t=round(t, 3), phase='restore', why=reason, cap=round(f, 3),
                            load=read_status(bus, temperature=False)['load']))
        if f >= 1.:
            break
        env.robot.wait(env.config['step_seconds'])
    cap.cap.restore()
    cap.done = True
    return q_meas


def plan_summary(planner, ik, wps, phases, dts, Q):
    """Per-phase table of the joint path: waypoints, seconds, tip height range, lowest spoon and claw clearance above
    the modelled bowl (negative = planned press into the floor). Returns the printable lines."""
    lines = [f"{'phase':9s} {'n':>4s} {'s':>6s} {'tip z mm':>15s} {'spoon clr mm':>13s} {'claw clr mm':>12s}"]
    sp = ~planner.is_claw
    Q = np.asarray(Q)
    for ph in dict.fromkeys(phases[:len(Q)]):
        idx = [k for k in range(len(Q)) if phases[k] == ph]
        tips, cs, cc = [], [], []
        for k in idx:
            tip, R = ik.fk(Q[k])
            pts = tip + planner.under @ R.T
            clr = pts[:, 2] - planner.bowl.floor(pts[:, :2])
            tips.append(tip[2]); cs.append(clr[sp].min()); cc.append(clr[~sp].min())
        lines.append(f"{ph:9s} {len(idx):4d} {float(np.sum(np.asarray(dts)[idx])):6.1f} "
                     f"{min(tips)*1e3:7.1f}..{max(tips)*1e3:6.1f} {min(cs)*1e3:13.1f} {min(cc)*1e3:12.1f}")
    return lines


def probe_plan(planner, ik, entry, P, extra=.015, speed=.005, floor_press=None, slow_above=.015):
    """Touch-off probe at `speed`, tried with `extra` = 15, 12, 9, 6, 3, 0 mm (up to the given extra).
    pile (floor_press None): the planned approach + insert, the insert extended `extra` deeper along the same line, cut
      after the insert.
    floor (floor_press = the scrape's press): the scrape itself planned with the spoon `press + extra` into the floor (its
      insert end is held up by the claw margin; the dish only reaches the floor once the drag pitches it), cut two
      waypoints after the dish first reaches that depth. The capped arm stalls on the floor; the camera / lag stop it.
    Returns (wps, phases, dts, Q, extra_used) or None."""
    from dataclasses import replace
    from types import SimpleNamespace
    from .controller import Planner, plan_and_solve
    for ex in [e for e in (.015, .012, .009, .006, .003, 0.) if e <= extra + 1e-9]:   # 0: the planned insert itself (margin-bound)
        cfg = dict(planner.cfg, insert_speed=speed)
        if floor_press is not None:
            cfg['wall_margin'] = -(floor_press + ex)
        pl = Planner(SimpleNamespace(bowl=planner.bowl, spoon=planner.spoon, cfg=dict(planner.scene.cfg, scoop=cfg)),
                     floor_follow=planner.floor_follow)
        if floor_press is None:
            Pp = replace(P, insert_depth=P.insert_depth + ex)
        else:
            z_I = pl.clamp_z(entry.p, -1., entry.u, -np.deg2rad(P.alpha_deg)) + 1e-5
            Pp = replace(P, insert_depth=entry.surface_z - z_I)
        if pl.insert_length(entry, Pp) is None:
            continue
        wps, phases, dts, info, Q, ok, pe, ae = plan_and_solve(pl, ik, entry, Pp)
        k = max(i for i, ph in enumerate(phases) if ph == 'insert') + 1
        if floor_press is not None:
            sp = ~pl.is_claw
            for i in range(k, len(wps)):
                tip, a, n = wps[i]
                w = (tip + pl.under @ np.column_stack([a, np.cross(n, a), n]).T)[sp]
                if np.min(w[:, 2] - pl.bowl.floor(w[:, :2])) < -(floor_press + ex) + 5e-4 or phases[i] != 'drag':
                    k = min(i + 3, len(wps))
                    break
        if len(Q) >= k:
            dts = np.asarray(dts, float)[:k].copy()
            for i in range(1, k):            # slow (`speed`) from slow_above over the surface down; planner timing above
                if phases[i] != 'approach' or wps[i][0][2] < entry.surface_z + slow_above:
                    dts[i] = max(dts[i], np.linalg.norm(wps[i][0] - wps[i-1][0])/speed)
            return wps[:k], phases[:k], dts, np.asarray(Q[:k]), ex
    return None


def retreat_up(env, ik, q, jaw, rise=.04, speed=.01):
    """From joints q straight up by `rise` keeping the spoon orientation, at `speed` (after a touch-off probe: never back
    along the probe path, which runs below the floor / surface). Returns the reached joints."""
    tip, R = ik.fk(np.asarray(q)[:5])
    q_up, pe, ae = ik.solve(tip + [0, 0, rise], R[:, 0], R[:, 2], np.asarray(q)[:5])
    if pe > .003 or ae > 3:
        raise ValueError(f'No IK solution {rise*100:.0f} cm straight above the probe stop')
    path = np.array([q[:5] + f*(q_up - q[:5]) for f in np.linspace(0, 1, 11)])
    follow(env, path, np.r_[0., np.full(10, rise/10/speed)], jaw)
    return q_up


def model_floor_clearance(planner, ik, q):
    """Lowest spoon (not claw) point above the modelled bowl at joints q (m)."""
    tip, R = ik.fk(np.asarray(q)[:5])
    pts = (tip + planner.under @ R.T)[~planner.is_claw]
    return float(np.min(pts[:, 2] - planner.bowl.floor(pts[:, :2])))
