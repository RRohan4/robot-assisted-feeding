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


def follow(env, Q, dts, jaw, log=None, phases=None, ladder=None, feedback=None):
    """Follow arm waypoints Q[k] reached dts[k] after Q[k-1] (the sim's timing). The clock slows while the arm
    lags its command and a long stall raises, like ReKepSO101Env.execute_path. Dry run: jumps to the end.

    Depth feedback ("too deep -> come up a little"): `ladder` holds the same scoop at increasing heights
    (height_ladder). While the phase is in feedback['phases'] and the signal (feedback['signal']: 'load' =
    largest |Present_Load| of the lift/elbow/wrist-flex servos, or 'lag' = degrees behind the command) stays
    above feedback['threshold'] for feedback['steps'] control steps, the path moves up one rung, blended over
    feedback['blend_s'], then waits feedback['settle_s'] before judging again; it never comes back down. Returns the number of rungs climbed."""
    Q, T = np.asarray(Q, float), np.cumsum(np.r_[0., np.asarray(dts, float)[1:]])
    if not env.execute:
        env.q = np.r_[Q[-1], jaw]
        env.sim_time += float(T[-1])
        return 0
    import time
    ladder = ladder if ladder is not None and feedback else [Q]
    fb = feedback or {}
    bus = env.robot.reader.robot.bus
    step = env.config['step_seconds']
    t, rate, last, stalled, lag = 0., 1., time.monotonic(), 0., 0.
    level, level_f, over, climbed_at = 0, 0., 0, -1e9
    while t < T[-1]:
        now = time.monotonic()
        dt = now - last
        t, stalled = t + rate*dt, (stalled + dt if rate == 0 else 0.)
        last = now
        if stalled > env.config['stall_seconds']:
            raise ValueError(f'Arm stalled during the scoop: {np.rad2deg(lag):.1f} deg behind its command')
        level_f = min(level, level_f + dt/max(fb.get('blend_s', .3), 1e-3))
        lo = int(min(np.floor(level_f), len(ladder)-1))
        hi, w = min(lo+1, len(ladder)-1), level_f - lo
        arm = [(1-w)*np.interp(t, T, ladder[lo][:, j]) + w*np.interp(t, T, ladder[hi][:, j]) for j in range(5)]
        target = np.r_[arm, jaw]
        rate, lag = env._command_lagging(target)
        k = int(min(np.searchsorted(T, t), len(T)-1))
        phase = phases[k] if phases else ''
        load = None
        try:
            raw = bus.sync_read('Present_Load', list(LOAD_JOINTS), normalize=False, num_retry=1)
            load = [int(raw[n]) for n in LOAD_JOINTS]
        except Exception:
            pass
        if fb and phase in fb.get('phases', ('insert', 'drag')):
            signal = np.rad2deg(lag) if fb.get('signal', 'load') == 'lag' else (max(map(abs, load)) if load else 0.)
            # judge only once the last raise has been carried out and had settle_s to take effect
            settled = now - climbed_at > fb.get('blend_s', .3) + fb.get('settle_s', .2)
            over = over + 1 if settled and signal > fb['threshold'] else 0
            if over >= fb.get('steps', 3) and level < len(ladder)-1:
                level, over, climbed_at = level + 1, 0, now
        if log is not None:
            log.append(dict(t=round(t, 3), phase=phase, cmd=target[:5].round(4).tolist(),
                            lag_deg=round(float(np.rad2deg(lag)), 2), load=load, level=level))
        env.robot.wait(step)
    env.robot.command_joints(np.r_[ladder[level][-1], jaw], max_delta_rad=.1)
    return level
