"""One scoop trial: perceive -> select entry -> waypoints -> IK -> execute -> hold -> score.

Phases (v1 design):
  approach  spoon tip hovers `hover` above the bean surface, tilted alpha below horizontal along u
            (IK only; the arm is placed there, free-air motion is not simulated)
  insert    one diagonal, tip-first motion along the spoon axis to insert_depth below the surface
  drag      spoon-bowl centre at constant height along u for sweep_len, pitching up (about that centre)
            by pitch_timing * final_pitch; the bowl-wall clamp raises the spoon near the far wall
  lift      finish the pitch, rise to inspect_above_rim above the rim, hold `hold` s
Score (the bowl-scale reading): grams of beans above the rim after the hold, minus spill_weight * grams on the
table; 0 if aborted. Abort on spoon-bowl contact above abort_bowl_force during insert/drag (the sim's "load spike near z_inner"),
or any arm-bowl contact above abort_arm_force
or if IK / entry selection fails.
"""
import json
import time
from dataclasses import asdict, dataclass

import mujoco
import numpy as np
from scipy.spatial import cKDTree

from .perception import bean_depth_map, observe, select_entry
from .solver import SpoonIK


@dataclass
class ScoopParams:
    alpha_deg: float = 45.        # entry tilt of the spoon axis below horizontal
    insert_depth: float = .017    # m below the bean surface
    sweep_len: float = .07        # m of flat drag
    pitch_timing: float = .3      # fraction of final_pitch done during the drag
    final_pitch_deg: float = 60.  # total pitch-up from the entry orientation

    @classmethod
    def from_vector(cls, x):
        return cls(*map(float, x))

    def vector(self):
        return [self.alpha_deg, self.insert_depth, self.sweep_len, self.pitch_timing, self.final_pitch_deg]


def spoon_axes(u2, elev):
    u = np.r_[u2, 0.]
    z = np.array([0, 0, 1.])
    a = np.cos(elev)*u + np.sin(elev)*z           # handle -> tip
    n = -np.sin(elev)*u + np.cos(elev)*z          # concave side
    return a, n, np.cross(n, a)


class Planner:
    def __init__(self, scene):
        self.scene, self.bowl, self.spoon = scene, scene.bowl, scene.spoon
        self.cfg = scene.cfg['scoop']
        spoon_pts, claw_pts = self.spoon.underside_points(), self.spoon.extra_points
        self.under = np.vstack([spoon_pts, claw_pts]) - self.spoon.tip   # relative to the tip, spoon frame
        # the claw gets a larger margin: the shoulder servo saturates near full reach and the arm sags ~1 cm
        self.is_claw = np.r_[np.zeros(len(spoon_pts), bool), np.ones(len(claw_pts), bool)]

    def world_points(self, tip, u2, elev):
        a, n, v = spoon_axes(u2, elev)
        return tip + self.under @ np.column_stack([a, v, n]).T

    def clamp_z(self, xy, z, u2, elev, lift=False):
        """Raise the tip until every spoon point is wall_margin and every claw point claw_margin (lift:
        claw_margin_lift) above the bowl (rim, table)."""
        pts = self.world_points(np.r_[xy, 0.], u2, elev)
        margin = np.where(self.is_claw, self.cfg['claw_margin_lift' if lift else 'claw_margin'], self.cfg['wall_margin'])
        need = self.bowl.floor(pts[:, :2]) + margin - pts[:, 2]
        return max(z, float(need.max()))

    def plan(self, entry, P, approach=.03):
        c, s = self.cfg, self.cfg['waypoint_step']
        alpha, fp = np.deg2rad(P.alpha_deg), np.deg2rad(P.final_pitch_deg)
        u2, p = entry.u, entry.p
        e0 = -alpha
        a0, n0, _ = spoon_axes(u2, e0)
        z_ins = entry.surface_z - P.insert_depth
        I = np.r_[p, z_ins]
        clearance_raise = self.clamp_z(p, z_ins, u2, e0) - z_ins
        L = self.insert_length(entry, P)
        H = I - L*a0
        wps, phases, dts = [], [], []

        def add(tip, elev, phase, dt):
            a, n, _ = spoon_axes(u2, elev)
            wps.append((tip, a, n))
            phases.append(phase)
            dts.append(dt)
        # approach: the arm starts `approach` above the hover pose and descends to it (free air)
        for dz in np.arange(approach, 0, -s):
            add(H + [0, 0, dz], e0, 'approach', s/(2.5*c['insert_speed']))
        # insert: fast in air, slow from 1 cm above the surface
        for t in np.linspace(0, L, max(int(L/s), 2)):
            tip = H + t*a0
            speed = c['insert_speed'] if tip[2] < entry.surface_z + .01 else 2.5*c['insert_speed']
            add(tip, e0, 'insert', s/speed)
        # drag: the spoon-bowl centre (not the tip) moves flat along u while the spoon pitches up about it,
        # so the dish stays in the beans and the tip rises; pitching about the tip would swing the dish down
        d_ref = self.spoon.bowl_center - self.spoon.tip            # spoon frame, tip -> bowl centre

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
            add(np.r_[tip[:2], self.clamp_z(tip[:2], tip[2], u2, elev)], elev, 'drag', dt)
        # lift A: finish the pitch about the bowl centre while it rises 1.5 cm
        ref1 = ref0 + np.r_[P.sweep_len*u2, 0.]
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
        return wps, phases, np.array(dts), dict(hover=H.tolist(), insert_end=I.tolist(),
                                                 insert_clearance_raise=float(clearance_raise))

    def insert_length(self, entry, P):
        """Longest straight insertion (tip starting at most `hover` above the surface, at least 1 cm) whose
        whole path clears the bowl without raising the tip; None if even the shortest does not."""
        alpha = np.deg2rad(P.alpha_deg)
        a0, _, _ = spoon_axes(entry.u, -alpha)
        I = np.r_[entry.p, entry.surface_z - P.insert_depth]
        L_min = (P.insert_depth + .01)/np.sin(alpha)
        L_max = (P.insert_depth + self.cfg['hover'])/np.sin(alpha)
        for L in np.linspace(L_max, L_min, 6):
            if all(self.clamp_z(tip[:2], tip[2], entry.u, -alpha) <= tip[2] + 1e-4
                   for tip in (I - t*a0 for t in np.linspace(0, L, max(int(L/self.cfg['waypoint_step']), 2)))) and \
                    all(self.clamp_z(H[:2], H[2], entry.u, -alpha) <= H[2] + 1e-4      # approach from above
                        for H in (I - L*a0 + [0, 0, dz] for dz in (.01, .02, .03))):
                return float(L)
        return None

    def insertion_feasible(self, P):
        """Entry check used inside select_entry: the straight insertion clears the bowl unraised."""
        return lambda entry: self.insert_length(entry, P) is not None


def plan_and_solve(planner, ik, entry, P):
    """Plan + IK with two fallbacks for the 5-DoF reach limits:
    - approach height 3 -> 1.5 -> 0 cm: high above a full bowl, a steeply pitched spoon needs more wrist_flex
      than the joint has; the hover pose itself is already in free air above the beans
    - a lift that runs out of reach is cut at the last reachable waypoint if the tip is >= 5 cm above the rim
      (scoring needs beans 2 cm above the rim)
    Returns wps, phases, dts, info, Q, ok, worst_pos_err, worst_axis_err."""
    cfg = planner.cfg
    for approach in (.03, .015, 0.):
        wps, phases, dts, info = planner.plan(entry, P, approach)
        q0 = _initial_guess(ik, *wps[0], entry.u)
        Q, ok, pe, ae = ik.solve_path(wps, q0, cfg['ik_pos_tol'], cfg['ik_axis_tol_deg'])
        if ok or phases[len(Q)-1] != 'approach':
            break
    info = dict(info, approach_height=approach)
    if not ok and phases[len(Q)-1] == 'lift' and len(Q) > 1:
        rim = planner.bowl.center[2]
        tip_z = ik.fk(Q[-2])[0][2]
        if tip_z > rim + .05:
            n = len(Q)-1
            wps, phases, dts, Q, ok = wps[:n], phases[:n], dts[:n], Q[:n], True
            info['lift_cut_above_rim'] = float(tip_z - rim)
    return wps, phases, dts, info, Q, ok, pe, ae


def _initial_guess(ik, tip, axis, normal, u2):
    pan = np.arctan2(u2[1], u2[0])
    best = None
    for guess in ([pan, 0., 0., 1.2, 0.], [pan, -.5, .5, 1.2, 0.], [pan, .3, -.3, 1.4, 0.], [pan, -.8, 1., .8, 0.]):
        q, pe, ae = ik.solve(tip, axis, normal, np.array(guess))
        if best is None or pe + ae*1e-3 < best[1] + best[2]*1e-3:
            best = (q, pe, ae)
    return best[0]


def active_beans(scene, ik, Q, radius):
    """Beans that can matter for this trial: within `radius` of the spoon/claw anywhere along the planned path
    (Q, every waypoint), plus anything resting on top of those (so nothing is left floating when the beans
    under it move). Everything else is frozen by ScoopScene.reduced()."""
    sp = scene.spoon
    local = np.vstack([sp.underside_points(), sp.extra_points, sp.tip])
    pts = []
    for q in Q:
        tip, R = ik.fk(np.asarray(q)[:5])
        pts.append(tip - R @ sp.tip + local @ R.T)
    beans = scene.bean_positions()
    near = cKDTree(np.vstack(pts)).query(beans, distance_upper_bound=radius)[0] < np.inf
    xy = cKDTree(beans[:, :2])
    for _ in range(20):                          # grow upwards: beans stacked on an active bean
        grow = near.copy()
        for i in np.flatnonzero(near):
            for j in xy.query_ball_point(beans[i, :2], .009):
                if not near[j] and beans[j, 2] > beans[i, 2] + .003:
                    grow[j] = True
        if grow.sum() == near.sum():
            break
        near = grow
    return near


def run_trial(scene, P, seed=0, ik=None, renderer=None, video=None, entry_offset=(0., 0.), log_path=None,
              entry_override=None, plan=None):
    t_wall = time.time()
    m, d, cfg = scene.model, scene.data, scene.cfg['scoop']
    rng = np.random.default_rng(seed)
    scene.reset()
    ik = ik or SpoonIK(scene.spoon, scene.cfg['closed_jaw'])
    planner = Planner(scene)
    out = dict(params=asdict(P), seed=seed, scene_seed=scene.seed, aborted=False, reason='', grams=0., spill_g=0.,
               reward=0.)

    points = observe(scene, rng)
    dmap = bean_depth_map(points, scene.bowl)
    out['bean_depth_max'] = float(np.nanmax(dmap.depth))
    entry = entry_override or select_entry(dmap, scene.bowl, scene.spoon.s['width'], P.insert_depth, P.sweep_len,
                                           cfg, feasible=planner.insertion_feasible(P),
                                           offset=np.asarray(entry_offset, float))
    if entry is None:
        out.update(aborted=True, reason='no_valid_entry')
        return _finish(out, t_wall, log_path)
    out.update(entry_p=entry.p.tolist(), entry_u=entry.u.tolist(), entry_score=entry.score,
               entry_surface_z=entry.surface_z, n_valid_entries=entry.n_valid)
    # plan: a ready (wps, phases, dts, info, Q, ok, pe, ae), e.g. the hardware pipeline's own plan
    wps, phases, dts, info, Q, ok, pe, ae = plan or plan_and_solve(planner, ik, entry, P)
    out.update(info)
    out.update(ik_worst_pos_err=pe, ik_worst_axis_err_deg=ae)
    if not ok:
        out.update(aborted=True, reason=f'ik_failed_at_{phases[len(Q)-1]}')
        return _finish(out, t_wall, log_path)

    # Reduced physics (cfg active_radius > 0): beans are free only while they can matter. Videos are still
    # rendered with the full scene (its state synced from the reduced one each frame).
    #   stage 'air'   settle + approach, spoon above the pile: every bean frozen (they start at rest)
    #   stage 'pile'  insert, drag, lift until the spoon clears the pile: beans within active_radius of the
    #                 planned spoon/claw path (plus beans resting on those) are free
    #   stage 'spoon' rest of the lift + hold: beans in or near the spoon, airborne or still moving are free
    radius = cfg.get('active_radius', 0.)
    full = scene
    stage = None
    if radius > 0:
        path_active = active_beans(full, ik, Q, radius)
        z_top = float(full.bean_positions()[:, 2].max())
        dish = scene.spoon.underside_points()[:48]
        scene = full.reduced(np.zeros(full.n_beans, bool))
        m, d = scene.model, scene.data
        stage = 'air'
        out['n_free_beans'] = int(path_active.sum())
    # place the arm at the hover pose (approach is free-air) and let the servos settle
    scene.set_arm(Q[0])
    frames, next_frame = [], 0.

    def step(n, target_from, target_to):
        nonlocal next_frame
        for i in range(n):
            q = target_from + (target_to-target_from)*(i+1)/n
            d.ctrl[scene.act[:5]] = q
            mujoco.mj_step(m, d)
            if video is not None and d.time >= next_frame:
                if scene is not full:
                    _sync_full(full, scene)
                renderer.update_scene(full.data, camera='side_cam')
                frames.append(renderer.render().copy())
                next_frame += 1/30
    ts = m.opt.timestep
    step(int(.3/ts), Q[0], Q[0])
    log = dict(t=[], phase=[], tip=[], q=[], ctrl=[], load=[], f_beans=[], f_bowl=[])
    contact_z = None
    for k in range(1, len(Q)):
        if stage == 'air' and phases[k] != 'approach':
            scene = full.reduced(path_active, state=scene)
            m, d = scene.model, scene.data
            stage = 'pile'
        elif stage == 'pile' and phases[k] == 'lift':
            p, R = scene.spoon_pose()
            if (p + dish @ R.T)[:, 2].min() > z_top + .01:
                pos = scene.bean_positions()
                near = cKDTree(p + np.vstack([dish, scene.spoon.tip]) @ R.T).query(pos)[0] < .02
                keep = near | (pos[:, 2] > z_top + .003) | (scene.bean_speeds() > .05)
                scene = full.reduced(keep, state=scene)
                m, d = scene.model, scene.data
                stage = 'spoon'
                out['n_free_beans_lift'] = int(keep.sum())
        step(max(int(round(dts[k]/ts)), 1), Q[k-1], Q[k])
        f_beans, f_bowl, f_arm_bowl = scene.contact_forces()
        tip, R = scene.spoon_pose()
        tip = tip + R @ scene.spoon.tip
        log['t'].append(float(d.time))
        log['phase'].append(phases[k])
        log['tip'].append(tip.round(5).tolist())
        log['q'].append(d.qpos[scene.arm_qadr[:5]].round(5).tolist())
        log['ctrl'].append(Q[k].round(5).tolist())
        log['load'].append(d.actuator_force[scene.act[:5]].round(4).tolist())
        log['f_beans'].append(round(f_beans, 4))
        log['f_bowl'].append(round(f_bowl + f_arm_bowl, 4))
        if contact_z is None and phases[k] == 'insert' and f_beans > .2:
            contact_z = float(tip[2])
        out['max_spoon_bowl_force'] = max(out.get('max_spoon_bowl_force', 0.), f_bowl)
        out['max_arm_bowl_force'] = max(out.get('max_arm_bowl_force', 0.), f_arm_bowl)
        if phases[k] in ('approach', 'insert', 'drag') and f_bowl > cfg['abort_bowl_force']:
            out.update(aborted=True, reason=f'spoon_hit_bowl_{phases[k]}', abort_force=f_bowl)
            break
        if f_arm_bowl > cfg['abort_arm_force']:
            out.update(aborted=True, reason=f'arm_hit_bowl_{phases[k]}', abort_force=f_arm_bowl)
            break
    out['surface_contact_err'] = None if contact_z is None else contact_z - entry.surface_z
    out['tracking_err_max'] = float(np.max(np.linalg.norm(np.array(log['tip'])-np.array([w[0] for w in wps[1:len(log['tip'])+1]]), axis=1))) if log['tip'] else None
    if not out['aborted']:
        step(int(cfg['hold']/ts), Q[-1], Q[-1])
        out.update(_score(scene))
        out['reward'] = out['grams'] - cfg['spill_weight']*out['spill_g']
    out['log'] = log
    if video is not None:
        _write_video(video, frames)
    return _finish(out, t_wall, log_path)


def _sync_full(full, scene):
    """Copy the arm and every bean pose of a reduced scene into the full scene (for rendering)."""
    fd, d = full.data, scene.data
    fd.qpos[full.arm_qadr] = d.qpos[scene.arm_qadr]
    a = full.bean_qadr[:, None] + np.arange(7)
    fd.qpos[a] = np.hstack([d.xpos[scene.bean_bodies], d.xquat[scene.bean_bodies]])
    mujoco.mj_kinematics(full.model, fd)


def _score(scene):
    p = scene.bean_positions()
    b = scene.bowl
    rho = np.hypot(p[:, 0]-b.center[0], p[:, 1]-b.center[1])
    lifted = p[:, 2] > b.center[2] + .02
    on_table = (rho > b.rim_radius + b.wall + .003) & (p[:, 2] < b.center[2] - b.height + .03)
    return dict(grams=float(scene.bean_mass[lifted].sum()*1000), n_lifted=int(lifted.sum()),
                spill_g=float(scene.bean_mass[on_table].sum()*1000), n_spilled=int(on_table.sum()))


def _finish(out, t_wall, log_path):
    out['wall_s'] = round(time.time()-t_wall, 2)
    if log_path is not None:
        with open(log_path, 'a') as f:
            f.write(json.dumps(out) + '\n')
    return out


def _write_video(path, frames):
    import cv2
    if not frames:
        return
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 30, (w, h))
    for f in frames:
        vw.write(f[:, :, ::-1])
    vw.release()
