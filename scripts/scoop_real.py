#!/usr/bin/env python3
"""One (or several) real scoops with the tuned classical pipeline: observe -> locate bowl -> bean depth map ->
entry -> plan + IK (same code as the simulation) -> execute -> hold -> dump back -> return.

  .venv/bin/python scripts/scoop_real.py --sim                # no hardware: synthetic camera + virtual arm
  .venv/bin/python scripts/scoop_real.py                      # real camera + arm connected, nothing moves
  .venv/bin/python scripts/scoop_real.py --execute --mount    # real run; --mount clamps the spoon first

Start with the arm folded at rest WITHOUT the spoon (it cannot unfold with the spoon on), or already holding
the spoon at the halfway pose from an earlier run. q / Esc in the preview window stops and holds.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from feeding.paths import CALIBRATION_DIR  # noqa: E402
from feeding.rekep.environment import ReKepSO101Env  # noqa: E402
from feeding.scoop import real  # noqa: E402
from feeding.scoop.bowl import Bowl  # noqa: E402
from feeding.scoop.controller import Planner, ScoopParams, _initial_guess, plan_and_solve, run_trial, spoon_axes  # noqa: E402
from feeding.scoop.perception import select_entry  # noqa: E402
from feeding.scoop.scene import ScoopScene, load_config  # noqa: E402
from feeding.scoop.solver import SpoonIK  # noqa: E402


def sim_observation(scene, q_obs, K, T_real):
    """Synthetic RGB-D of the sim scene from (about) where the real camera is, arm at the observe pose."""
    import mujoco
    m, d = scene.model, scene.data
    scene.set_arm(q_obs)
    H, W = 480, 640
    m.vis.global_.fovy = np.degrees(2*np.arctan(H/2/K[1, 1]))
    m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, W), max(m.vis.global_.offheight, H)
    cam = mujoco.MjvCamera()
    axis, pos = T_real[:3, 2], T_real[:3, 3]
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = .6
    cam.lookat[:] = pos + .6*axis
    cam.azimuth, cam.elevation = np.degrees(np.arctan2(axis[1], axis[0])), np.degrees(np.arcsin(axis[2]))
    r = mujoco.Renderer(m, H, W)
    r.update_scene(d, camera=cam)
    rgb = r.render().copy()
    r.enable_depth_rendering()
    depth = r.render().copy()
    r.disable_depth_rendering()
    gl = r.scene.camera
    p = (np.array(gl[0].pos) + np.array(gl[1].pos))/2
    fwd, up = np.array(gl[0].forward), np.array(gl[0].up)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([np.cross(fwd, up), -up, fwd])
    T[:3, 3] = p
    f = H/2/np.tan(np.radians(m.vis.global_.fovy)/2)
    depth[depth > 3] = 0
    depth = depth + np.random.default_rng(0).normal(0, .0015, depth.shape)*(depth > 0)
    return dict(rgb=rgb, depth=depth, intrinsics=np.array([[f, 0, W/2], [0, f, H/2], [0, 0, 1.]]), T_base_camera=T)


def save_debug(out, obs, bowl, fit, dmap, entry, P):
    K, T = obs['intrinsics'], obs['T_base_camera']
    img = cv2.cvtColor(obs['rgb'], cv2.COLOR_RGB2BGR)

    def px(pts):
        pc = (np.atleast_2d(pts) - T[:3, 3]) @ T[:3, :3]
        return (pc[:, :2]/pc[:, 2:]*[K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]).astype(int)
    phi = np.linspace(0, 2*np.pi, 90)
    ring = bowl.center + bowl.rim_radius*np.column_stack([np.cos(phi), np.sin(phi), 0*phi])
    cv2.polylines(img, [px(ring)], True, (0, 255, 0) if fit['ok'] else (0, 0, 255), 2)
    if entry is not None:
        a = np.r_[entry.p, entry.surface_z]
        b = a + np.r_[P.sweep_len*entry.u, 0]
        cv2.arrowedLine(img, tuple(px(a)[0]), tuple(px(b)[0]), (255, 255, 0), 2, tipLength=.3)
    cv2.imwrite(str(out/'view.jpg'), img)
    dep = np.nan_to_num(dmap.depth)
    vis = cv2.applyColorMap(np.uint8(np.clip(dep/.05, 0, 1)*255), cv2.COLORMAP_VIRIDIS)
    vis = cv2.resize(vis.transpose(1, 0, 2)[::-1], None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(out/'bean_depth.png'), vis)   # x to the right, y up; 0-5 cm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--sim', action='store_true', help='no hardware: synthetic camera, virtual arm, sim physics check')
    ap.add_argument('--sim-seed', type=int, default=0, help='--sim: which settled bean pile')
    ap.add_argument('--config', default=str(ROOT/'config/scoop_real.json'))
    ap.add_argument('--preset', default='plastic_spoon')
    ap.add_argument('--params', default=None, help='alpha_deg,insert_depth,sweep_len,pitch_timing,final_pitch_deg')
    ap.add_argument('--bowl-xy', default=None, help='nominal bowl centre x,y in the base frame (m)')
    ap.add_argument('--no-rim-fit', action='store_true', help='trust --bowl-xy instead of fitting the rim')
    ap.add_argument('--scoops', type=int, default=1)
    ap.add_argument('--mount', action='store_true', help='open the jaw at halfway, wait for the spoon sleeve, close on it')
    ap.add_argument('--fold', action='store_true', help='at the end: release the spoon and fold to rest')
    ap.add_argument('--weigh', action='store_true', help='ask for the scale reading before the scoop and at the hold')
    ap.add_argument('--no-dump', action='store_true')
    ap.add_argument('--check-center', action='store_true', help='hold the spoon tip 3 cm above the fitted bowl centre and '
                    'save a picture (center_check.jpg) with the target marked; no scoop')
    ap.add_argument('--check-spoon', action='store_true', help='hold the spoon level in front of the camera and save '
                    'a picture with the modelled spoon drawn on it (spoon_check.jpg); no scoop')
    ap.add_argument('--yes', action='store_true', help='do not ask before moving into the bowl')
    a = ap.parse_args()

    rc = json.loads(Path(a.config).read_text())
    P = ScoopParams.from_vector([float(v) for v in a.params.split(',')] if a.params else rc['presets'][a.preset])
    guess = np.array([float(v) for v in a.bowl_xy.split(',')] if a.bowl_xy else rc['bowl_xy_nominal'])
    cfg = load_config()
    cfg['spoon'].update(rc['spoon'])
    if rc.get('fingertip_to_dish_center'):       # the one measurement that matters most: sets the neck length
        cfg['spoon']['neck'] = rc['fingertip_to_dish_center'] - cfg['spoon']['length']/2
    cfg['bowl_center_xy'] = guess.tolist()
    cfg['scoop'].update(rc.get('scoop_overrides', {}))
    prof = json.loads((ROOT/cfg['bowl_profile']).read_text())
    r_in, r_out, height = prof['rim_inner_diameter_m']/2, prof['rim_outer_diameter_m']/2, prof['height_m']

    env = ReKepSO101Env(yaml.safe_load((ROOT/'src/feeding/rekep/configs/config.yaml').read_text())['env'],
                        execute=a.execute, hardware=not a.sim)
    out_root = ROOT/rc['output_root']/time.strftime('%Y-%m-%d')
    sim_scene = None
    if a.sim:
        table_z = cfg['table_top_z']
        sim_scene = ScoopScene(dict(cfg, scoop=dict(cfg['scoop'], active_radius=.04)), seed=a.sim_seed, n_beans=1050)
    else:
        plane = json.loads((CALIBRATION_DIR/'table_plane.json').read_text())
        n, d = plane['normal'], plane['offset']
        table_z = float(-(d + n[0]*guess[0] + n[1]*guess[1])/n[2])
        cfg['table_top_z'] = table_z
    # geometry-only scene (1 bean): gives the spoon, its claw points and the planner
    geo_cfg = json.loads(json.dumps(cfg))
    geo_cfg['beans']['settle_seconds'] = .01
    geo = ScoopScene(geo_cfg, seed=0, n_beans=1, cache_dir=ROOT/'outputs/scoop_sim/placement_cache')

    try:
        # Only a folded arm is unfolded (to the halfway pose, in front). Anywhere else, e.g. still out at the side
        # after a run that found no plan, it goes straight to the observe pose from where it is.
        env.reset(unfold=False)
        if a.execute and env.at_rest(tolerance_deg=env.config['near_rest_deg']):
            env.reset(unfold=True)
        jaw = float(env.get_command_jaw())
        if a.mount and a.execute:
            env.open_gripper()
            input('Slide the spoon sleeve onto the fixed jaw from the front (dish facing the moving jaw) until it stops '
                  'hard on the jaw tip, fit the zip tie, then press Enter to close the jaw onto the pad: ')
            jaw = real.clamp_spoon(env, torque_limit=rc.get('clamp_torque_limit', 600))
        elif a.execute:                           # enabling torque latched the jaw where it is: squeeze again
            jaw = real.clamp_spoon(env, torque_limit=rc.get('clamp_torque_limit', 600))
        jaw_model = float(np.clip(jaw, *env.kinematics.joint_limits_rad[-1]))   # for FK / collision checks
        ik = SpoonIK(geo.spoon, jaw_model)
        ik.bounds = env.kinematics.joint_limits_rad[:5]
        tc = rc.get('tip_correction', {})
        ik.correction = (tc.get('radial', 0.), tc.get('down', 0.))
        limits = env.kinematics.joint_limits_rad
        model_clear = lambda q: float(np.min(env.kinematics.clearances(np.r_[q, jaw_model])))
        home = np.asarray(env.reset_joints[:5], float)
        q_obs = home.copy()
        cam_y = float(np.array(env.T_base_camera)[1, 3])
        for sign in (1., -1.):                    # pan to the side away from the camera
            q_obs[0] = np.clip(sign*abs(rc['observe_pan']), limits[0, 0]+.05, limits[0, 1]-.05)
            if ik.fk(q_obs)[0][1]*cam_y < 0:
                break

        if a.check_spoon:
            clear = real.Clearance(Planner(geo), ik)
            target = np.array(rc.get('spoon_check_tip', [.30, 0., .20]))
            for elev in (0., -10., -20., -30., -40.):          # as level as the wrist allows
                ax, nrm, _ = spoon_axes(np.array([1., 0.]), np.deg2rad(elev))
                q, pe, ae = ik.solve(target, ax, nrm, _initial_guess(ik, target, ax, nrm, np.array([1., 0.])))
                if pe < .003 and ae < 2:
                    break
            else:
                raise SystemExit(f'Spoon-check pose not reachable ({pe*1e3:.0f} mm, {ae:.0f} deg off)')
            for p in real.route(clear, env.get_arm_joint_positions(), q, limits, rc['transit_clearance'], model_clear):
                env.execute_path(np.atleast_2d(p), rc.get('travel_speed', env.config['travel_speed']), jaw)
            env.hold(.5)
            q_meas = env.get_arm_joint_positions()
            obs = env.get_cam_obs()
            K, T = obs['intrinsics'], obs['T_base_camera']
            img = cv2.cvtColor(obs['rgb'], cv2.COLOR_RGB2BGR)

            def px(pt):
                pc = (np.asarray(pt) - T[:3, 3]) @ T[:3, :3]
                return tuple(int(v) for v in pc[:2]/pc[2]*[K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]])
            sp = geo.spoon
            tip, R = ik.fk(q_meas)
            org = tip - R @ sp.tip
            ring = [px(org + R @ np.array([sp.xc+sp.a*np.cos(t), sp.b*np.sin(t), 0.])) for t in np.linspace(0, 2*np.pi, 40)]
            cv2.polylines(img, [np.array(ring)], True, (0, 0, 255), 1)
            cv2.line(img, px(org), px(org + R @ np.array([sp.s['neck'], 0, 0.])), (0, 255, 255), 1)
            out_root.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_root/'spoon_check.jpg'), img)
            u, v = px(tip)
            crop = img[max(v-70, 0):max(v-70, 0)+130, max(u-140, 0):max(u-140, 0)+190]
            cv2.imwrite(str(out_root/'spoon_check_zoom.png'), crop.repeat(4, 0).repeat(4, 1))
            np.savez_compressed(out_root/'spoon_check.npz', q=np.r_[q_meas, jaw], **obs)
            print(f'[spoon] saved {(out_root/"spoon_check.jpg").relative_to(ROOT)}: the red ellipse should sit on the dish')
            return
        for n_scoop in range(a.scoops):
            out = out_root/time.strftime('%H%M%S')
            out.mkdir(parents=True, exist_ok=True)
            rec = dict(params=P.vector(), execute=a.execute, sim=a.sim, spoon=cfg['spoon'], table_z=table_z)
            # ---- observe, arm panned out of the camera's view of the bowl
            planner = Planner(geo)
            clear = real.Clearance(planner, ik)
            move = lambda pts: [env.execute_path(np.atleast_2d(p), rc.get('travel_speed', env.config['travel_speed']), jaw) for p in pts]
            move(real.route(clear, env.get_arm_joint_positions(), q_obs, limits, rc['transit_clearance'], model_clear))
            obs = sim_observation(sim_scene, q_obs, np.array(env.intrinsics), np.array(env.T_base_camera)) if a.sim \
                else env.get_cam_obs()
            np.savez_compressed(out/'obs.npz', **obs)
            pts = real.backproject(obs['depth'], obs['intrinsics'], obs['T_base_camera'])
            fit = real.locate_bowl(pts, r_in, r_out, table_z+height, guess, rc)
            print(f"[bowl] rim fit: centre ({fit['center_xy'][0]:.3f}, {fit['center_xy'][1]:.3f}) m, rim z "
                  f"{fit['rim_z']*1e3:.0f} mm (expected {(table_z+height)*1e3:.0f}), {fit['n']} points over "
                  f"{fit['arc_deg']:.0f} deg, rms {fit['rms']*1e3:.1f} mm -> {'ok' if fit['ok'] else 'REJECTED: '+fit['why']}")
            if a.no_rim_fit:
                centre = guess
            elif fit['ok']:
                centre = fit['center_xy']
            else:
                raise SystemExit('Bowl not located. Fix the view / position, or pass --bowl-xy x,y --no-rim-fit')
            # rim height = table seen next to the bowl + scanned bowl height (the rim band itself reads low:
            # it includes the top of the outer wall)
            seen_table = real.table_height(pts, centre, r_out, table_z)
            if seen_table is None:
                print('[bowl] table next to the bowl not visible: using the calibrated table plane')
                seen_table = table_z
            print(f'[bowl] table at the bowl: {seen_table*1e3:.1f} mm seen, {table_z*1e3:.1f} mm from the table plane')
            if abs(seen_table-table_z) > .008:
                print('[bowl] WARNING: seen table is >8 mm from the calibrated plane (using the seen height); '
                      'check the camera calibration if the scoop depth looks wrong')
            rim_z = seen_table + height
            rec['table_seen_z'] = seen_table
            bowl = Bowl(geo.bowl.inner_rh, geo.bowl.wall, height, np.r_[centre, rim_z])
            geo.bowl = bowl
            planner = Planner(geo)
            clear = real.Clearance(planner, ik)
            if a.check_center:
                target = np.r_[bowl.center[:2], bowl.center[2] + .03]
                u2 = bowl.center[:2]/np.linalg.norm(bowl.center[:2])
                ax, nrm, _ = spoon_axes(u2, np.deg2rad(-45.))
                q, pe, ae = ik.solve(target, ax, nrm, _initial_guess(ik, target, ax, nrm, u2))
                if pe > .003 or ae > 3:
                    raise SystemExit(f'Centre-check pose not reachable ({pe*1e3:.0f} mm, {ae:.0f} deg off)')
                move(real.route(clear, env.get_arm_joint_positions(), q, limits, rc['transit_clearance'], model_clear))
                env.hold(1.)
                q_meas = env.get_arm_joint_positions()
                o2 = env.get_cam_obs()
                K, T = o2['intrinsics'], o2['T_base_camera']
                img = cv2.cvtColor(o2['rgb'], cv2.COLOR_RGB2BGR)

                def px(pt):
                    pc = (np.asarray(pt) - T[:3, 3]) @ T[:3, :3]
                    return tuple(int(v) for v in pc[:2]/pc[2]*[K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]])
                cv2.drawMarker(img, px(target), (0, 255, 0), cv2.MARKER_CROSS, 14, 1)       # where the tip was sent
                cv2.circle(img, px(ik.fk(q_meas)[0]), 4, (0, 0, 255), 1)                     # where the model says it is
                cv2.circle(img, px(np.r_[bowl.center[:2], bowl.center[2]]), 3, (255, 0, 0), -1)   # bowl centre at rim height
                cv2.imwrite(str(out_root/'center_check.jpg'), img)
                np.savez_compressed(out_root/'center_check.npz', q=np.r_[q_meas, jaw], target=target, **o2)
                u, v = px(target)
                cv2.imwrite(str(out_root/'center_check_zoom.png'), img[max(v-60, 0):v+60, max(u-80, 0):u+80].repeat(4, 0).repeat(4, 1))
                print(f'[centre] tip sent to {target.round(3)}; model tip from measured joints {ik.fk(q_meas)[0].round(3)}; '
                      f'saved {(out_root/"center_check.jpg").relative_to(ROOT)}')
                return
            dmap, seen = real.bean_depth_map(pts, bowl, obs['T_base_camera'][:2, 3])
            print(f'[beans] camera saw {seen*100:.0f}% of the bowl interior; bean depth max '
                  f'{np.nanmax(dmap.depth)*100:.1f} cm, median {np.nanmedian(dmap.depth)*100:.1f} cm')
            if seen < rc['min_observed_fraction']:
                raise SystemExit('Too little of the bowl interior is visible: raise / tilt the camera and recalibrate')
            # ---- entry + plan + IK (the simulation's code)
            # baseline: the spoon TIP's drag is centred on the bowl centre (as close to that as an insertion that
            # clears the near rim allows)
            insertable = planner.insertion_feasible(P)
            for tol in (.01, .02, .03, .045):
                def feasible(e, tol=tol):
                    mid = e.p + P.sweep_len/2*e.u
                    return np.hypot(*(mid - bowl.center[:2])) < tol and insertable(e)
                entry = select_entry(dmap, bowl, geo.spoon.s['width'], P.insert_depth, P.sweep_len, cfg['scoop'],
                                     feasible=feasible)
                if entry is not None:
                    print(f'[plan] tip drag centred within {tol*100:.0f} cm of the bowl centre')
                    break
            save_debug(out, obs, bowl, fit, dmap, entry, P)
            rec.update(bowl_fit={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fit.items()},
                       observed_fraction=seen, bean_depth_max=float(np.nanmax(dmap.depth)))
            if entry is None:
                (out/'trial.json').write_text(json.dumps(dict(rec, aborted='no_valid_entry'), indent=1))
                raise SystemExit('No valid entry: beans too shallow for this insert depth, or no clear insertion')
            wps, phases, dts, info, Q, ok, pe, ae = plan_and_solve(planner, ik, entry, P)
            if len(Q) > 1:                        # never ask a joint to move faster than the servos can follow
                dq = np.abs(np.diff(Q, axis=0)).max(1)
                dts[1:len(Q)] = np.maximum(dts[1:len(Q)], dq/rc.get('max_joint_speed', .5))
            print(f"[plan] entry ({entry.p[0]:.3f}, {entry.p[1]:.3f}), surface {entry.surface_z*1e3:.0f} mm, score "
                  f"{entry.score*1e6:.0f}, {entry.n_valid} valid entries; IK worst {pe*1e3:.1f} mm / {ae:.1f} deg; "
                  f"{len(Q)} waypoints, {np.sum(dts[1:len(Q)]):.1f} s; approach height {info['approach_height']*100:.1f} cm")
            rec.update(entry_p=entry.p.tolist(), entry_u=entry.u.tolist(), entry_surface_z=entry.surface_z,
                       entry_score=entry.score, plan=info, ik_worst_pos=pe, ik_worst_axis_deg=ae)
            if not ok:
                (out/'trial.json').write_text(json.dumps(dict(rec, aborted=f'ik_failed_at_{phases[len(Q)-1]}'), indent=1))
                raise SystemExit(f'IK failed in the {phases[len(Q)-1]} phase: move the bowl closer to x = 0.40 m')
            worst = min(clear(q) for q in Q)
            to_start = real.route(clear, q_obs, Q[0], limits, rc['transit_clearance'], model_clear)
            back = real.route(clear, Q[-1], q_obs, limits, rc['transit_clearance'], model_clear)   # wait at the side
            print(f'[plan] lowest spoon/claw clearance over the bowl along the scoop: {worst*1e3:.0f} mm; '
                  f'transit in via {len(to_start)-1} extra pose(s), out via {len(back)-1}')
            rec.update(Q=np.round(Q, 5).tolist(), dts=np.round(dts[:len(Q)], 4).tolist(), phases=phases[:len(Q)],
                       min_clearance=worst)
            if a.sim:
                o = run_trial(sim_scene, P, seed=0, ik=SpoonIK(sim_scene.spoon, sim_scene.cfg['closed_jaw']),
                              entry_override=entry, plan=(wps, phases, dts, info, Q, ok, pe, ae))
                print(f"[sim] physics of this exact joint path in the true sim bowl: {o['grams']:.1f} g lifted, "
                      f"{o['spill_g']:.1f} g spilled, max spoon-bowl force {o.get('max_spoon_bowl_force', 0):.1f} N "
                      f"{o['reason']}")
                rec['sim_grams'], rec['sim_reason'] = o['grams'], o['reason']
            # ---- execute
            before = None
            if a.execute and not a.yes and input('Run this scoop? [y/N] ').strip().lower() != 'y':
                (out/'trial.json').write_text(json.dumps(dict(rec, aborted='declined'), indent=1))
                break
            if a.weigh:
                before = float(input('Scale reading now (g): '))
            log = []
            move(to_start)
            try:
                fb = rc.get('depth_feedback', {})
                ladder = real.height_ladder(ik, wps[:len(Q)], Q, fb.get('raise_steps', []), cfg['scoop']['ik_pos_tol'],
                                            cfg['scoop']['ik_axis_tol_deg']) if fb.get('enabled') else None
                climbed = real.follow(env, Q, dts[:len(Q)], jaw, log, phases, ladder,
                                      fb if fb.get('enabled') else None)
                if ladder is not None:
                    Q = ladder[climbed]                    # the hold, dump and return use the height it ended on
                    rec['raised_m'] = float(sum(np.diff(np.r_[0., fb['raise_steps']])[:climbed]))
                    print(f"[feedback] {len(ladder)-1} raise steps available, climbed {climbed} "
                          f"({rec['raised_m']*1e3:.0f} mm)")
            except (ValueError, KeyboardInterrupt) as e:
                print(f'[abort] {e!r}: stopped and holding')
                rec['aborted'] = repr(e)
                env.stop()
                (out/'trial.json').write_text(json.dumps(dict(rec, log=log), indent=1))
                raise
            env.hold(cfg['scoop']['hold'])
            if a.execute:                         # picture of the spoon held up (what did it lift?)
                cv2.imwrite(str(out/'hold.jpg'), cv2.cvtColor(env.get_cam_obs()['rgb'], cv2.COLOR_RGB2BGR))
            if a.weigh:
                rec['grams'] = before - float(input('Scale reading now, spoon held up (g): '))
                rec['spill_g'] = float(input('Grams of beans on the table (0 if none): ') or 0)
                print(f"[result] {rec['grams']:.1f} g lifted")
            # ---- dump back into the bowl: down the lift to just above the rim, roll the wrist, come back up
            if not a.no_dump:
                # lowest point of the lift (>= dump_height_above_rim) where rolling the spoon stays 5 mm clear
                lift_idx = [k for k in range(len(Q)) if phases[k] == 'lift'
                            and ik.fk(Q[k])[0][2] > bowl.center[2] + rc['dump_height_above_rim']]
                for k in lift_idx:
                    sgn = 1. if abs(limits[4, 1]-Q[k][4]) > abs(limits[4, 0]-Q[k][4]) else -1.
                    rolled = Q[k].copy()
                    rolled[4] = np.clip(rolled[4] + sgn*rc['dump_roll'], limits[4, 0]+.02, limits[4, 1]-.02)
                    if min(clear(rolled + f*(Q[k]-rolled)) for f in np.linspace(0, 1, 15)) > .005:
                        down = Q[k:][::-1]
                        if len(down) > 1:
                            move([down[1:]])
                        move([rolled])                     # tilt over the bowl ...
                        env.hold(rc.get('dump_hold', 1.5))
                        up = Q[k+1:].copy()                # ... and rise still tilted, so nothing rides back up
                        if len(up):
                            up[:, 4] = rolled[4]
                            if min(clear(q) for q in up) > .005:
                                move([up])
                                move([Q[-1]])
                            else:
                                move([Q[k]])
                                move([Q[k+1:]])
                        else:
                            move([Q[k]])
                        print(f'[dump] tilted the spoon {ik.fk(Q[k])[0][2]-bowl.center[2]:.2f} m above the rim, rose tilted')
                        break
                else:
                    print('[dump] skipped: no height on the lift where rolling the spoon clears the bowl')
            move(back)
            rec['log'] = log
            (out/'trial.json').write_text(json.dumps(rec, indent=1))
            print(f'[done] scoop {n_scoop+1}/{a.scoops}; logs in {out.relative_to(ROOT)}')
        if a.fold and a.execute:
            input('Hold the spoon; press Enter to open the jaw, then take the spoon away: ')
            env.open_gripper()
            input('Spoon removed? Press Enter to fold the arm to rest: ')
            env.fold_to_rest()
    finally:
        env.close()


if __name__ == '__main__':
    main()
