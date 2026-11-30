#!/usr/bin/env python3
"""One (or several) real scoops with the tuned classical pipeline: observe -> locate bowl -> bean depth map ->
entry -> plan + IK (same code as the simulation) -> execute -> hold -> dump back -> return.

  .venv/bin/python scripts/scoop_real.py --sim                # no hardware: synthetic camera + virtual arm
  .venv/bin/python scripts/scoop_real.py --dry-run            # real camera + arm connected, nothing moves; prints the plan
  .venv/bin/python scripts/scoop_real.py --execute --mount    # real run; --mount clamps the spoon first

Presets (config/scoop_real.json): side_base (default), side_deep (the sim's "deeper and tighter" correction, scaled
for real margins), side_scrape (thin-layer floor-following scrape; needs --torque-cap on hardware).
  --sim --preset side_scrape --torque-cap --sim-beans 120     # sim replay of a capped thin-layer scrape
  --execute --preset side_scrape --torque-cap --touchoff      # scrape, floor found by the wrist camera first
  --execute --scoops 10 --stop-after-empty 3 --stop-prompt    # ask for help after 3 near-empty scoops in a row
Run scripts/scoop_torque_bench.py on the arm before the first capped scrape (docs/SCOOP_REAL_TEST_PLAN.md).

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
from feeding.scoop import real, torque, wrist  # noqa: E402
from feeding.scoop.bowl import Bowl  # noqa: E402
from feeding.scoop.controller import (Planner, ScoopParams, _initial_guess, plan_and_solve, plan_scrape,  # noqa: E402
                                      run_trial, scrape_planner, spoon_axes)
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
    if getattr(bowl, 'rim_pts', None) is not None:              # tilted bowl: its own rim
        ring = bowl.rim_pts[::max(len(bowl.rim_pts)//90, 1)]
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



def path_photo(env, ik, geo, Q, k, phase, entry, out, a):
    """Photo at waypoint k: RealSense (+ ZED from the perception server, if running) with the PLANNED spoon tip / dish
    (yellow), the tip / dish from the MEASURED joints (cyan) and the planned scoop spot (green cross)."""
    import urllib.request
    obs = env.get_cam_obs()
    qm = np.asarray(env.get_arm_joint_positions(), float)[:5]
    tp, Rp = ik.fk(np.asarray(Q[k])[:5]); tm, Rm = ik.fk(qm)
    pts = dict(plan_tip=tp, plan_dish=tp - Rp[:, 0]*geo.spoon.a, meas_tip=tm, meas_dish=tm - Rm[:, 0]*geo.spoon.a,
               spot=np.r_[np.asarray(entry.p, float)[:2], float(entry.surface_z)])
    views = [('realsense', cv2.cvtColor(obs['rgb'], cv2.COLOR_RGB2BGR), np.asarray(obs['intrinsics']), np.asarray(obs['T_base_camera']))]
    try:
        urllib.request.urlopen(f'http://127.0.0.1:8765/snap?tag=scoopcam', timeout=20).read()
        zj = json.loads((CALIBRATION_DIR/'zed_bowlarm.json').read_text())
        Tsb = np.asarray(json.loads((CALIBRATION_DIR/'bowl_arm_base.json').read_text())['T_spoonbase_bowlbase'])
        z = cv2.imread(str(ROOT/'outputs/cfg_probe/scoopcam_zed.jpg'))
        if z is not None:
            views.append(('zed', z, np.asarray(zj['intrinsics']), Tsb @ np.asarray(zj['T_base_camera'])))
    except Exception as e:
        print(f'[photo] no ZED view ({e})')
    d = out/'path_photos'; d.mkdir(exist_ok=True)
    err = (tm - tp)*1e3
    for name, img, K, Tc in views:
        Tcb = np.linalg.inv(Tc)

        def px(P):
            c = Tcb[:3, :3] @ P + Tcb[:3, 3]
            return int(K[0, 0]*c[0]/c[2] + K[0, 2]), int(K[1, 1]*c[1]/c[2] + K[1, 2])
        cv2.line(img, px(pts['plan_dish']), px(pts['plan_tip']), (0, 255, 255), 2)
        cv2.line(img, px(pts['meas_dish']), px(pts['meas_tip']), (255, 255, 0), 2)
        cv2.circle(img, px(pts['plan_tip']), 4, (0, 255, 255), -1); cv2.circle(img, px(pts['meas_tip']), 4, (255, 255, 0), -1)
        s_ = px(pts['spot']); cv2.drawMarker(img, s_, (0, 255, 0), cv2.MARKER_CROSS, 14, 2)
        cv2.putText(img, f'#{k} {phase}  tip meas-plan {np.round(err).astype(int).tolist()} mm', (8, 22), 0, .55, (255, 255, 255), 2)
        c = px(pts['plan_tip']); h = 110 if name == 'realsense' else 150
        crop = img[max(c[1]-h, 0):c[1]+h, max(c[0]-h, 0):c[0]+h]
        cv2.imwrite(str(d/f'{k:03d}_{phase}_{name}.jpg'), img)
        cv2.imwrite(str(d/f'{k:03d}_{phase}_{name}_crop.jpg'), cv2.resize(crop, None, fx=2, fy=2))
    print(f'[photo] #{k} {phase}: planned tip {np.round(tp*1e3).astype(int).tolist()} mm, from measured joints '
          f'{np.round(tm*1e3).astype(int).tolist()} (diff {np.round(err).astype(int).tolist()})', flush=True)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--sim', action='store_true', help='no hardware: synthetic camera, virtual arm, sim physics check')
    ap.add_argument('--sim-seed', type=int, default=0, help='--sim: which settled bean pile')
    ap.add_argument('--config', default=str(ROOT/'config/scoop_real.json'))
    ap.add_argument('--preset', default=None, help='config presets (default: default_preset in the config)')
    ap.add_argument('--params', default=None, help='alpha_deg,insert_depth,sweep_len,pitch_timing,final_pitch_deg')
    ap.add_argument('--bowl-xy', default=None, help='nominal bowl centre x,y in the base frame (m)')
    ap.add_argument('--no-rim-fit', action='store_true', help='trust --bowl-xy instead of fitting the rim')
    ap.add_argument('--scoops', type=int, default=1)
    ap.add_argument('--mount', action='store_true', help='open the jaw at halfway, wait for the spoon sleeve, close on it')
    ap.add_argument('--fold', action='store_true', help='at the end: release the spoon and fold to rest')
    ap.add_argument('--weigh', action='store_true', help='ask for the scale reading before the scoop and at the hold')
    ap.add_argument('--no-dump', action='store_true')
    ap.add_argument('--dump-xy', default=None, help='x,y (m): pour over this point instead of the bowl centre '
                    '(e.g. away from the bowl arm)')
    ap.add_argument('--dump-height', type=float, default=None, help='m above the rim for the dump (config: dump_height_above_rim)')
    ap.add_argument('--dump-side', choices=('any', 'left', 'right'), default='any', help='pour over this lip, seen from '
                    'the spoon arm (left = +90 deg from the radial line); any = whichever clears best')
    ap.add_argument('--check-center', action='store_true', help='hold the spoon tip 3 cm above the fitted bowl centre and '
                    'save a picture (center_check.jpg) with the target marked; no scoop')
    ap.add_argument('--check-spoon', action='store_true', help='hold the spoon level in front of the camera and save '
                    'a picture with the modelled spoon drawn on it (spoon_check.jpg); no scoop')
    ap.add_argument('--slow', type=float, default=1., help='--photos: stretch the scoop timing by this factor')
    ap.add_argument('--photos', type=int, default=0, help='slow replay: stop N times (+ every phase change) and photograph '
                    'the planned vs measured spoon (outputs/scoop_real/<run>/path_photos)')
    ap.add_argument('--replay', default=None, help='trial.json of an earlier run: execute its exact joint path')
    ap.add_argument('--yes', action='store_true', help='do not ask before moving into the bowl')
    ap.add_argument('--dry-run', action='store_true', help='plan and print (per-phase table, torque schedule) without '
                    'moving: the arm and camera are read, nothing is commanded (same as leaving out --execute)')
    ap.add_argument('--sim-beans', type=int, default=1050, help='--sim: beans in the pile (~120 = one thin layer)')
    ap.add_argument('--torque-cap', nargs='?', type=float, const=-1., default=None, metavar='FRACTION',
                    help='cap the RAM torque limit of shoulder lift / elbow / wrist flex during insert + drag (default '
                         'fraction from the config, 0.20; never below its min_fraction)')
    ap.add_argument('--allow-stiff-scrape', action='store_true', help='run the scrape on hardware without the torque cap')
    ap.add_argument('--touchoff', action='store_true', help='probe slowly first and set the bean surface (scoop) or the '
                    'floor (scrape) where the wrist camera sees the dish tip covered (fallback: capped-joint lag)')
    ap.add_argument('--touchoff-calibrate', type=int, default=0, metavar='N', help='N touch-off probes, no scoop: print '
                    'the bias (reference - measured) to copy into touchoff.bias')
    ap.add_argument('--wrist-reference', action='store_true', help='capture the empty-spoon reference frame at the '
                    'observe pose (config/calibration/spoon_view.npz) and save the footprint overlay; no scoop')
    ap.add_argument('--stop-after-empty', type=int, default=0, metavar='N', help='end the session after N near-empty '
                    'scoops in a row (wrist-camera fill; --weigh: grams; --sim: sim grams). 0 = off')
    ap.add_argument('--stop-prompt', action='store_true', help='with --stop-after-empty: ask for help (tilt the bowl) '
                    'and continue instead of ending')
    # ---- tilted bowl (src/feeding/scoop/tilt.py): the rim is fitted in 3-D every observation; a bowl tilted more than
    # tilt_min_deg (config, 2) is planned on the tilted-bowl model, with the preset's mode (tilt_v10 = the sim's capped
    # scrape at the pool; any scoop preset = the plain stiff scoop entering where the beans pool)
    ap.add_argument('--check-tilt', action='store_true', help='no motion, arm untouched: one RealSense frame, print the '
                    'measured bowl tilt (angle, low-side direction) and exit')
    ap.add_argument('--v10-dir', choices=('push', 'pull'), default=None, help='tilt_v10: force the drag direction '
                    '(push = start nearer the spoon arm and drag away from it; default: by where the pool is)')
    ap.add_argument('--v10-pitch', default=None, help='tilt_v10: d0,d1 dish pitch (deg, relative to the floor slope) at '
                    'the drag start / end (recipe -43.8,-30.8)')
    ap.add_argument('--v10-margin', type=float, default=None, help='tilt_v10: claw/camera margin above the floor (m, recipe 0.010)')
    ap.add_argument('--v10-abs-pitch', action='store_true', help='tilt_v10: --v10-pitch from horizontal, not from the local floor slope (a drag starting on the near wall)')
    ap.add_argument('--v10-L', type=float, default=None, help='tilt_v10: drag length (m, recipe 0.05)')
    ap.add_argument('--v10-end', default=None, help='tilt_v10: dr,dt (m) offset of the drag END from --aim '
                    '(recipe -0.0056,0.0063); 0,0 = the dish ends exactly at --aim')
    ap.add_argument('--aim', default=None, help='tilted bowl: scoop at this x,y (base frame, m) instead of the '
                    'deepest pool, e.g. to stay away from the bowl arm')
    ap.add_argument('--near-edge', default=None, metavar='START[,START_MAX[,LAT]]', help='tilted bowl, scoop presets: '
                    'start the drag with the dish centre START m from the rim centre toward the spoon arm (e.g. -0.05; '
                    'tried up to START_MAX, default -0.03) and drag outward along the floor for the sweep length; LAT '
                    '(m, + = left) offsets the drag line sideways (default: toward the low point)')
    ap.add_argument('--auto-candidates', action='store_true', help='with --near-edge on a tilted bowl: ONE run tries, in order, the drag aimed at the bean pile (SAM through the perception server, /segment), the --near-edge one, then a short shallow scoop (40 deg, 7 cm) at both, and uses the first that plans and has a clear route (instead of one process per attempt)')
    ap.add_argument('--tilt-az-measured', action='store_true', help='with --bowl-tilt-deg: the low side from this run\'s own 3-D rim fit (the magnitude stays the given one)')
    ap.add_argument('--require-rim-fit', action='store_true', help='refuse to plan when the 3-D rim fit is rejected (the bowl centre would be the --bowl-xy guess)')
    ap.add_argument('--enter-high', action='store_true', help='transit INTO the bowl via the scoop\'s lift-end pose (spoon high over the bowl), then down onto the start, instead of the direct joint-space swing from the side (Rohan, Nov 28: the low entry pushed the bowl off its wheel)')
    ap.add_argument('--enter-above', type=float, default=None, help='with --near-edge: enter ONLY straight down onto the start of the drag, from this much extra height (m, e.g. 0.06), never the low slide over the near rim')
    ap.add_argument('--bowl-tilt-deg', type=float, default=None, help='override the measured tilt (deg), bowl resting '
                    'on the table at the fitted rim centre (propped-bowl tests)')
    ap.add_argument('--bowl-tilt-az', type=float, default=0., help='with --bowl-tilt-deg: low-side direction, deg from '
                    'the radial line spoon-arm base -> bowl (0 = far side, 180 = toward the spoon arm, +90 = left)')
    ap.add_argument('--lift-in-place', action='store_true', help='after the drag the wrist pitches the spoon up in place '
                    'about the dish centre (no backoff, no rise), then straight up')
    ap.add_argument('--lift-rise', type=float, default=.02, help='with --lift-in-place: the dish rises this much (m) while '
                    'the wrist pitches it up, so it does not push against the bowl (Rohan, Nov 28)')
    ap.add_argument('--lift-backoff', type=float, default=None, help='m: pull the spoon back toward the spoon arm '
                    'while it pitches up, before it rises (keeps it off a bowl arm gripping the far rim)')
    ap.add_argument('--bowl-arm-keepout', type=float, default=None, help='m: smallest allowed gap between the spoon arm '
                    'and the bowl arm (default: bowl_arm_keepout in the config, 0.03)')
    ap.add_argument('--lift-height', type=float, default=None, help='m above the rim the lift ends (config: '
                    'inspect_above_rim, 0.10); lower keeps the spoon arm under a bowl arm holding the far rim')
    ap.add_argument('--bowl-arm-pose', default=None, help='dry run: check the bowl-arm keep-out against a planned pose '
                    '(JSON with T = spoon-frame base pose, q = 6 model joints, rad) instead of the arm\'s current joints')
    a = ap.parse_args()
    if a.bowl_arm_pose and a.execute:
        raise SystemExit('--bowl-arm-pose is for dry runs (the real check reads the bowl arm)')
    if a.dry_run and a.execute:
        raise SystemExit('--dry-run and --execute together make no sense')

    rc = json.loads(Path(a.config).read_text())
    if a.bowl_arm_keepout is not None:
        rc['bowl_arm_keepout'] = a.bowl_arm_keepout
    a.preset = a.preset or rc.get('default_preset', 'plastic_spoon')
    preset = rc['presets'][a.preset]
    preset = preset if isinstance(preset, dict) else dict(params=preset)
    if a.v10_dir or a.v10_L or a.v10_end or a.v10_pitch or a.v10_margin or a.v10_abs_pitch:
        preset = dict(preset, tilt=dict(preset.get('tilt', {})))
        if a.v10_dir: preset['tilt']['dir'] = a.v10_dir
        if a.v10_L: preset['tilt']['L'] = a.v10_L
        if a.v10_abs_pitch: preset['tilt']['abs_pitch'] = True
        if a.v10_margin: preset['tilt']['margin'] = a.v10_margin
        if a.v10_pitch: preset['tilt']['d0'], preset['tilt']['d1'] = (float(v) for v in a.v10_pitch.split(','))
        if a.v10_end: preset['tilt']['dr'], preset['tilt']['dt'] = (float(v) for v in a.v10_end.split(','))
    if a.near_edge:
        if preset.get('mode') in ('tilt_scrape', 'scrape'):
            raise SystemExit('--near-edge is for the parameterized scoop presets (side_base, bo_top2, ...)')
        v = [float(x) for x in a.near_edge.split(',')]
        preset = dict(preset, near_edge=dict(start=v[0], **({'start_max': v[1]} if len(v) > 1 else {}),
                                             **({'lat': v[2]} if len(v) > 2 else {}),
                                             **({'from_above': a.enter_above} if a.enter_above else {})))
    P = ScoopParams.from_vector([float(v) for v in a.params.split(',')] if a.params else preset['params'])
    scrape = preset.get('mode') == 'scrape'
    tcfg = dict(rc.get('torque_cap', {}))
    if a.torque_cap is not None and a.torque_cap > 0:
        tcfg['fraction'] = a.torque_cap
    if a.torque_cap is not None and tcfg['fraction'] < tcfg.get('min_fraction', .2):
        raise SystemExit(f"--torque-cap {tcfg['fraction']} is below min_fraction {tcfg.get('min_fraction', .2)}: "
                         'the arm cannot hold itself up (sim: 10% collapses)')
    if scrape and a.execute and a.torque_cap is None and not a.allow_stiff_scrape:
        raise SystemExit('The scrape presses into the bowl floor: run it with --torque-cap (sim: 30-55 N stiff, ~10 N '
                         'at 20%), after scripts/scoop_torque_bench.py. --allow-stiff-scrape overrides.')
    if preset.get('mode') == 'tilt_scrape' and a.execute and a.torque_cap is None and not a.allow_stiff_scrape:
        raise SystemExit('tilt_v10 presses into the tilted floor: run it with --torque-cap (after '
                         'scripts/scoop_torque_bench.py), or use a plain scoop preset on the tilted bowl')
    tcfg_used = tcfg if a.torque_cap is not None else None
    ocfg = rc.get('touchoff', {})
    print(f"[preset] {a.preset}: {'scrape' if scrape else 'scoop'} alpha {P.alpha_deg:.1f} deg, "
          + (f"press {preset.get('press', .003)*1e3:.0f} mm" if scrape else f'insert {P.insert_depth*1e3:.0f} mm')
          + f', sweep {P.sweep_len*1e3:.0f} mm, final pitch {P.final_pitch_deg:.1f} deg; torque cap '
          + (f"{tcfg['fraction']*100:.0f}% on {', '.join(tcfg['joints'])}" if tcfg_used else 'off')
          + f"; touch-off {'on' if a.touchoff or a.touchoff_calibrate else 'off'}")
    guess = np.array([float(v) for v in a.bowl_xy.split(',')] if a.bowl_xy else rc['bowl_xy_nominal'])
    cfg = load_config()
    if rc.get('bowl_profile'):                    # the real bowl's own profile (scoop_real.json), else the sim's
        cfg['bowl_profile'] = rc['bowl_profile']
    cfg['spoon'].update(rc['spoon'])
    if rc.get('fingertip_to_dish_center'):       # the one measurement that matters most: sets the neck length
        cfg['spoon']['neck'] = rc['fingertip_to_dish_center'] - cfg['spoon']['length']/2
    cfg['bowl_center_xy'] = guess.tolist()
    cfg['scoop'].update(rc.get('scoop_overrides', {}))
    cfg['scoop'].update(preset.get('scoop_overrides', {}) if not scrape else {})
    if a.lift_backoff is not None:
        cfg['scoop']['lift_backoff'] = float(a.lift_backoff)
    if a.lift_in_place:
        cfg['scoop']['lift_backoff'], cfg['scoop']['lift_rise'] = 0., a.lift_rise
    if a.lift_height is not None:
        cfg['scoop']['inspect_above_rim'] = float(a.lift_height)
    prof = json.loads((ROOT/cfg['bowl_profile']).read_text())
    r_in, r_out, height = prof['rim_inner_diameter_m']/2, prof['rim_outer_diameter_m']/2, prof['height_m']

    env = ReKepSO101Env(yaml.safe_load((ROOT/'src/feeding/rekep/configs/config.yaml').read_text())['env'],
                        execute=a.execute, hardware=not a.sim)
    out_root = ROOT/rc['output_root']/time.strftime('%Y-%m-%d')
    sim_scene = None
    if a.sim:
        table_z = cfg['table_top_z']
        # the scrape presses by design: its sim abort is raised (the cap, not the abort, bounds the force there)
        sim_scoop = dict(cfg['scoop'], active_radius=.04, **({'abort_bowl_force': 40.} if scrape else {}))
        sim_scene = ScoopScene(dict(cfg, scoop=sim_scoop), seed=a.sim_seed, n_beans=a.sim_beans)
    else:
        plane = json.loads((CALIBRATION_DIR/'table_plane.json').read_text())
        n, d = plane['normal'], plane['offset']
        table_z = float(-(d + n[0]*guess[0] + n[1]*guess[1])/n[2])
        cfg['table_top_z'] = table_z
    # geometry-only scene (1 bean): gives the spoon, its claw points and the planner
    geo_cfg = json.loads(json.dumps(cfg))
    geo_cfg['beans']['settle_seconds'] = .01
    geo = ScoopScene(geo_cfg, seed=0, n_beans=1, cache_dir=ROOT/'outputs/scoop_sim/placement_cache')
    # ---- tilted bowl
    from feeding.scoop import tilt as tiltmod
    outer_rh = tiltmod.load_outer(prof)
    tilt_override = None if a.bowl_tilt_deg is None else (a.bowl_tilt_deg, None if a.tilt_az_measured else a.bowl_tilt_az)
    if (tilt_override or preset.get('mode') == 'tilt_scrape') and (a.touchoff or a.touchoff_calibrate):
        raise SystemExit('Touch-off is not implemented for a tilted bowl')
    if a.check_tilt:                              # no motion: the arm is not even connected
        if a.execute or a.sim:
            raise SystemExit('--check-tilt only observes (no --execute / --sim)')
        pts = real.backproject(*(lambda o: (o['depth'], o['intrinsics'], o['T_base_camera']))(env.get_cam_obs()))
        ffit = real.locate_bowl(pts, r_in, r_out, table_z + height, guess, rc)
        print(f"[bowl] flat rim fit: {'ok' if ffit['ok'] else 'REJECTED: ' + ffit['why']}, centre "
              f"({ffit['center_xy'][0]:.3f}, {ffit['center_xy'][1]:.3f})")
        tb, fit, lines = tiltmod.observe_tilt(pts, geo.bowl, outer_rh, guess, table_z, rc, tilt_override,
                                              start=ffit['center_xy'] if ffit['ok'] else None)
        print('\n'.join(lines))
        if fit['ok'] and tb is None:
            print(f"[tilt] below {rc.get('tilt_min_deg', 2.)} deg: a scoop would treat the bowl as flat")
        print('[tilt] (the spoon arm may hide part of the rim: if the fit is rejected, move it out of view)')
        return

    try:
        # Only a folded arm is unfolded (to the halfway pose, in front). Anywhere else, e.g. still out at the side
        # after a run that found no plan, it goes straight to the observe pose from where it is.
        env.reset(unfold=False)
        if a.execute and env.at_rest(tolerance_deg=env.config['near_rest_deg']):
            env.reset(unfold=True)
        jaw = float(env.get_command_jaw())
        if a.mount and a.execute:
            env.open_gripper()
            input('Slide the spoon sleeve onto the fixed jaw from the front (side-mount spoon: dish facing the wrist '
                  'camera side) until it stops hard on the jaw tip, fit the zip tie, then press Enter to close the jaw '
                  'onto the pad: ')
            jaw = real.clamp_spoon(env, torque_limit=rc.get('clamp_torque_limit', 600))
        elif a.execute:                           # enabling torque latched the jaw where it is: squeeze again
            jaw = real.clamp_spoon(env, torque_limit=rc.get('clamp_torque_limit', 600))
        jaw_model = float(np.clip(jaw, *env.kinematics.joint_limits_rad[-1]))   # for FK / collision checks
        ik = SpoonIK(geo.spoon, jaw_model)
        ik.bounds = env.kinematics.joint_limits_rad[:5]
        tc = rc.get('tip_correction', {})
        ik.correction = (tc.get('radial', 0.), tc.get('down', 0.))
        if a.sim:   # the sim arm has no sag: planning with the hardware tip correction would replay a path 2 cm off
            ik.correction = (0., 0.)
            print('[sim] tip_correction off (it models the real arm\'s sag; the sim arm lands where the model says)')
        limits = env.kinematics.joint_limits_rad
        model_clear = lambda q: float(np.min(env.kinematics.clearances(np.r_[q, jaw_model])))
        home = np.asarray(env.reset_joints[:5], float)
        q_obs = home.copy()
        cam_y = float(np.array(env.T_base_camera)[1, 3])
        # Observe from the reset pose itself (config.yaml halfway_deg, pan +75: already out of the RealSense's view of the
        # bowl and on the side AWAY from the bowl arm). The old rule (pan observe_pan to the side away from the camera)
        # swung the spoon arm into the bowl-arm side on Nov 28.
        if rc.get('observe_from_home', True):
            pass
        else:
            for sign in (1., -1.):                    # pan to the side away from the camera
                q_obs[0] = np.clip(sign*abs(rc['observe_pan']), limits[0, 0]+.05, limits[0, 1]-.05)
                if ik.fk(q_obs)[0][1]*cam_y < 0:
                    break
        if a.execute and not a.yes:
            input(f"[motion] The arm will now move (travel speed {rc.get('travel_speed', .25)} rad/s) to the observe pose, "
                  f"{'then probe and ' if a.touchoff or a.touchoff_calibrate else ''}scoop when you confirm each scoop. "
                  'q / Esc in the preview window stops and holds. Enter to start, Ctrl-C to abort: ')

        # ---- torque cap (RAM Torque_Limit of the pitch joints; dry: only records what it would write)
        cap_dev = None
        if tcfg_used is not None:
            cap_dev = torque.TorqueCap(env.robot.reader.robot.bus if a.execute else None, tcfg['joints'],
                                       tcfg.get('min_fraction', .2))
            print(f"[torque] {torque.REGISTER} (RAM addr {torque.RAM_ADDRESS}) start values {cap_dev.full}; capped "
                  f"{cap_dev.values(tcfg['fraction'])} during {', '.join(tcfg['phases'])}; ramp in "
                  f"{tcfg['ramp_in_s']} s, restored before the lift over {tcfg['ramp_out_s']} s"
                  + ('' if a.execute else ' (dry: nothing written)'))
        # ---- wrist camera (touch-off, fill estimate): footprint of the spoon model through the hand-eye calibration
        wcam = view = ref_cal = None
        if a.touchoff or a.touchoff_calibrate or a.wrist_reference or a.stop_after_empty:
            view = wrist.SpoonView.from_calibration(geo.spoon, CALIBRATION_DIR/'wrist_hand_eye.json', ocfg)
            if not view.in_view:
                raise SystemExit('The projected spoon footprint is not in the wrist image: check the spoon config / '
                                 'hand-eye calibration')
            ref_path = CALIBRATION_DIR/'spoon_view.npz'
            ref_cal = np.load(ref_path)['reference'] if ref_path.exists() else None
            if not a.sim:
                from feeding.mouth_tracking import WristCamera
                from feeding.paths import WRIST_CALIBRATION
                wcam = WristCamera(ocfg.get('camera', '/dev/video0'), WRIST_CALIBRATION, 'none')   # sensor pixels
                wcam.camera.connect()

        def wrist_frame(n=1):
            """Median of n wrist frames (RGB, sensor pixels); None without the camera."""
            if wcam is None:
                return None
            frames = []
            for _ in range(n):
                frames.append(wcam.read())
                env.hold(.04)
            return np.median(np.stack(frames), 0).astype(np.uint8)

        if a.wrist_reference:
            clear = real.Clearance(Planner(geo), ik)
            for p in real.route(clear, env.get_arm_joint_positions(), q_obs, limits, rc['transit_clearance'], model_clear):
                env.execute_path(np.atleast_2d(p), rc.get('travel_speed', env.config['travel_speed']), jaw)
            out_root.mkdir(parents=True, exist_ok=True)
            if wcam is None:
                raise SystemExit('--wrist-reference needs the wrist camera (not --sim)')
            input('Empty and wipe the spoon (nothing in the dish), then press Enter to capture the reference: ')
            frame = wrist_frame(9)
            np.savez_compressed(CALIBRATION_DIR/'spoon_view.npz', reference=frame, dish=view.dish,
                                tip_band=view.tip_band, neck=view.neck, q=env.get_arm_joint_positions())
            cv2.imwrite(str(out_root/'spoon_view_overlay.jpg'), view.overlay(frame))
            print(f"[wrist] saved {CALIBRATION_DIR/'spoon_view.npz'} and {out_root/'spoon_view_overlay.jpg'}: the green "
                  'outline must sit on the inside of the dish, the red band at the dish tip (else set '
                  'touchoff.mask_shift_px and re-run)')
            return

        if a.check_spoon:
            clear = real.Clearance(Planner(geo), ik)
            target = np.array(rc.get('spoon_check_tip', [.30, 0., .20]))
            u_dir = target[:2]/np.linalg.norm(target[:2])     # spoon pointing radially out from the base
            for elev in (0., -10., -20., -30., -40., -50., -60.):          # as level as the wrist allows
                ax, nrm, _ = spoon_axes(u_dir, np.deg2rad(elev))
                q, pe, ae = ik.solve(target, ax, nrm, _initial_guess(ik, target, ax, nrm, u_dir))
                if pe < .003 and ae < 2:
                    break
            else:
                raise SystemExit(f'Spoon-check pose not reachable ({pe*1e3:.0f} mm, {ae:.0f} deg off)')
            for p in real.route(clear, env.get_arm_joint_positions(), q, limits, rc['transit_clearance'], model_clear):
                env.execute_path(np.atleast_2d(p), rc.get('travel_speed', env.config['travel_speed']), jaw)
            env.hold(.5)
            q_meas = env.get_arm_joint_positions()
            tip_m = ik.fk(q_meas)[0]
            print(f'[spoon] tip sent to {np.round(np.asarray(target)*1e3, 1).tolist()} mm (tip_correction {ik.correction}); '
                  f'encoders put it at {np.round(tip_m*1e3, 1).tolist()} mm, dish elevation {elev:.0f} deg')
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
        streak = wrist.EmptyStreak(a.stop_after_empty)
        srule = rc.get('stop_rule', {})
        calib = []
        n_runs = a.touchoff_calibrate or a.scoops
        cand = dict(todo=None, failed=0)             # --auto-candidates: (name, P, preset) still to try for this scoop

        def next_candidate(why):
            nonlocal P, preset
            if not cand['todo']:
                return False
            name, P, preset = cand['todo'].pop(0)
            cand['failed'] += 1; cand['retry'] = True
            print(f'[candidates] {str(why).splitlines()[0][:160]} -> next: {name} (alpha {P.alpha_deg:.0f} deg, sweep '
                  f'{P.sweep_len*1e3:.0f} mm, near-edge {preset["near_edge"]})', flush=True)
            return True

        def pile_near_edge(obs, out, tb, sweep):
            """Drag start / lateral through the centre of the bean pile: SAM mask (perception server /segment) on this
            observation, prompted at the tilted bowl's low point. None when there is no pile-sized mask / no server."""
            import urllib.request
            try:
                K, T = np.asarray(obs['intrinsics'], float), np.asarray(obs['T_base_camera'], float)
                Tcb = np.linalg.inv(T)
                def px(pt):
                    q = Tcb[:3, :3] @ np.asarray(pt, float) + Tcb[:3, 3]
                    return float(K[0, 0]*q[0]/q[2] + K[0, 2]), float(K[1, 1]*q[1]/q[2] + K[1, 2])
                c = tb.center[:2]; low = tb.low_point()
                u, v = px(np.r_[low, .03])
                with urllib.request.urlopen(f'http://127.0.0.1:8765/segment?npz={out/"obs.npz"}&u={u:.1f}&v={v:.1f}', timeout=20) as r:
                    res = json.loads(r.read())
                m = np.load(res['masks']); sc = np.asarray(res['scores']); area = m.sum((1, 2))
                ok = [k for k in np.argsort(-sc) if 150 < area[k] < 6000]         # a pile, not the whole bowl
                if not ok:
                    print(f'[pile] no pile-sized mask at the low point (areas {area.tolist()})'); return None
                D_ = np.asarray(obs['depth'], float); vv, uu = np.nonzero(m[ok[0]] & (D_ > 0)); d = D_[vv, uu]
                Pw = np.c_[(uu - K[0, 2])/K[0, 0]*d, (vv - K[1, 2])/K[1, 1]*d, d] @ T[:3, :3].T + T[:3, 3]
                pc = np.median(Pw, 0)
                rad = c/np.linalg.norm(c); lat_ax = np.array([-rad[1], rad[0]])
                r_p, l_p = float((pc[:2] - c) @ rad), float((pc[:2] - c) @ lat_ax)
                start = float(np.clip(r_p - sweep/2, -.065, -.015)); lat = float(np.clip(l_p, -.045, .045))
                print(f'[pile] SAM mask {int(area[ok[0]])} px; pile centre ({pc[0]:.3f}, {pc[1]:+.3f}), {r_p*1e3:+.0f} mm radial / '
                      f'{l_p*1e3:+.0f} mm lateral from the rim centre: drag {start*1e3:+.0f} -> {(start + sweep)*1e3:+.0f} mm at lateral {lat*1e3:+.0f}')
                return start, min(start + .02, -.01), lat, l_p
            except Exception as e:
                print(f'[pile] no pile aim ({e!r})'); return None

        for _it in range(n_runs + 8):
            n_scoop = _it - cand['failed']
            if n_scoop >= n_runs:
                break
            if not cand.get('retry'):                 # a candidate retry keeps the observation below
                out = out_root/time.strftime('%H%M%S')
                out.mkdir(parents=True, exist_ok=True)
                rec = dict(params=P.vector(), preset=a.preset, mode='scrape' if scrape else 'scoop', execute=a.execute,
                           sim=a.sim, spoon=cfg['spoon'], table_z=table_z, torque_cap=tcfg_used)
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
                # tilted bowl: 3-D rim fit every observation (tb None = flat, the code below is unchanged then)
                tb, tfit, tlines = tiltmod.observe_tilt(pts, Bowl(geo.bowl.inner_rh, geo.bowl.wall, height,
                                                                  np.r_[guess, table_z + height]),
                                                        outer_rh, guess, table_z, rc, tilt_override,
                                                        start=fit['center_xy'] if fit['ok'] else None,
                                                        auto=preset.get('mode') == 'tilt_scrape' or rc.get('tilt_auto', False),
                                                        trust_guess=a.no_rim_fit)
                print('\n'.join(tlines))
                rec['tilt_fit'] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in tfit.items()}
                if a.require_rim_fit and not tfit['ok']:
                    raise SystemExit('Not moving: no 3-D rim fit from the spoon camera (--require-rim-fit): the bowl centre is not known well enough')
                if a.auto_candidates and cand['todo'] is None and tb is not None and preset.get('near_edge'):
                    from dataclasses import replace as _rep
                    ne0 = preset['near_edge']; mk = lambda s0, s1, lat: dict(preset, near_edge=dict(ne0, start=s0, start_max=s1, lat=lat))
                    pa = pile_near_edge(obs, out, tb, P.sweep_len)
                    Ps = _rep(P, alpha_deg=40., sweep_len=.07)
                    todo = ([('aimed at the bean pile', P, mk(*pa[:3]))] if pa else []) + [('the --near-edge drag', P, preset)] + \
                        ([('short scoop at the pile', Ps, mk(-.065, -.035, float(np.clip(pa[3], -.045, .045))))] if pa else []) + \
                        [('short scoop', Ps, mk(-.065, -.035, ne0.get('lat')))]
                    cand['todo'] = todo
                    name, P, preset = todo.pop(0)
                    print(f'[candidates] {len(todo) + 1} to try; first: {name} (near-edge {preset["near_edge"]})')
                if a.no_rim_fit:
                    centre = guess
                elif fit['ok']:
                    centre = fit['center_xy']
                elif tb is not None:
                    centre = tb.center[:2]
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
                if tb is not None:                    # the tilted model replaces the flat bowl everywhere below
                    bowl = tb
                    rec['tilt'] = dict(theta_deg=tb.theta_deg, az_deg=tb.az_deg, rim_center=tb.center.tolist(),
                                       override=tilt_override)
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
                dmap, seen = (tiltmod.bean_depth_map_tilted(pts, bowl) if tb is not None
                              else real.bean_depth_map(pts, bowl, obs['T_base_camera'][:2, 3]))
                print(f'[beans] camera saw {seen*100:.0f}% of the bowl interior; bean depth max '
                      f'{np.nanmax(dmap.depth)*100:.1f} cm, median {np.nanmedian(dmap.depth)*100:.1f} cm')
                if seen < rc['min_observed_fraction']:
                    raise SystemExit('Too little of the bowl interior is visible: raise / tilt the camera and recalibrate')
            cand['retry'] = False
            # ---- entry + plan + IK (the simulation's code)
            P_used = P
            if tb is not None:                    # tilted bowl: plan at the pool (tilt.plan_tilted), say why not
                depths = [P.insert_depth] + ([d for d in np.arange(P.insert_depth - .003, .0049, -.003)]
                                             if rc.get('insert_fallback', True) else [])
                entry, P_used, plan, planner, tl = tiltmod.plan_tilted(
                    tb, geo, ik, P, preset, cfg, dmap, depths, diagnose=not a.auto_candidates,   # no 8-tilt diagnosis per candidate
                    aim=None if a.aim is None else [float(v) for v in a.aim.split(',')])
                print('\n'.join(tl))
                rec['tilt_plan'] = tl
                clear = real.Clearance(planner, ik)
            elif scrape:
                # thin layer: floor-following scrape from the default entry (dish-drag midpoint nearest the fitted bowl
                # centre); the bean map is not used for aiming (worse in sim), only shown in the debug picture
                planner = scrape_planner(geo, preset.get('press', .003), preset.get('lift_wall', .004),
                                         preset.get('scoop_overrides'))
                clear = real.Clearance(planner, ik)
                res = plan_scrape(planner, ik, P)
                entry, P_used, plan = res if res is not None else (None, P, None)
                if entry is not None:
                    print(f"[plan] scrape: dish-drag midpoint {plan[3]['scrape_dish_mid_from_centre']*1e3:.0f} mm from "
                          f"the bowl centre, {entry.n_valid} clear entries, press {preset.get('press', .003)*1e3:.0f} mm")
            else:
                plan = None
                # baseline: the spoon TIP's drag is centred on the bowl centre (as close to that as an insertion that
                # clears the near rim allows)
                # insert_fallback (the sim base, transic base_job): if nothing is insertable at the preset's depth, go
                # as deep as the bean depth and the margins allow, in 3 mm steps down to 5 mm
                from dataclasses import replace
                depths = [P.insert_depth] + ([d for d in np.arange(P.insert_depth - .003, .0049, -.003)]
                                             if rc.get('insert_fallback', True) else [])
                for ins in depths:
                    P_used = replace(P, insert_depth=float(ins))
                    insertable = planner.insertion_feasible(P_used)
                    for tol in (.01, .02, .03, .045):
                        def feasible(e, tol=tol):
                            mid = e.p + P.sweep_len/2*e.u
                            return np.hypot(*(mid - bowl.center[:2])) < tol and insertable(e)
                        entry = select_entry(dmap, bowl, geo.spoon.s['width'], P_used.insert_depth, P.sweep_len,
                                             cfg['scoop'], feasible=feasible)
                        if entry is not None:
                            print(f'[plan] tip drag centred within {tol*100:.0f} cm of the bowl centre')
                            break
                    if entry is not None:
                        break
                if entry is not None and P_used.insert_depth < P.insert_depth:
                    print(f'[plan] insert reduced from {P.insert_depth*1e3:.0f} to {P_used.insert_depth*1e3:.0f} mm: '
                          'the deepest that the bean depth and the margins allow here')
            if a.replay:            # run a saved trial's exact joint path (transit + clearance checks still planned here)
                from types import SimpleNamespace
                tr = json.loads(Path(a.replay).read_text())
                Qr = np.asarray(tr['Q'], float)
                entry = SimpleNamespace(p=np.asarray(tr['entry_p'], float), u=np.asarray(tr['entry_u'], float),
                                        surface_z=float(tr['entry_surface_z']), score=float(tr.get('entry_score') or 0),
                                        n_valid=1)
                plan = ([ik.fk(q[:5])[0] for q in Qr], list(tr['phases']), np.asarray(tr['dts'], float), dict(tr['plan']),
                        Qr, True, float(tr['ik_worst_pos']), float(tr['ik_worst_axis_deg']))
                print(f'[replay] {len(Qr)} waypoints from {a.replay}; scoop spot {np.round(entry.p, 3).tolist()}')
            save_debug(out, obs, bowl, fit, dmap, entry, P_used)
            rec.update(bowl_fit={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fit.items()},
                       observed_fraction=seen, bean_depth_max=float(np.nanmax(dmap.depth)))
            if entry is None:
                (out/'trial.json').write_text(json.dumps(dict(rec, aborted='no_valid_entry'), indent=1))
                if next_candidate('no plan'):
                    continue
                raise SystemExit('No valid entry: beans too shallow for this insert depth, or no clear insertion'
                                 + (' (scrape: no entry clears the bowl at these margins)' if scrape else ''))

            def timed(plan):
                """Never ask a joint to move faster than the servos can follow."""
                wps, phases, dts, info, Q, ok, pe, ae = plan
                if len(Q) > 1:
                    dq = np.abs(np.diff(Q, axis=0)).max(1)
                    dts[1:len(Q)] = np.maximum(dts[1:len(Q)], dq/rc.get('max_joint_speed', .5))
                return wps, phases, dts, info, Q, ok, pe, ae
            wps, phases, dts, info, Q, ok, pe, ae = timed(plan or plan_and_solve(planner, ik, entry, P_used))
            print(f"[plan] entry ({entry.p[0]:.3f}, {entry.p[1]:.3f}), surface {entry.surface_z*1e3:.0f} mm, score "
                  f"{entry.score*1e6:.0f}, {entry.n_valid} valid entries; IK worst {pe*1e3:.1f} mm / {ae:.1f} deg; "
                  f"{len(Q)} waypoints, {np.sum(dts[1:len(Q)]):.1f} s; approach height {info['approach_height']*100:.1f} cm")
            rec.update(entry_p=entry.p.tolist(), entry_u=entry.u.tolist(), entry_surface_z=entry.surface_z,
                       entry_score=entry.score, plan=info, ik_worst_pos=pe, ik_worst_axis_deg=ae,
                       params_used=P_used.vector())
            if not ok:
                (out/'trial.json').write_text(json.dumps(dict(rec, aborted=f'ik_failed_at_{phases[len(Q)-1]}'), indent=1))
                if next_candidate(f'IK failed in the {phases[len(Q)-1]} phase'):
                    continue
                raise SystemExit(f'IK failed in the {phases[len(Q)-1]} phase: move the bowl closer to x = '
                                 f'{rc["bowl_xy_nominal"][0]:.2f} m')
            worst = min(clear(q) for q in Q)
            bowl_arm_clear, B = None, None
            # the bowl arm (holding the bowl) is not in the planner's model: keep the whole motion (routes, dump) away
            # from its links at their current pose (Nov 24: a tilted-bowl scoop ran straight into it; the bowl arm gave
            # way, so no load or tracking error ever fired)
            if (not a.sim or a.bowl_arm_pose) and rc.get('bowl_arm_keepout', .03):   # sim: only with an explicit pose
                from feeding import bowl_arm as BA
                try:
                    if a.bowl_arm_pose:
                        hp = json.loads(Path(a.bowl_arm_pose).read_text())
                        B = BA.bowl_arm_points(BA.arm_kinematics(None, table=False), hp['q'], hp['T'])
                    else:
                        B = BA.bowl_arm_polyline_spoon_frame()
                except Exception as e:
                    B = None
                    print(f'[bowl arm] could not read it ({e}); not checked')
                if B is not None:
                    keep = float(rc.get('bowl_arm_keepout', .03))
                    # half-thicknesses: links / claws / brackets ~6 cm wide -> 30 mm; the spoon (neck, dish, tip) its
                    # half-width; the bowl arm's jaw fingers ~2 cm wide -> 10 mm
                    r_link, r_spoon, r_finger = .03, float(cfg['spoon']['width'])/2, .01
                    B_link, B_finger = B[:len(BA.LINK_BODIES)], B[len(BA.LINK_BODIES) - 1:]

                    def arm_clear(q):
                        tip, R = ik.fk(q[:5])
                        S = BA.link_polyline(env.kinematics, np.r_[q[:5], jaw_model],
                                             extra=[tip - R[:, 0]*geo.spoon.a, tip])     # dish centre, tip
                        nl = len(BA.LINK_BODIES)
                        return min(BA.polyline_distance(sp, bp) - rs - rb
                                   for sp, rs in ((S[:nl], r_link), (S[nl - 1:], r_spoon))
                                   for bp, rb in ((B_link, r_link), (B_finger, r_finger)))
                    bowl_arm_clear = arm_clear

                    def bowl_arm_where(q):
                        """The closest spoon-arm / bowl-arm point pair at q (names, mm)."""
                        tip, R = ik.fk(q[:5])
                        S = BA.link_polyline(env.kinematics, np.r_[q[:5], jaw_model], extra=[tip - R[:, 0]*geo.spoon.a, tip])
                        sn = list(BA.LINK_BODIES) + ['spoon dish', 'spoon tip']
                        bn = list(BA.LINK_BODIES) + ['fixed jaw tip', 'gripper', 'moving jaw tip']
                        i_, j_ = np.unravel_index(np.argmin(np.linalg.norm(S[:, None] - B[None], axis=2)), (len(S), len(B)))
                        return f'{sn[i_]} {np.round(S[i_]*1e3).tolist()} ~ {bn[j_]} {np.round(B[j_]*1e3).tolist()}'
            # routes: the model's self/table clearance, and the bowl-arm keep-out (as route()'s model_clear >= 3 mm)
            route_clear = model_clear if bowl_arm_clear is None else \
                (lambda q: min(model_clear(q), bowl_arm_clear(q) - keep + .003))
            def retreat_route(q_end):
                """Out of the bowl when the direct way back passes the bowl arm: first pull the spoon straight back toward
                the spoon arm and up (same orientation), then route to the observe pose from there."""
                tip, R = ik.fk(q_end[:5])
                u_r = np.r_[tip[:2], 0.]/np.linalg.norm(tip[:2])
                for back_m, up_m in ((.05, .03), (.08, .05), (.11, .07)):
                    q_r, pe, ae = ik.solve(tip - back_m*u_r + [0, 0, up_m], R[:, 0], R[:, 2], q_end)
                    if pe > .005 or ae > 5:
                        continue
                    seg = [q_end + f*(q_r - q_end) for f in np.linspace(0, 1, 21)]
                    if min(route_clear(q) for q in seg) < .003 or min(clear(q) for q in seg) < min(clear(q_end), .005):
                        continue
                    try:
                        return [q_r] + real.route(clear, q_r, q_obs, limits, rc['transit_clearance'], route_clear)
                    except ValueError:
                        continue
                raise ValueError('No clear route for the spoon between the two poses (also not via a retreat toward the arm)')
            to_start = None
            try:
                to_start = real.route(clear, q_obs, Q[0], limits, rc['transit_clearance'], route_clear)
                if a.enter_high:        # in over the bowl HIGH (the scoop's own end pose), then down onto the start
                    to_start = real.route(clear, q_obs, Q[-1], limits, rc['transit_clearance'], route_clear) + \
                        real.route(clear, Q[-1], Q[0], limits, rc['transit_clearance'], route_clear)
                    zs = [ik.fk(np.asarray(Q[-1])[:5] + f*(np.asarray(Q[0])[:5] - np.asarray(Q[-1])[:5]))[0][2] for f in np.linspace(0, 1, 21)]
                    print(f'[plan] entering from HIGH: via the lift-end pose, spoon tip {zs[0]*1e3:.0f} mm up, then down to the '
                          f'start at {zs[-1]*1e3:.0f} mm (lowest on the way {min(zs)*1e3:.0f} mm)')
                try:
                    back = real.route(clear, Q[-1], q_obs, limits, rc['transit_clearance'], route_clear)   # wait at the side
                except ValueError:
                    back = retreat_route(Q[-1])
            except ValueError as e:
                ends = dict(observe=q_obs, scoop_start=Q[0], scoop_end=Q[-1])
                print('[plan] failing leg: ' + ('in (observe -> scoop start)' if to_start is None else 'out (scoop end -> observe)'))
                for nm_, (qa, qb) in dict(straight_in=(q_obs, Q[0]), straight_out=(Q[-1], q_obs)).items():
                    lo = min(route_clear(qa + f*(qb - qa)) for f in np.linspace(0, 1, 41))
                    lc = min(clear(qa + f*(qb - qa)) for f in np.linspace(0, 1, 41))
                    print(f'[plan]   {nm_}: worst model/bowl-arm term {lo*1e3:.0f} mm, worst bowl clearance {lc*1e3:.0f} mm')
                print(f'[plan] {e}. At the ends: ' + ', '.join(
                    f'{k}: bowl {clear(q)*1e3:.0f} mm, model {model_clear(q)*1e3:.0f} mm'
                    + ('' if bowl_arm_clear is None else f', bowl arm {bowl_arm_clear(q)*1e3:.0f} mm ({bowl_arm_where(q)})')
                    for k, q in ends.items()))
                (out/'trial.json').write_text(json.dumps(dict(rec, aborted='no_route'), indent=1))
                if next_candidate('no clear route to / from the scoop'):
                    continue
                raise SystemExit('Not moving: no clear route to / from the scoop')
            print(f'[plan] lowest spoon/claw clearance over the bowl along the scoop: {worst*1e3:.0f} mm; '
                  f'transit in via {len(to_start)-1} extra pose(s), out via {len(back)-1}')
            def plan_dump(q_last):
                """Dump back into the bowl, centred: the claw moves so that, once the wrist is rolled by dump_roll, the
                dish centre sits over the bowl centre dump_height_above_rim up. --dump-side picks the pouring lip.
                Returns (clearance, roll sign, q_pre, q_dump, path) or None."""
                sp = geo.spoon
                dxy = bowl.center[:2] if a.dump_xy is None else np.array([float(v) for v in a.dump_xy.split(',')])
                target = np.r_[dxy, bowl.center[2] + (rc['dump_height_above_rim'] if a.dump_height is None else a.dump_height)]
                u_b = bowl.center[:2]/np.linalg.norm(bowl.center[:2])
                left = np.array([-u_b[1], u_b[0]])
                best, why = None, []
                for sgn in (1., -1.):
                    r_q = q_last.copy()
                    r_q[4] = np.clip(r_q[4] + sgn*rc['dump_roll'], limits[4, 0]+.02, limits[4, 1]-.02)
                    tip_r, R_r = ik.fk(r_q)
                    dish = tip_r - R_r @ sp.tip + R_r @ sp.bowl_center
                    # the beans leave over the lip the dish opening faces once rolled: shift the dish the other way by
                    # dump_shift so the pour (not the dish centre) lands over the bowl centre
                    h = R_r[:2, 2]
                    shift = np.zeros(3)
                    if np.linalg.norm(h) > 1e-6:
                        shift[:2] = -rc.get('dump_shift', 0.)*h/np.linalg.norm(h)
                    side = 'left' if h @ left > 0 else 'right'
                    if a.dump_side != 'any' and side != a.dump_side:
                        continue
                    q_d, pe, ae = ik.solve(tip_r + (target + shift - dish), R_r[:, 0], R_r[:, 2], r_q)
                    if pe > .005 or ae > 10:                # a pour only needs to be roughly rolled over
                        why.append(f'{side}: IK off {pe*1e3:.0f} mm / {ae:.0f} deg')
                        continue
                    q_pre = q_d.copy()
                    q_pre[4] = q_last[4]                      # same claw pose, wrist not yet rolled
                    path = [q_last + f*(q_pre - q_last) for f in np.linspace(0, 1, 15)] + \
                           [q_pre + f*(q_d - q_pre) for f in np.linspace(0, 1, 15)]
                    c_min = min(clear(q) for q in path)
                    why.append(f'{side}: bowl/table clearance {c_min*1e3:.0f} mm')
                    if bowl_arm_clear is not None:            # stay off the bowl arm too
                        ba = min(bowl_arm_clear(q) for q in path)
                        why[-1] += f', bowl arm {ba*1e3:.0f} mm'
                        c_min = min(c_min, ba - keep + .005)
                    if c_min > .005 and (best is None or c_min > best[0]):
                        best = (c_min, sgn, q_pre, q_d, path)
                if best is None:
                    print('[dump] no pour pose: ' + '; '.join(why))
                return best
            dump_plan = None if a.no_dump else plan_dump(Q[-1])
            if not a.no_dump:
                print('[plan] dump: ' + ('none reachable' + (f' pouring {a.dump_side}' if a.dump_side != 'any' else '')
                                         if dump_plan is None else f'wrist roll {np.degrees(dump_plan[1]*rc["dump_roll"]):+.0f} deg'
                                         + (f', pouring over the {a.dump_side} lip' if a.dump_side != 'any' else '')))
            if B is not None:
                    def dense(path, n=8):
                        P = np.atleast_2d(path)
                        return [P[0]] + [a + (b - a)*f for a, b in zip(P[:-1], P[1:]) for f in np.linspace(0, 1, n)[1:]]
                    legs = dict(transit_in=[q_obs, *to_start, Q[0]], scoop=list(Q[:len(phases)]), transit_out=[Q[-1], *back, q_obs])
                    if dump_plan is not None:
                        legs['dump'] = dump_plan[4]
                    bowl_arm_clear = arm_clear
                    worst_arm = {k: min(arm_clear(q) for q in dense(v)) for k, v in legs.items()}
                    bad = {k: v for k, v in worst_arm.items() if v < keep}
                    print('[bowl arm] closest approach of the spoon arm to the bowl arm: ' +
                          ', '.join(f'{k} {v*1e3:.0f} mm' for k, v in worst_arm.items()) + f' (keep-out {keep*1e3:.0f} mm)')
                    rec['bowl_arm_clearance'] = worst_arm
                    # where: per leg, the worst pose and the closest spoon-arm / bowl-arm points
                    sn = list(BA.LINK_BODIES) + ['spoon dish', 'spoon tip']
                    bn = list(BA.LINK_BODIES) + ['fixed jaw tip', 'gripper', 'moving jaw tip']
                    for leg, qs in legs.items():
                        qs = dense(qs)
                        cl = [arm_clear(q) for q in qs]
                        k = int(np.argmin(cl))
                        tip, R = ik.fk(qs[k][:5])
                        S = BA.link_polyline(env.kinematics, np.r_[qs[k][:5], jaw_model], extra=[tip - R[:, 0]*geo.spoon.a, tip])
                        i_, j_ = np.unravel_index(np.argmin(np.linalg.norm(S[:, None] - B[None], axis=2)), (len(S), len(B)))
                        print(f'[bowl arm]   {leg}: worst {cl[k]*1e3:.0f} mm at {k}/{len(cl)}, spoon-arm {sn[i_]} '
                              f'{np.round(S[i_]*1e3).tolist()} near bowl-arm {bn[j_]} {np.round(B[j_]*1e3).tolist()} mm')
                    if bad and a.execute:
                        (out/'trial.json').write_text(json.dumps(dict(rec, aborted='bowl_arm_too_close'), indent=1))
                        if next_candidate(f'within {min(bad.values())*1e3:.0f} mm of the bowl arm'):
                            continue
                        raise SystemExit('Not moving: the spoon arm would pass within '
                                         f'{min(bad.values())*1e3:.0f} mm of the bowl arm ({", ".join(bad)})')
            rec.update(Q=np.round(Q, 5).tolist(), dts=np.round(dts[:len(Q)], 4).tolist(), phases=phases[:len(Q)],
                       min_clearance=worst)
            for line in real.plan_summary(planner, ik, wps, phases, dts, Q):
                print('[plan] ' + line)
            if tcfg_used is not None:
                t_cap = np.cumsum(np.r_[0., dts[1:len(Q)]])
                capped = [k for k in range(len(Q)) if phases[k] in tcfg['phases']]
                if capped:
                    print(f"[torque] capped {t_cap[capped[0]]:.1f}-{t_cap[capped[-1]]:.1f} s of the path at "
                          f"{tcfg['fraction']*100:.0f}% (register {cap_dev.values(tcfg['fraction'])}); restore over "
                          f"{tcfg['ramp_out_s']} s holding the measured pose before the lift; guard: lag > "
                          f"{tcfg['max_error_deg']} deg or > {tcfg['max_temp_c']} C aborts")
            if a.sim and tb is not None:
                print('[sim] no physics check for a tilted bowl here (the MuJoCo scene bowl is flat): see '
                      'experiments/tilt_port/')
            elif a.sim:
                o = run_trial(sim_scene, P_used, seed=0, ik=SpoonIK(sim_scene.spoon, sim_scene.cfg['closed_jaw']),
                              entry_override=entry, plan=(wps, phases, dts, info, Q, ok, pe, ae),
                              torque_cap=None if tcfg_used is None else dict(tcfg_used, joints=(1, 2, 3)))
                print(f"[sim] physics of this exact joint path in the true sim bowl: {o['grams']:.1f} g lifted, "
                      f"{o['spill_g']:.1f} g spilled, max spoon-bowl force {o.get('max_spoon_bowl_force', 0):.1f} N "
                      f"{o['reason']}" + (f" (torque cap {tcfg_used['fraction']*100:.0f}% emulated)" if tcfg_used else ''))
                rec['sim_grams'], rec['sim_reason'] = o['grams'], o['reason']
                rec['sim_max_force'] = o.get('max_spoon_bowl_force', 0.)
            # ---- execute
            before = None
            touch = a.touchoff or a.touchoff_calibrate
            what = 'touch-off probe' + ('' if a.touchoff_calibrate else ' and this scoop') if touch else 'this scoop'
            if a.execute and not a.yes and input(f'Run {what}? [y/N] ').strip().lower() != 'y':
                (out/'trial.json').write_text(json.dumps(dict(rec, aborted='declined'), indent=1))
                break
            if a.weigh and not a.touchoff_calibrate:
                before = float(input('Scale reading now (g): '))
            log = []
            # ---- touch-off: slow probe along the insert, stop where the camera (or the capped joints) feel contact
            if touch:
                mode = 'floor' if scrape else 'pile'
                if mode == 'floor' and cap_dev is None and not a.allow_stiff_scrape:
                    raise SystemExit('The floor touch-off presses into the bowl: it needs --torque-cap')
                pp = real.probe_plan(planner, ik, entry, P_used, ocfg.get('probe_extra', .015),
                                     ocfg.get('probe_speed', .005), preset.get('press', .003) if scrape else None,
                                     ocfg.get('probe_slow_above', .015))
                if pp is None:
                    print('[touchoff] no clear probe path: keeping the planned surface')
                elif not a.execute:
                    print(f'[touchoff] would probe {len(pp[3])} waypoints, {pp[4]*1e3:.0f} mm past the plan at '
                          f"{ocfg.get('probe_speed', .005)*1e3:.0f} mm/s ({'sim: no wrist camera, ' if a.sim else ''}"
                          'dry run: surface kept)')
                else:
                    pw, pph, pdt, PQ, ex = pp
                    move(real.route(clear, env.get_arm_joint_positions(), PQ[0], limits, rc['transit_clearance'],
                                    model_clear))
                    env.hold(.3)
                    ref = wrist_frame(5)               # fresh reference in free air over the bowl (same lighting)
                    det, lagdet, last_eval = wrist.TouchDetector(ocfg), wrist.ContactByLag(ocfg), [0.]
                    stiffdet = wrist.ErrorJump(ocfg) if cap_dev is None else None   # stiff arm: error jumps off its trend
                    from collections import deque
                    recent, vis_log, t0 = deque(maxlen=6), [], time.monotonic()

                    def stop_when(phase, err):
                        if phase not in ('approach', 'insert', 'drag'):   # approach too: the pile may be higher than seen
                            return None
                        if wcam is not None and time.monotonic() - last_eval[0] > 1/30:
                            last_eval[0] = time.monotonic()
                            fr = wcam.read()
                            v = wrist.tip_visibility(fr, ref, view, ocfg)
                            recent.append((round(last_eval[0] - t0, 3), phase, v, fr))
                            vis_log.append((round(last_eval[0] - t0, 3), phase, round(float(v), 4)))
                            if det(v):
                                return f'camera: tip band {v:.2f} visible'
                        if cap_dev is not None and lagdet(err):
                            return f'lag: {max(err.values()):.1f} deg'
                        if stiffdet is not None and phase in ('insert', 'drag') and stiffdet(err):
                            return f'error jump: {stiffdet.last}'
                        return None
                    sched = torque.CapSchedule(cap_dev, dict(tcfg, phases=['insert', 'drag'])) if cap_dev is not None else None
                    tinfo, plog = {}, []
                    real.follow(env, PQ, pdt, jaw, plog, pph, cap=sched, stop_when=stop_when, info=tinfo,
                                sag=rc.get('sag_correction'))
                    if sched is not None and not sched.done:
                        real.stiffen_in_place(env, sched, jaw, plog, 'probe end')
                    rec['touchoff_log'] = plog
                    rec['touchoff_vis'] = vis_log           # (t s, phase, tip-band visible fraction) per camera check
                    if ref is not None:                     # pictures: reference + the last frames before the stop
                        cv2.imwrite(str(out/'probe_ref.jpg'), view.overlay(ref))
                        for j, (tt, ph, v, fr) in enumerate(recent):
                            im = view.overlay(fr)
                            cv2.putText(im, f'{tt:.2f} s {ph} tip visible {v:.3f}', (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                                        1., (0, 255, 255), 2)
                            cv2.imwrite(str(out/f'probe_{j}.jpg'), im)
                        print(f'[touchoff] saved probe_ref.jpg and probe_0..{len(recent)-1}.jpg (last = at the stop) in {out}')
                    if not tinfo.get('stopped'):
                        print(f'[touchoff] nothing felt down to {ex*1e3:.0f} mm past the plan: keeping the planned surface')
                        rec['touchoff'] = dict(fired=None)
                        q_now = env.get_arm_joint_positions()
                    else:
                        q_now = np.asarray(tinfo['q'])
                        tip_z, clr = float(ik.fk(q_now)[0][2]), real.model_floor_clearance(planner, ik, q_now)
                        meas = wrist.touch_surface(mode, tip_z, clr, ocfg.get('bias', {}))
                        ref_val = entry.surface_z - tip_z if mode == 'pile' else clr    # what the bias should be
                        rec['touchoff'] = dict(fired=tinfo['stopped'], mode=mode, tip_z=tip_z, floor_clearance=clr,
                                               measured=meas, bias_sample=ref_val, planned_surface=entry.surface_z)
                        calib.append(ref_val)
                        print(f"[touchoff] {tinfo['stopped']} at tip z {tip_z*1e3:.1f} mm (model spoon-floor clearance "
                              f"{clr*1e3:+.1f} mm); bias sample {ref_val*1e3:+.1f} mm")
                    # straight up out of the bowl (stiff again, holding the measured pose first; never back along the
                    # probe path, which runs below the surface / floor)
                    real.retreat_up(env, ik, np.asarray(q_now)[:5], jaw)
                    if rec['touchoff'].get('fired') and not a.touchoff_calibrate:
                        if mode == 'pile' and abs(meas - entry.surface_z) < .02:
                            entry.surface_z = meas
                            plan = plan_and_solve(planner, ik, entry, P_used)
                        elif mode == 'floor' and abs(meas) < .01:
                            from types import SimpleNamespace
                            shifted = Bowl(bowl.inner_rh, bowl.wall, bowl.height, bowl.center + [0, 0, meas])
                            planner = scrape_planner(SimpleNamespace(bowl=shifted, spoon=geo.spoon, cfg=geo.cfg),
                                                     preset.get('press', .003), preset.get('lift_wall', .004),
                                                     preset.get('scoop_overrides'))
                            clear = real.Clearance(planner, ik)
                            res = plan_scrape(planner, ik, P)
                            plan = None if res is None else res[2]
                        else:
                            print(f'[touchoff] measured {meas*1e3:+.1f} mm is implausible: keeping the planned surface')
                            plan = None
                        if plan is not None and plan[5]:
                            wps, phases, dts, info, Q, ok, pe, ae = timed(plan)
                            rec.update(Q=np.round(Q, 5).tolist(), dts=np.round(dts[:len(Q)], 4).tolist(),
                                       phases=phases[:len(Q)], replanned_after_touchoff=True)
                            print(f'[touchoff] replanned: {"surface" if mode == "pile" else "floor shift"} '
                                  f'{meas*1e3:+.1f} mm' + (' (world z)' if mode == 'pile' else ''))
                            back = real.route(clear, Q[-1], q_obs, limits, rc["transit_clearance"], route_clear)
                        elif plan is not None:
                            print('[touchoff] the replanned scoop has no IK solution: keeping the original plan')
                    to_start = real.route(clear, env.get_arm_joint_positions(), Q[0], limits, rc['transit_clearance'],
                                          route_clear)
                if a.touchoff_calibrate:
                    move(real.route(clear, env.get_arm_joint_positions(), q_obs, limits, rc['transit_clearance'],
                                    model_clear))
                    (out/'trial.json').write_text(json.dumps(rec, indent=1))
                    continue
            move(to_start)
            try:
                fb = rc.get('depth_feedback', {})
                ladder = real.height_ladder(ik, wps[:len(Q)], Q, fb.get('raise_steps', []), cfg['scoop']['ik_pos_tol'],
                                            cfg['scoop']['ik_axis_tol_deg']) if fb.get('enabled') else None
                sched = torque.CapSchedule(cap_dev, tcfg) if cap_dev is not None else None
                if a.photos:          # slow replay, stopping to photograph planned vs measured spoon (Rohan, Nov 27)
                    climbed = 0
                    dd = np.asarray(dts[:len(Q)], float)*a.slow
                    stops = set(np.linspace(0, len(Q) - 1, a.photos + 1).round().astype(int).tolist())
                    stops |= {k for k in range(1, len(Q)) if phases[k] != phases[k - 1]} | {len(Q) - 1}
                    stops = sorted(stops)
                    for s_, e_ in zip(stops[:-1], stops[1:]):
                        real.follow(env, Q[s_:e_ + 1], np.r_[0., dd[s_ + 1:e_ + 1]], jaw, log, phases[s_:e_ + 1],
                                    sag=rc.get('sag_correction'))
                        time.sleep(.6)
                        path_photo(env, ik, geo, Q, e_, phases[e_], entry, out, a)
                else:
                    climbed = real.follow(env, Q, dts[:len(Q)], jaw, log, phases, ladder,
                                          fb if fb.get('enabled') else None, cap=sched, sag=rc.get('sag_correction'))
                if cap_dev is not None:
                    rec['torque_writes'] = [(round(t, 3), v) for t, v in cap_dev.writes[-60:]]
                    if a.execute:
                        rb = cap_dev.read_back()
                        if rb != cap_dev.full:
                            raise ValueError(f'Torque limit not restored: read back {rb}, expected {cap_dev.full}')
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
            if wcam is not None and a.execute:    # fill estimate: dish coverage against the empty-spoon reference
                frame = wrist_frame(3)
                cv2.imwrite(str(out/'hold_wrist.jpg'), view.overlay(frame))
                if ref_cal is not None:
                    rec['dish_coverage'] = wrist.dish_coverage(frame, ref_cal, view, ocfg)
                    print(f"[fill] dish coverage {rec['dish_coverage']*100:.0f}% (wrist camera)")
            if a.weigh:
                rec['grams'] = before - float(input('Scale reading now, spoon held up (g): '))
                rec['spill_g'] = float(input('Grams of beans on the table (0 if none): ') or 0)
                print(f"[result] {rec['grams']:.1f} g lifted")
            # ---- dump back into the bowl, centred: move the claw so that, once the wrist is rolled by dump_roll, the
            # dish centre sits over the bowl centre dump_height_above_rim up; roll, hold, roll back, rejoin the lift top.
            # (Rolling in place where the lift ended would swing the dish sideways and drop beans off-centre.)
            if not a.no_dump:
                sp = geo.spoon
                best = plan_dump(Q[-1])
                if best is not None and bowl_arm_clear is not None and \
                        min(bowl_arm_clear(q) for q in best[4]) < float(rc.get('bowl_arm_keepout', .03)):
                    print('[dump] skipped: from where the lift ended the dump passes too close to the bowl arm')
                    best = None
                if best is not None:
                    c_min, sgn, q_pre, q_d, _ = best
                    move([q_pre])
                    move([q_d])                               # tilt: the dish centre is over the bowl centre
                    env.hold(rc.get('dump_hold', 1.5))
                    move([q_pre])
                    move([Q[-1]])
                    tip_d, R_d = ik.fk(q_d)
                    dish_d = tip_d - R_d @ sp.tip + R_d @ sp.bowl_center
                    print(f'[dump] shifted {rc.get("dump_shift", 0.)*1e3:.0f} mm away from the pouring lip')
                    print(f'[dump] rolled {np.degrees(sgn*rc["dump_roll"]):+.0f} deg with the dish centre '
                          f'{np.hypot(*(dish_d[:2] - bowl.center[:2]))*1e3:.0f} mm from the bowl axis, '
                          f'{(dish_d[2] - bowl.center[2])*100:.0f} cm above the rim (clearance {c_min*1e3:.0f} mm)')
                else:
                    print('[dump] skipped: no reachable centred pour pose that clears the bowl')
            move(back)
            rec['log'] = log
            (out/'trial.json').write_text(json.dumps(rec, indent=1))
            print(f'[done] scoop {n_scoop+1}/{a.scoops}; logs in {out.relative_to(ROOT)}')
            # ---- stop rule: N near-empty scoops in a row -> end the session / ask for help
            if a.stop_after_empty:
                near_empty = None
                if rec.get('dish_coverage') is not None:
                    near_empty = rec['dish_coverage'] < srule.get('empty_cover', .05)
                elif rec.get('grams') is not None:
                    near_empty = rec['grams'] < srule.get('near_empty_g', .5)
                elif a.sim:
                    near_empty = rec['sim_grams'] < srule.get('near_empty_g', .5)
                if near_empty is None:
                    print('[stop] no fill estimate for this scoop (no wrist reference / --weigh): not counted')
                elif streak.add(near_empty):
                    msg = (f'[stop] {streak.streak} near-empty scoops in a row: the bowl is nearly empty or the beans '
                           'are out of reach.')
                    if a.stop_prompt and n_scoop < n_runs - 1:
                        ans = input(msg + ' Tilt the bowl / push the beans to the centre, then Enter to continue '
                                    '(q to end): ')
                        if ans.strip().lower() == 'q':
                            break
                        streak.reset()
                    else:
                        print(msg + ' Ending the session.')
                        break
                else:
                    print(f'[stop] near empty: {near_empty} ({streak.streak}/{streak.n} in a row)')
        if calib:
            c = np.array(calib)
            print(f"[touchoff] calibration ({'floor' if scrape else 'pile'}): {len(c)} probes, bias mean "
                  f"{c.mean()*1e3:+.1f} mm, sd {c.std()*1e3:.1f} mm -> set touchoff.bias.{'floor' if scrape else 'pile'}"
                  f' = {c.mean():.4f} in {a.config}')
        if a.fold and a.execute:
            input('Hold the spoon; press Enter to open the jaw, then take the spoon away: ')
            env.open_gripper()
            input('Spoon removed? Press Enter to fold the arm to rest: ')
            env.fold_to_rest()
    finally:
        env.close()


if __name__ == '__main__':
    main()
