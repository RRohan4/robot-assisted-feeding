#!/usr/bin/env python3
"""Calibrate the ZED (NEURAL depth) and the RealSense to the robot base together, and compare ways of using depth.

The spoon arm (spoon removed, claw closed) drives through a spread of poses. At each one, both cameras capture
colour + depth: the ZED gives NEURAL depth, the RealSense its aligned depth, each a per-pixel median over a few
frames. Then you confirm or click the claw tip in every frame of each camera. A guess is pre-filled: from the
existing calibration, from a fit on the tips clicked so far, or (--prefill molmo) from Molmo2 pointing. Enter
accepts the guess.

The tip offset is fixed to the claw's known value. FK (MuJoCo) gives each tip in the base frame. For each camera,
the script tries:
  pixels              pixel-only fit
  pixels+depth        pixels and depth jointly; depth weighted by --sigma-depth-{zed,rs}
  pixels+depth affine the same, plus a fitted depth correction a*d+b for that camera
  depth from ZED      (RealSense only) its depth corrected to agree with the ZED's NEURAL depth over the whole
                      overlapping scene (dense comparison); then pixels + corrected depth
For each method, every tip is held out in turn: fit on the rest, locate the held-out tip from its pixel + depth,
and compare with FK. The best method has the lowest median held-out 3D error. The report also covers the two
cameras' agreement and a noise-weighted fusion of the two. Comparing runs with different camera placements
(--compare) is how to choose where the cameras go.

Outputs (run dir outputs/dual_cam_calib/<UTC time>/): frames, clicks.json, results.json, RESULTS.md.
  config/calibration/zed_camera.json             written (the old one backed up), best ZED method
  config/calibration/external_camera_dualcal.json RealSense candidate; external_camera.json (which the scoop
                                                  uses) is replaced only with --install-realsense (backed up)

  scripts/zed_sdk/zed_env.sh not needed: the script re-execs itself under it when the ZED is used.
  SO100_PORT=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5A7C121236-if00 \\
    .venv/bin/python experiments/dual_camera_calib.py                 # dry run: plan + model checks, no motion
    .venv/bin/python experiments/dual_camera_calib.py --execute       # move, capture, label, solve
    .venv/bin/python experiments/dual_camera_calib.py --label RUN     # relabel a saved run (no robot)
    .venv/bin/python experiments/dual_camera_calib.py --solve RUN     # re-solve from saved clicks (no GUI)
    .venv/bin/python experiments/dual_camera_calib.py --scene         # arm out of view: dense RealSense vs ZED
    .venv/bin/python experiments/dual_camera_calib.py --compare RUN1 RUN2 ...
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for path in (HERE, ROOT/'src', ROOT/'lerobot'/'src'):
    sys.path.insert(0, str(path))

from feeding import camera_calib as cc  # noqa: E402

CALIBRATION = ROOT/'config/calibration'
OUT = ROOT/'outputs/dual_cam_calib'
MAX_DEG_PER_TICK = .6
CAMERAS = ('realsense', 'zed')
EXISTING = {'realsense': CALIBRATION/'external_camera.json', 'zed': CALIBRATION/'zed_camera.json'}
MOLMO_PROMPT = 'Point to the tip of the closed robot gripper claw (the stationary jaw tip).'


# ---------------------------------------------------------------- cameras
class RealSense:
    name = 'realsense'

    def __init__(self, frames=5):
        import pyrealsense2 as rs
        self.frames = frames
        self.pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        profile = self.pipeline.start(cfg)
        self.align = rs.align(rs.stream.color)
        i = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = np.array([[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1.]])
        self.size = (i.width, i.height)
        self.depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
        for _ in range(30):
            self.pipeline.wait_for_frames()

    def preview(self):
        return np.asanyarray(self.pipeline.wait_for_frames().get_color_frame().get_data()).copy()

    def capture(self):
        """(bgr, depth m: per-pixel median over self.frames, 0 = none)"""
        for _ in range(5):                       # frames buffered during motion
            self.pipeline.wait_for_frames()
        bgr, depths = None, []
        for _ in range(self.frames):
            f = self.align.process(self.pipeline.wait_for_frames())
            bgr = np.asanyarray(f.get_color_frame().get_data()).copy()
            depths.append(np.asanyarray(f.get_depth_frame().get_data()).astype(np.float32)*self.depth_scale)
        return bgr, median_depth(depths)

    def close(self):
        self.pipeline.stop()


class Zed:
    name = 'zed'

    def __init__(self, mode='NEURAL', resolution='HD720', frames=10):
        from feeding.zed_camera import ZedCamera
        self.frames = frames
        self.cam = ZedCamera(backend='sdk', depth_mode=mode, resolution=resolution, fps=15, max_depth=3.)
        self.K, self.size, self.mode = self.cam.intrinsics, self.cam.size, mode

    def preview(self):
        return cv2.cvtColor(self.cam.grab()[0], cv2.COLOR_RGB2BGR)

    def capture(self):
        for _ in range(3):
            self.cam.grab()
        grabs = self.cam.frames(self.frames)
        return cv2.cvtColor(grabs[-1][0], cv2.COLOR_RGB2BGR), median_depth([d for _, d in grabs])

    def close(self):
        self.cam.close()


def median_depth(depths):
    d = np.stack(depths).astype(np.float32)
    d[~(d > 0)] = np.nan
    with np.errstate(all='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return np.nan_to_num(np.nanmedian(d, 0)).astype(np.float32)


def open_cameras(names, a):
    cams = []
    try:
        for n in names:
            cams.append(RealSense(a.rs_frames) if n == 'realsense' else Zed(a.zed_mode, a.zed_resolution, a.zed_frames))
    except Exception:
        for c in cams:
            c.close()
        raise
    return cams


# ---------------------------------------------------------------- motion (spoon arm only)
def move(robot, ria, goal, preview_cam):
    """ria.move with any camera as the stop window: linear joint interpolation, capped speed, q/Esc stops."""
    current = ria.read_arm(robot)[0]
    ticks = max(1, int(np.ceil(np.max(np.abs(goal-current))/MAX_DEG_PER_TICK)))
    for target in np.linspace(current, goal, ticks+1)[1:]:
        robot.send_action({f'{j}.pos': float(v) for j, v in zip(ria.ARM, target)})
        image = preview_cam.preview()
        cv2.putText(image, 'Calibrating | q/Esc: STOP', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 255), 2)
        cv2.imshow('Camera View', image)
        if cv2.waitKey(1) & 0xff in (ord('q'), 27):
            robot.send_action({f'{j}.pos': float(v) for j, v in zip(ria.ARM, ria.read_arm(robot)[0])})
            raise KeyboardInterrupt
    time.sleep(1.)


def collect(a):
    import realsense_ik as rik
    import realsense_ik_auto as ria
    names = [c for c in a.cameras.split(',') if c]
    model = ria.Model()
    robot = rik.SO100Follower(rik.SO100FollowerConfig(port=rik.ROBOT_PORT, id=rik.ROBOT_ID,
                                                      disable_torque_on_disconnect=False, max_relative_target=5.))
    cams = open_cameras(names, a)
    run = OUT/time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    try:
        robot.connect()
        start, roll, gripper = ria.read_arm(robot)
        center = ria.LOW_CENTER if a.low and a.center is None else np.array(a.center or ria.CENTER)
        max_height = a.max_height if a.max_height is not None else (ria.LOW_MAX_HEIGHT if a.low else None)
        for name, q in (('halfway', ria.HALFWAY), ('center', center)):
            if not model.safe(model.q(q, roll, gripper)):
                raise SystemExit(f'{name} pose {q} fails the model check')
        if not (model.above_table(start, ria.HALFWAY, roll, gripper) and model.path_safe(ria.HALFWAY, center, roll, gripper)):
            raise SystemExit('Route rest -> halfway -> center is not clear in the model')
        poses = ria.plan(model, center, roll, gripper, a.poses, np.random.default_rng(a.seed), candidates=1200,
                         max_height=max_height)
        print('Cameras:', names, '| start (deg):', np.round(start, 1), '| roll', round(roll, 1), '| gripper',
              round(gripper, 1), flush=True)
        for n, q in enumerate(poses):
            print(f'  pose {n:2d}:', np.round(q, 1), flush=True)
        if not a.execute:
            print(f'Dry run: {len(poses)} poses planned, nothing moved. Rerun with --execute.', flush=True)
            return None
        run.mkdir(parents=True)
        meta = dict(cameras={c.name: dict(intrinsics=c.K.tolist(), size=list(c.size),
                                          **({'mode': c.mode} if c.name == 'zed' else {})) for c in cams},
                    tag=a.tag, poses=[])
        move(robot, ria, ria.HALFWAY, cams[0])
        move(robot, ria, center, cams[0])
        previous = center
        for n, q in enumerate(poses):
            if not model.path_safe(previous, q, roll, gripper):
                print(f'pose {n}: path not clear in the model, skipped', flush=True)
                continue
            move(robot, ria, q, cams[0])
            previous = q
            arm, r, g = ria.read_arm(robot)
            k = len(meta['poses'])
            for c in cams:
                bgr, depth = c.capture()
                cv2.imwrite(str(run/f'{c.name}_color_{k:02d}.png'), bgr)
                np.save(run/f'{c.name}_depth_{k:02d}.npy', depth)
            meta['poses'].append(dict(arm_deg=arm.tolist(), roll_deg=r, gripper=g))
            (run/'poses.json').write_text(json.dumps(meta, indent=1)+'\n')     # saved as we go
            print(f'pose {n}: captured ({k+1} saved)', flush=True)
        for q in (center, ria.HALFWAY):
            if model.path_safe(previous, q, roll, gripper):
                move(robot, ria, q, cams[0])
                previous = q
        print('Holding at the halfway pose (torque stays on). Saved', run, flush=True)
        return run
    finally:
        for c in cams:
            c.close()
        cv2.destroyAllWindows()
        robot.disconnect()


# ---------------------------------------------------------------- labelling
def fk_tips(run):
    meta = json.loads((run/'poses.json').read_text())
    if 'tips_base' in meta:                          # bowl-arm runs (--from-bowl-run): tips precomputed
        return np.array(meta['tips_base']), meta
    import realsense_ik_auto as ria
    model = ria.Model()
    G = [model.kinematics.T_base_gripper(model.q(np.array(p['arm_deg']), p['roll_deg'], p['gripper']))
         for p in meta['poses']]
    return cc.tips_from_fk(G), meta


def molmo_points(paths, prompt=MOLMO_PROMPT):
    """First Molmo2 point per image (or None). Loads the model once."""
    import re
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    name = 'allenai/Molmo2-4B'
    if not hasattr(molmo_points, 'model'):          # load once per process
        print('[molmo] loading Molmo2-4B for tip guesses...', flush=True)
        molmo_points.proc = AutoProcessor.from_pretrained(name, trust_remote_code=True, dtype='auto', device_map='auto')
        molmo_points.model = AutoModelForImageTextToText.from_pretrained(name, trust_remote_code=True,
                                                                         dtype=torch.bfloat16, device_map='auto')
    proc, model = molmo_points.proc, molmo_points.model
    out = []
    for p in paths:
        image = Image.open(p).convert('RGB')
        w, h = image.size
        msgs = [{'role': 'user', 'content': [dict(type='text', text=prompt), dict(type='image', image=image)]}]
        inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_tensors='pt',
                                       return_dict=True)
        inp = {k: v.to(model.device) for k, v in inp.items()}
        with torch.inference_mode():
            ids = model.generate(**inp, max_new_tokens=64, do_sample=False)
        text = proc.tokenizer.decode(ids[0, inp['input_ids'].shape[1]:], skip_special_tokens=True)
        pt = None
        for coords in re.findall(r'coords="([^"]+)"', text):
            nums = [float(x) for x in re.findall(r'[\d.]+', coords)][1:]
            if len(nums) >= 3:
                pt = (nums[1]/1000*w, nums[2]/1000*h)
                break
        out.append(pt)
    return out


def label(run, prefill='fit'):
    """Click (or accept with Enter) the claw tip in every frame of each camera. Guesses: Molmo2 points, else a
    pixel-only fit of the tips clicked so far (from 6 on), else the existing calibration."""
    X, meta = fk_tips(run)
    clicks_path = run/'clicks.json'
    clicks = json.loads(clicks_path.read_text()) if clicks_path.exists() else {}
    for cam, info in meta['cameras'].items():
        K = np.array(info['intrinsics'])
        n = len(meta['poses'])
        paths = [run/f'{cam}_color_{i:02d}.png' for i in range(n)]
        mine = {int(k): v for k, v in clicks.get(cam, {}).items()}
        molmo = [None]*n
        if prefill == 'molmo':
            try:
                molmo = molmo_points(paths)
            except Exception as e:                  # e.g. a transformers version Molmo2 does not support
                print(f'[molmo] unavailable ({type(e).__name__}: {e}); guessing from a fit of your clicks', flush=True)
                prefill = 'fit'
        existing = (json.loads(EXISTING[cam].read_text())['T_base_camera']
                    if EXISTING[cam].exists() and meta.get('arm') != 'bowl' else None)

        def guess(i):
            if i in mine:
                return mine[i]
            if molmo[i] is not None:
                return molmo[i]
            if len(mine) >= 6:
                idx = sorted(mine)
                f = cc.fit_camera([mine[j] for j in idx], X[idx], np.full(len(idx), np.nan), K, sigma_depth=np.inf)
                return cc.project(f['T_base_camera'], K, X[i])[0][0].tolist()
            if existing is not None:
                return cc.project(np.array(existing), K, X[i])[0][0].tolist()
            return None

        win = f'{cam}: claw tip'
        point = []
        cv2.namedWindow(win)
        cv2.moveWindow(win, 40, 40)
        zoom = 2 if info['size'][0] <= 640 else 1           # RealSense frames shown 2x; scroll to zoom further
        cv2.setMouseCallback(win, lambda e, x, y, *_: point.append((int(round(x/zoom)), int(round(y/zoom))))
                             if e == cv2.EVENT_LBUTTONDOWN else None)
        i = 0
        while i < n:
            image = cv2.imread(str(paths[i]))
            g = guess(i)
            point.clear()
            if g is not None and 0 <= g[0] < image.shape[1] and 0 <= g[1] < image.shape[0]:
                point.append((int(round(g[0])), int(round(g[1]))))
            step = None
            while step is None:
                canvas = cv2.resize(image, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
                if point:
                    cv2.drawMarker(canvas, (point[-1][0]*zoom, point[-1][1]*zoom), (0, 255, 0), cv2.MARKER_CROSS, 18, 1)
                cv2.putText(canvas, f'{cam} {i+1}/{n}: click the tip of the STATIONARY jaw (where the closed jaws meet)',
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 255), 2)
                cv2.putText(canvas, 'green cross = guess | Enter accept | s skip (tip hidden) | z back | Esc quit',
                            (10, 50), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 255), 1)
                cv2.imshow(win, canvas)
                key = cv2.waitKey(20) & 0xff
                if key in (13, 10, 32) and point:
                    mine[i] = list(point[-1]); step = 1
                elif key == ord('s'):
                    mine.pop(i, None); step = 1
                elif key == ord('z') and i > 0:
                    step = -1
                elif key == 27:
                    raise KeyboardInterrupt
            i += step
            clicks[cam] = {str(k): v for k, v in sorted(mine.items())}
            clicks_path.write_text(json.dumps(clicks, indent=1)+'\n')
        cv2.destroyWindow(win)
    return clicks


def from_bowl_run(src, base_json=None):
    """Turn a scripts/calibrate_bowl_arm.py --zed capture into a dual run in the BOWL ARM's base frame: claw tips
    from its FK (measured joints + model joint offsets). Nothing from any existing camera calibration is used; only
    the joint offsets of bowl_arm_base.json (or base_json) seed the fit, which refits lift/elbow/wrist."""
    from feeding import bowl_arm as BA
    from feeding import bowl_arm_calib as BC
    src = Path(src).resolve()
    rec = json.loads((src/'poses.json').read_text())
    if 'zed' not in rec:
        print('[bowl run] no ZED frames in this run (captured without --zed): RealSense only', flush=True)
    base = json.loads(Path(base_json or BA.BASE_CAL).read_text())
    off = np.array(base['model_joint_offsets_deg'], float)
    kin = BA.arm_kinematics(None)
    tips = BC.tips_for(kin, [p['q_measured'] for p in rec['poses']], off)
    run = OUT/f'{src.name}_bowlarm'
    run.mkdir(parents=True, exist_ok=True)
    cams = dict(realsense=dict(intrinsics=rec['intrinsics'], size=[640, 480]))
    if 'zed' in rec:
        cams['zed'] = rec['zed']
    for k, p in enumerate(rec['poses']):
        for name, files in (('realsense', (p['color'], p['depth'])),
                            ('zed', (f'zed_color_{p["index"]:02d}.png', f'zed_depth_{p["index"]:02d}.npy'))):
            if name not in cams:
                continue
            for f, kind in zip(files, ('color', 'depth')):
                dst = run/f'{name}_{kind}_{k:02d}{Path(f).suffix}'
                if not dst.exists():
                    dst.symlink_to(src/f)
    meta = dict(cameras=cams, tag=f'bowl arm {BA.SERIAL}, run {src.name}', poses=rec['poses'],
                tips_base=tips.tolist(), arm='bowl', frame='bowl arm base (SO-101 model base frame)',
                offsets_prior_deg=off.tolist(), offsets_prior_source=str(base_json or BA.BASE_CAL), source=str(src))
    (run/'poses.json').write_text(json.dumps(meta, indent=1)+'\n')
    print(f'[bowl run] {len(tips)} poses -> {run}', flush=True)
    return run


# ---------------------------------------------------------------- solving
def camera_data(run, cam, clicks, X):
    idx = sorted(int(k) for k in clicks.get(cam, {}))
    px = np.array([clicks[cam][str(i)] for i in idx], float)
    d = np.array([cc.tip_depth(np.load(run/f'{cam}_depth_{i:02d}.npy'), *clicks[cam][str(i)]) for i in idx])
    return np.array(idx), px, X[idx], d


def summarise(loo, fit):
    e = loo['point_err_m']
    return dict(loo_point_err_mm_median=float(1e3*np.nanmedian(e)) if np.isfinite(e).any() else None,
                loo_point_err_mm_p90=float(1e3*np.nanpercentile(e, 90)) if np.isfinite(e).any() else None,
                loo_pixel_err_px_median=float(np.nanmedian(loo['pixel_err_px'])),
                fit_pixel_err_px_median=float(np.median(fit['pixel_err_px'])),
                fit_depth_res_mm_median=float(1e3*np.nanmedian(np.abs(fit['depth_res_m'])))
                if np.isfinite(fit['depth_res_m']).any() else None,
                depth_a=fit['depth_a'], depth_b_mm=1e3*fit['depth_b'],
                camera_position_m=np.round(fit['T_base_camera'][:3, 3], 4).tolist())


def solve(run, a):
    if json.loads((run/'poses.json').read_text()).get('arm') == 'bowl':
        return solve_joint(run, a)
    X, meta = fk_tips(run)
    clicks = json.loads((run/'clicks.json').read_text())
    sig_d = {'zed': a.sigma_depth_zed, 'realsense': a.sigma_depth_rs}
    data, results, fits, loos = {}, {}, {}, {}
    for cam, info in meta['cameras'].items():
        idx, px, Xc, d = camera_data(run, cam, clicks, X)
        if len(idx) < 6:
            print(f'{cam}: only {len(idx)} tips labelled, skipped', flush=True)
            continue
        K = np.array(info['intrinsics'])
        data[cam] = (idx, px, Xc, d, K)
        methods = {'pixels': dict(sigma_depth=np.inf),
                   'pixels+depth': dict(sigma_depth=sig_d[cam]),
                   'pixels+depth affine': dict(sigma_depth=sig_d[cam], depth_model='affine')}
        for m, kw in methods.items():
            kw = dict(sigma_px=a.sigma_px, **kw)
            fits[cam, m] = cc.fit_camera(px, Xc, d, K, **kw)
            loos[cam, m] = cc.leave_one_out(px, Xc, d, K, **kw)
            results.setdefault(cam, {})[m] = summarise(loos[cam, m], fits[cam, m])

    # RealSense depth corrected to the ZED's NEURAL depth over the whole overlapping scene
    if 'realsense' in data and 'zed' in data:
        zbest = best_method(results['zed'])
        zf, rf = fits['zed', zbest], fits['realsense', 'pixels+depth affine']   # RS geometry free of its depth bias
        zK, rK = data['zed'][4], data['realsense'][4]
        rsize = meta['cameras']['realsense']['size']
        box = cc.workspace_box(X)
        meas, ref = [], []
        for i in range(len(meta['poses'])):
            zd = cc.correct_depth(np.load(run/f'zed_depth_{i:02d}.npy'), zf['depth_a'], zf['depth_b'])
            zd[~(np.load(run/f'zed_depth_{i:02d}.npy') > 0)] = 0
            ref.append(cc.depth_in_other_camera(zd, zK, zf['T_base_camera'], rK, rf['T_base_camera'], rsize, box=box))
            meas.append(np.load(run/f'realsense_depth_{i:02d}.npy'))
        dm = cc.fit_depth_map(np.stack(meas), np.stack(ref))
        results['realsense_vs_zed_dense'] = dm
        print(f'[dense] RealSense vs ZED ({zbest}): zed = {dm["a"]:.4f}*rs {1e3*dm["b"]:+.1f} mm over {dm["n"]} px, '
              f'residual std {dm["res_std_mm"]:.1f} mm', flush=True)
        if np.isfinite(dm['a']):
            idx, px, Xc, d, K = data['realsense']
            dz = cc.correct_depth(d, dm['a'], dm['b'])
            kw = dict(sigma_px=a.sigma_px, sigma_depth=a.sigma_depth_rs)
            f = cc.fit_camera(px, Xc, dz, K, **kw)
            f['depth_a'], f['depth_b'] = dm['a'], dm['b']           # stored as the RealSense correction
            loo = cc.leave_one_out(px, Xc, dz, K, **kw)
            fits['realsense', 'depth from ZED'], loos['realsense', 'depth from ZED'] = f, loo
            s = summarise(loo, f)
            results['realsense']['depth from ZED'] = s

    best = {cam: best_method(results[cam]) for cam in data}
    # cross-camera agreement and fusion on poses both cameras labelled (held-out locations, so no self-fit)
    if len(best) == 2:
        common = sorted(set(data['zed'][0]) & set(data['realsense'][0]))
        P, sig = {}, {}
        for cam in best:
            idx = list(data[cam][0])
            P[cam] = np.array([loos[cam, best[cam]]['located_base'][idx.index(i)] for i in common])
            sig[cam] = 1e-3*results[cam][best[cam]]['loo_point_err_mm_median']
        Xi = X[common]
        fused = np.array([cc.fuse_points([P['zed'][k], P['realsense'][k]], [sig['zed'], sig['realsense']])
                          for k in range(len(common))])
        agree = np.linalg.norm(P['zed']-P['realsense'], axis=1)
        results['cross'] = dict(poses=len(common),
                                zed_vs_realsense_mm_median=float(1e3*np.nanmedian(agree)),
                                fused_point_err_mm_median=float(1e3*np.nanmedian(np.linalg.norm(fused-Xi, axis=1))),
                                fused_point_err_mm_p90=float(1e3*np.nanpercentile(np.linalg.norm(fused-Xi, axis=1), 90)),
                                weights={c: float(1/sig[c]**2/sum(1/s**2 for s in sig.values())) for c in sig})
    results['best'] = best
    (run/'results.json').write_text(json.dumps(dict(clicks=clicks, settings=vars(a) | {'cameras': list(data)},
                                                    results=results), indent=1, default=str)+'\n')
    write_report(run, results, meta)
    if not a.no_save:
        save_calibrations(run, a, data, fits, best, results)
    return results


def solve_joint(run, a):
    """Bowl-arm runs: both cameras + the arm's lift/elbow/wrist offsets in ONE fit, in the bowl arm's base frame."""
    from feeding import bowl_arm as BA
    from feeding import bowl_arm_calib as BC
    meta = json.loads((run/'poses.json').read_text())
    clicks = json.loads((run/'clicks.json').read_text())
    kin = BA.arm_kinematics(None)
    Q = [p['q_measured'] for p in meta['poses']]
    prior = np.array(meta['offsets_prior_deg'], float)

    fit_idx = [1, 2, 3, 4] if a.fit_roll else [1, 2, 3]     # lift, elbow, wrist flex (+ wrist roll)
    sig_off = np.array([a.offset_sigma]*3 + ([a.roll_sigma] if a.fit_roll else []))

    def tips_fn(off_fit):
        o = prior.copy()
        o[fit_idx] = off_fit
        return BC.tips_for(kin, Q, o)

    obs = {}
    for cam, info in meta['cameras'].items():
        idx = np.array(sorted(int(k) for k, v in clicks.get(cam, {}).items() if v is not None))
        if len(idx) < 6:
            print(f'{cam}: only {len(idx)} tips labelled, left out', flush=True)
            continue
        px = np.array([clicks[cam][str(i)] for i in idx], float)
        d = np.array([cc.tip_depth(np.load(run/f'{cam}_depth_{i:02d}.npy'), *clicks[cam][str(i)]) for i in idx])
        pre = {'zed': a.zed_depth_correction, 'realsense': a.rs_depth_correction}[cam]
        if pre:                                          # e.g. from experiments/board_camera_link.py
            d = pre[0]*d + pre[1]
        obs[cam] = (idx, px, d, np.array(info['intrinsics']))
    if not obs:
        raise SystemExit('No camera has 6 labelled tips')
    sd = {'zed': a.sigma_depth_zed, 'realsense': a.sigma_depth_rs}
    methods = {'pixels': dict(sigma_depth={}),
               'pixels+depth': dict(sigma_depth=sd),
               'pixels+depth, RealSense depth fitted': dict(sigma_depth=sd, depth_model={'realsense': 'affine'}),
               'pixels+depth, both depths fitted': dict(sigma_depth=sd, depth_model={'realsense': 'affine', 'zed': 'affine'})}
    if 'realsense' not in obs:
        methods.pop('pixels+depth, RealSense depth fitted')
    off0 = prior[fit_idx].copy()
    if a.fit_roll:     # wrist roll: the tip is ~13.6 mm off the roll axis, so a quarter-turn error is ~19 mm at the tip;
        starts = []    # try the prior and quarter / half turns from it, keep the lowest cost
        for dr in (0, 90, -90, 180):
            o = off0.copy()
            o[3] += dr
            f = cc.fit_joint(obs, tips_fn, o, off_sigma_deg=np.r_[sig_off[:3], 1e3], sigma_px=a.sigma_px,
                             sigma_depth=sd)
            starts.append((f['cost'], dr, f['offsets_deg'][3]))
            print(f'[roll] start prior{dr:+d}: cost {f["cost"]:.1f}, roll offset -> {f["offsets_deg"][3]:.1f} deg', flush=True)
        off0[3] = min(starts)[2]
        print(f'[roll] using {off0[3]:.1f} deg (prior {prior[4]:.1f}) as the roll centre', flush=True)
    results, fulls = {}, {}
    for m, kw in methods.items():
        full, located, fk = cc.leave_one_pose_out(obs, tips_fn, off0, sigma_px=a.sigma_px, off_sigma_deg=sig_off, **kw)
        fulls[m] = full
        err = {c: np.linalg.norm(located[c] - fk, axis=1) for c in obs}
        sig = {c: np.nanmedian(err[c]) for c in obs}
        fused = np.array([cc.fuse_points([located[c][i] for c in obs], [sig[c] for c in obs]) for i in range(len(fk))])
        fe = np.linalg.norm(fused - fk, axis=1)
        r = dict(offsets_deg=np.round(full['offsets_deg'], 2).tolist(), cams={},
                 fused_mm_median=float(1e3*np.nanmedian(fe)), fused_mm_p90=float(1e3*np.nanpercentile(fe, 90)))
        for c in obs:
            fc = full['cams'][c]
            r['cams'][c] = dict(loo_point_err_mm_median=float(1e3*sig[c]),
                                loo_point_err_mm_p90=float(1e3*np.nanpercentile(err[c], 90)),
                                fit_pixel_err_px_median=float(np.median(fc['pixel_err_px'])),
                                fit_depth_res_mm_median=float(1e3*np.nanmedian(np.abs(fc['depth_res_m']))),
                                depth_a=fc['depth_a'], depth_b_mm=1e3*fc['depth_b'],
                                camera_position_m=np.round(fc['T_base_camera'][:3, 3], 4).tolist())
        if len(obs) == 2:
            r['zed_vs_realsense_mm_median'] = float(1e3*np.nanmedian(np.linalg.norm(located['zed']-located['realsense'], axis=1)))
        results[m] = r
        print(f'[{m}] fused {r["fused_mm_median"]:.1f} mm; ' + '; '.join(
            f'{c} {r["cams"][c]["loo_point_err_mm_median"]:.1f} mm / {r["cams"][c]["fit_pixel_err_px_median"]:.1f} px'
            for c in obs) + f'; offsets {r["offsets_deg"]}', flush=True)
    best = min(results, key=lambda m: results[m]['fused_mm_median'])
    out = dict(best=best, methods=results)
    if len(obs) == 2:                  # dense check of the best fit: RealSense depth vs ZED depth in the workspace
        f = fulls[best]['cams']
        box = cc.workspace_box(fulls[best]['tips'])
        meas, ref = [], []
        for i in range(len(meta['poses'])):
            z = np.load(run/f'zed_depth_{i:02d}.npy')
            za, zb = a.zed_depth_correction or (1., 0.)
            z = np.where(z > 0, f['zed']['depth_a']*(za*z + zb) + f['zed']['depth_b'], 0)
            ref.append(cc.depth_in_other_camera(z, obs['zed'][3], f['zed']['T_base_camera'], obs['realsense'][3],
                                                f['realsense']['T_base_camera'], meta['cameras']['realsense']['size'], box=box))
            m = np.load(run/f'realsense_depth_{i:02d}.npy')
            ra, rb = a.rs_depth_correction or (1., 0.)
            meas.append(np.where(m > 0, f['realsense']['depth_a']*(ra*m + rb) + f['realsense']['depth_b'], 0))
        out['realsense_vs_zed_dense'] = cc.fit_depth_map(np.stack(meas), np.stack(ref))
    (run/'results.json').write_text(json.dumps(dict(clicks=clicks, results=out), indent=1, default=float)+'\n')
    lines = [f'# Joint calibration, bowl arm frame: {run.name}', '',
             'Both cameras + the bowl arm\'s lift/elbow/wrist offsets in one fit. Held-out = each pose left out of the '
             'fit, its tip located from pixel + depth, compared with FK.', '',
             '| method | camera | held-out 3D median mm | p90 mm | fit px | depth a | depth b mm | fused mm |', '|---|---|---|---|---|---|---|---|']
    for m, r in results.items():
        for c, x in r['cams'].items():
            lines.append(f'| {m}{" **(best)**" if m == best else ""} | {c} | {x["loo_point_err_mm_median"]:.1f} | '
                         f'{x["loo_point_err_mm_p90"]:.1f} | {x["fit_pixel_err_px_median"]:.1f} | {x["depth_a"]:.4f} | '
                         f'{x["depth_b_mm"]:.1f} | {r["fused_mm_median"]:.1f} |')
    if 'realsense_vs_zed_dense' in out:
        dm = out['realsense_vs_zed_dense']
        lines += ['', f'Dense check (best fit, workspace box): zed = {dm["a"]:.4f} x rs {1e3*dm["b"]:+.1f} mm, residual '
                  f'std {dm["res_std_mm"]:.1f} mm over {dm["n"]} px; by depth: {dm["by_depth"]}']
    (run/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines), flush=True)
    if not a.no_save:
        stamp = time.strftime('%Y%m%dT%H%M%S')
        for c, fc in fulls[best]['cams'].items():
            t = CALIBRATION/f'{c}_bowlarm.json'
            if t.exists():
                shutil.copy(t, t.with_name(f'{t.stem}_backup_{stamp}.json'))
            off = prior.copy()
            off[fit_idx] = fulls[best]['offsets_deg']
            dc = dict(a=fc['depth_a'], b=fc['depth_b'], applies='depth_true = a*depth + b')
            pre = {'zed': a.zed_depth_correction, 'realsense': a.rs_depth_correction}[c]
            if pre:                                       # pre-applied correction composed with any fitted one
                a0, b0 = pre
                dc = dict(a=fc['depth_a']*a0, b=fc['depth_a']*b0 + fc['depth_b'], applies='depth_true = a*depth + b',
                          includes_checkerboard_correction=[a0, b0])
            t.write_text(json.dumps(dict(
                frame='bowl arm base (SO-101 model base frame); NOT the spoon-arm base frame', T_base_camera=fc['T_base_camera'].tolist(),
                intrinsics=obs[c][3].tolist(), depth_correction=dc,
                bowl_arm_joint_offsets_deg=off.tolist(), tip_offset_gripperframe_m=BA.TIP_OFFSET.tolist(),
                method=best, held_out=results[best]['cams'][c], fused_mm_median=results[best]['fused_mm_median'],
                source=str(run.relative_to(ROOT))), indent=1)+'\n')
            print(f'saved {t.relative_to(ROOT)}', flush=True)
    return out


def best_method(res):
    ok = {m: r['loo_point_err_mm_median'] for m, r in res.items() if r.get('loo_point_err_mm_median') is not None}
    return min(ok, key=ok.get) if ok else 'pixels'


def write_report(run, results, meta):
    lines = [f'# Dual camera calibration: {run.name}', '', f'Tag: {meta.get("tag")}', '',
             'Held-out (leave-one-out) errors against FK. "3D" locates the tip from its pixel + depth.', '',
             '| camera | method | 3D median mm | 3D p90 mm | pixel px | depth a | depth b mm | camera position m |',
             '|---|---|---|---|---|---|---|---|']
    for cam in CAMERAS:
        for m, r in results.get(cam, {}).items():
            mark = ' **(best)**' if results['best'].get(cam) == m else ''
            f = lambda v, p=1: '-' if v is None else f'{v:.{p}f}'
            lines.append(f'| {cam} | {m}{mark} | {f(r["loo_point_err_mm_median"])} | {f(r["loo_point_err_mm_p90"])} | '
                         f'{f(r["loo_pixel_err_px_median"])} | {f(r["depth_a"], 4)} | {f(r["depth_b_mm"])} | '
                         f'{r["camera_position_m"]} |')
    if 'realsense_vs_zed_dense' in results:
        d = results['realsense_vs_zed_dense']
        lines += ['', f'Dense RealSense vs ZED: zed = {d["a"]:.4f} x rs {1e3*d["b"]:+.1f} mm over {d["n"]} px, '
                  f'residual std {d["res_std_mm"]:.1f} mm.', '', 'Mean (ZED - RealSense) by RealSense depth: ' +
                  ', '.join(f'{b["depth_m"]:.1f} m: {b["mean_diff_mm"]:+.1f} mm' for b in d['by_depth'])]
    if 'cross' in results:
        c = results['cross']
        lines += ['', f'Both cameras, {c["poses"]} poses: ZED and RealSense tips agree to {c["zed_vs_realsense_mm_median"]:.1f} mm '
                  f'(median). Noise-weighted fusion: {c["fused_point_err_mm_median"]:.1f} mm median, '
                  f'{c["fused_point_err_mm_p90"]:.1f} mm p90 against FK (weights {c["weights"]}).']
    lines += ['', 'FK itself is only good to a few mm (servo backlash, lag), so errors near that are the floor.']
    (run/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines), flush=True)


def save_calibrations(run, a, data, fits, best, results):
    stamp = time.strftime('%Y%m%dT%H%M%S')
    for cam, m in best.items():
        f, K = fits[cam, m], data[cam][4]
        rec = dict(T_base_camera=f['T_base_camera'].tolist(), intrinsics=K.tolist(),
                   tip_offset_gripperframe_m=cc.TIP_OFFSET_GRIPPERFRAME_M.tolist(),
                   depth_correction=dict(a=f['depth_a'], b=f['depth_b'], applies='depth_true = a*depth + b'),
                   reprojection_error_px=f['pixel_err_px'].tolist(), method=m, held_out=results[cam][m],
                   source=str(run.relative_to(ROOT)))
        if cam == 'zed':
            rec['depth_mode'] = json.loads((run/'poses.json').read_text())['cameras']['zed'].get('mode')
            targets = [CALIBRATION/'zed_camera.json']
        else:
            targets = [CALIBRATION/'external_camera_dualcal.json'] + ([EXISTING['realsense']] if a.install_realsense else [])
        for t in targets:
            if t.exists():
                shutil.copy(t, t.with_name(f'{t.stem}_backup_{stamp}.json'))
            t.write_text(json.dumps(rec, indent=1)+'\n')
            print(f'saved {t.relative_to(ROOT)} ({cam}, {m})', flush=True)


# ---------------------------------------------------------------- dense scene check (no arm motion)
def scene(a):
    """Arm out of view: capture both cameras and compare RealSense depth with ZED depth rendered into the RealSense
    image, using the saved calibrations."""
    cams = {c.name: c for c in open_cameras(['realsense', 'zed'], a)}
    out = OUT/('scene_'+time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()))
    out.mkdir(parents=True)
    try:
        caps = {n: c.capture() for n, c in cams.items()}
    finally:
        for c in cams.values():
            c.close()
    cal = {n: json.loads(EXISTING[n].read_text()) for n in cams}
    if (CALIBRATION/'external_camera_dualcal.json').exists() and not a.use_installed:
        cal['realsense'] = json.loads((CALIBRATION/'external_camera_dualcal.json').read_text())
    for n, (bgr, d) in caps.items():
        cv2.imwrite(str(out/f'{n}_color.png'), bgr)
        np.save(out/f'{n}_depth.npy', d)
    zc = cal['zed'].get('depth_correction', {})
    zd = caps['zed'][1].copy()
    zd = np.where(zd > 0, cc.correct_depth(zd, zc.get('a', 1.), zc.get('b', 0.)), 0)
    rs = cams['realsense']
    ref = cc.depth_in_other_camera(zd, np.array(cal['zed']['intrinsics']), np.array(cal['zed']['T_base_camera']),
                                   rs.K, np.array(cal['realsense']['T_base_camera']), rs.size)
    dm = cc.fit_depth_map(caps['realsense'][1], ref)
    diff = ref - caps['realsense'][1]
    diff[~(caps['realsense'][1] > 0)] = np.nan
    vis = cv2.applyColorMap(np.clip(127 + np.nan_to_num(diff)*1e3*4, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    vis[~np.isfinite(diff)] = 0
    cv2.imwrite(str(out/'zed_minus_realsense_4px_per_mm.png'), vis)
    (out/'results.json').write_text(json.dumps(dm, indent=1)+'\n')
    print(f'[scene] zed = {dm["a"]:.4f}*rs {1e3*dm["b"]:+.1f} mm over {dm["n"]} px, residual std '
          f'{dm["res_std_mm"]:.1f} mm; by depth: {dm["by_depth"]} -> {out}', flush=True)


def compare(runs):
    rows = ['| run | tag | camera | best method | 3D median mm | 3D p90 mm | camera position m | fused mm |',
            '|---|---|---|---|---|---|---|---|']
    for r in runs:
        r = Path(r)
        res = json.loads((r/'results.json').read_text())['results']
        tag = json.loads((r/'poses.json').read_text()).get('tag')
        for cam, m in res['best'].items():
            s = res[cam][m]
            fused = res.get('cross', {}).get('fused_point_err_mm_median')
            rows.append(f'| {r.name} | {tag} | {cam} | {m} | {s["loo_point_err_mm_median"]:.1f} | '
                        f'{s["loo_point_err_mm_p90"]:.1f} | {s["camera_position_m"]} | '
                        f'{"-" if fused is None else f"{fused:.1f}"} |')
    print('\n'.join(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cameras', default='realsense,zed', help='comma list; first one is the motion preview')
    ap.add_argument('--execute', action='store_true', help='move the spoon arm and capture')
    ap.add_argument('--poses', type=int, default=20)
    ap.add_argument('--center', type=float, nargs=4, default=None, help='pose (deg) to spread around')
    ap.add_argument('--low', action='store_true', help='low, flat poses (claw ~10 cm above the table)')
    ap.add_argument('--max-height', type=float, default=None)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default=None, help='free text saved with the run, e.g. the camera placement')
    ap.add_argument('--zed-mode', default='NEURAL', help='NEURAL, NEURAL_PLUS, NEURAL_LIGHT')
    ap.add_argument('--zed-resolution', default='HD720')
    ap.add_argument('--zed-frames', type=int, default=10, help='ZED frames per depth median')
    ap.add_argument('--rs-frames', type=int, default=10, help='RealSense frames per depth median')
    ap.add_argument('--prefill', default='fit', choices=['fit', 'molmo'], help='tip guesses for labelling')
    ap.add_argument('--sigma-px', type=float, default=1.)
    ap.add_argument('--sigma-depth-zed', type=float, default=.002, help='m; ZED NEURAL depth trusted more')
    ap.add_argument('--sigma-depth-rs', type=float, default=.005, help='m')
    ap.add_argument('--install-realsense', action='store_true', help='also overwrite external_camera.json')
    ap.add_argument('--no-save', action='store_true', help='solve and report only; write nothing to config/')
    ap.add_argument('--label', help='relabel + solve a saved run')
    ap.add_argument('--solve', help='solve a saved run from its clicks.json')
    ap.add_argument('--scene', action='store_true', help='dense RealSense vs ZED check, no arm motion')
    ap.add_argument('--use-installed', action='store_true', help='--scene: use external_camera.json, not dualcal')
    ap.add_argument('--compare', nargs='+', help='summarise solved runs')
    ap.add_argument('--from-bowl-run', metavar='DIR', help='a scripts/calibrate_bowl_arm.py --zed capture: convert, '
                    'label (both cameras), solve')
    ap.add_argument('--zed-depth-correction', type=float, nargs=2, metavar=('A', 'B'), default=None,
                    help='apply depth_true = A*depth + B to ZED depth before the fit (zed_checker_depth.py)')
    ap.add_argument('--rs-depth-correction', type=float, nargs=2, metavar=('A', 'B'), default=None,
                    help='apply depth_true = A*depth + B to RealSense depth before the fit')
    ap.add_argument('--fit-roll', action=argparse.BooleanOptionalAction, default=True,
                    help='bowl-arm runs: also fit the wrist-roll offset (multi-start over quarter turns)')
    ap.add_argument('--offset-sigma', type=float, default=5., help='prior on lift/elbow/wrist offsets (deg)')
    ap.add_argument('--roll-sigma', type=float, default=30., help='prior on the roll offset around its best start (deg)')
    ap.add_argument('--bowl-base', default=None, help='--from-bowl-run: bowl-arm base calibration (default bowl_arm_base.json)')
    a = ap.parse_args()
    if a.from_bowl_run:
        run = from_bowl_run(a.from_bowl_run, a.bowl_base)
        label(run, a.prefill)
        return solve(run, a)
    if a.compare:
        return compare(a.compare)
    if a.solve:
        return solve(Path(a.solve).resolve(), a)
    if a.label:
        run = Path(a.label).resolve()
        label(run, a.prefill)
        return solve(run, a)
    if a.scene or 'zed' in a.cameras:
        from feeding.zed_camera import use_sdk_env
        use_sdk_env()                                # re-execs under scripts/zed_sdk/zed_env.sh if needed
    if a.scene:
        return scene(a)
    run = collect(a)
    if run is not None:
        label(run, a.prefill)
        solve(run, a)


if __name__ == '__main__':
    main()
