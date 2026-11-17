#!/usr/bin/env python3
"""Scan the red bowl with the D435 and build a metric mesh of it.

  capture  live view; SPACE saves a snapshot (colour + depth), q quits.
           Each snapshot is checked straight away and reported as a good or
           bad view. Hold the bowl ~35-50 cm from the camera with its opening
           tilted towards the lens, so you can see well into it.
  build    reads every snapshot in the folder and writes bowl.ply / bowl.obj,
           bowl_profile.json (dimensions, profile curves), frame_poses.npz and
           report.png into <folder>/model.

The camera can stay where it is (its calibration is untouched) or be moved
around a still bowl: only the bowl's pose relative to the camera matters.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from feeding.bowl_scan import (Intrinsics, Segmentation, T_camera_bowl, axis_hypotheses,  # noqa: E402
                               bowl_mask, build_model, elevation_deg, frame_points, profile_coords, revolve,
                               save_model, _angle)


def seg_from(args):
    return Segmentation(hue_tol=args.hue_tol, sat_min=args.sat_min)


# --------------------------------------------------------------------------- capture

def open_camera(width=848, height=480, fps=30):
    import pyrealsense2 as rs
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
    cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    device = cfg.resolve(rs.pipeline_wrapper(pipe)).get_device()
    sensor = device.first_depth_sensor()
    # 0.1 mm depth units; projector on at its default power (max power saturates on the red plastic)
    for option, value in ((rs.option.depth_units, .0001), (rs.option.emitter_enabled, 1.)):
        if sensor.supports(option):
            sensor.set_option(option, value)
    profile = pipe.start(cfg)
    i = profile.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
    K = Intrinsics(i.fx, i.fy, i.ppx, i.ppy, i.width, i.height)
    scale = profile.get_device().first_depth_sensor().get_depth_scale()
    align = rs.align(rs.stream.depth)  # colour resampled onto the depth pixels; depth stays untouched
    for _ in range(30):  # auto-exposure
        pipe.wait_for_frames()

    def grab():
        frames = align.process(pipe.wait_for_frames())
        raw = np.asanyarray(frames.get_depth_frame().get_data()).copy()
        return np.asanyarray(frames.get_color_frame().get_data()).copy(), raw
    meta = dict(intrinsics=K.__dict__, depth_scale=scale, serial=device.get_info(rs.camera_info.serial_number),
                created=time.strftime('%Y-%m-%d %H:%M:%S'))
    return grab, pipe.stop, K, scale, meta


def check_view(bgr, depth, K, seg):
    f = frame_points(bgr, depth, K, seg=seg)
    if f is None:
        return False, 'bowl not found (move it into view, 35-50 cm away)'
    hyps = axis_hypotheses(f.points[f.sparse], f.normals[f.sparse])
    if not hyps:
        return False, 'no axis found'
    spread = max(_angle(h.a, hyps[0].a) for h in hyps)
    elev = elevation_deg(hyps[0])
    if spread > 3:
        return False, 'axis ambiguous: show more of the inside (tilt the opening towards the camera)'
    if elev < 40:
        return False, f'only {elev:.0f} deg into the bowl: tilt the opening further towards the camera'
    return True, f'good: looking {elev:.0f} deg into the bowl'


def capture(args):
    out = Path(args.folder)
    (out/'frames').mkdir(parents=True, exist_ok=True)
    grab, stop, K, scale, meta = open_camera()
    (out/'meta.json').write_text(json.dumps(meta, indent=1))
    seg = seg_from(args)
    saved = len(list((out/'frames').glob('*_depth.png')))
    good = 0
    last_msg = 'SPACE: snapshot   q: quit'
    print(f'Saving to {out}. {last_msg}', flush=True)
    try:
        auto_next = time.time()
        while True:
            bgr, raw = grab()
            depth = raw*scale
            mask = bowl_mask(bgr, depth, seg)
            view = bgr.copy()
            view[mask] = (.5*view[mask] + .5*np.array([0, 255, 0])).astype(np.uint8)
            dist = np.median(depth[mask]) if mask.any() else 0
            warn = ('bowl not found' if not mask.any() else 'too close' if dist < .3 else
                    'too far' if dist > .7 else '')
            cv2.putText(view, f'{saved} saved ({good} good)  bowl at {dist*100:.0f} cm  {warn}', (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 255) if warn else (0, 200, 0), 2)
            cv2.putText(view, last_msg, (10, view.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
            key = -1
            if args.auto:
                if time.time() >= auto_next:
                    key, auto_next = 32, time.time() + args.auto_interval
            else:
                cv2.imshow('scan bowl', view)
                key = cv2.waitKey(1) & 0xff
            if key in (ord('q'), 27):
                break
            if key == 32:
                name = f'{saved:04d}'
                cv2.imwrite(str(out/'frames'/f'{name}_color.png'), bgr)
                cv2.imwrite(str(out/'frames'/f'{name}_depth.png'), raw)
                ok, msg = check_view(bgr, depth, K, seg)
                saved += 1
                good += ok
                last_msg = f'#{name}: {msg}'
                print(last_msg, flush=True)
                if args.auto and saved >= args.auto:
                    break
    finally:
        stop()
        cv2.destroyAllWindows()
    print(f'{saved} snapshots ({good} good views into the bowl) in {out}')


# --------------------------------------------------------------------------- build

def load(folder, seg, log=print):
    meta = json.loads((folder/'meta.json').read_text())
    K = Intrinsics(**meta['intrinsics'])
    frames, images = [], {}
    for path in sorted((folder/'frames').glob('*_depth.png')):
        i = int(path.name.split('_')[0])
        bgr = cv2.imread(str(path).replace('_depth.png', '_color.png'))
        depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)*meta['depth_scale']
        f = frame_points(bgr, depth, K, index=i, seg=seg)
        if f is None:
            log(f'  frame {i}: bowl not found')
            continue
        frames.append(f)
        images[i] = bgr
    return K, frames, images


def report(model, frames, images, K, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    by_index = {f.index: f for f in frames}
    used = sorted(model.poses)
    fig = plt.figure(figsize=(16, 9))
    ax = fig.add_subplot(1, 2, 1)
    for i in used:
        f = by_index[i]
        r, h, inner = profile_coords(f.points, f.normals, model.poses[i].a, model.poses[i].o)
        k = slice(None, None, max(1, len(r)//3000))
        ax.scatter(r[k], h[k], s=.3, c=np.where(inner[k], 'tab:blue', 'tab:orange'))
    poly = model.profile.polygon
    ax.plot(poly[:, 0], poly[:, 1], 'k', lw=1)
    ax.set_aspect('equal')
    ax.set_xlabel('r from axis (m)')
    ax.set_ylabel('h above rim top (m)')
    d = model.profile.dims()
    ax.set_title('profile: blue inner points, orange outer points, black model\n' +
                 f"rim {d['rim_outer_diameter_m']*1e3:.1f} mm outer / {d['rim_inner_diameter_m']*1e3:.1f} inner, "
                 f"height {d['height_m']*1e3:.1f}, inside depth {d['inner_depth_m']*1e3:.1f}, "
                 f"wall {d['wall_thickness_m']*1e3:.1f} mm", fontsize=9)
    V, _ = revolve(model.profile, segments=96)
    show = used[:: max(1, len(used)//6)][:6]
    for n, i in enumerate(show):
        T = T_camera_bowl(model.poses[i])
        p = V @ T[:3, :3].T + T[:3, 3]
        uv = p[:, :2]/p[:, 2:]*[K.fx, K.fy] + [K.cx, K.cy]
        img = cv2.cvtColor(images[i], cv2.COLOR_BGR2RGB)
        a = fig.add_subplot(3, 4, [3, 4, 7, 8, 11, 12][n])
        a.imshow(img)
        a.scatter(uv[::3, 0], uv[::3, 1], s=.2, c='lime', alpha=.5)
        (x0, y0), (x1, y1) = uv.min(0) - 30, uv.max(0) + 30
        a.set_xlim(max(x0, 0), min(x1, img.shape[1]))
        a.set_ylim(min(y1, img.shape[0]), max(y0, 0))
        s = model.stats[i]
        a.set_title(f"#{i}: {elevation_deg(model.poses[i]):.0f} deg in, RMS {s['rms_inlier']*1e3:.1f} mm", fontsize=8)
        a.axis('off')
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def build(args):
    folder = Path(args.folder)
    out = Path(args.out) if args.out else folder/'model'
    seg = seg_from(args)
    print(f'Loading {folder}')
    K, frames, images = load(folder, seg)
    print(f'  {len(frames)} frames with the bowl in view')
    model = build_model(frames, wall=args.wall_mm/1e3)
    summary = save_model(model, out, extra=dict(source=str(folder)))
    report(model, frames, images, K, out/'report.png')
    for i, why in sorted(model.rejected.items()):
        print(f'  frame {i} not used: {why}')
    for k, v in summary.items():
        if k.endswith('_m'):
            print(f"  {k[:-2].replace('_', ' ')}: {v*1e3:.1f} mm")
    for note in summary['notes']:
        print(f'  note: {note}')
    print(f'Wrote {out}/bowl.ply, bowl.obj, bowl_profile.json, frame_poses.npz, report.png')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('capture', 'build'):
        s = sub.add_parser(name)
        s.add_argument('folder', nargs='?', default=str(ROOT/'outputs'/'bowl_scan'/time.strftime('%Y-%m-%d')))
        s.add_argument('--hue-tol', type=int, default=7, help='red hue tolerance (OpenCV units)')
        s.add_argument('--sat-min', type=int, default=130, help='minimum saturation of bowl pixels')
    sub.choices['capture'].add_argument('--auto', type=int, default=0, help='headless: take N snapshots, then stop')
    sub.choices['capture'].add_argument('--auto-interval', type=float, default=1.)
    sub.choices['build'].add_argument('--out')
    sub.choices['build'].add_argument('--wall-mm', type=float, default=3.,
                                      help='wall thickness to assume where the outer wall was not seen')
    args = p.parse_args()
    (capture if args.cmd == 'capture' else build)(args)


if __name__ == '__main__':
    main()
