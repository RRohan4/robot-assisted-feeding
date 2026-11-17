#!/usr/bin/env python3
"""Side-camera video (+ a frame strip) of one scoop in a given setup. Physics uses bean freezing (--radius, as in
the BO/validation runs; 0 = all beans free); frames are rendered from the full scene."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--params', required=True, help='alpha_deg,insert_m,sweep_m,pitch_timing,final_pitch_deg')
    p.add_argument('--bowl-x', type=float, default=.40)
    p.add_argument('--platform', type=float, default=0.)
    p.add_argument('--n-beans', type=int, default=1050)
    p.add_argument('--scene-seed', type=int, default=0)
    p.add_argument('--radius', type=float, default=.04)
    p.add_argument('--out', required=True, help='output path without extension')
    a = p.parse_args()
    import cv2
    import mujoco
    from feeding.scoop.batch import _scene
    from feeding.scoop.controller import ScoopParams, run_trial
    scene = _scene(a.scene_seed, a.n_beans, {'bowl_center_xy': [a.bowl_x, 0.], 'bowl_platform': a.platform})
    scene.cfg['scoop']['active_radius'] = a.radius
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    r = mujoco.Renderer(scene.model, 480, 640)
    x = [float(v) for v in a.params.split(',')]
    res = run_trial(scene, ScoopParams.from_vector(x), seed=a.scene_seed, renderer=r, video=out.with_suffix('.mp4'))
    res.pop('log', None)
    out.with_suffix('.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res.get(k) for k in ('aborted', 'reason', 'grams', 'spill_g', 'wall_s')}, default=float))
    import shutil
    import subprocess
    if shutil.which('ffmpeg'):                      # h264 so it plays in browsers / VS Code
        raw = out.with_suffix('.mp4')
        tmp = out.with_name(out.name + '_h264.mp4')
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(raw), '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                        str(tmp)], check=False)
        if tmp.exists():
            tmp.replace(raw)
    cap = cv2.VideoCapture(str(out.with_suffix('.mp4')))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    if frames:
        idx = np.linspace(0, len(frames)-1, 8).astype(int)
        strip = np.vstack([np.hstack([frames[i] for i in idx[:4]]), np.hstack([frames[i] for i in idx[4:]])])
        cv2.imwrite(str(out.with_name(out.name + '_frames.jpg')), cv2.resize(strip, None, fx=.5, fy=.5))


if __name__ == '__main__':
    main()
