"""ZED sanity capture (ZED only; never opens the RealSense or touches an arm).

Grabs N frames, saves the left image, the median depth map (metres, .npy + false-colour .png), per-pixel depth
noise, the achieved frame rate and a summary to outputs/zed/<timestamp>/.

  .venv/bin/python scripts/zed_capture.py [--resolution HD720|VGA] [--fps 15] [--frames 30] [--backend sdk --depth-mode NEURAL]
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
from feeding.zed_camera import ZedCamera, use_sdk_env  # noqa: E402


def colour(depth, lo, hi):
    d = np.clip((depth-lo)/(hi-lo), 0, 1)
    img = cv2.applyColorMap((255*(1-d)).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[depth <= 0] = 0
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backend', default='uvc', help="'uvc' (raw stereo + SGBM) or 'sdk' (ZED SDK, NEURAL depth)")
    ap.add_argument('--depth-mode', default=None, help="sdk backend only: NEURAL (default), NEURAL_LIGHT, NEURAL_PLUS")
    ap.add_argument('--max-depth', type=float, default=2.)
    ap.add_argument('--resolution', default='HD720')
    ap.add_argument('--fps', type=int, default=15)
    ap.add_argument('--frames', type=int, default=30)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    if a.backend == 'sdk':
        use_sdk_env()
    out = Path(a.out) if a.out else ROOT/'outputs/zed'/time.strftime('%Y%m%dT%H%M%S')
    out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    with ZedCamera(backend=a.backend, depth_mode=a.depth_mode, resolution=a.resolution, fps=a.fps, max_depth=a.max_depth) as cam:
        t_open = time.time()-t
        t = time.time()
        grabs = cam.frames(a.frames)
        rate = a.frames/(time.time()-t)
        obs_depth = np.stack([d for _, d in grabs]).astype(float)
        info = dict(serial=cam.serial, backend=cam.backend, depth_mode=cam.depth_mode, resolution=list(cam.size), fps_requested=a.fps,
                    fps_measured=round(rate, 2), open_s=round(t_open, 1), baseline_m=cam.baseline_m,
                    intrinsics=cam.intrinsics.tolist())
    d = obs_depth.copy()
    d[d <= 0] = np.nan
    med, std = np.nanmedian(d, 0), np.nanstd(d, 0)
    med = np.nan_to_num(med)
    valid = med > 0
    lo, hi = np.percentile(med[valid], [2, 98]) if valid.any() else (0, 1)
    info.update(valid_fraction=float(valid.mean()), depth_m_p2_p50_p98=[float(lo), float(np.median(med[valid])), float(hi)],
                per_pixel_std_mm_median=float(np.nanmedian(std)*1e3))
    rgb = grabs[-1][0]
    cv2.imwrite(str(out/'left.jpg'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out/'depth.png'), colour(med, lo, hi))
    cv2.imwrite(str(out/'overlay.jpg'), cv2.addWeighted(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), .5, colour(med, lo, hi), .5, 0))
    np.save(out/'depth_m.npy', med.astype(np.float32))
    np.save(out/'depth_std_m.npy', np.nan_to_num(std).astype(np.float32))
    (out/'summary.json').write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != 'intrinsics'}), f'-> {out}')


if __name__ == '__main__':
    main()
