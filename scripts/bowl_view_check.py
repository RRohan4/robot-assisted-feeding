#!/usr/bin/env python3
"""Camera check that the bowl really moved: one RealSense frame (or --obs FILE), rim-band height per 45 deg sector around
the bowl, compared with a reference frame (--save-ref stores one; take it with the bowl flat). Prints the per-sector
change and a tilt estimate from it (the view bias cancels in the difference). No motion; saves a picture."""
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'lerobot/src')]
from feeding.scoop import real  # noqa: E402
REF = ROOT/'outputs/bowl_tilt/view_ref.npz'


def grab():
    import cv2, yaml  # noqa
    from feeding.rekep.environment import ReKepSO101Env
    cfg = yaml.safe_load((ROOT/'src/feeding/rekep/configs/config.yaml').read_text())
    env = ReKepSO101Env(cfg['env'] if 'env' in cfg else cfg, execute=False, hardware=True)
    return env.get_cam_obs()


def sectors(o, c, r=.0815):
    pts = real.backproject(o['depth'], o['intrinsics'], o['T_base_camera'])
    pl = json.loads((ROOT/'config/calibration/table_plane.json').read_text()); n = np.array(pl['normal'])
    h = (pts @ n + pl['offset'])/np.linalg.norm(n)
    q = pts[:, :2] - c; rho = np.hypot(*q.T); az = np.degrees(np.arctan2(q[:, 1], q[:, 0]))
    out = {}
    for a0 in range(-180, 180, 45):
        m = (rho > r - .015) & (rho < r + .012) & (((az - a0) % 360) < 45) & (h > .02) & (h < .11)
        out[a0 + 22.5] = (float(np.percentile(h[m], 90)) if m.sum() > 15 else np.nan, int(m.sum()))
    return out


ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--bowl-xy', type=float, nargs=2, required=True)
ap.add_argument('--save-ref', action='store_true')
ap.add_argument('--obs')
a = ap.parse_args()
o = dict(np.load(a.obs)) if a.obs else grab()
c = np.array(a.bowl_xy)
import cv2  # noqa: E402
REF.parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(REF.parent/('view_ref.jpg' if a.save_ref else 'view_now.jpg')), cv2.cvtColor(o['rgb'], cv2.COLOR_RGB2BGR))
s = sectors(o, c)
if a.save_ref:
    np.savez_compressed(REF, **o)
    print('[view] reference saved; rim-band height p90 per sector (mm):', {k: round(v[0]*1e3) for k, v in s.items()})
    sys.exit()
s0 = sectors(dict(np.load(REF)), c)
print(' sector(deg, base frame)  ref mm  now mm  change mm')
d = {}
for k in s:
    if np.isfinite(s[k][0]) and np.isfinite(s0[k][0]):
        d[k] = (s[k][0] - s0[k][0])*1e3
    print(f'  {k:+7.1f}            {s0[k][0]*1e3:6.1f}  {s[k][0]*1e3:6.1f}  {d.get(k, np.nan):+6.1f}')
if len(d) >= 3:
    A = np.array([[1, np.cos(np.radians(k)), np.sin(np.radians(k))] for k in d]); b = np.array(list(d.values()))
    k0, kc, ks = np.linalg.lstsq(A, b, rcond=None)[0]
    amp = np.hypot(kc, ks); hi = np.degrees(np.arctan2(ks, kc))
    print(f'[view] rim rose {amp:.0f} mm on the side at {hi:+.0f} deg and dropped as much opposite (mean {k0:+.0f} mm): '
          f'~{np.degrees(np.arctan2(amp, .0815)):.1f} deg tilt as seen by the camera')
