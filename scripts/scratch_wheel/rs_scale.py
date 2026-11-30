"""How far along the RealSense ray are triangulated points vs the RealSense depth? -> scale s; table plane re-fitted
with the RealSense points scaled about the camera centre by s.  python rs_scale.py TAG"""
import sys, json, numpy as np
from pathlib import Path
ROOT = Path(__import__('os').environ.get('FEEDING_ROOT', Path.home()/'feeding')); sys.path[:0] = [str(ROOT/'src')]
from feeding import two_camera as tc
z = np.load(ROOT/f'outputs/cfg_probe/{sys.argv[1]}.npz'); W = json.loads(Path('/tmp/wheel_arm.json').read_text())
rs, zed = tc.load(); C = rs.center
D = z['realsense_depth']; H, Wd = D.shape; v, u = np.mgrid[:H, :Wd]
for name, key in (('wheel centroid', 'centre_tri'), ('bowl centroid', 'bowl_tri'), ('wheel top', 'top_tri')):
    X = np.array(W[key]); px = rs.project(X)[0][0].round().astype(int)
    win = D[px[1]-2:px[1]+3, px[0]-2:px[0]+3]; dd = np.median(win[win > 0])
    P = rs.point(px, dd)[0]
    print(f'{name}: triangulated range {np.linalg.norm(X-C)*1e3:.0f} mm, RealSense depth range {np.linalg.norm(P-C)*1e3:.0f} mm '
          f'-> ratio {np.linalg.norm(X-C)/np.linalg.norm(P-C):.3f}')
