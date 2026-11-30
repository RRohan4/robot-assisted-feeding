"""Calibrate BowlPose's bowl scale (arm frame vs metric) on FLAT-bowl snapshots: the scale with the lowest summed fit
cost; prints cost, tilt, rim height (ruler: 65 mm) and lowest point (0 = on the table) per scale.
  python fit_scale.py FLAT1.npz FLAT2.npz ...  [--scales 1.00:1.10:0.01]"""
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT = Path.home()/'feeding'
sys.path[:0] = [str(ROOT/'src')]
from feeding.bowl_pose import BowlPose, Sam2Prompter

ap = argparse.ArgumentParser()
ap.add_argument('npz', nargs='+')
ap.add_argument('--scales', default='1.00:1.10:0.01')
a = ap.parse_args()
lo, hi, st = map(float, a.scales.split(':'))
sam = Sam2Prompter.load(dtype='float32')
prior = np.array(json.loads(Path('/tmp/wheel_arm.json').read_text())['bowl_tri'], float)
F = [(lambda z: {k: (z[f'{k}_bgr'], z[f'{k}_depth']) for k in ('realsense', 'zed')})(np.load(p)) for p in a.npz]
for s in np.arange(lo, hi + 1e-9, st):
    bp = BowlPose(sam, scale=float(s))
    R = [bp.estimate(f, prior=prior) for f in F]
    print(json.dumps(dict(scale=round(float(s), 3), cost=round(sum(r['cost'] for r in R), 2),
                          tilt=[r['tilt_deg'] for r in R], height=[r['height_mm'] for r in R],
                          lowest=[r['lowest_point_mm'] for r in R])), flush=True)
