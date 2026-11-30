"""Compare BowlPose variants on saved snapshots (flat ones should read ~0 deg).
  python variants.py SNAP.npz ..."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path.home()/'feeding'
sys.path[:0] = [str(ROOT/'src')]
from feeding.bowl_pose import BowlPose, Sam2Prompter
sam = Sam2Prompter.load(dtype='float32')
prior = np.array(json.loads(Path('/tmp/wheel_arm.json').read_text())['bowl_tri'], float)
F = [(Path(p).stem, (lambda z: {k: (z[f'{k}_bgr'], z[f'{k}_depth']) for k in ('realsense', 'zed')})(np.load(p))) for p in sys.argv[1:]]
V = {'metric (both cameras)': dict(), 'metric, RealSense only': dict(), 'metric, ZED only': dict(),
     'metric, DIAGNOSTIC free scale': dict(free_scale=True)}
for name, kw in V.items():
    bp = BowlPose(sam, **kw)
    print(f'== {name}', flush=True)
    for tag, f in F:
        f_ = {k: v for k, v in f.items() if 'only' not in name or k[:3] in name.lower()}
        r = bp.estimate(f_, prior_arm=prior)          # the table: the measured calibration (TABLE_CAL)
        print(f'  {tag:14s} tilt {r["tilt_deg"]:5.1f} az {str(r["low_side_az_arm_deg"]):>6s} scale {r["bowl_scale"]:.3f} '
              f'h {r["height_mm"]:5.1f} lowest {r["lowest_point_mm"]:5.1f} cost {r["cost"]:.1f} {r["seconds"]*1e3:.0f} ms', flush=True)
