"""CLI for feeding.bowl_pose (camera-only bowl tilt vs the table) on saved perception_server snapshots.

  python bowl_pose.py SNAP.npz [...] [--prior x,y,z] [--track] [--sam large|small] [--cams realsense,zed] [--out DIR]

--track: each snapshot warm-starts from the previous result (as the closed loop would). Prints one JSON row per file.
The first call includes CUDA warm-up; --warmup runs the first file once untimed."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path.home()/'feeding'
sys.path[:0] = [str(ROOT/'src')]
from feeding.bowl_pose import BowlPose, Sam2Prompter

ap = argparse.ArgumentParser()
ap.add_argument('npz', nargs='+')
ap.add_argument('--prior', default=None, help='bowl centre x,y,z (arm frame, m); default /tmp/wheel_arm.json bowl_tri')
ap.add_argument('--track', action='store_true')
ap.add_argument('--sam', default='large', choices=('large', 'small'))
ap.add_argument('--dtype', default='float32')
ap.add_argument('--fast', action='store_true', help='BowlPose(quality=False)')
ap.add_argument('--cams', default='realsense,zed')
ap.add_argument('--out', default=None, help='overlay directory')
ap.add_argument('--warmup', action='store_true')
a = ap.parse_args()

prior = (np.array([float(v) for v in a.prior.split(',')]) if a.prior else
         np.array(json.loads(Path('/tmp/wheel_arm.json').read_text())['bowl_tri'], float))
t0 = time.time()
bp = BowlPose(Sam2Prompter.load(f'facebook/sam2.1-hiera-{a.sam}', a.dtype), quality=not a.fast)
print(f'[load] {time.time() - t0:.1f} s', file=sys.stderr, flush=True)
cams = a.cams.split(',')
load = lambda p: (lambda z: {k: (z[f'{k}_bgr'], z[f'{k}_depth'] if f'{k}_depth' in z.files else None) for k in cams})(np.load(p))
if a.warmup:
    bp.estimate(load(a.npz[0]), prior=prior)
prev = None
for p in a.npz:
    fr = load(p)
    r = bp.estimate(fr, prior_arm=prior, warm=prev if a.track else None, overlay_dir=a.out, tag=Path(p).stem)
    prev = r
    r = dict(npz=Path(p).name, **r)
    print(json.dumps(r), flush=True)
