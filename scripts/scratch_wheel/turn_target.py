"""Wheel target for 'low side far': the last located wheel (/tmp/wheel_arm.json) turned about the bowl centre by
TURN deg (CCW from above). Writes a wheel json side_plan.py can read (--wheel-json). Planning only, nothing moves.
    python scripts/scratch_wheel/turn_target.py 81 --out /tmp/wheel_turned.json"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT/'src'))
from feeding import bowl_arm as BA
ap = argparse.ArgumentParser(); ap.add_argument('turn', type=float); ap.add_argument('--src', default='/tmp/wheel_arm.json')
ap.add_argument('--out', default='/tmp/wheel_turned.json'); ap.add_argument('--r', type=float, default=.105)
a = ap.parse_args()
W = json.loads(Path(a.src).read_text())
n = np.array(W['table_normal']); n = n if n[2] > 0 else -n
hor = lambda v: v - (v @ n)*n
c = np.array(W['centre_fit']); u = hor(np.array(W['axle'])); u /= np.linalg.norm(u)
b = c - a.r*u                                                  # the axle points from the bowl out through the wheel
R = Rot.from_rotvec(n*np.deg2rad(a.turn)).as_matrix()
c2 = b + R @ (c - b)
T = dict(W)
for k in ('centre_fit', 'centre_tri'): T[k] = c2.tolist()
for k in ('top', 'top_tri'): T[k] = (b + R @ (np.array(W[k]) - b)).tolist()
for k in ('axle', 'axle_fit'): T[k] = (R @ np.array(W[k])).tolist()
for k in ('bowl_tri', 'bowl_geo'): T[k] = (b + R @ (np.array(W[k]) - b)).tolist()
T['src'] = f'turned {a.turn:+.0f} deg from {a.src} ({W.get("time")})'
Path(a.out).write_text(json.dumps(T, indent=1))
Tsb = np.array(json.loads((BA.CALIBRATION_DIR/'bowl_arm_base.json').read_text())['T_spoonbase_bowlbase'])
S = lambda p: Tsb[:3, :3] @ p + Tsb[:3, 3]
print(f'bowl centre (spoon frame) {np.round(S(b)[:2], 3).tolist()}; wheel now {np.round(S(c)[:2], 3).tolist()} -> target {np.round(S(c2)[:2], 3).tolist()}')
print(f'wheel target (bowl-arm frame) {np.round(c2, 3).tolist()}; written {a.out}')
