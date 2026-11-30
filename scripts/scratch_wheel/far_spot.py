"""Bowl spots where the wheel faces the bowl arm as in today's good grab (facing FACING deg, place_guide.py convention)
AND the low side (opposite the wheel) points straight away from the spoon arm. Writes one wheel json per spot for
side_plan.py --wheel-json. Planning only, nothing moves.
    python scripts/scratch_wheel/far_spot.py --src /tmp/wheel_arm_1402.json"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT/'src'))
from feeding import bowl_arm as BA
ap = argparse.ArgumentParser(); ap.add_argument('--src', default='/tmp/wheel_arm.json'); ap.add_argument('--r', type=float, default=.105)
ap.add_argument('--dists', default='0.30,0.34,0.38'); a = ap.parse_args()
W = json.loads(Path(a.src).read_text())
n = np.array(W['table_normal']); n = n if n[2] > 0 else -n
hor = lambda v: v - (v @ n)*n; unit = lambda v: v/np.linalg.norm(v)
Tsb = np.array(json.loads((BA.CALIBRATION_DIR/'bowl_arm_base.json').read_text())['T_spoonbase_bowlbase'])
toS = lambda p: Tsb[:3, :3] @ p + Tsb[:3, 3]; toB = lambda p: Tsb[:3, :3].T @ (p - Tsb[:3, 3])
c0 = np.array(W['centre_fit']); u0 = unit(hor(np.array(W['axle']))); b0 = c0 - a.r*u0
facing = lambda b, u: np.degrees(np.arctan2(np.cross(unit(hor(-b)), u) @ n, unit(hor(-b)) @ u))
f0 = facing(b0, u0); spoon_base = toB(np.zeros(3))
print(f'today: facing {f0:.1f} deg, bowl centre (spoon frame) {np.round(toS(b0)[:2], 3).tolist()}, bowl-arm base (spoon frame) {np.round(Tsb[:2, 3], 3).tolist()}')
out = []
for d in map(float, a.dists.split(',')):
    best = None
    for az in np.radians(np.arange(-80, 80.1, .5)):             # bowl centre on a circle of radius d around the spoon base
        bs = np.array([d*np.cos(az), d*np.sin(az), toS(b0)[2]]); b = toB(bs)
        u = unit(hor(spoon_base - b))                           # wheel toward the spoon arm -> low side straight away
        err = abs((facing(b, u) - f0 + 180) % 360 - 180)
        if best is None or err < best[0]: best = (err, az, b, u)
    err, az, b, u = best
    R = Rot.align_vectors([u], [u0])[0].as_matrix()            # turn about the vertical, then shift
    c = b + a.r*u; T = dict(W)
    move = lambda p: b + R @ (np.array(p) - b0)
    for k in ('centre_fit', 'centre_tri', 'top', 'top_tri', 'bowl_tri', 'bowl_geo'): T[k] = move(W[k]).tolist()
    for k in ('axle', 'axle_fit'): T[k] = (R @ np.array(W[k])).tolist()
    T['src'] = f'far spot d={d}'; p = f'/tmp/wheel_far{int(d*100)}.json'; Path(p).write_text(json.dumps(T, indent=1))
    print(f'd {d:.2f}: facing err {err:.1f} deg; bowl centre (spoon frame) {np.round(toS(b)[:2], 3).tolist()}, wheel {np.round(toS(c)[:2], 3).tolist()} (bowl-arm frame {np.round(c, 3).tolist()}) -> {p}')
