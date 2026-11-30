"""Bowl placement guide: locate the wheel + bowl (perception server /wheel, read-only), report where the bowl centre is
(spoon-arm frame) and which way the wheel faces, against a target.
  python place_guide.py [--bowl 0.38,-0.03] [--facing 60]
Directions are as seen standing behind the spoon arm looking at the bowl: 'away' = +x, 'left' = +y."""
import argparse, json, sys, urllib.request
from pathlib import Path
import numpy as np
ROOT = Path(__import__('os').environ.get('FEEDING_ROOT', Path.home()/'feeding')); sys.path[:0] = [str(ROOT/'src')]
from feeding import bowl_arm as BA
ap = argparse.ArgumentParser(); ap.add_argument('--bowl', default='0.38,-0.03'); ap.add_argument('--facing', type=float, default=60.)
ap.add_argument('--wheel-to-bowl', type=float, default=.105, help='wheel centre to bowl centre, horizontal (m)')
ap.add_argument('--near', default=None, help='x,y,z bowl-arm frame: prompt SAM around here instead of the last saved wheel')
a = ap.parse_args(); tgt = np.array([float(v) for v in a.bowl.split(',')])
with urllib.request.urlopen('http://127.0.0.1:8765/wheel' + (f'?near={a.near}' if a.near else ''), timeout=60) as r:
    res = json.loads(r.read())
if 'error' in res:
    sys.exit(f'locate failed: {res["error"]}')
W = json.load(open('/tmp/wheel_arm.json'))
Tsb = np.array(json.loads((BA.CALIBRATION_DIR/'bowl_arm_base.json').read_text())['T_spoonbase_bowlbase'])
n = np.array(W['table_normal']); n = n if n[2] > 0 else -n
hor = lambda v: v - (v @ n)*n
b_tri, c = np.array(W['bowl_tri']), np.array(W['centre_fit'])
# Bowl centre from the WHEEL (located well: a rigid disc), not from the centroid of the bowl's mask (that moves by
# centimetres with the beans in the bowl and the viewing angle): the bowl is glued to the wheel, its centre is
# WHEEL_TO_BOWL along the wheel's axle (W['axle'] points from the bowl out through the wheel).
_rc = json.loads((ROOT/'config/scoop_real.json').read_text()); _prof = json.loads((ROOT/_rc['bowl_profile']).read_text())
R_RIM, H_RIM = _prof['rim_outer_diameter_m']/2, .076             # rim height as the two-camera rim fit reads it (the profile's 65 mm drew the ring low)
u = hor(np.array(W['axle'])); u /= np.linalg.norm(u)
b = c - R_RIM*u                                                     # the wheel sits ON the rim: bowl axis one rim radius in (side: W['side_by'])
to_arm = hor(-b); to_arm /= np.linalg.norm(to_arm)
facing = float(np.degrees(np.arctan2(np.cross(to_arm, u) @ n, to_arm @ u)))
bs = Tsb[:3, :3] @ b + Tsb[:3, 3]; ws = Tsb[:3, :3] @ c + Tsb[:3, 3]
from scipy.spatial.transform import Rotation as _Rot
_tgt_arm = Tsb[:3, :3].T @ (np.r_[tgt, bs[2]] - Tsb[:3, 3]); _to_t = hor(-_tgt_arm); _to_t /= np.linalg.norm(_to_t)
u_t = _Rot.from_rotvec(n*np.deg2rad(a.facing)).as_matrix() @ _to_t
wt = _tgt_arm + a.wheel_to_bowl*u_t                                  # where the WHEEL must be (bowl-arm frame): what the grab needs
wts = Tsb[:3, :3] @ wt + Tsb[:3, 3]
d = (wts[:2] - ws[:2])*100                                           # wheel now -> wheel target, spoon frame, cm
rw = float(np.linalg.norm(hor(c - b_tri)))
if not .07 < rw < .14 and 'bowl_geo' in W:                           # triangulated bowl centre off (mask): check against the geometric one
    rg = float(np.linalg.norm(hor(c - np.array(W['bowl_geo']))))
    print(f'warning: bowl_tri {rw*1e3:.0f} mm from the wheel, bowl_geo {rg*1e3:.0f} mm; using bowl_geo for the check', file=sys.stderr)
    rw = rg
if not .07 < rw < .14:
    sys.exit(f'BAD LOCATE: wheel {rw*1e3:.0f} mm from the bowl centre (glued on the rim: ~100 mm); bowl found {res.get("bowl_found")}; retry')
rw = a.wheel_to_bowl
turn = a.facing - facing
print(f'wheel at ({ws[0]:.3f}, {ws[1]:+.3f}) -> target ({wts[0]:.3f}, {wts[1]:+.3f}); bowl centre ({bs[0]:.3f}, {bs[1]:+.3f}); '
      f'wheel facing {facing:.0f} deg (target {a.facing:.0f}); bowl side by {res.get("side_by")}, disc IoU {res.get("axle_iou", 0):.2f}')
moves = []
if abs(d[0]) >= .5: moves.append(f'{abs(d[0]):.1f} cm {"AWAY from" if d[0] > 0 else "TOWARD"} the spoon arm')
if abs(d[1]) >= .5: moves.append(f'{abs(d[1]):.1f} cm to the {"LEFT" if d[1] > 0 else "RIGHT"} (seen from behind the spoon arm)')
if abs(turn) >= 4: moves.append(f'turn the bowl {abs(turn):.0f} deg {"COUNTERCLOCKWISE" if turn > 0 else "CLOCKWISE"} seen from above')
print('MOVE: ' + ('; '.join(moves) if moves else 'in place (within 5 mm / 4 deg)'))
_wt = wt - (wt @ n + W['table_offset'])*n + float(c @ n + W['table_offset'])*n
print(json.dumps(dict(bowl=bs[:2].round(4).tolist(), wheel=ws[:2].round(4).tolist(), facing=round(facing, 1), dx_cm=round(d[0], 1), dy_cm=round(d[1], 1), turn_deg=round(turn, 1),
                      wheel_arm=np.round(c, 4).tolist(), wheel_target_arm=np.round(_wt, 4).tolist(),
                      iou=round(float(res.get('axle_iou', 0)), 2), wheel_up_mm=round(float(c @ n + W['table_offset'])*1e3))))

# ---- picture: where it is (green) and where it goes (magenta), on a fresh ZED + RealSense frame
import cv2
from scipy.spatial.transform import Rotation
from feeding import two_camera as tc
with urllib.request.urlopen('http://127.0.0.1:8765/snap?tag=guide', timeout=60) as r:
    json.loads(r.read())
Z = np.load(ROOT/'outputs/cfg_probe/guide.npz')
d_tab = W['table_offset']
on = lambda p, hgt: p - (p @ n + d_tab)*n + hgt*n
tgt_arm = Tsb[:3, :3].T @ (np.r_[tgt, bs[2]] - Tsb[:3, 3])
to_t = hor(-tgt_arm); to_t /= np.linalg.norm(to_t)
hw = float(c @ n + d_tab)
cur_c, tgt_c = on(b, H_RIM), on(wt - R_RIM*u_t, H_RIM)           # rings at the rim's height, one rim radius in from each wheel
cur_w, tgt_w = on(c, hw), on(wt, hw)
e1 = np.cross(n, [0, 1., 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
ring = lambda cc: np.array([cc + R_RIM*(np.cos(t)*e1 + np.sin(t)*e2) for t in np.linspace(0, 2*np.pi, 73)])
tiles = []
for cam, name in zip(tc.load(), ('realsense', 'zed')):
    img = Z[f'{name}_bgr'].copy()
    P = lambda X: cam.project(np.atleast_2d(X))[0].astype(int)
    cv2.polylines(img, [P(ring(cur_c))], True, (0, 255, 0), 2)
    cv2.polylines(img, [P(ring(tgt_c))], True, (255, 0, 255), 2)
    cv2.circle(img, tuple(P(cur_w)[0]), 9, (0, 255, 0), 3)
    cv2.circle(img, tuple(P(tgt_w)[0]), 9, (255, 0, 255), 3)
    cv2.arrowedLine(img, tuple(P(cur_c)[0]), tuple(P(tgt_c)[0]), (255, 0, 255), 3, tipLength=.25)
    cv2.arrowedLine(img, tuple(P(cur_w)[0]), tuple(P(tgt_w)[0]), (0, 200, 255), 2, tipLength=.25)
    pts = np.vstack([P(ring(cur_c)), P(ring(tgt_c))]); x0, y0 = np.maximum(pts.min(0) - 120, 0); x1, y1 = pts.max(0) + 120
    crop = img[y0:y1, x0:x1]
    crop = cv2.resize(crop, (int(crop.shape[1]*520/crop.shape[0]), 520))
    cv2.putText(crop, name, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, .9, (255, 255, 255), 2)
    tiles.append(crop)
leg = np.zeros((70, sum(t.shape[1] for t in tiles), 3), np.uint8)
cv2.putText(leg, 'GREEN = bowl rim + wheel now    MAGENTA = where they go    (move: ' + ('; '.join(moves) if moves else 'in place') + ')',
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
cv2.imwrite(str(ROOT/'outputs/cfg_probe/place_guide.jpg'), np.vstack([np.hstack(tiles), leg]))
print('picture: outputs/cfg_probe/place_guide.jpg')
