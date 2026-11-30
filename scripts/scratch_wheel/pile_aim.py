"""Aim the near-edge scoop at the CENTRE OF THE BEAN PILE (Rohan, Nov 28): SAM 2 mask of the pile on the scoop's own
RealSense observation (scoop_real.py obs.npz: rgb + depth, spoon-arm frame through external_camera.json), prompted at
the bowl model's pool, then the drag line that passes through the pile's centre at mid-sweep.
  python pile_aim.py OBS.npz --bowl-xy X,Y --pool X,Y [--sweep .09]
Prints  --near-edge=START,START_MAX,LAT  (scoop_real.py); picture next to OBS.npz (pile_aim.jpg)."""
import argparse, json, sys
from pathlib import Path
import cv2, numpy as np, torch
ROOT = Path(__import__('os').environ.get('FEEDING_ROOT', Path.home()/'feeding')); sys.path[:0] = [str(ROOT/'src')]
from PIL import Image
from transformers import Sam2Model, Sam2Processor

ap = argparse.ArgumentParser()
ap.add_argument('obs'); ap.add_argument('--bowl-xy', required=True); ap.add_argument('--pool', required=True)
ap.add_argument('--sweep', type=float, default=.09); ap.add_argument('--pool-z', type=float, default=.03)
a = ap.parse_args()
c = np.array([float(v) for v in a.bowl_xy.split(',')]); pool = np.array([float(v) for v in a.pool.split(',')])
z = np.load(a.obs)
rgb, D = z['rgb'], z['depth'].astype(float)
cal = json.loads((ROOT/'config/calibration/external_camera.json').read_text())
K, T = np.array(cal['intrinsics']), np.array(cal['T_base_camera'])
Tcb = np.linalg.inv(T)


def px(p):
    q = Tcb[:3, :3] @ np.asarray(p, float) + Tcb[:3, 3]
    return [float(K[0, 0]*q[0]/q[2] + K[0, 2]), float(K[1, 1]*q[1]/q[2] + K[1, 2])]


prompt = px(np.r_[pool, a.pool_z])
proc = Sam2Processor.from_pretrained('facebook/sam2.1-hiera-large'); model = Sam2Model.from_pretrained('facebook/sam2.1-hiera-large').to('cuda')
inp = proc(images=Image.fromarray(rgb), input_points=[[[prompt]]], input_labels=[[[1]]], return_tensors='pt').to('cuda')
with torch.inference_mode():
    out = model(**inp, multimask_output=True)
m = proc.post_process_masks(out.pred_masks.cpu(), inp['original_sizes'])[0][0].numpy() > 0
sc = out.iou_scores[0, 0].float().cpu().numpy(); area = m.sum((1, 2))
ok = [k for k in np.argsort(-sc) if 150 < area[k] < 6000]                # a pile, not the whole bowl
if not ok:
    sys.exit(f'[pile_aim] no pile-sized mask at the prompt (areas {area.tolist()}): the prompt (bowl model pool) is not on the beans')
mask = m[ok[0]]
v, u = np.nonzero(mask & (D > 0))
d = D[v, u]
P = np.c_[(u - K[0, 2])/K[0, 0]*d, (v - K[1, 2])/K[1, 1]*d, d] @ T[:3, :3].T + T[:3, 3]
p = np.median(P, 0)
rad = c/np.linalg.norm(c); lat_ax = np.array([-rad[1], rad[0]])
r_p, l_p = float((p[:2] - c) @ rad), float((p[:2] - c) @ lat_ax)
start = float(np.clip(r_p - a.sweep/2, -.065, -.015)); lat = float(np.clip(l_p, -.045, .045))
vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
cnt, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
cv2.drawContours(vis, cnt, -1, (0, 255, 0), 1)
cv2.drawMarker(vis, tuple(int(x) for x in prompt), (255, 255, 0), cv2.MARKER_TILTED_CROSS, 8, 1)
cv2.drawMarker(vis, tuple(int(x) for x in px(p)), (255, 0, 255), cv2.MARKER_CROSS, 12, 2)
A, B = c + start*rad + lat*lat_ax, c + (start + a.sweep)*rad + lat*lat_ax
cv2.arrowedLine(vis, tuple(int(x) for x in px(np.r_[A, p[2]])), tuple(int(x) for x in px(np.r_[B, p[2]])), (0, 255, 255), 2)
cx, cy = (int(x) for x in px(np.r_[c, .05]))
cv2.imwrite(str(Path(a.obs).with_name('pile_aim.jpg')), cv2.resize(vis[max(cy - 110, 0):cy + 110, max(cx - 130, 0):cx + 130], None, fx=3, fy=3))
print(f'[pile_aim] pile mask {int(mask.sum())} px (areas {area.tolist()}, scores {np.round(sc, 2).tolist()}); centre ({p[0]:.3f}, {p[1]:+.3f}, '
      f'{p[2]*1e3:.0f} mm), {r_p*1e3:+.0f} mm radial / {l_p*1e3:+.0f} mm lateral from the rim centre (model pool: '
      f'{(pool - c) @ rad*1e3:+.0f} / {(pool - c) @ lat_ax*1e3:+.0f}); drag {start*1e3:+.0f} -> {(start + a.sweep)*1e3:+.0f} mm at lateral {lat*1e3:+.0f}', file=sys.stderr)
print(f'--near-edge={start:.3f},{min(start + .02, -.01):.3f},{lat:.3f}')
