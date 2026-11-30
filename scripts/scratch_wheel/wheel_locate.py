"""Locate the bowl (red) and the wheel taped to it (dark blob next to the bowl, on the bowl-arm side) in the spoon frame."""
import sys, json, yaml, cv2, numpy as np
from pathlib import Path
ROOT = Path(__import__('os').environ.get('FEEDING_ROOT', Path.home()/'feeding')); sys.path[:0] = [str(ROOT/s) for s in ('scripts', 'src', 'lerobot/src', 'experiments')]
from feeding.rekep.environment import ReKepSO101Env
env = ReKepSO101Env(yaml.safe_load((ROOT/'src/feeding/rekep/configs/config.yaml').read_text())['env'], execute=False, hardware=True)
o = env.get_cam_obs(); rgb, D, K, T = o['rgb'], o['depth'], o['intrinsics'], o['T_base_camera']
np.savez_compressed('/tmp/wheel_obs.npz', rgb=rgb, depth=D, K=K, T=T)
H, W = D.shape
v, u = np.mgrid[:H, :W]
pc = np.dstack([(u-K[0, 2])*D/K[0, 0], (v-K[1, 2])*D/K[1, 1], D]) @ T[:3, :3].T + T[:3, 3]
pl = json.loads((ROOT/'config/calibration/table_plane.json').read_text()); n, d = np.array(pl['normal']), pl['offset']
ht = pc @ n + d
hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
ok = D > 0
red = ok & ((hsv[..., 0] <= 4) | (hsv[..., 0] >= 172)) & (hsv[..., 1] > 150) & (hsv[..., 2] > 60) & (ht > .005)
P = pc[red]
# bowl centre: rim points = top 15 mm of the red points; circle centre = robust centre of their xy
top = P[P @ n + d > np.percentile(P @ n + d, 85)]
c = np.median(top[:, :2], 0)
for _ in range(20):  # fit circle radius 81.5 mm to the rim points (centre only)
    r = top[:, :2] - c; dist = np.linalg.norm(r, axis=1)
    c = c + np.mean((dist - .0815)[:, None]*r/dist[:, None], 0)
rim_h = float(np.median(top @ n + d))
print(f'bowl centre {np.round(c, 3).tolist()}, rim {rim_h*1e3:.0f} mm above table, {len(top)} rim pts, '
      f'fit rms {np.std(np.linalg.norm(top[:, :2]-c, axis=1)-.0815)*1e3:.1f} mm')
# wheel: dark pixels, > 1 cm above the table, within 3..8 cm outside the rim radius
dark = ok & (hsv[..., 2] < 70) & (ht > .01) & (ht < .12)
rr = np.linalg.norm(pc[..., :2] - c, axis=-1)
cand = dark & (rr > .075) & (rr < .16)
ys, xs = np.nonzero(cand)
nl, lab, st, cen = cv2.connectedComponentsWithStats(cand.astype(np.uint8), 8)
out = []
for i in range(1, nl):
    if st[i, 4] < 60: continue
    Q = pc[lab == i]; hq = Q @ n + d
    out.append(dict(px=int(st[i, 4]), uv=np.round(cen[i]).astype(int).tolist(), xyz=np.round(np.median(Q, 0), 3).tolist(),
                    h_mm=[round(float(hq.min())*1e3), round(float(hq.max())*1e3)],
                    r_from_bowl=round(float(np.median(rr[lab == i]))*1e3), az_deg=round(float(np.degrees(np.arctan2(*(np.median(Q[:, :2], 0)-c)[::-1]))))))
for b in sorted(out, key=lambda b: -b['px']): print('dark blob', b)
vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR); vis[red] = (.5*vis[red] + [0, 0, 120]).astype(np.uint8); vis[cand] = (0, 255, 0)
cv2.imwrite(str(ROOT/'outputs/cfg_probe/wheel_mask.jpg'), vis)
json.dump(dict(bowl_xy=c.tolist(), rim_h=rim_h, blobs=out), open('/tmp/wheel_loc.json', 'w'))
