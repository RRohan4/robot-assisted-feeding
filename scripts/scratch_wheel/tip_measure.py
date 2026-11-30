"""Real claw tip (camera, background-subtracted against /tmp/wheel_obs.npz) vs the model tip at the current joints."""
import sys, json, yaml, cv2, numpy as np
from pathlib import Path
ROOT = Path(__import__('os').environ.get('FEEDING_ROOT', Path.home()/'feeding')); sys.path[:0] = [str(ROOT/s) for s in ('scripts', 'src', 'lerobot/src', 'experiments')]
from feeding import bowl_arm as BA
from feeding.rekep.environment import ReKepSO101Env
base = BA.load_base(); T = np.asarray(base['T']); jm = BA.JointMap(offsets_deg=base['offsets_deg'])
with BA.BowlArmIO(jm) as r:
    q = r.q()
kin = BA.arm_kinematics(None, table=False)
tip_model = BA.to_spoon(T, BA.tip_position(kin, q))[0]
env = ReKepSO101Env(yaml.safe_load((ROOT/'src/feeding/rekep/configs/config.yaml').read_text())['env'], execute=False, hardware=True)
o = env.get_cam_obs(); D, K, Tc, rgb = o['depth'], o['intrinsics'], o['T_base_camera'], o['rgb']
B = np.load('/tmp/wheel_obs.npz')['depth']
H, W = D.shape; v, u = np.mgrid[:H, :W]
pc = np.dstack([(u-K[0, 2])*D/K[0, 0], (v-K[1, 2])*D/K[1, 1], D]) @ Tc[:3, :3].T + Tc[:3, 3]
new = (D > 0) & ((B == 0) | (D < B - .02))
new &= np.linalg.norm(pc - tip_model, axis=-1) < .15
hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
new &= hsv[..., 2] < 90
new = cv2.morphologyEx(new.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
nl, lab, st, _ = cv2.connectedComponentsWithStats(new.astype(np.uint8), 8)
big = 1 + int(np.argmax(st[1:, 4])) if nl > 1 else 0
new = lab == big
P = pc[new]
pl = json.loads((ROOT/'config/calibration/table_plane.json').read_text()); n, d = np.array(pl['normal']), pl['offset']
h = P @ n + d
low = P[h <= np.percentile(h, 3)]
tip_real = np.median(low, 0)
print(f'model tip {np.round(tip_model, 3).tolist()}  real tip (lowest new points, {len(P)} new px) {np.round(tip_real, 3).tolist()}')
print(f'real - model (mm): {np.round((tip_real - tip_model)*1e3).tolist()}; real tip {float(tip_real @ n + d)*1e3:.0f} mm above the table')
vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR); vis[new] = (255, 0, 255)
def px(p):
    c = np.linalg.inv(Tc) @ np.r_[p, 1]; return int(K[0, 0]*c[0]/c[2] + K[0, 2]), int(K[1, 1]*c[1]/c[2] + K[1, 2])
cv2.circle(vis, px(tip_model), 6, (0, 255, 255), 2); cv2.circle(vis, px(tip_real), 6, (0, 255, 0), 2)
cv2.imwrite(str(ROOT/'outputs/cfg_probe/tip_measure.jpg'), vis)
json.dump(dict(q=q.tolist(), tip_model=tip_model.tolist(), tip_real=tip_real.tolist()), open('/tmp/tip_measure.json', 'w'))
