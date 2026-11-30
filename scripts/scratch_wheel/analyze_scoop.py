"""Where did the spoon actually go? For a scoop_real run dir: spoon tip from the COMMANDED and MEASURED joints (trial
log), the planned waypoints, the scoop spot, drawn on the planning camera image; plus a side view along the scoop:
tip height vs the real surface under it (RealSense point cloud of obs.npz: bowl floor / beans).
  python analyze_scoop.py outputs/scoop_real/<date>/<run>     -> <run>/analysis_{image,side}.png"""
import sys, json
from pathlib import Path
import numpy as np, cv2
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = Path(__import__('os').environ.get('FEEDING_ROOT', Path.home()/'feeding')); sys.path[:0] = [str(ROOT/'src')]
from feeding.paths import CALIBRATION_DIR
from feeding.scoop import real
from feeding.scoop.scene import ScoopScene, load_config
from feeding.scoop.solver import SpoonIK

run = ROOT/sys.argv[1]
tr = json.loads((run/'trial.json').read_text()); obs = np.load(run/'obs.npz')
rc = json.loads((ROOT/'config/scoop_real.json').read_text())
cfg = load_config()
if rc.get('bowl_profile'):
    cfg['bowl_profile'] = rc['bowl_profile']
cfg['spoon'].update(rc['spoon'])
if rc.get('fingertip_to_dish_center'):
    cfg['spoon']['neck'] = rc['fingertip_to_dish_center'] - cfg['spoon']['length']/2
cfg['table_top_z'] = tr['table_z']; cfg['beans']['settle_seconds'] = .01
geo = ScoopScene(cfg, seed=0, n_beans=1, cache_dir=ROOT/'outputs/scoop_sim/placement_cache')
ik = SpoonIK(geo.spoon, 0.)
tc = rc.get('tip_correction', {}); ik.correction = (tc.get('radial', 0.), tc.get('down', 0.))
L = [e for e in tr['log'] if 'cmd' in e and 'meas' in e]
tips = lambda Qs: np.array([ik.fk(np.asarray(q)[:5])[0] for q in Qs])
dishes = lambda Qs: np.array([(lambda t, R: t - R[:, 0]*geo.spoon.a)(*ik.fk(np.asarray(q)[:5])) for q in Qs])
cmd, meas = (tips([e['cmd'] for e in L]), tips([e['meas'] for e in L])) if L else (tips(tr['Q']), tips(tr['Q']))   # dry run: plan only
plan = tips(tr['Q']); ph = [e['phase'] for e in L] if L else list(tr['phases'])
spot = np.asarray(tr['entry_p'], float)
K, Tc = np.asarray(obs['intrinsics']), np.asarray(obs['T_base_camera'])
Tcb = np.linalg.inv(Tc)


def px(P):
    c = np.atleast_2d(P) @ Tcb[:3, :3].T + Tcb[:3, 3]
    return np.c_[K[0, 0]*c[:, 0]/c[:, 2] + K[0, 2], K[1, 1]*c[:, 1]/c[:, 2] + K[1, 2]]


img = cv2.cvtColor(obs['rgb'], cv2.COLOR_RGB2BGR) if obs['rgb'].shape[-1] == 3 else obs['rgb']
for P, col, w in ((plan, (0, 255, 255), 2), (meas, (255, 255, 0), 1), (dishes(tr['Q']), (0, 0, 255), 2)):
    cv2.polylines(img, [px(P).astype(np.int32)], False, col, w)
i_low = int(np.argmin(meas[:, 2]))
cv2.circle(img, tuple(px(meas[i_low])[0].astype(int)), 5, (255, 0, 255), 2)
s = px(np.r_[spot, tr['entry_surface_z'] if tr['entry_surface_z'] > -.5 else meas[i_low, 2]])[0].astype(int)
cv2.drawMarker(img, tuple(s), (0, 255, 0), cv2.MARKER_CROSS, 16, 2)
pts = real.backproject(obs['depth'], obs['intrinsics'], obs['T_base_camera'])
c = px(np.r_[spot, meas[i_low, 2]])[0].astype(int); h = 90
crop = img[max(c[1]-h, 0):c[1]+h, max(c[0]-h, 0):c[0]+h]
cv2.imwrite(str(run/'analysis_image.png'), np.hstack([cv2.resize(img, None, fx=1, fy=1)[:, :],
                                                       cv2.resize(crop, (img.shape[0], img.shape[0]))]))
# side view: along the drag direction through the spot
u = np.asarray(tr['entry_u'], float); u /= np.linalg.norm(u)
P = pts.reshape(-1, 3); P = P[np.isfinite(P).all(1) & (np.abs(P[:, 2]) < .3)]
rel = P[:, :2] - spot; along, across = rel @ u, rel @ np.r_[-u[1], u[0]]
band = (np.abs(across) < .012) & (np.abs(along) < .12)
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.scatter(along[band]*1e3, P[band, 2]*1e3, s=2, c='0.6', label='camera points (beans / bowl), ±12 mm of the scoop line')
for T_, lab, col in ((plan, 'planned tip (waypoints)', 'orange'), (cmd, 'commanded tip', 'gold'), (meas, 'tip from measured joints', 'tab:blue')):
    r_ = T_[:, :2] - spot
    ax.plot((r_ @ u)*1e3, T_[:, 2]*1e3, '-', color=col, lw=1.5, label=lab)
dp = dishes(tr['Q']); r_ = dp[:, :2] - spot
ax.plot((r_ @ u)*1e3, dp[:, 2]*1e3, '--', color='tab:red', lw=1.5, label='planned DISH centre')
ax.axvline(0, color='g', ls=':', label='scoop spot')
ax.set_xlabel('mm along the drag direction'); ax.set_ylabel('z mm (spoon frame)'); ax.set_xlim(-120, 120)
ax.set_ylim(min(P[band, 2].min()*1e3, meas[:, 2].min()*1e3) - 10, 200); ax.legend(fontsize=7, loc='upper right'); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(run/'analysis_side.png', dpi=110)
lo = meas[i_low]; near = band & (np.abs(along - (lo[:2] - spot) @ u) < .01)
surf = np.percentile(P[near, 2], 90) if near.any() else np.nan
d_spot = np.linalg.norm(lo[:2] - spot)
print(f'lowest measured tip {np.round(lo*1e3).astype(int).tolist()} mm in phase {ph[i_low]}: {d_spot*1e3:.0f} mm from the scoop spot; '
      f'camera surface there {surf*1e3:.0f} mm -> tip {(lo[2] - surf)*1e3:+.0f} mm relative to it')
print(f'planned lowest tip {np.round(plan[np.argmin(plan[:, 2])]*1e3).astype(int).tolist()} mm; commanded-vs-measured tip gap at the lowest point '
      f'{np.round((meas[i_low] - cmd[i_low])*1e3).astype(int).tolist()} mm')
