"""Print the planned dish centre / tip per waypoint relative to the bowl: python dish_trace.py RUN"""
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(__import__('os').environ.get('FEEDING_ROOT', Path.home()/'feeding')); sys.path[:0] = [str(ROOT/'src')]
from feeding.scoop.scene import ScoopScene, load_config
from feeding.scoop.solver import SpoonIK
run = ROOT/sys.argv[1]; tr = json.loads((run/'trial.json').read_text())
rc = json.loads((ROOT/'config/scoop_real.json').read_text()); cfg = load_config()
if rc.get('bowl_profile'): cfg['bowl_profile'] = rc['bowl_profile']
cfg['spoon'].update(rc['spoon'])
if rc.get('fingertip_to_dish_center'): cfg['spoon']['neck'] = rc['fingertip_to_dish_center'] - cfg['spoon']['length']/2
cfg['table_top_z'] = tr['table_z']; cfg['beans']['settle_seconds'] = .01
geo = ScoopScene(cfg, seed=0, n_beans=1, cache_dir=ROOT/'outputs/scoop_sim/placement_cache')
ik = SpoonIK(geo.spoon, 0.); tc = rc.get('tip_correction', {}); ik.correction = (tc.get('radial', 0.), tc.get('down', 0.))
c = np.asarray(tr['tilt_fit']['center'][:2]); rad = c/np.linalg.norm(c)
print('bowl centre', np.round(c, 3), 'plan', {k: v for k, v in tr['plan'].items() if not isinstance(v, list) or len(v) < 4})
print(' i  phase      dish_x  dish_y  dish_z | radial(+far) side(+left) mm | tip z  | spoon x-axis')
for i, (q, ph) in enumerate(zip(tr['Q'], tr['phases'])):
    t, R = ik.fk(np.asarray(q)[:5]); d = t - R[:, 0]*geo.spoon.a
    r = d[:2] - c
    if i % 3 == 0 or ph != tr['phases'][i-1]:
        print(f'{i:3d} {ph:9s} {d[0]:.3f} {d[1]:+.3f} {d[2]*1e3:6.1f} | {r@rad*1e3:+6.0f} {(r@np.r_[-rad[1],rad[0]])*1e3:+6.0f} | {t[2]*1e3:6.1f} | {np.round(R[:,0],2)}')
