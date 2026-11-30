"""Tilted-bowl inner floor across y / along x through the centre (same model scoop_real plans on):
  python corner_probe.py RUN THETA REL_AZ"""
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(__import__('os').environ.get('FEEDING_ROOT', Path.home()/'feeding')); sys.path[:0] = [str(ROOT/'src')]
from feeding.scoop import tilt as T
from feeding.scoop.bowl import Bowl
from feeding.scoop.scene import ScoopScene, load_config
tr = json.loads((ROOT/sys.argv[1]/'trial.json').read_text()); th, rel = float(sys.argv[2]), float(sys.argv[3])
rc = json.loads((ROOT/'config/scoop_real.json').read_text()); cfg = load_config()
if rc.get('bowl_profile'): cfg['bowl_profile'] = rc['bowl_profile']
cfg['beans']['settle_seconds'] = .01
geo = ScoopScene(cfg, seed=0, n_beans=1, cache_dir=ROOT/'outputs/scoop_sim/placement_cache')
prof = json.loads((ROOT/cfg['bowl_profile']).read_text()); h = prof['height_m']
tz = tr['table_z']; c = np.asarray(tr['tilt_fit']['center'][:2])
base = Bowl(geo.bowl.inner_rh, geo.bowl.wall, h, np.r_[c, tz + h])
tb = T.TiltedBowl.resting(base, T.load_outer(prof), th, T.abs_azimuth(rel, c), c, tz)
lp = tb.low_point(); print('centre', c.round(3), 'low point', lp.round(3), 'floor z there', np.round(tb.inner_z(lp)*1e3, 1), 'mm')
print('across y at x = centre x (inner z mm):')
for dy in np.arange(-.10, .101, .01):
    p = np.r_[c[0], c[1] + dy]; print(f'  y {p[1]:+.3f}: {tb.inner_z(p)[0]*1e3:6.1f}')
print('along x at y = low point y:')
for dx in np.arange(-.10, .101, .01):
    p = np.r_[c[0] + dx, lp[1]]; print(f'  x {p[0]:.3f}: {tb.inner_z(p)[0]*1e3:6.1f}')
