"""Offline: every SAM candidate mask pile() sees on saved runs, with stats, plus an image per run (scratch, Nov 29)."""
import json, sys, urllib.request
from pathlib import Path
import numpy as np, cv2
sys.path[:0] = [str(Path(__file__).resolve().parents[2]/'src'), str(Path(__file__).resolve().parent)]
import real_trace as RT
from feeding.scoop import tilt as tiltmod
from feeding.scoop.bowl import Bowl
from feeding.scoop.scene import ScoopScene, load_config
from feeding.paths import CALIBRATION_DIR
from feeding import bowl_arm as BA

ROOT = RT.ROOT
for run in sys.argv[1:]:
    out = ROOT/'outputs/few_beans/real/2026-11-29'/run
    rec = json.loads((out/'run.json').read_text()); obs = dict(np.load(out/'obs.npz'))
    guess = np.array([float(v) for v in rec['args']['bowl_xy'].split(',')])
    rc = json.loads((ROOT/'config/scoop_real.json').read_text()); cfg = load_config()
    cfg['bowl_profile'] = rc.get('bowl_profile', cfg['bowl_profile']); cfg['bowl_center_xy'] = guess.tolist()
    prof = json.loads((ROOT/cfg['bowl_profile']).read_text()); height = prof['height_m']
    pl = json.loads((CALIBRATION_DIR/'table_plane.json').read_text()); n_, d_ = pl['normal'], pl['offset']
    table_z = float(-(d_ + n_[0]*guess[0] + n_[1]*guess[1])/n_[2]); cfg['table_top_z'] = table_z
    cfg['beans']['settle_seconds'] = .01
    geo = ScoopScene(cfg, seed=0, n_beans=1, cache_dir=ROOT/'outputs/scoop_sim/placement_cache')
    cb = rec['cam_bowl']; S = BA.load_base()['T']
    c_s = S[:3, :3] @ np.asarray(cb['rim_centre_arm']) + S[:3, 3]
    n_s = S[:3, :3] @ np.asarray(cb['axis_arm']); n_s = n_s/np.linalg.norm(n_s)*np.sign(n_s[2])
    tb = tiltmod.TiltedBowl.from_rim(Bowl(geo.bowl.inner_rh, geo.bowl.wall, height, np.r_[guess, table_z + height]),
                                     tiltmod.load_outer(prof), c_s, n_s, table_z)
    P, c, m = RT.pile(obs, out, tb)
    img = cv2.cvtColor(obs['rgb'], cv2.COLOR_RGB2BGR)
    if m is not None:
        img[m] = (.4*img[m] + .6*np.array([255, 255, 0])).astype(np.uint8)
    cv2.imwrite(f'/tmp/probe_{run}.jpg', img)
