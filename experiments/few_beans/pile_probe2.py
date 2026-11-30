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
    px, K, T = RT._px(obs)
    D = np.asarray(obs['depth'], float); H_, W_ = D.shape
    g_ = cv2.cvtColor(obs['rgb'], cv2.COLOR_RGB2GRAY).astype(float)
    grad = np.hypot(cv2.Sobel(g_, cv2.CV_64F, 1, 0), cv2.Sobel(g_, cv2.CV_64F, 0, 1))
    th_ = np.linspace(0, 2*np.pi, 72, endpoint=False); seen = []
    ring_ = np.array([px(tb.center + tb.rim_radius*(np.cos(t)*tb.R[:, 0] + np.sin(t)*tb.R[:, 1])) for t in th_], np.int32)
    E = np.zeros((H_, W_), np.uint8); cv2.fillPoly(E, [ring_], 1)
    gv, gu = np.mgrid[0:H_:12, 0:W_:12]; sel = E[gv, gu] > 0
    for pu, pv in zip(gu[sel], gv[sel]):
        with urllib.request.urlopen(f'http://127.0.0.1:8765/segment?npz={out/"obs.npz"}&u={pu}&v={pv}', timeout=30) as r:
            ms_ = np.load(json.loads(r.read())['masks'])
        for m_ in ms_:
            if not 100 < m_.sum() < 8000 or any((m_ & s_).sum() > .9*m_.sum() for s_ in seen):
                continue
            seen.append(m_)
            v3, u3 = np.nonzero(m_ & (D > 0)); d3 = D[v3, u3]
            Q = np.c_[(u3 - K[0, 2])/K[0, 0]*d3, (v3 - K[1, 2])/K[1, 1]*d3, d3] @ T[:3, :3].T + T[:3, 3]
            L = (Q - tb.center) @ tb.R
            rr = np.linalg.norm(L[:, :2], axis=1)
            n_, _, st_, _ = cv2.connectedComponentsWithStats(m_.astype(np.uint8))
            blob = st_[1:, cv2.CC_STAT_AREA].max()/m_.sum()
            print(f'{run} #{len(seen)-1}: {int(m_.sum())} px depth {len(Q)} tex {grad[cv2.erode(m_.astype(np.uint8), np.ones((5, 5))) > 0].mean():.0f} '
                  f'inside {np.mean(rr < tb.rim_radius - .005) if len(Q) else 0:.2f} below {np.mean(L[:, 2] < -.005) if len(Q) else 0:.2f} blob {blob:.2f}')
    img = cv2.cvtColor(obs['rgb'], cv2.COLOR_RGB2BGR); tiles = []
    for i, m_ in enumerate(seen):
        t_ = img.copy(); t_[m_] = (.4*t_[m_] + .6*np.array([255, 255, 0])).astype(np.uint8)
        cv2.putText(t_, f'#{i}', (10, 30), 0, 1, (0, 255, 0), 2); tiles.append(cv2.resize(t_[150:400, 250:600], (350, 250)))
    while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(f'/tmp/probe_{run}.jpg', np.vstack([np.hstack(tiles[i:i+4]) for i in range(0, len(tiles), 4)]))
