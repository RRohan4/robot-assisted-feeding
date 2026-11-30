"""Render side-view keyframes from a recorded soft.py render batch (separate process, no warp; MUJOCO_GL=egl).
  MUJOCO_GL=egl SEL='[...]' python render_rec.py SPEC.npz.rec.npy SPEC.npz.res.json"""
import json, os, sys
import numpy as np
import soft as S
import mujoco
from PIL import Image

rec, res = np.load(sys.argv[1]), json.loads(open(sys.argv[2]).read())
sel = json.loads(os.environ['SEL'])
sc, cfg, _ = S.on.make_scene(S.T.DES, .30, S.T.NB['thin'])
m, d = sc.model, mujoco.MjData(sc.model)
r = mujoco.Renderer(m, 480, 640)
ts = m.opt.timestep
for w, c in enumerate(sel):
    p = S.plan_press(dict(entry=c['entry'], press=c['press'], variant=c['variant'], tip=S.TIPERR[c['err']]))
    _, ph = S.ctrl_rows(p, ts, cfg['closed_jaw'], 2.)
    steps = np.arange(rec.shape[1])*25
    pick, labels = [], []
    for code, lab, fr in ((1, 'insert end', .95), (2, 'mid drag', .5), (3, 'lift', .5)):
        idx = np.where(ph == code)[0]
        pick.append(idx[int(len(idx)*fr)]); labels.append(lab)
    pick.append(len(ph) - 1); labels.append('hold')
    tiles = []
    for st in pick:
        f = min(int(np.argmin(np.abs(steps - st))), rec.shape[1]-1)
        d.qpos[:] = rec[w, f]
        mujoco.mj_forward(m, d)
        r.update_scene(d, camera='side_cam')
        tiles.append(r.render().copy())
    img = np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)], 0)
    name = f"key_thin{c['scene']}_kp1-{round(1/c['kp'])}_press{int(c['press']*1e3)}_{c['err']}.png"
    Image.fromarray(img).save(S.OUT/name)
    print('wrote', name, 'panels', labels, 'grams', res['grams'][w], 'F_ema', res['f_ema'][w], flush=True)
