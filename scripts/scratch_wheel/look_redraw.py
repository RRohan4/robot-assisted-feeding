"""Redraw a look.py capture: one panel per roll offset, fixed jaw tips green, moving magenta, joined by a line.
   python look_redraw.py TAG ROLL [ROLL ...]   (runs offline, no hardware)"""
import sys, json, cv2, numpy as np
from pathlib import Path
ROOT = Path(__import__('os').environ.get('FEEDING_ROOT', Path.home()/'feeding')); sys.path[:0] = [str(ROOT/'src')]
from feeding import bowl_arm as BA, two_camera as tc
tag, rolls = sys.argv[1], [float(r) for r in sys.argv[2:]]
z = np.load(ROOT/f'outputs/cfg_probe/{tag}.npz'); raw_q = z['q']
off = np.array(json.loads((BA.CALIBRATION_DIR/'realsense_bowlarm.json').read_text())['bowl_arm_joint_offsets_deg'])
kin = BA.arm_kinematics(None, table=False)
for name in ('realsense', 'zed'):
    cam = tc.CameraCal.load(name); panels = []
    for r in rolls:
        o = off.copy(); o[4] = r; q = raw_q.copy(); q[:5] += np.deg2rad(o); kin._update(q)
        img = z[f'{name}_bgr'].copy(); cen = {}
        for j, col in (('fixed', (0, 255, 0)), ('moving', (255, 0, 255))):
            P = np.array([kin._data.geom_xpos[kin.model.geom(f'{j}_jaw_sph_tip{i}').id] for i in (1, 2, 3)])
            uv, _ = cam.project(P); cen[j] = uv.mean(0)
            for u in uv: cv2.circle(img, tuple(int(x) for x in u), 2, col, -1)
        cv2.line(img, tuple(int(x) for x in cen['fixed']), tuple(int(x) for x in cen['moving']), (0, 255, 255), 1)
        c = ((cen['fixed'] + cen['moving'])/2).astype(int); h = 45 if name == 'realsense' else 60
        crop = cv2.resize(img[c[1]-h:c[1]+h, c[0]-h:c[0]+h], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        cv2.putText(crop, f'roll {r:.0f}', (8, 24), 0, .8, (255, 255, 255), 2); panels.append(crop)
    cv2.imwrite(str(ROOT/f'outputs/cfg_probe/{tag}_{name}_rolls.jpg'), np.hstack(panels))
