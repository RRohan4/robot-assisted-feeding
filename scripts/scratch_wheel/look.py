"""Snapshot both cameras and overlay the bowl arm's model fingertips (bowl-arm frame, two-camera calibration).
   python look.py TAG [ROLL_OFFSET ...]     fixed jaw = green, moving jaw = magenta, tip = yellow ring; one colour
   tint per roll offset (first = full colour). Saves outputs/cfg_probe/TAG_{realsense,zed}.jpg (+ _crop) and TAG.npz."""
import sys, json, cv2, numpy as np
from pathlib import Path
ROOT = Path(__import__('os').environ.get('FEEDING_ROOT', Path.home()/'feeding')); sys.path[:0] = [str(ROOT/s) for s in ('src', 'experiments')]
from feeding.zed_camera import use_sdk_env; use_sdk_env()
from feeding import bowl_arm as BA, two_camera as tc
import dual_camera_calib as D

tag = sys.argv[1]
rolls = [float(r) for r in sys.argv[2:]] or [None]
cal = json.loads((BA.CALIBRATION_DIR/'realsense_bowlarm.json').read_text())
off = np.array(cal['bowl_arm_joint_offsets_deg'], float)
cams = dict(realsense=tc.CameraCal.load('realsense'), zed=tc.CameraCal.load('zed'))
with BA.BowlArmIO(BA.JointMap(offsets_deg=np.zeros(5))) as io:
    raw_q = io.q()                     # model q with zero offsets
print('raw q (deg, zero offsets):', np.round(np.rad2deg(raw_q), 1).tolist())
kin = BA.arm_kinematics(None, table=False)
imgs = {}
for C in (D.RealSense(), D.Zed()):
    imgs[C.name] = C.capture(); C.close()
np.savez(ROOT/f'outputs/cfg_probe/{tag}.npz', q=raw_q, **{f'{k}_bgr': v[0] for k, v in imgs.items()},
         **{f'{k}_depth': v[1] for k, v in imgs.items()})
for name, (bgr, _) in imgs.items():
    img = bgr.copy(); cam = cams[name]; pts = []
    for k, r in enumerate(rolls):
        o = off.copy()
        if r is not None: o[4] = r
        q = raw_q.copy(); q[:5] += np.deg2rad(o)
        kin._update(q)
        f = 1. if k == 0 else .45
        for j, col in (('fixed', (0, 255, 0)), ('moving', (255, 0, 255))):
            P = np.array([kin._data.geom_xpos[kin.model.geom(f'{j}_jaw_sph_tip{i}').id] for i in (1, 2, 3)])
            uv, _ = cam.project(P)
            for u in uv:
                cv2.circle(img, tuple(int(x) for x in u), 3 if k == 0 else 2, tuple(int(c*f) for c in col), -1)
            pts += list(uv)
        tip = BA.tip_position(kin, q)
        uv, _ = cam.project(tip); cv2.circle(img, tuple(int(x) for x in uv[0]), 7, (0, 255, 255), 1)
        cv2.putText(img, f'roll {o[4]:.0f}', tuple(int(x)+8 for x in uv[0]), 0, .4, (0, 255, 255), 1)
        print(name, f'roll {o[4]:.1f}: tip {np.round(tip, 3).tolist()} px {np.round(uv[0]).tolist()}')
    cv2.imwrite(str(ROOT/f'outputs/cfg_probe/{tag}_{name}.jpg'), img)
    c = np.mean(pts, 0).astype(int); h = 90 if name == 'realsense' else 120
    y0, x0 = max(c[1]-h, 0), max(c[0]-h, 0)
    crop = img[y0:c[1]+h, x0:c[0]+h]
    cv2.imwrite(str(ROOT/f'outputs/cfg_probe/{tag}_{name}_crop.jpg'), cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC))
print('saved', tag)
