import sys, json, numpy as np
from pathlib import Path
ROOT = Path(__import__('os').environ.get('FEEDING_ROOT', Path.home()/'feeding')); sys.path[:0] = [str(ROOT/'src')]
from feeding import two_camera as tc, bowl_arm as BA
rs, zed = tc.load(); W = json.loads(Path('/tmp/wheel_arm.json').read_text()); X = np.array(W['centre_tri'])
print('RS centre', np.round(rs.center, 3).tolist(), 'ZED centre', np.round(zed.center, 3).tolist())
a, b = X - rs.center, X - zed.center
print(f'angle between rays at the wheel {np.degrees(np.arccos(a@b/np.linalg.norm(a)/np.linalg.norm(b))):.1f} deg')
ur, uz = rs.project(X)[0][0], zed.project(X)[0][0]
for dr, dz in (((2, 0), (0, 0)), ((0, 2), (0, 0)), ((0, 0), (2, 0)), ((0, 0), (0, 2))):
    P, g = tc.triangulate(rs, ur + dr, zed, uz + np.array(dz))
    print(f'RS +{dr} px, ZED +{dz} px -> moves {np.round((P[0]-X)*1e3, 1).tolist()} mm (gap {g[0]*1e3:.1f})')
cal = json.loads((BA.CALIBRATION_DIR/'realsense_bowlarm.json').read_text())
z = np.load(ROOT/'outputs/cfg_probe/look2.npz'); q = z['q'].copy(); q[:5] += np.deg2rad(cal['bowl_arm_joint_offsets_deg'])
kin = BA.arm_kinematics(None, table=False); t = BA.tip_position(kin, q)
print('claw (fixed finger) tip at capture', np.round(t, 4).tolist(), 'px RS', np.round(rs.project(t)[0][0]).tolist(), 'ZED', np.round(zed.project(t)[0][0]).tolist())
