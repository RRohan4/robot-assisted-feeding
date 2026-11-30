"""Triangulate each labelled pose's RealSense + ZED clicks with the saved *_bowlarm.json and compare with FK (in-sample)."""
import sys, json, numpy as np
from pathlib import Path
ROOT = Path(__import__('os').environ.get('FEEDING_ROOT', Path.home()/'feeding')); sys.path[:0] = [str(ROOT/'src')]
from feeding import bowl_arm as BA, bowl_arm_calib as BC, two_camera as tc
run = ROOT/sys.argv[1]
meta, clicks = json.loads((run/'poses.json').read_text()), json.loads((run/'clicks.json').read_text())
cal = json.loads((BA.CALIBRATION_DIR/'realsense_bowlarm.json').read_text())
tip = np.array(cal['tip_offset_gripperframe_m']); off = np.array(cal['bowl_arm_joint_offsets_deg'])
rs, zed = tc.load(); kin = BA.arm_kinematics(None)
fk = BC.tips_for(kin, [p['q_measured'] for p in meta['poses']], off, tip)
idx = [i for i in range(len(fk)) if clicks['realsense'].get(str(i)) and clicks['zed'].get(str(i))]
P, gap = tc.triangulate(rs, [clicks['realsense'][str(i)] for i in idx], zed, [clicks['zed'][str(i)] for i in idx])
e = np.linalg.norm(P - fk[idx], axis=1)*1e3
print(f'tip {np.round(tip*1e3,1).tolist()} mm, offsets {np.round(off,1).tolist()}; {len(idx)} poses: triangulated vs FK '
      f'median {np.median(e):.1f} mm, p90 {np.percentile(e,90):.1f}, max {e.max():.1f}; ray gap median {np.median(gap)*1e3:.1f} mm')
