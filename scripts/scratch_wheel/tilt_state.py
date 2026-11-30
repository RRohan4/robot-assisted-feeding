"""The tilted bowl's state from the BOWL ARM's measured joints (not the RealSense rim fit, which has been erratic):
tilt = rotation of the pinch point about the foot since the grasp (ReKep plan keypoints k0, k2), low side = the foot
direction, rim-top centre = the located bowl centre shifted toward the high side by height*sin(tilt).
Prints scoop_real.py arguments:  --bowl-xy X,Y --no-rim-fit --bowl-tilt-deg T --bowl-tilt-az A
  python tilt_state.py [--plan /tmp/rekep_live.json] [--height .063]"""
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__import__('os').environ.get('FEEDING_ROOT', Path.home()/'feeding')); sys.path[:0] = [str(ROOT/'src')]
from feeding import bowl_arm as BA
from feeding.scoop import tilt as T

ap = argparse.ArgumentParser(); ap.add_argument('--plan', default='/tmp/rekep_live.json'); ap.add_argument('--height', type=float, default=.063)
a = ap.parse_args()
P = json.loads(Path(a.plan).read_text()); kp = np.array(P['keypoints'])
W = json.loads(Path(P.get('wheel_json', '/tmp/wheel_arm.json')).read_text())
n = np.array(W['table_normal']); n = n if n[2] > 0 else -n
hor = lambda v: v - (v @ n)*n
off = np.array(json.loads((BA.CALIBRATION_DIR/'realsense_bowlarm.json').read_text())['bowl_arm_joint_offsets_deg'])
jm = BA.JointMap(offsets_deg=off)
with BA.BowlArmIO(jm) as io:
    q = io.q()
from feeding.rekep import wheel_tilt as WT          # the same measurement as grip_arm ctilt
G = dict(dict(shift=[.0035, -.0146, .001], shift_closing=-.010, depth=.006, open_pct=60., rs_scale=.94, foot_r=.045),
         **P.get('geom', {}))
g = WT.wheel_geometry(W, G['shift'], G['rs_scale'], G['foot_r'])
A = WT.make_arm(g, jm, G['depth'], G['shift_closing'], G['open_pct'])
tilt, drift, twist = WT.measured_tilt(g, A, np.asarray(P['q_grasp']), np.asarray(q)[:5])
f = g.foot
Tsb = np.array(json.loads((BA.CALIBRATION_DIR/'bowl_arm_base.json').read_text())['T_spoonbase_bowlbase'])
b = np.array(W['bowl_tri'])
low_a = hor(f - b); low_a /= np.linalg.norm(low_a)
rim_a = b - a.height*np.sin(np.deg2rad(tilt))*low_a          # rim-top centre moves toward the high side
rim_s = Tsb[:3, :3] @ rim_a + Tsb[:3, 3]
low_s = Tsb[:3, :3] @ low_a
rel = float(T.rel_azimuth(np.degrees(np.arctan2(low_s[1], low_s[0])), rim_s[:2]))
print(f'[tilt_state] tilt {tilt:.1f} deg (pinch point {drift*1e3:.0f} mm off its circle about the foot, twist '
      f'{twist:.1f} deg), low side {rel:+.0f} deg rel, rim centre ({rim_s[0]:.3f}, {rim_s[1]:+.3f})',
      file=sys.stderr)
print(f'--bowl-xy {rim_s[0]:.3f},{rim_s[1]:.3f} --no-rim-fit --bowl-tilt-deg {tilt:.1f} --bowl-tilt-az {rel:.0f}')
