"""The tilted bowl's state for the scoop, SIDE grip (wheel_side plan): the bowl is carried rigidly by the pinch from
the grasp, so its rim centre and low side follow the bowl arm's MEASURED joints (forward kinematics of the plan's
keypoints; the bowl's far foot slides on the table). Prints scoop_real.py arguments:
  --bowl-xy X,Y --no-rim-fit --bowl-tilt-deg T --bowl-tilt-az A
  python tilt_state_side.py [--plan /tmp/side_live.json] [--rim-below-pinch .010]"""
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__import__('os').environ.get('FEEDING_ROOT', Path.home()/'feeding')); sys.path[:0] = [str(ROOT/'src')]
from feeding import bowl_arm as BA
from feeding.scoop import tilt as T
from feeding.rekep import wheel_side as WS, wheel_tilt as WT

ap = argparse.ArgumentParser(); ap.add_argument('--plan', default='/tmp/side_live.json')
ap.add_argument('--rim-below-pinch', type=float, default=.010, help='rim top this far below the pinch point (m)')
a = ap.parse_args()
P = json.loads(Path(a.plan).read_text()); G = P['geom']
g = WT.wheel_geometry(P['wheel'], G['shift'], G['rs_scale'], G['foot_r'])
jm = BA.JointMap(offsets_deg=np.array(json.loads((BA.CALIBRATION_DIR/'realsense_bowlarm.json').read_text())['bowl_arm_joint_offsets_deg']))
A = WS.make_arm(g, jm, G['tip_past'], G['open_pct'], G['joint_margin_deg'], obstacles=False)
with BA.BowlArmIO(jm) as io:
    q = io.q()
kp0, qg = np.array(P['keypoints']), np.asarray(P['q_grasp'], float)
s = WS.bowl_state(g, kp0, WS.carried(A, kp0, qg, q[:5]))
Tg = A.kin.T_base_gripper(np.r_[qg, A.jaw_hold]); Tq = A.kin.T_base_gripper(np.r_[q[:5], A.jaw_hold])
M = Tq @ np.linalg.inv(Tg)
hor = lambda v: v - (v @ g.up)*g.up
rim0 = g.bowl_axis + (g.h(kp0[0]) - a.rim_below_pinch - g.h(g.bowl_axis))*g.up       # rim-top centre at the grasp
rim = M[:3, :3] @ rim0 + M[:3, 3]
low = hor(M[:3, :3] @ -g.u); low /= np.linalg.norm(low)                                # toward the foot (the low side)
Tsb = np.array(json.loads((BA.CALIBRATION_DIR/'bowl_arm_base.json').read_text())['T_spoonbase_bowlbase'])
rim_s, low_s = Tsb[:3, :3] @ rim + Tsb[:3, 3], Tsb[:3, :3] @ low
rel = float(T.rel_azimuth(np.degrees(np.arctan2(low_s[1], low_s[0])), rim_s[:2]))
print(f'[tilt_state_side] claw tilt {s["tilt"]:.1f} deg, pinch up {s["rise"]*1e3:.0f} mm, model foot {s["foot_h"]*1e3:+.0f} mm vs the '
      f'table, slid {s["foot_slide"]*1e3:.0f} mm; low side {rel:+.0f} deg rel, rim centre ({rim_s[0]:.3f}, {rim_s[1]:+.3f})', file=sys.stderr)
print(f'--bowl-xy {rim_s[0]:.3f},{rim_s[1]:.3f} --no-rim-fit --bowl-tilt-deg {s["tilt"]:.1f} --bowl-tilt-az {rel:.0f}')
