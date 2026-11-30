"""Joint-margin study for the ReKep wheel tilt (handoff task A). PLANNING ONLY: no serial port is opened.

  python margin_study.py WHEEL_JSON MARGIN_DEG [--auto-tilt] [--q DEG*5] > row.json

Plans hover -> grasp -> tilt 30 -> tilt 15 (wheel_tilt.solve) with the solvers' joint bounds shrunk by MARGIN_DEG
(negative widens them: shows where the tilt would WANT the joints) and prints one JSON row: per stage success,
per-joint margin to the calibrated limits (deg), achieved tilt, solve time."""
import argparse, json, sys, time, io, contextlib
from pathlib import Path
import numpy as np
ROOT = Path.home()/'feeding'
sys.path[:0] = [str(ROOT/'src')]
from feeding import bowl_arm as BA
from feeding.rekep import wheel_tilt as WT

ap = argparse.ArgumentParser()
ap.add_argument('wheel_json')
ap.add_argument('margin', type=float)
ap.add_argument('--auto-tilt', action='store_true')
ap.add_argument('--q', type=float, nargs=5, default=[66.0, -24.7, -10.4, 59.3, 113.9],
                help='start joints (model deg); default: the 15:47 live plan start (arm raised, not gripping)')
ap.add_argument('--theta1', type=float, default=30.)
ap.add_argument('--theta2', type=float, default=15.)
ap.add_argument('--chain', type=float, default=None, help='wheel_tilt.solve chain_step_deg')
a = ap.parse_args()

G = dict(shift=[.0035, -.0146, .001], shift_closing=-.010, depth=.006, open_pct=60., rs_scale=.94, foot_r=.045)
W = json.loads(Path(a.wheel_json).read_text())
g = WT.wheel_geometry(W, G['shift'], G['rs_scale'], G['foot_r'])
jm = BA.JointMap(offsets_deg=np.array(json.loads((BA.CALIBRATION_DIR/'realsense_bowlarm.json').read_text())['bowl_arm_joint_offsets_deg']))
q0 = np.r_[np.deg2rad(a.q), jm.jaw_pct_to_rad(60.)]
A = WT.make_arm(g, jm, G['depth'], G['shift_closing'], G['open_pct'], joint_margin_deg=a.margin)
log = io.StringIO()
t0 = time.time()
with contextlib.redirect_stdout(log):
    r = WT.solve(g, A, q0, G['depth'], a.theta1, a.theta2, close_sign=None, auto_tilt=a.auto_tilt, chain_step_deg=a.chain,
                 out=f'/tmp/margin_study/prog_{Path(a.wheel_json).stem}_{a.margin:+.0f}{"_auto" if a.auto_tilt else ""}_c{a.chain}')
st = r['stages']
row = dict(wheel=Path(a.wheel_json).name, margin_req=a.margin, auto_tilt=a.auto_tilt, chain=a.chain, ok=r['ok'], facing=WT.facing_deg(g),
           max_tilt=r['max_tilt'], theta1=r['theta1'], theta2=r['theta2'], seconds=time.time() - t0,
           close_sign=st['grasp']['close_sign'], approach_deg=st['grasp']['approach_from_down_deg'],
           axle_err_deg=st['grasp']['axle_err_deg'])
for n in ('grasp', 'hover', 'tilt1', 'tilt2'):
    s = st[n]
    row[n] = dict(success=bool(s.get('success_all', s['success'])), margin_deg=np.round(s['margin_deg'], 1).tolist(),
                  min_margin=float(np.min(s['margin_deg'])),
                  **{k: float(s[k]) for k in ('theta_achieved', 'solve_time', 'foot_drift', 'twist_deg', 'k0_err', 'k1_err', 'jaw_turn_deg', 'jaw_turn_path_max', 'joint_travel_deg')
                     if k in s})
    if 'path' in s:
        row[n]['path_time'] = float(s['path']['solve_time'])
        row[n]['subgoal_ok'] = bool(s['success'])
        row[n]['path_ok'] = bool(s['path']['success'])
        row[n]['chained'] = bool(s['path'].get('chained'))
for n in ('q_grasp', 'q_tilt1', 'q_tilt2'):
    row[n] = np.round(np.degrees(r[n]), 1).tolist()
row['log'] = [l for l in log.getvalue().splitlines() if l.startswith('[rekep]')]
print(json.dumps(row))
