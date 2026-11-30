"""Offline check of grip_arm.py's ctilt loop with the joint margin (handoff task A). NO ROBOT: the 'measured' joints
are a SYNTHETIC sag: the pose for (goal tilt - SAG_DEG), SAG ramping in over the first 10 deg
(the 15:42 open-loop 15 deg measured 9.5 deg, so the default 5.5).

  python ctilt_sim.py WHEEL_JSON [--plan-margin 5] [--reserve 1] [--sag 5.5]

Plans (wheel_tilt.solve, chained), then runs the ctilt loop (same logic as grip_arm.py ctilt) to 30 and then 15 deg."""
import argparse, json, sys, contextlib, io as _io
from pathlib import Path
import numpy as np
ROOT = Path.home()/'feeding'
sys.path[:0] = [str(ROOT/'src')]
from feeding import bowl_arm as BA
from feeding.rekep import wheel_tilt as WT

ap = argparse.ArgumentParser()
ap.add_argument('wheel_json')
ap.add_argument('--plan-margin', type=float, default=5.)
ap.add_argument('--reserve', type=float, default=1.)
ap.add_argument('--sag', type=float, default=5.5)
ap.add_argument('--q', type=float, nargs=5, default=[66.0, -24.7, -10.4, 59.3, 113.9])
a = ap.parse_args()

G = dict(shift=[.0035, -.0146, .001], shift_closing=-.010, depth=.006, open_pct=60., rs_scale=.94, foot_r=.045)
g = WT.wheel_geometry(json.loads(Path(a.wheel_json).read_text()), G['shift'], G['rs_scale'], G['foot_r'])
jm = BA.JointMap(offsets_deg=np.array(json.loads((BA.CALIBRATION_DIR/'realsense_bowlarm.json').read_text())['bowl_arm_joint_offsets_deg']))
mk = lambda m: WT.make_arm(g, jm, G['depth'], G['shift_closing'], G['open_pct'], joint_margin_deg=m)
A, A_r, A_wide = mk(a.plan_margin), (mk(a.reserve) if a.reserve < a.plan_margin else None), mk(-20.)
with contextlib.redirect_stdout(_io.StringIO()):
    r = WT.solve(g, A, np.r_[np.deg2rad(a.q), jm.jaw_pct_to_rad(60.)], G['depth'], chain_step_deg=5.)
print(f'plan (margin {a.plan_margin:g}): ok {r["ok"]}, tilt-stage margins {np.round(r["stages"]["tilt1"]["margin_deg"], 1).tolist()} / '
      f'{np.round(r["stages"]["tilt2"]["margin_deg"], 1).tolist()}')
qg = r['q_grasp']
# synthetic sag, as a tilt shortfall: the arm settles at the pose for (goal tilt - sag), sag = a.sag * min(1, tilt/10)
# (5.5 deg at 15: the 15:42 open-loop run). Solved warm from the goal on the same program (wide bounds: the real arm
# can sag past the planning bounds). A model of the loop's job, not of the real arm's joint deflections.
goal_q, goal_th = qg.copy(), 0.
cache = {}
def meas():
    k = (goal_th, tuple(np.round(goal_q, 6)))
    if k not in cache:
        s = a.sag*min(1., goal_th/10.)
        cache[k] = goal_q if s <= 0 else WT.tilt_step(g, A_wide, qg, goal_th - s, goal_q)[0]
    return cache[k]
summary = []
for target in (30., 15.):
    prev, corr, used_reserve, stop = WT.measured_tilt(g, A, qg, meas())[0], 0., 0, None
    worst = np.full(5, np.inf)
    for it in range(16):
        th = WT.measured_tilt(g, A, qg, meas())[0]
        ramp_done = abs(prev - (target + corr)) < 1e-6
        if ramp_done and abs(target - th) <= 1.:
            break
        if ramp_done:
            corr = float(np.clip(corr + (target - th), -10., 10.))
        goal = float(np.clip(target + corr, 0., 45.))
        nxt = prev + float(np.clip(goal - prev, -5., 5.))
        q_s, dense, d, dp = WT.tilt_step(g, A, qg, nxt, goal_q)
        tag = ''
        if not (d['success'] and dp['success']) and A_r is not None:
            q_s, dense, d, dp = WT.tilt_step(g, A_r, qg, nxt, goal_q)
            used_reserve += 1
            tag = ' (reserve)'
        if not (d['success'] and dp['success']):
            stop = f'{nxt:.1f} deg not reachable'
            print(f'  iter {it}: goal {nxt:.1f}{tag}: NOT MET, stopping')
            break
        m = WT.margins_deg(dense, A.lim)
        worst = np.minimum(worst, m)
        print(f'  iter {it}: measured {th:.1f} -> goal {nxt:.1f} deg (corr {corr:+.1f}){tag}, goal joint margin '
              f'{np.round(m, 1).tolist()}; the last goal sagged by {np.degrees(np.abs(meas() - goal_q)).max():.1f} deg (joints)')
        goal_q, prev, goal_th = q_s, nxt, nxt
    th = WT.measured_tilt(g, A, qg, meas())[0]
    print(f'ctilt {target:.0f}: measured {th:.1f} deg after {it} rounds; reserve used {used_reserve}x; worst commanded '
          f'margin {np.round(worst, 1).tolist()}{"; " + stop if stop else ""}')
    summary.append(dict(target=target, measured=th, rounds=it, reserve_used=used_reserve, worst_margin=worst.tolist(), stop=stop))
print(json.dumps(dict(wheel=Path(a.wheel_json).name, plan_margin=a.plan_margin, reserve=a.reserve, sag=a.sag,
                      plan_ok=r['ok'], runs=summary)))
