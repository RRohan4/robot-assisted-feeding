#!/usr/bin/env python3
"""Bowl arm, ReKep, DRY RUN ONLY: solve the bowl-arm joints that grip the rim and tilt the bowl to --tilt-deg with its
low side toward --tilt-az, then check that the spoon arm can scoop the bowl in that pose. Never opens a serial port
(the bowl arm is not touched) or a camera unless --observe is given (RealSense only, no arm).

  .venv/bin/python scripts/bowl_tilt_rekep.py --tilt-deg 20 --tilt-az 180 --bowl-xy 0.32,-0.085
  .venv/bin/python scripts/bowl_tilt_rekep.py --tilt-deg 15 --tilt-az -45 --bowl-arm-base 0.55,-0.30,135 --preset tilt_v10

--tilt-az: low-side direction in deg from the radial line spoon-arm base -> bowl (0 far side, 180 toward the spoon arm,
+90 left). The bowl arm's base pose comes from config/calibration/bowl_arm.json (missing today: a placeholder is used
and flagged) or --bowl-arm-base x,y,yaw_deg (spoon-arm base frame, same table).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from feeding.rekep import bowl_tilt as BT  # noqa: E402
from feeding.scoop import tilt  # noqa: E402
from feeding.scoop.bowl import Bowl  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tilt-deg', type=float, required=True)
    ap.add_argument('--tilt-az', type=float, default=180.)
    ap.add_argument('--bowl-xy', default='0.32,-0.085')
    ap.add_argument('--bowl-arm-base', default=None, help='x,y,yaw_deg of the bowl arm base (placeholder pose)')
    ap.add_argument('--preset', default=None, help='also plan the spoon arm on the resulting bowl (e.g. tilt_v10, side_base)')
    ap.add_argument('--config', default=str(ROOT/'config/scoop_real.json'))
    a = ap.parse_args()
    rc = json.loads(Path(a.config).read_text())
    prof = json.loads((ROOT/rc['bowl_profile']).read_text())
    outer = tilt.load_outer(prof)
    xy = np.array([float(v) for v in a.bowl_xy.split(',')])
    plane = json.loads((ROOT/'config/calibration/table_plane.json').read_text())
    n, d = plane['normal'], plane['offset']
    tz = float(-(d + n[0]*xy[0] + n[1]*xy[1])/n[2])
    bowl = Bowl.from_json(ROOT/rc['bowl_profile'], xy, tz)
    az = tilt.abs_azimuth(a.tilt_az, xy)
    arm = BT.BowlArm.load(base_xy_yaw=None if a.bowl_arm_base is None else [float(v) for v in a.bowl_arm_base.split(',')],
                          bowl_xy=xy)
    print(f"[bowl arm] base at {np.round(arm.T[:3, 3], 3).tolist()} yaw "
          f"{np.degrees(np.arctan2(arm.T[1, 0], arm.T[0, 0])):.0f} deg ({'calibrated' if arm.calibrated else 'PLACEHOLDER: config/calibration/bowl_arm.json is missing'})")
    kp = BT.bowl_keypoints(bowl, outer, np.eye(3), bowl.center, az, tz)
    out = ROOT/'outputs/rekep/bowl_tilt'/f'tilt{a.tilt_deg:.0f}_az{a.tilt_az:.0f}'
    r = BT.solve_tilt(arm, kp, a.tilt_deg, bowl.rim_radius + bowl.wall/2, out=out)
    print(f"[rekep] program + constraints: {out.relative_to(ROOT)} (2 stages: grasp keypoint 0, tilt)")
    for name, key in (('grasp', 'grasp'), ('tilt', 'tilt')):
        dbg = r[key]
        print(f"[rekep] {name}: success {dbg['success']}, sub-goal violations {np.round(dbg['subgoal_violation'], 4).tolist()}, "
              f"min clearance {dbg['min_clearance']*1e3:.0f} mm")
    print(f"[rekep] path: success {r['path_debug']['success']}, {len(r['path'])} poses")
    print(f"[rekep] joints (model rad) grasp {np.round(r['q_grasp'], 3).tolist()} -> tilt {np.round(r['q_tilt'], 3).tolist()}")
    print(f"[rekep] resulting bowl: {tilt.describe_tilt(r['theta_deg'], r['az_deg'], r['rim_center'][:2])}; "
          f"rim centre {np.round(r['rim_center'], 3).tolist()}; {'OK' if r['ok'] else 'NOT SOLVED within tolerance'}")
    print('[rekep] not modelled: bowl-arm vs bowl / spoon-arm collisions, the bowl and beans load, the grip slipping')
    if a.preset:
        from feeding.scoop.controller import ScoopParams
        from feeding.scoop.scene import ScoopScene, load_config
        from feeding.scoop.solver import SpoonIK
        cfg = load_config()
        cfg['bowl_profile'] = rc['bowl_profile']
        cfg['spoon'].update(rc['spoon'])
        cfg['scoop'].update(rc['scoop_overrides'])
        pre = rc['presets'][a.preset]
        pre = pre if isinstance(pre, dict) else dict(params=pre)
        cfg['scoop'].update(pre.get('scoop_overrides', {}) if pre.get('mode') != 'scrape' else {})
        cfg['bowl_center_xy'], cfg['table_top_z'] = xy.tolist(), tz
        cfg['beans']['settle_seconds'] = .01
        geo = ScoopScene(cfg, seed=0, n_beans=1, cache_dir=ROOT/'outputs/scoop_sim/placement_cache')
        tb = tilt.TiltedBowl.from_rim(bowl, outer, r['rim_center'], r['axis'], tz)
        P = ScoopParams.from_vector(pre['params'])
        entry, Pu, plan, pl, lines = tilt.plan_tilted(tb, geo, SpoonIK(geo.spoon, 0.), P, pre, geo.cfg,
                                                      tilt.synthetic_pool_map(tb, .015),
                                                      [P.insert_depth] + list(np.arange(P.insert_depth - .003, .0049, -.003)))
        print('\n'.join(lines))
        if plan is not None:
            # the bowl arm's gripper sits on the high rim: how close does the spoon / claw come to the grip point?
            from feeding.scoop.solver import SpoonIK as _IK
            ik = _IK(geo.spoon, 0.)
            grip = r['keypoints_tilted'][0]
            dmin = min(float(np.min(np.linalg.norm(ik.fk(q)[0] + pl.under @ ik.fk(q)[1].T - grip, axis=1))) for q in plan[4])
            print(f'[spoon] closest spoon/claw point to the bowl-arm grip point along the scoop: {dmin*1e3:.0f} mm')


if __name__ == '__main__':
    main()
