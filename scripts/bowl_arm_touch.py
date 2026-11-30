#!/usr/bin/env python3
"""Bowl-arm joint offsets from claw-tip TABLE TOUCHES (no camera).

The LeRobot motor calibration puts each joint's zero at the middle of the swept range, not at the model's zero, so the
bowl arm's FK is off by tens of mm (Nov 21: model 83 mm, ruler 35 mm). Touching the closed claw tip to the table at
several postures gives "tip height = 0" equations in the arm's own frame (base on the same table as the spoon arm,
table 38 mm below the base origin), which fit the shoulder_lift / elbow_flex / wrist_flex offsets.

  .venv/bin/python scripts/bowl_arm_touch.py --record     # arm 1-5 torque OFF (support it!), Enter per touch, q to end
  .venv/bin/python scripts/bowl_arm_touch.py --record --capture   # + a RealSense frame per touch (poses.json, the
        calibrate_bowl_arm.py format: --label DIR works on it). Each touch then also fixes the tip's distance from the
        camera (tip height 0, the table depth right under it), which the claw clicks alone cannot.
  .venv/bin/python scripts/bowl_arm_touch.py --fit DIR [--ruler-mm H --ruler-q d1,d2,d3,d4,d5]

Record: the jaw stays closed (torque on). Put the closed claw tip on the table and press Enter; vary the reach (near /
far), the elbow and the wrist angle between touches (6-10 touches). 'q' + Enter: the arm is held where it is (torque on).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from feeding import bowl_arm as BA  # noqa: E402
from feeding import bowl_arm_calib as BC  # noqa: E402

OUT = ROOT/'outputs/bowl_touch'
OFF_J = (1, 2, 3)          # shoulder_lift, elbow_flex, wrist_flex


def record(args):
    jm = BA.JointMap()
    run = OUT/time.strftime('%Y%m%dT%H%M%S')
    run.mkdir(parents=True)
    touches = []
    cam = rec = None
    if args.capture:
        import cv2
        import yaml
        from feeding.rekep.environment import ReKepSO101Env
        cam = ReKepSO101Env(yaml.safe_load((ROOT/'src/feeding/rekep/configs/config.yaml').read_text())['env'],
                            execute=False, hardware=True)
        camcal = json.loads((BA.CALIBRATION_DIR/'external_camera.json').read_text())
        rec = dict(poses=[], intrinsics=camcal['intrinsics'], T_base_camera_at_capture=camcal['T_base_camera'],
                   depth_units='m', touch_run=True, joint_note='q_* are model rad with ZERO joint offsets')
    io = BA.BowlArmIO(jm, write=True).open()
    try:
        print('Hold the bowl arm (joints 1-5 go limp), then press Enter.', flush=True)
        input()
        for i in jm.ids[:5]:
            io._write(BA.TORQUE_ENABLE, i, 0, 1)
        print('Arm torque OFF (jaw still on). Claw tip on the table -> Enter to record; q + Enter to finish.', flush=True)
        while True:
            print(f'touch {len(touches)+1}: claw tip on the table, Enter (or q + Enter to finish)', flush=True)
            s = input().strip().lower()
            if s == 'q':
                break
            raw = np.median([io.raw() for _ in range(5)], 0)
            q = jm.raw_to_q(raw)
            touches.append(dict(raw=raw.tolist(), q=q.tolist()))
            (run/'touches.json').write_text(json.dumps(dict(touches=touches), indent=1) + '\n')
            if cam is not None:
                i = len(touches) - 1
                for k in range(6):
                    try:
                        obs = cam.get_cam_obs()
                        break
                    except RuntimeError as e:
                        print(f'  [camera] {e}; retry {k+1}/6', flush=True)
                        time.sleep(3.)
                else:
                    raise RuntimeError('RealSense unavailable')
                cv2.imwrite(str(run/f'color_{i:02d}.png'), cv2.cvtColor(obs['rgb'], cv2.COLOR_RGB2BGR))
                np.save(run/f'depth_{i:02d}.npy', obs['depth'].astype(np.float32))
                rec['poses'].append(dict(index=i, q_measured=q.tolist(), raw=raw.tolist(), color=f'color_{i:02d}.png',
                                         depth=f'depth_{i:02d}.npy', touch=True))
                (run/'poses.json').write_text(json.dumps(rec, indent=1) + '\n')
                print('  frame saved', flush=True)
            print(f'  recorded: {np.round(np.degrees(q[:5]), 1).tolist()} deg', flush=True)
    finally:
        try:
            io.hold_here()
            print('Holding (torque on) at the current pose.', flush=True)
        except Exception as e:
            print(f'[warn] could not re-enable torque: {e}', flush=True)
        io.close()
    print(f'{len(touches)} touches -> {run/"touches.json"}\nNext: .venv/bin/python scripts/bowl_arm_touch.py --fit '
          f'{run.relative_to(ROOT)}', flush=True)


def fit_offsets(Q, heights, prior_deg=30.):
    """Offsets (deg, joints OFF_J) so the own-frame tip heights above the table match `heights` (m)."""
    from scipy.optimize import least_squares
    kin = BA.arm_kinematics(None)

    def h(x, q):
        off = np.zeros(5)
        off[list(OFF_J)] = x
        return BC.tips_for(kin, [q], off)[0][2] - BA.TABLE_Z_ARM

    def resid(x):
        r = [h(x, q) - z for q, z in zip(Q, heights)]
        return np.r_[np.array(r)*1e3, x/prior_deg]          # mm; weak prior
    s = least_squares(resid, np.zeros(3), loss='soft_l1', f_scale=5.)
    res = np.array([h(s.x, q) - z for q, z in zip(Q, heights)])*1e3
    return s.x, res, np.array([h(np.zeros(3), q) - z for q, z in zip(Q, heights)])*1e3


def fit(args):
    run = Path(args.fit)
    T = json.loads((run/'touches.json').read_text())['touches']
    Q = [np.array(t['q']) for t in T]
    H = [0.]*len(Q)
    if args.ruler_mm is not None:
        Q.append(np.r_[np.radians([float(v) for v in args.ruler_q.split(',')]), 0.])
        H.append(args.ruler_mm/1e3)
    x, res, res0 = fit_offsets(Q, H)
    print(f'{len(Q)} points; zero offsets: height error median {np.median(np.abs(res0)):.0f} mm (max {np.abs(res0).max():.0f})')
    print(f'offsets (lift, elbow, wrist) {np.round(x, 1).tolist()} deg -> residual median {np.median(np.abs(res)):.1f} mm, '
          f'max {np.abs(res).max():.1f} mm')
    print('per point (mm):', np.round(res, 1).tolist())
    out = dict(offsets_deg=dict(zip(('shoulder_lift', 'elbow_flex', 'wrist_flex'), x.tolist())),
               residual_mm=res.tolist(), n=len(Q), source=str(run), ruler_mm=args.ruler_mm, ruler_q_deg=args.ruler_q,
               time=time.strftime('%Y-%m-%d %H:%M:%S'))
    (run/'offsets.json').write_text(json.dumps(out, indent=1) + '\n')
    print(f'saved {run/"offsets.json"}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--record', action='store_true')
    ap.add_argument('--capture', action='store_true', help='--record: also save a RealSense frame per touch')
    ap.add_argument('--fit', metavar='DIR')
    ap.add_argument('--ruler-mm', type=float, help='an extra point: claw tip height measured with a ruler (mm)')
    ap.add_argument('--ruler-q', help='its model joints (deg, 5, comma-separated)')
    a = ap.parse_args()
    if a.record:
        return record(a)
    if a.fit:
        return fit(a)
    ap.print_help()


if __name__ == '__main__':
    main()
