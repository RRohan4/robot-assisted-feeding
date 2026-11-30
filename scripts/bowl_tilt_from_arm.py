#!/usr/bin/env python3
"""Bowl tilt from the bowl arm's own joints (READ-ONLY: never writes to a motor).

The bowl starts flat on the table. Grip its rim with the bowl arm, then:
  .venv/bin/python scripts/bowl_tilt_from_arm.py --save-flat        # remember the gripper pose with the bowl flat
tilt the bowl (teleop / ReKep / by hand with torque off), then:
  .venv/bin/python scripts/bowl_tilt_from_arm.py                    # print the tilt since --save-flat
It prints the tilt angle (the rotation of the gripper since the flat pose, i.e. of the rigidly held bowl) and the
--bowl-tilt-deg / --bowl-tilt-az flags for scripts/scoop_real.py. The low side is opposite the gripped rim, so the
direction only needs which side you grip: --grip-az (deg, same convention as --bowl-tilt-az: 0 = the far side of the
bowl, on the line from the spoon arm's base through the bowl centre, +90 = to the left seen from the spoon arm).
No base pose of the bowl arm is needed: the tilt angle is a relative rotation, measured in the bowl arm's own frame.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT/'experiments', ROOT/'src', ROOT/'lerobot'/'src'):
    sys.path.insert(0, str(p))

from feeding.bowl_arm import PORT, MOTOR_CAL  # noqa: E402
JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']
STATE = ROOT/'outputs/bowl_tilt/flat.json'


def read_raw(port=PORT, n=5):
    """Median of n reads of Present_Position (addr 56) for ids 1-6. Read-only."""
    import scservo_sdk as scs
    ph, pk = scs.PortHandler(port), scs.PacketHandler(0)
    if not ph.openPort() or not ph.setBaudRate(1000000):
        raise SystemExit(f'cannot open {port}')
    try:
        reads = []
        for _ in range(n):
            row = []
            for i in range(1, 7):
                v, res, _ = pk.read2ByteTxRx(ph, i, 56)
                if res != scs.COMM_SUCCESS:
                    raise SystemExit(f'motor {i} did not answer')
                row.append(v)
            reads.append(row)
            time.sleep(.02)
        return np.median(np.array(reads, float), 0)
    finally:
        ph.closePort()


def to_lerobot(raw, cal):
    """LeRobot normalisation: joints in degrees about the middle of the calibrated range, gripper in percent."""
    out = []
    for j, r in zip(JOINTS, raw):
        c = cal[j]
        if j == 'gripper':
            out.append((r - c['range_min'])/(c['range_max'] - c['range_min'])*100.)
        else:
            out.append((r - (c['range_min'] + c['range_max'])/2)*360./4095.)
    return np.array(out)


def gripper_rotation(deg):
    import realsense_ik_auto as ria          # SO-101 MuJoCo model + joint mapping (same arm type as the spoon arm)
    model = ria.Model()
    return model.kinematics.T_base_gripper(model.q(deg[:4], deg[4], deg[5]))[:3, :3]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--save-flat', action='store_true', help='store the current gripper pose as the flat-bowl reference')
    ap.add_argument('--grip-az', type=float, default=None, help='where the gripped rim is (deg, --bowl-tilt-az convention)')
    a = ap.parse_args()
    cal = json.loads(MOTOR_CAL.read_text())
    deg = to_lerobot(read_raw(), cal)
    print('[bowl arm] joints (deg; gripper %):', np.round(deg, 1).tolist())
    if a.save_flat:
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps(dict(deg=deg.tolist(), time=time.strftime('%Y-%m-%d %H:%M:%S')), indent=1))
        print(f'[bowl arm] flat reference saved to {STATE.relative_to(ROOT)}')
        return
    if not STATE.exists():
        raise SystemExit('No flat reference: grip the flat bowl and run with --save-flat first')
    flat = np.array(json.loads(STATE.read_text())['deg'])
    R = gripper_rotation(deg) @ gripper_rotation(flat).T      # rotation since the flat pose (bowl arm base frame)
    axis = R @ np.array([0, 0, 1.])                            # the bowl's axis, initially vertical
    tilt = float(np.degrees(np.arccos(np.clip(axis[2], -1, 1))))
    spin = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1)/2, -1, 1))))
    print(f'[bowl tilt] {tilt:.1f} deg from flat (gripper rotated {spin:.1f} deg in total; '
          f'joint change {np.round(deg - flat, 1).tolist()})')
    if a.grip_az is not None:
        low = (a.grip_az + 180 + 180) % 360 - 180
        print(f'[bowl tilt] low side opposite the grip, at {low:.0f} deg. For scoop_real.py:')
        print(f'  --bowl-tilt-deg {tilt:.1f} --bowl-tilt-az {low:.0f}')
    else:
        print('[bowl tilt] pass --grip-az to get the scoop_real.py flags')


if __name__ == '__main__':
    main()
