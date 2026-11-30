"""Wrist-roll slack test for the bowl arm (jaws empty): roll torque OFF for N s, print the joint each second, lock again.
  python roll_slack_test.py [seconds=20]"""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path[:0] = [str(Path.home()/'feeding/src')]
from feeding import bowl_arm as BA
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
jm = BA.JointMap(offsets_deg=np.array(json.loads((BA.CALIBRATION_DIR/'realsense_bowlarm.json').read_text())['bowl_arm_joint_offsets_deg']))
with BA.BowlArmIO(jm, write=True) as io:
    rid = int(jm.ids[4])
    r0 = io._read(BA.PRESENT, rid)
    io._write(BA.TORQUE_ENABLE, rid, 0, 1)
    print(f'ROLL IS OFF NOW for {N} s (torque enable reads {io._read(BA.TORQUE_ENABLE, rid, 1)}): twist the claw', flush=True)
    worst = 0.
    try:
        for k in range(N*4):
            d = (io._read(BA.PRESENT, rid) - r0)*360/4096; worst = max(worst, abs(d))
            if k % 4 == 0:
                print(f'  {N - k//4:2d} s left: roll moved {d:+6.1f} deg', flush=True)
            time.sleep(.25)
    finally:
        io._write(BA.GOAL, rid, io._read(BA.PRESENT, rid)); io._write(BA.TORQUE_ENABLE, rid, 1, 1)
    print(f'LOCKED again (torque enable {io._read(BA.TORQUE_ENABLE, rid, 1)}). Largest turn: {worst:.1f} deg', flush=True)
