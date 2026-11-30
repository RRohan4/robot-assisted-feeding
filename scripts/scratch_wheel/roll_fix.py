"""Bowl arm wrist roll left past its encoder zero by hand (raw wrapped to ~4000): roll torque OFF, live readout while
it is twisted back by hand, locks as soon as it is back inside the range for 1 s.   python roll_fix.py [timeout_s=90]"""
import json, sys, time
sys.exit("roll_fix.py is obsolete since the Nov 29 re-seam (roll_reseam.py): the roll is a bounded joint, raw 285..3810; its 80..1500 numbers are wrong now")
from pathlib import Path
import numpy as np
sys.path[:0] = [str(Path.home()/'feeding/src')]
from feeding import bowl_arm as BA
T = int(sys.argv[1]) if len(sys.argv) > 1 else 90
LO, HI = 80, 1500                        # raw: the grab uses ~100 (-87.5 deg)
jm = BA.JointMap(offsets_deg=np.array(json.loads((BA.CALIBRATION_DIR/'realsense_bowlarm.json').read_text())['bowl_arm_joint_offsets_deg']))
with BA.BowlArmIO(jm, write=True) as io:
    rid = int(jm.ids[4])
    io._write(BA.TORQUE_ENABLE, rid, 0, 1)
    print('ROLL IS OFF: twist the orange claw back (it was left ~15 deg too far). Go slowly, stop when it says GOOD.', flush=True)
    good, t0, ok = 0, time.time(), False
    try:
        while time.time() - t0 < T:
            r = io._read(BA.PRESENT, rid)
            if LO <= r <= HI:
                good += 1; msg = 'GOOD - hold it there'
            else:
                good = 0; off = ((r - 4096) if r > 2048 else r) - LO
                msg = f'{abs(off)*360/4096:5.1f} deg {"short: keep twisting back the way you came" if off < 0 else "too far"}'
            print(f'\r  roll raw {r:4d}: {msg}            ', end='', flush=True)
            if good >= 5:
                ok = True; break
            time.sleep(.2)
    finally:
        io._write(BA.GOAL, rid, io._read(BA.PRESENT, rid)); io._write(BA.TORQUE_ENABLE, rid, 1, 1)
    print(f'\nLOCKED at raw {io._read(BA.PRESENT, rid)}: {"OK, in range - let go" if ok else "NOT in range (timed out)"}', flush=True)
