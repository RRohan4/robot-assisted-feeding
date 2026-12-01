"""Rohan sets the grasp by hand (Nov 30): `off` turns the bowl arm's torque off (all six motors: the arm goes limp,
he holds it), `record` reads the joints (read-only) and saves them as the reference grasp. Torque stays off after
`record` (he sets the arm down; the next run's settle step turns it back on).

    python scripts/scratch_wheel/teach_grasp.py off|record"""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from feeding import bowl_arm as BA

jm = BA.JointMap(offsets_deg=np.array(json.loads((BA.CALIBRATION_DIR/'realsense_bowlarm.json').read_text())['bowl_arm_joint_offsets_deg']))
cmd = sys.argv[1] if sys.argv[1:] else ''
if cmd == 'off':
    with BA.BowlArmIO(jm, write=True) as io:
        for i in jm.ids:
            io._write(BA.TORQUE_ENABLE, i, 0, 1)
        print('[teach] torque OFF on all six bowl-arm motors:', io.torque().tolist(), flush=True)
elif cmd == 'record':
    with BA.BowlArmIO(jm) as io:                      # read-only
        raw, q = io.raw(), io.q()
    rec = dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), raw=raw.astype(int).tolist(),
               q_model_deg=np.round(np.degrees(q[:5]), 2).tolist(), jaw_pct=round(float(jm.raw_to_lerobot(raw)[5]), 1),
               lerobot=np.round(jm.raw_to_lerobot(raw), 2).tolist())
    out = ROOT/'config/taught_grasp.json'
    hist = ROOT/'outputs/teach'; hist.mkdir(parents=True, exist_ok=True)
    (hist/f'grasp_{time.strftime("%Y%m%d_%H%M%S")}.json').write_text(json.dumps(rec, indent=1))
    out.write_text(json.dumps(rec, indent=1))
    print('[teach] recorded:', json.dumps(rec), flush=True)
    print(f'[teach] saved {out}', flush=True)
else:
    sys.exit(__doc__)
