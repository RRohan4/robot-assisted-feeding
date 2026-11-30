"""Hold the bowl arm where it is and move only the jaw:  python jaw.py PCT"""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path.home()/'feeding/src'))
from feeding import bowl_arm as BA
io = BA.BowlArmIO(BA.JointMap(), write=True).open()
try:
    if not io.torque().all(): io.hold_here()
    io.jaw_to(float(sys.argv[1]))
    print('jaw now', round(float(io.lerobot()[5]), 1), '%; torque', io.torque().tolist())
finally:
    io.close()
