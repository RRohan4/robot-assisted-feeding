"""End of day: torque OFF on all six motors of one arm (the arm goes limp; Rohan holds it). Writes only the torque-enable
register (40) = 0; no goals, no gains. Reads back the torque flags.

    python scripts/scratch_wheel/arm_off.py bowl|spoon"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'src'))
import scservo_sdk as scs
from feeding import bowl_arm as BA

which = sys.argv[1] if sys.argv[1:] else ''
if which not in ('bowl', 'spoon'):
    sys.exit('usage: arm_off.py bowl|spoon')
port = BA.SPOON_PORT if which == 'spoon' else BA.PORT
ph, pk = scs.PortHandler(port), scs.PacketHandler(0)
if not ph.openPort() or not ph.setBaudRate(1000000):
    sys.exit(f'cannot open {port}')
try:
    for i in range(1, 7):
        for _ in range(3):
            if pk.write1ByteTxRx(ph, i, 40, 0)[0] == scs.COMM_SUCCESS:
                break
    flags = [pk.read1ByteTxRx(ph, i, 40)[0] for i in range(1, 7)]
    print(f'[off] {which} arm torque flags (0 = off): {flags}', flush=True)
finally:
    ph.closePort()
