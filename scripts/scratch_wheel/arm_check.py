"""READ-ONLY health check of an arm's bus: every motor answers? position, goal, torque on/off, voltage, temperature,
load, and the EEPROM homing offset (register 31). Never writes anything.

    python scripts/scratch_wheel/arm_check.py [bowl|spoon]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'src'))
import scservo_sdk as scs
from feeding import bowl_arm as BA

port = BA.SPOON_PORT if sys.argv[1:] == ['spoon'] else BA.PORT
REG = [('pos', 56, 2), ('goal', 42, 2), ('torque', 40, 1), ('volt', 62, 1), ('temp', 63, 1), ('load', 60, 2),
       ('offset', 31, 2), ('min', 9, 2), ('max', 11, 2), ('mode', 33, 1)]
ph, pk = scs.PortHandler(port), scs.PacketHandler(0)
if not ph.openPort() or not ph.setBaudRate(1000000):
    sys.exit(f'cannot open {port}')
bad = 0
try:
    for i in range(1, 7):
        out = []
        for name, a, n in REG:
            v = None
            for _ in range(3):
                v_, c, _ = (pk.read2ByteTxRx if n == 2 else pk.read1ByteTxRx)(ph, i, a)
                if c == scs.COMM_SUCCESS:
                    v = v_; break
            if v is None:
                bad += 1
            elif name == 'volt':
                v = f'{v/10:.1f}V'
            elif name == 'load':
                v = -(v & 1023) if v & 1024 else v
            elif name == 'offset':
                v = -(v & 2047) if v & 2048 else v
            out.append(f'{name}={"FAIL" if v is None else v}')
        print(f'motor {i}: ' + '  '.join(out), flush=True)
finally:
    ph.closePort()
print('ALL OK' if bad == 0 else f'{bad} READS FAILED')
