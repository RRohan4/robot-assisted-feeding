"""Bowl-arm shoulder pan (motor 1): set the motor's own max-angle register (EEPROM 11) to the calibrated max (2971,
Nov 30) + DEG clockwise from above (+raw = clockwise). Writes ONLY that register (no torque, no goal); prints it
before/after. Pair with BOWL_PAN_CW_DEG=DEG for the software limit (bowl_arm.JointMap).
    python scripts/scratch_wheel/pan_limit.py DEG      # DEG=0 restores 2971"""
import fcntl, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'src'))
import scservo_sdk as scs
from feeding import bowl_arm as BA

CAL_MAX, ID, MAX_REG, LOCK_REG = 2971, 1, 11, 55
new = int(round(CAL_MAX + float(sys.argv[1])*4096/360))
if not CAL_MAX <= new <= 3500:
    sys.exit(f'refused: max {new} outside [{CAL_MAX}, 3500]')
lk = open(BA.BowlArmIO.LOCK, "w"); fcntl.flock(lk, fcntl.LOCK_EX)
ph, pk = scs.PortHandler(BA.PORT), scs.PacketHandler(0)
if not ph.openPort() or not ph.setBaudRate(1000000):
    sys.exit('cannot open the bowl-arm port')
before, c, _ = pk.read2ByteTxRx(ph, ID, MAX_REG)
assert c == scs.COMM_SUCCESS, 'read failed'
pk.write1ByteTxRx(ph, ID, LOCK_REG, 0)
r1 = pk.write2ByteTxRx(ph, ID, MAX_REG, new)[0]
pk.write1ByteTxRx(ph, ID, LOCK_REG, 1)
after, c, _ = pk.read2ByteTxRx(ph, ID, MAX_REG)
print(f'pan (motor {ID}) max-angle register: {before} -> {after} (asked {new}; write {"ok" if r1 == scs.COMM_SUCCESS else "FAILED"})')
ph.closePort()
