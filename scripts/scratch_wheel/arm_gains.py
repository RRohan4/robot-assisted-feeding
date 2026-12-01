"""Orange (bowl) arm servo P / I on pan, lift, elbow, flex (RAM: back to stock P16 I0 at power-off); read back.
  python arm_gains.py 32 3     # while it holds against the scoop
  python arm_gains.py 16 0     # stock, the rest of the time"""
import sys, os
from pathlib import Path
ROOT = Path(os.environ.get('FEEDING_ROOT', Path.home()/'feeding')); sys.path.insert(0, str(ROOT/'src'))
from feeding import bowl_arm as BA
P, I = int(sys.argv[1]), int(sys.argv[2])
base = BA.load_base(); jm = BA.JointMap(offsets_deg=base['offsets_deg'])
io = BA.BowlArmIO(jm, write=True).open()
try:
    for i in jm.ids[:4]:
        io._write(23, i, I, 1); io._write(21, i, P, 1)
    got = [(io._read(21, i, 1), io._read(23, i, 1)) for i in jm.ids[:4]]
finally:
    io.close()
ok = all(g == (P, I) for g in got)
print(f'[arm] gains P{P} I{I} on pan/lift/elbow/flex' if ok else f'[arm] gains did not take: {got} (P, I per joint)', flush=True)
sys.exit(0 if ok else 1)
