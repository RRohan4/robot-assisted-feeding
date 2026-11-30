import sys, time, numpy as np; sys.path.insert(0, "src")
from feeding import bowl_arm as BA
jm = BA.JointMap()
io = BA.BowlArmIO(jm, write=True).open()
try:
    io.hold_here()
    raw = io.raw().astype(int)
    goal = raw.copy()
    for e in np.linspace(raw[2], 2940, 40):
        goal[2] = int(round(e)); io.command(goal, joints=[2]); time.sleep(.05)
    time.sleep(1.)
    print("elbow raw now", int(io.raw()[2]), "all raw", io.raw().astype(int).tolist())
finally:
    io.close()
