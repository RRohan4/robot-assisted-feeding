import sys; sys.path.insert(0, "src")
from feeding import bowl_arm as BA
jm = BA.JointMap()
with BA.BowlArmIO(jm) as r:
    for j, i in enumerate(jm.ids):
        g = lambda a, n=2: r._read(a, i, n)
        print(f"id {i}: present {g(56)} goal {g(42)} min_lim {g(9)} max_lim {g(11)} torque_en {g(40, 1)} torque_lim {g(48)} load {g(60)} status {g(65, 1)} temp {g(63, 1)} volt {g(62, 1)}")
