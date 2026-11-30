"""BowlArmIO safety rules (no hardware: a fake bus)."""
import json
import numpy as np
import pytest
from feeding import bowl_arm as BA

pytestmark = pytest.mark.skipif(not BA.MOTOR_CAL.exists(), reason='bowl-arm motor calibration not on this machine')


class Bus(BA.BowlArmIO):
    def __init__(self, present, goal):
        super().__init__(BA.JointMap(), write=True)
        self.reg = {(BA.PRESENT, int(i)): int(p) for i, p in zip(self.jm.ids, present)}
        self.reg.update({(BA.GOAL, int(i)): int(g) for i, g in zip(self.jm.ids, goal)})
        self.sent = []

    def _read(self, addr, i, nbytes=2):
        return self.reg.get((addr, int(i)), 0)

    def _write(self, addr, i, v, nbytes=2):          # the real checks, a fake wire
        v = int(round(v)); self._check(addr, i, v); self.sent.append((addr, int(i), v))
        if addr == BA.GOAL:
            self.reg[(addr, int(i))] = v


def mid():
    jm = BA.JointMap(); return np.round(jm.mid).astype(int)


def test_roll_is_bounded_not_full_turn():
    jm = BA.JointMap()
    assert jm.hi[4] - jm.lo[4] < 4000, 'the wrist roll must be a bounded joint (scripts/scratch_wheel/roll_reseam.py)'
    with pytest.raises(ValueError):
        jm.q_to_raw(jm.raw_to_q(np.r_[mid()[:4], jm.hi[4] + 50, mid()[5]]))


def test_goal_out_of_range_refused():
    b = Bus(mid(), mid()); rid = b.roll_id
    with pytest.raises(RuntimeError, match='outside its range'):
        b._write(BA.GOAL, rid, 4090)
    with pytest.raises(RuntimeError, match='outside its range'):
        b._write(BA.GOAL, rid, 5)


def test_big_jump_refused_small_step_ok():
    b = Bus(mid(), mid()); rid = b.roll_id; p = int(mid()[4])
    b._write(BA.GOAL, rid, p + 300)                  # ~26 deg
    with pytest.raises(RuntimeError, match='deg from where it is'):
        b._write(BA.GOAL, rid, p + 1000)             # ~88 deg


def test_torque_on_needs_goal_at_present():
    m = mid(); b = Bus(m, np.zeros(6))               # after a power cycle the goal registers read 0
    with pytest.raises(RuntimeError, match='write the goal first'):
        b._write(BA.TORQUE_ENABLE, b.jm.ids[0], 1, 1)
    b.hold_here()                                    # goal first, then torque: fine
    assert sum(1 for a, _, v in b.sent if a == BA.TORQUE_ENABLE and v) == 6


def test_torque_on_refused_past_range():
    m = mid(); m[4] = 20; b = Bus(m, m)              # roll turned by hand past its limit
    with pytest.raises(RuntimeError):
        b._write(BA.TORQUE_ENABLE, b.roll_id, 1, 1)
