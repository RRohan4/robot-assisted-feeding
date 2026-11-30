"""Torque cap and servo monitoring for the STS3215 pitch joints during a scrape (thin_layer_fixes, sim: a 20% cap on
shoulder lift, elbow and wrist flex bounds the spoon-bowl force at ~10-16 N whatever the tip error).

Register: `Torque_Limit`, STS/SMS control table address 48 (2 bytes), in the SRAM block (addresses 40-71, from
Torque_Enable at 40; LeRobot lerobot/motors/feetech/tables.py). Units 0-1000 = 0-100% of the servo's maximum torque. It is
RAM: it does not survive a power cycle and writing it does not wear the EEPROM, so it can be written in a loop. At power-on
the servo copies it from the EEPROM `Max_Torque_Limit` (address 16), which this module never writes (EEPROM writes need
Lock = 0 and wear the flash). verify_ram_register() checks the table before any write and refuses otherwise.

100% = the value read back from each servo before capping (normally its Max_Torque_Limit), restored exactly afterwards.
"""
import time

import numpy as np

REGISTER = 'Torque_Limit'          # SRAM, addr 48
RAM_ADDRESS = 48
SRAM_START = 40                    # Torque_Enable: first SRAM register of the STS/SMS table
EEPROM_REGISTER = 'Max_Torque_Limit'   # addr 16, never written here
CAPPED = ('shoulder_lift', 'elbow_flex', 'wrist_flex')
FULL_SCALE = 1000


def verify_ram_register(bus=None):
    """Raise unless Torque_Limit is the 2-byte SRAM register at address 48 in LeRobot's STS3215 table (and, given a
    bus, every arm motor is an STS3215 using that table)."""
    from lerobot.motors.feetech.tables import MODEL_CONTROL_TABLE
    table = MODEL_CONTROL_TABLE['sts3215']
    addr, size = table[REGISTER]
    if (addr, size) != (RAM_ADDRESS, 2) or addr < table['Torque_Enable'][0] or table[EEPROM_REGISTER][0] >= SRAM_START:
        raise RuntimeError(f'{REGISTER} is at {addr}/{size} bytes in the LeRobot table, expected SRAM 48/2: not writing it')
    if bus is not None:
        for name in CAPPED:
            model = bus.motors[name].model
            if model != 'sts3215':
                raise RuntimeError(f'{name} is a {model}, not an STS3215: torque cap not verified for it')
    return addr, size


def ramp(f0, f1, elapsed, duration):
    """Linear ramp from fraction f0 to f1 over `duration` s."""
    return float(f1 if duration <= 0 else f0 + (f1 - f0)*min(max(elapsed/duration, 0.), 1.))


class TorqueCap:
    """Writes the RAM torque limit of the capped joints as a fraction of the value read from each servo at start.
    Dry (bus None): only records what it would write."""

    def __init__(self, bus, joints=CAPPED, min_fraction=.2, min_step=10):
        self.bus, self.joints, self.min_fraction, self.min_step = bus, list(joints), float(min_fraction), int(min_step)
        self.writes = []                 # (time, {joint: value}) for the log
        if bus is not None:
            verify_ram_register(bus)
            raw = bus.sync_read(REGISTER, self.joints, normalize=False, num_retry=2)
            self.full = {j: int(raw[j]) for j in self.joints}
            if min(self.full.values()) < 300:
                raise RuntimeError(f'{REGISTER} already low at start ({self.full}): an earlier run did not restore it. '
                                   'Power-cycle the arm (RAM resets to Max_Torque_Limit) and check it.')
        else:
            self.full = {j: FULL_SCALE for j in self.joints}
        self.current = dict(self.full)
        self.fraction = 1.

    def values(self, fraction):
        """Register value per joint for `fraction` of nominal (1000), never above the start value, never below the
        gravity floor min_fraction (except fraction >= 1, which restores the start value exactly)."""
        if fraction >= 1.:
            return dict(self.full)
        f = max(float(fraction), self.min_fraction)
        return {j: int(min(self.full[j], round(f*FULL_SCALE))) for j in self.joints}

    def set(self, fraction, force=False):
        """Write if any joint changes by >= min_step (or reaches its target / force). Returns True if it wrote."""
        target = self.values(fraction)
        if target == self.current and not force:
            return False
        big = max(abs(target[j] - self.current[j]) for j in self.joints) >= self.min_step
        end = fraction >= 1. or fraction <= self.min_fraction       # ramp end points are always written exactly
        if not (force or big or end):
            return False
        if self.bus is not None:
            self.bus.sync_write(REGISTER, target, normalize=False, num_retry=2)
        self.current, self.fraction = target, float(fraction)
        self.writes.append((time.monotonic(), dict(target)))
        return True

    def restore(self):
        """Back to the start values (one write, retried)."""
        return self.set(1., force=True)

    def read_back(self):
        if self.bus is None:
            return dict(self.current)
        raw = self.bus.sync_read(REGISTER, self.joints, normalize=False, num_retry=2)
        return {j: int(raw[j]) for j in self.joints}


def read_status(bus, joints=CAPPED, temperature=True):
    """Present load (signed, 0-1000 = 0-100% of max torque) and temperature (deg C) per joint; None on a bus error."""
    out = dict(load=None, temp=None)
    try:
        raw = bus.sync_read('Present_Load', list(joints), normalize=False, num_retry=1)
        out['load'] = {j: int(raw[j]) for j in joints}
        if temperature:
            raw = bus.sync_read('Present_Temperature', list(joints), normalize=False, num_retry=1)
            out['temp'] = {j: int(raw[j]) for j in joints}
    except Exception:
        pass
    return out


def limit_breach(err_deg, temps, max_error_deg, max_temp_c):
    """Abort reason or None. err_deg: {joint: |command - measured| deg} of the capped joints; temps: {joint: C} or None."""
    for j, e in (err_deg or {}).items():
        if e > max_error_deg:
            return f'{j} {e:.1f} deg behind its command (limit {max_error_deg})'
    for j, t in (temps or {}).items():
        if t is not None and t > max_temp_c:
            return f'{j} at {t} C (limit {max_temp_c})'
    return None


class CapSchedule:
    """The cap over one scoop (used by real.follow): ramp in over ramp_in_s when the first capped phase starts, hold
    through the capped phases; when they end, the caller holds the measured pose, ramps out over ramp_out_s and blends
    back onto the plan over rejoin_s. Abort limits as limit_breach."""

    def __init__(self, cap, cfg):
        self.cap, self.cfg = cap, cfg
        self.phases = set(cfg.get('phases', ('insert', 'drag')))
        self.fraction = max(float(cfg['fraction']), float(cfg.get('min_fraction', .2)))
        self.t_on = None
        self.done = False

    def update(self, phase, now):
        """Fraction to command at `now` during the capped part (None once the capped phases have ended)."""
        if self.done:
            return None
        if phase in self.phases:
            if self.t_on is None:
                self.t_on = now
            f = ramp(1., self.fraction, now - self.t_on, self.cfg.get('ramp_in_s', .15))
            self.cap.set(f)
            return f
        return None

    def ending(self, phase):
        """True at the first step after the capped phases (time to restore before the lift)."""
        return self.t_on is not None and not self.done and phase not in self.phases


def joint_errors_deg(command, measured, names, joints=CAPPED):
    """{joint: |command - measured| in deg} for the capped joints (arrays over the 5 arm joints in `names` order)."""
    idx = [list(names).index(j) for j in joints]
    return {j: float(abs(np.rad2deg(command[i] - measured[i]))) for j, i in zip(joints, idx)}
