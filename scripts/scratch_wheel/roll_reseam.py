"""ONE-TIME (Nov 29): move the bowl-arm wrist roll's encoder seam (0/4095) out of the working range, then make the roll
an ordinary bounded joint. Nothing moves: the roll's torque must already be OFF and stays off.

Before: the seam sat at model roll ~-88 deg, where the side grip holds the roll, and every run near it needed unwrap /
clamp code, which went wrong (the wrist spun a full turn and wound its cable round).
After: the seam is at model roll SEAM_Q (-160 deg, a pose no plan uses; plans use -120..+160). The roll's range is
[LO, HI] counts (model roll -135..+175 deg), written into
  - the servo EEPROM: homing offset (reg 31) and min/max angle limits (reg 9/11), so the servo itself refuses goals
    outside it;
  - the motor calibration json (range_min / range_max / homing_offset);
  - the roll's model joint offset in realsense_bowlarm.json, zed_bowlarm.json and bowl_arm_base.json, shifted so every
    physical pose keeps the same model angle.
Every changed json is backed up first (<name>_preseam_<time>.json). If the servo's reading does not shift as expected,
the old offset and limits are written back and nothing else changes.

    python scripts/scratch_wheel/roll_reseam.py            # dry run: prints what it would do
    python scripts/scratch_wheel/roll_reseam.py --yes"""
import fcntl, json, shutil, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
import scservo_sdk as scs
from feeding import bowl_arm as BA

SEAM_Q = -160.                 # model roll (deg) of the new seam
MARGIN = 25.                   # deg of the range kept away from the seam on each side
OFS, MINL, MAXL, LOCK_REG = 31, 9, 11, 55
CAL = BA.CALIBRATION_DIR
OFFSET_FILES = [('realsense_bowlarm.json', 'bowl_arm_joint_offsets_deg'), ('zed_bowlarm.json', 'bowl_arm_joint_offsets_deg'),
                ('bowl_arm_base.json', 'model_joint_offsets_deg')]
yes = '--yes' in sys.argv

mc = json.loads(BA.MOTOR_CAL.read_text()); wr = mc['wrist_roll']; rid = wr['id']
if (wr['range_min'], wr['range_max']) != (0, 4095):
    sys.exit(f'motor calibration roll range is already {wr["range_min"]}..{wr["range_max"]}: re-seamed before? nothing done')
offs = [json.loads((CAL/f).read_text())[k][4] for f, k in OFFSET_FILES]
if max(offs) - min(offs) > .01:
    sys.exit(f'the roll offsets disagree between {OFFSET_FILES}: {offs}')
off4 = offs[0]
mid = (wr['range_min'] + wr['range_max'])/2
lr = (SEAM_Q - off4 + 180) % 360 - 180                     # LeRobot deg of the new seam
r_seam = mid + lr*4095/360                                  # its count now
shift = int(round((4096 - r_seam) % 4096))                  # new reading = (old + shift) mod 4096
off4_new = off4 - shift*360/4095
LO = int(np.ceil(MARGIN/360*4096)); HI = 4095 - LO
print(f'roll model offset {off4:.2f} deg; new seam at model {SEAM_Q} deg = count {r_seam:.0f} now; readings shift +{shift} counts')
print(f'new roll range [{LO}, {HI}] = model {off4_new + (LO - 2047.5)*360/4095:.1f} .. {off4_new + (HI - 2047.5)*360/4095:.1f} deg; new model offset {off4_new:.2f}')


def enc(v):                                                  # sign-magnitude, sign bit 11
    return (abs(v) & 2047) | (2048 if v < 0 else 0)


def dec(v):
    return -(v & 2047) if v & 2048 else v & 2047


lk = open(BA.BowlArmIO.LOCK, 'w'); fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)   # raises if another process has the bus
ph, pk = scs.PortHandler(BA.PORT), scs.PacketHandler(0)
assert ph.openPort() and ph.setBaudRate(1000000)


def rd(a, n=2):
    for _ in range(5):
        try:                                                 # the SDK raises IndexError on a short reply (servo busy after an EEPROM write)
            v, c, _ = (pk.read2ByteTxRx if n == 2 else pk.read1ByteTxRx)(ph, rid, a)
        except IndexError:
            time.sleep(.1); continue
        if c == scs.COMM_SUCCESS:
            return v
    raise RuntimeError(f'roll read {a} failed')


def wrt(a, v, n=2):
    for _ in range(5):
        c, _ = (pk.write2ByteTxRx if n == 2 else pk.write1ByteTxRx)(ph, rid, a, int(v))
        if c == scs.COMM_SUCCESS:
            return
    raise RuntimeError(f'roll write {a} failed')


try:
    if rd(40, 1):
        sys.exit('roll torque is ON: refusing (this must not move anything); turn it off first')
    o0, p0, lim0 = dec(rd(OFS)), rd(BA.PRESENT), (rd(MINL), rd(MAXL))
    o1 = (wr['homing_offset'] - shift + 2048) % 4096 - 2048
    resume = o0 == o1 and lim0 == (LO, HI)                  # the servo was already written (a run that stopped before the files)
    if resume:
        print('servo already re-seamed: updating the calibration files only')
        p1 = p0; p0 = (p1 - shift) % 4096
    elif o0 != wr['homing_offset']:
        sys.exit(f'servo offset {o0} differs from the calibration file {wr["homing_offset"]}: stop and look')
    if resume and not yes:
        sys.exit('dry run (add --yes)')
    if abs(o1) > 2047:
        sys.exit(f'new offset {o1} out of the register range')
    expect = (p0 + shift) % 4096
    print(f'servo now: offset {o0}, roll reading {p0}, limits {lim0}; new offset {o1}, the reading should become ~{expect}')
    if not LO <= expect <= HI:
        print(f'NOTE: the roll is now at {expect} after the change, outside [{LO}, {HI}]: turn it by hand into range before torque on')
    if not yes and not resume:
        sys.exit('dry run (add --yes)')
    if not resume:
        wrt(LOCK_REG, 0, 1)
        wrt(OFS, enc(o1)); wrt(MINL, LO); wrt(MAXL, HI)
        wrt(LOCK_REG, 1, 1)
        time.sleep(.3)
        p1, o_chk, lim1 = rd(BA.PRESENT), dec(rd(OFS)), (rd(MINL), rd(MAXL))
        err = (p1 - expect + 2048) % 4096 - 2048
        print(f'servo after: offset {o_chk}, reading {p1} (expected {expect}, off by {err}), limits {lim1}')
        if o_chk != o1 or lim1 != (LO, HI) or abs(err) > 20:
            print('UNEXPECTED: writing the old offset and limits back', flush=True)
            wrt(LOCK_REG, 0, 1); wrt(OFS, enc(o0)); wrt(MINL, lim0[0]); wrt(MAXL, lim0[1]); wrt(LOCK_REG, 1, 1)
            time.sleep(.3)
            sys.exit(f'restored: offset {dec(rd(OFS))}, reading {rd(BA.PRESENT)}, limits {(rd(MINL), rd(MAXL))}; calibration files unchanged')
finally:
    ph.closePort()

stamp = time.strftime('%Y%m%dT%H%M%S')
for f in [BA.MOTOR_CAL.name] + [f for f, _ in OFFSET_FILES]:
    shutil.copy(CAL/f, CAL/f.replace('.json', f'_preseam_{stamp}.json'))
mc['wrist_roll'].update(homing_offset=o1, range_min=LO, range_max=HI)
BA.MOTOR_CAL.write_text(json.dumps(mc, indent=4))
for f, k in OFFSET_FILES:
    d = json.loads((CAL/f).read_text()); d[k][4] = off4_new
    d.setdefault('notes_roll_reseam', f'{stamp}: roll seam moved to model {SEAM_Q} deg (readings +{shift}); roll offset {off4:.4f} -> {off4_new:.4f}')
    (CAL/f).write_text(json.dumps(d, indent=2))
print('calibration files updated (backups *_preseam_%s.json)' % stamp)
jm = BA.JointMap(offsets_deg=np.array(json.loads((CAL/'realsense_bowlarm.json').read_text())['bowl_arm_joint_offsets_deg']))
q_before = off4 + (p0 - 2047.5)*360/4095
q_after = float(np.degrees(jm.raw_to_q(np.r_[[2048]*4, p1, 2300])[4]))
print(f'model roll before {(q_before + 180) % 360 - 180:.1f} deg, after {q_after:.1f} deg (must match)')
