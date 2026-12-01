"""The second SO-101 ("bowl arm", serial SERIAL below; 58FA082244 since Nov 27, 58FA092789 Nov 23-27): joint mapping, kinematics in its own and the spoon-arm base
frame, and a small Feetech driver that refuses every motor write unless built with write=True.

Frames: the bowl arm's base frame is the SO-101 MuJoCo model's base frame (same arm type as the spoon arm).
config/calibration/bowl_arm_base.json (scripts/calibrate_bowl_arm.py --solve) holds T_spoonbase_bowlbase (bowl-arm base
-> spoon-arm base, the "base" frame everything else uses) and the bowl arm's model joint offsets.
config/calibration/bowl_arm_<SERIAL>.json is the LeRobot MOTOR calibration (homing / ranges), not a pose.

Joint convention as the spoon arm (so101_hardware.SO101Hardware): LeRobot degrees about the middle of each calibrated
range, model rad = deg2rad(deg + offset). Jaw: percent of the calibrated gripper range (0 = closed), model rad with
the spoon arm's closed reference and this arm's own counts-per-percent.
"""
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .paths import CALIBRATION_DIR, PROJECT_ROOT
from .pickup.adapters.mujoco_model import JOINT_NAMES, MujocoKinematics

SERIAL = '58FA082244'                               # the older orange arm, back in use from Nov 27
PORT = f'/dev/serial/by-id/usb-1a86_USB_Single_Serial_{SERIAL}-if00'
SPOON_PORT = '/dev/serial/by-id/usb-1a86_USB_Single_Serial_5A7C121236-if00'
WRIST_CAM = '/dev/v4l/by-path/pci-0000:00:14.0-usb-0:9.2:1.0-video-index0'
MOTOR_CAL = CALIBRATION_DIR/f'bowl_arm_{SERIAL}.json'
BASE_CAL = CALIBRATION_DIR/'bowl_arm_base.json'
FLAT_STATE = PROJECT_ROOT/'outputs/bowl_tilt/flat.json'
TIP_OFFSET = np.array([.005, .0002, -.021])       # end of the FIXED finger in the gripper frame (the model's
# fixed_jaw tip geoms). The spoon-arm value [-1.8, 13.5, -15.5] mm sits 13.5 mm off to the side of the finger and made
# the Nov 27 dual-camera fit swing the wrist-roll offset to 170 deg (the cameras show ~90).
TABLE_Z_ARM = -.038                                 # table below the SO-101 base origin (spoon arm: table_plane.json)
# Feetech STS registers
TORQUE_ENABLE, GOAL, TORQUE_LIMIT, PRESENT, LOAD = 40, 42, 48, 56, 60

# Rough base pose before calibrating (spoon-arm base frame), from the RealSense on Nov 21 ~21:00: the orange base at
# (0.57-0.59, 0.14-0.19) at table height, the claw holding the far rim at (0.39, -0.10, ~0.05) with the joints of
# outputs/bowl_tilt/flat.json; the yaw puts that claw on that rim point. Good to a few cm / degrees only.
GUESS_BASE_XYZ = (.585, .19, .030)
GUESS_GRIP_XY = (.395, -.100)
GUESS_FLAT_DEG = (10.0, 32.9, -15.2, 42.7, 1.5, 3.1)


def yaw_T(x, y, z, yaw_deg):
    T = np.eye(4)
    c, s = np.cos(np.deg2rad(yaw_deg)), np.sin(np.deg2rad(yaw_deg))
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    T[:3, 3] = x, y, z
    return T


def tip_position(kin, q, offset=TIP_OFFSET):
    T = kin.T_base_gripper(q)
    return T[:3, :3] @ offset + T[:3, 3]


class JointMap:
    """Raw Feetech counts <-> LeRobot degrees / percent <-> model rad, for the bowl arm's motor calibration."""

    def __init__(self, motor_cal=None, offsets_deg=None):
        cal = json.loads(Path(motor_cal or MOTOR_CAL).read_text())
        self.cal = cal
        self.ids = np.array([cal[n]['id'] for n in JOINT_NAMES])
        self.lo = np.array([cal[n]['range_min'] for n in JOINT_NAMES], float)
        self.hi = np.array([cal[n]['range_max'] for n in JOINT_NAMES], float)
        self.mid = (self.lo + self.hi)/2
        # Rohan Nov 30: past the calibrated pan range, CLOCKWISE from above (+raw = +q = clockwise, offline FK), by
        # BOWL_PAN_CW_DEG (env). After mid, so the raw <-> q map is unchanged. The motor's own max-angle register (EEPROM
        # 11) must be raised to match: scripts/scratch_wheel/pan_limit.py
        import os
        self.hi[0] += float(os.environ.get('BOWL_PAN_CW_DEG', 0) or 0)*4096/360
        self.offsets = np.zeros(5) if offsets_deg is None else np.asarray(offsets_deg, float)
        spoon = json.loads((CALIBRATION_DIR/'wrist_gripper_mapping.json').read_text())
        self.jaw_closed_rad = spoon['reference_model_rad'] - spoon['reference_motor_percent']*spoon['radians_per_percent']
        self.jaw_rad_per_pct = (self.hi[5] - self.lo[5])*2*np.pi/4096/100

    def raw_to_lerobot(self, raw):
        raw = np.asarray(raw, float)
        return np.r_[(raw[:5] - self.mid[:5])*360/4095, (raw[5] - self.lo[5])/(self.hi[5] - self.lo[5])*100]

    def lerobot_to_q(self, deg):
        deg = np.asarray(deg, float)
        return np.r_[np.deg2rad(deg[:5] + self.offsets), self.jaw_closed_rad + deg[5]*self.jaw_rad_per_pct]

    def raw_to_q(self, raw):
        return self.lerobot_to_q(self.raw_to_lerobot(raw))

    def q_to_lerobot(self, q):
        q = np.asarray(q, float)
        return np.r_[np.rad2deg(q[:5]) - self.offsets, (q[5] - self.jaw_closed_rad)/self.jaw_rad_per_pct]

    def jaw_pct_to_rad(self, pct):
        return self.jaw_closed_rad + pct*self.jaw_rad_per_pct

    def q_to_raw(self, q):
        """Goal counts; raises if any joint is outside its calibrated range (as SO101Hardware.motor_targets)."""
        d = self.q_to_lerobot(q)
        raw = np.r_[self.mid[:5] + d[:5]*4095/360, self.lo[5] + d[5]/100*(self.hi[5] - self.lo[5])]
        lo, hi = self.lo - .5, self.hi + .5
        if not np.isfinite(raw).all() or np.any(raw < lo) or np.any(raw > hi):
            bad = [JOINT_NAMES[i] for i in np.where((raw < lo) | (raw > hi))[0]]
            raise ValueError(f'Bowl arm command outside the calibrated motor range: {bad}')
        return np.round(raw).astype(int)

    def limits(self, kin_limits):
        """Model joint limits intersected with the calibrated motor ranges (rad), jaw included."""
        lim = np.array(kin_limits, float).copy()
        # each side from mid on its own (same as +-span while the range is symmetric; the pan extension is one-sided)
        phys = np.deg2rad(np.c_[self.lo[:5] - self.mid[:5], self.hi[:5] - self.mid[:5]]*360/4095 + self.offsets[:, None])
        lim[:5, 0] = np.maximum(lim[:5, 0], phys[:, 0])
        lim[:5, 1] = np.minimum(lim[:5, 1], phys[:, 1])
        # wrist_flex: the arm's own hand-swept motor range (minus 3 deg), not the generic model's +-95 deg: a vertical
        # grip on the bowl rim's top edge needs ~100 deg (Nov 24, after the touch calibration lowered the base)
        lim[3] = phys[3] + np.deg2rad([3., -3.])
        lim[5] = [max(lim[5, 0], self.jaw_pct_to_rad(0)), min(lim[5, 1], self.jaw_pct_to_rad(100))]
        lim[5, 0] = min(lim[5, 0], lim[5, 1])
        return lim


# ------------------------------------------------------------------------------------------------------- calibration
def load_base(path=None):
    """dict(T (spoon base <- bowl base), offsets_deg (5), calibrated, raw json) from bowl_arm_base.json, else the
    rough guess (calibrated False)."""
    p = Path(path or BASE_CAL)
    if p.exists():
        j = json.loads(p.read_text())
        return dict(T=np.array(j['T_spoonbase_bowlbase']), offsets_deg=np.array(j.get('model_joint_offsets_deg', [0]*5)),
                    calibrated=True, json=j, path=p)
    return dict(T=guess_base(), offsets_deg=np.zeros(5), calibrated=False, json=None, path=None)


def guess_base(kin=None, jm=None):
    """Rough T_spoonbase_bowlbase from GUESS_*: base at GUESS_BASE_XYZ, yaw so the claw tip of the flat-hold joints
    lands on the far-rim grip point seen on the RealSense."""
    kin = kin or MujocoKinematics()
    if jm is None and MOTOR_CAL.exists():
        jm = JointMap()
    q = jm.lerobot_to_q(GUESS_FLAT_DEG) if jm is not None else np.r_[np.deg2rad(GUESS_FLAT_DEG[:5]), 0.]
    tip = tip_position(kin, q)
    a_arm = np.arctan2(tip[1], tip[0])
    g = np.subtract(GUESS_GRIP_XY, GUESS_BASE_XYZ[:2])
    return yaw_T(*GUESS_BASE_XYZ, np.degrees(np.arctan2(g[1], g[0]) - a_arm))


def table_in_arm(T_sb):
    """The spoon-frame table plane (table_plane.json: n.x + d = 0) in the bowl arm's frame."""
    plane = json.loads((CALIBRATION_DIR/'table_plane.json').read_text())
    n, d = np.array(plane['normal'], float), float(plane['offset'])
    R, t = T_sb[:3, :3], T_sb[:3, 3]
    return SimpleNamespace(normal=R.T @ n, offset=d + n @ t)


def to_arm(T_sb, P):
    return (np.atleast_2d(P) - T_sb[:3, 3]) @ T_sb[:3, :3]


def to_spoon(T_sb, P):
    return np.atleast_2d(P) @ T_sb[:3, :3].T + T_sb[:3, 3]


# -------------------------------------------------------------------------------------------- obstacles (arm frame)
def cylinder_obstacle(name, T_sb, center_xy, z_bottom, z_top, radius):
    """Vertical (spoon-frame) cylinder as a MuJoCo geom in the bowl arm's frame."""
    c = to_arm(T_sb, np.r_[center_xy, (z_bottom + z_top)/2])[0]
    z = T_sb[:3, :3].T @ [0, 0, 1.]
    quat = np.r_[1 + z[2], -z[1], z[0], 0.]
    quat /= np.linalg.norm(quat)
    return dict(name=name, type='cylinder', size=[radius, (z_top - z_bottom)/2], pos=c, quat=quat)


def box_obstacle(name, T_sb, lo, hi):
    """Spoon-frame axis-aligned box (lo, hi corners) as a geom in the bowl arm's frame."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(T_sb[:3, :3].T).as_quat()        # xyzw
    return dict(name=name, type='box', size=(hi - lo)/2, pos=to_arm(T_sb, (lo + hi)/2)[0], quat=np.r_[q[3], q[:3]])


def arm_kinematics(T_sb=None, obstacles=(), table=True):
    """MujocoKinematics of the bowl arm with the table (from table_plane.json through T_sb; without T_sb a level
    table TABLE_Z_ARM below the base) and keep-out geoms."""
    tab = None
    if table:
        tab = table_in_arm(T_sb) if T_sb is not None else SimpleNamespace(normal=np.array([0, 0, 1.]), offset=-TABLE_Z_ARM)
    kin = MujocoKinematics(table=tab, obstacles=obstacles)
    # the shoulder and lower_arm convex hulls overlap once the elbow folds past ~75 deg although the parts do not
    # touch (the real arm rests folded at ~98 deg); that false collision capped the side-approach tilt (Nov 24)
    import mujoco
    body = lambda g: mujoco.mj_id2name(kin.model, mujoco.mjtObj.mjOBJ_BODY, kin.model.geom_bodyid[g])
    # likewise the open moving jaw "inside" the wrist mesh (-36 mm while the real arm sat in that very pose, jaw open)
    false = ({'shoulder', 'lower_arm'}, {'wrist', 'moving_jaw_so101_v1'})
    kin._pairs = [(a, b) for a, b in kin._pairs if {body(a), body(b)} not in false]
    return kin


LINK_BODIES = ('shoulder', 'upper_arm', 'lower_arm', 'wrist', 'gripper')


def link_polyline(kin, q, T=None, extra=()):
    """The arm's link chain as points (body origins shoulder -> gripper, then `extra` points, e.g. the claw tip or
    the spoon tip), in the frame T maps the arm's base into (None: own frame)."""
    import mujoco
    kin._update(np.asarray(q, float))
    P = [kin._data.xpos[mujoco.mj_name2id(kin.model, mujoco.mjtObj.mjOBJ_BODY, b)].copy() for b in LINK_BODIES]
    P = np.vstack([P] + [np.atleast_2d(e) for e in extra]) if len(extra) else np.array(P)
    return P if T is None else P @ np.asarray(T)[:3, :3].T + np.asarray(T)[:3, 3]


def polyline_distance(A, B, step=.01):
    """Smallest distance between two polylines (sampled every `step` m along each segment)."""
    def sample(P):
        out = [P[0]]
        for a, b in zip(P[:-1], P[1:]):
            n = max(1, int(np.ceil(np.linalg.norm(b - a)/step)))
            out += [a + (b - a)*f for f in np.linspace(0, 1, n + 1)[1:]]
        return np.array(out)
    a, b = sample(np.asarray(A, float)), sample(np.asarray(B, float))
    return float(np.min(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)))


def bowl_arm_polyline_spoon_frame(port=PORT):
    """The bowl arm's links + claw tip (spoon-arm base frame) at its CURRENT joints (read-only), or None when it is not
    connected / not calibrated."""
    base = load_base()
    if not base['calibrated'] or not Path(port).exists():
        return None
    jm = JointMap(offsets_deg=base['offsets_deg'])
    with BowlArmIO(jm, port=port) as io:
        q = io.q()
    kin = arm_kinematics(None, table=False)
    return bowl_arm_points(kin, q, base['T'])


def bowl_arm_points(kin, q, T):
    """Bowl-arm keep-out polyline (spoon frame): links, then gripper -> each jaw's fingertip (the moving jaw hangs
    INSIDE the bowl while gripping the rim: the spoon hit it on Nov 24)."""
    import mujoco
    kin._update(np.asarray(q, float))
    tips = [kin._data.geom_xpos[kin.model.geom(f'{j}_jaw_sph_tip1').id].copy() for j in ('fixed', 'moving')]
    P = link_polyline(kin, q)
    g = P[-1]
    P = np.vstack([P, tips[0], g, tips[1]])           # gripper -> fixed tip -> back -> moving tip
    return P @ np.asarray(T)[:3, :3].T + np.asarray(T)[:3, 3]


class TCPKinematics:
    """A kinematics object (for the ReKep solvers) whose 'gripper' is a point fixed in the gripper frame."""

    def __init__(self, kin, offset):
        self.kin, self.offset = kin, np.asarray(offset, float)
        self.joint_limits_rad = kin.joint_limits_rad
        self.joint_names = kin.joint_names

    def T_base_gripper(self, q):
        T = self.kin.T_base_gripper(q)
        T[:3, 3] = T[:3, :3] @ self.offset + T[:3, 3]
        return T

    def clearances(self, q):
        return self.kin.clearances(q)


def spoon_arm_box(q_spoon, margin=.05):
    """Spoon-frame box around the spoon arm's links (body origins + claw/spoon reach) at model joints q_spoon."""
    kin = MujocoKinematics()
    kin._update(np.r_[np.asarray(q_spoon, float)[:5], q_spoon[5] if len(q_spoon) > 5 else 0.])
    P = kin._data.xpos[1:].copy()
    T = kin.T_base_gripper(np.r_[np.asarray(q_spoon, float)[:5], 0.])
    P = np.vstack([P, T[:3, 3] + T[:3, :3] @ [.10, 0, 0], T[:3, 3] + T[:3, :3] @ [.0, .04, 0]])  # spoon / dish reach
    lo, hi = P.min(0) - margin, P.max(0) + margin
    lo[2] = min(lo[2], -.05)
    return lo, hi


def read_spoon_joints(port=SPOON_PORT, n=3):
    """Spoon arm model joints (rad, 6), READ-ONLY (Present_Position only), with its own calibration + offsets."""
    cal = json.loads((CALIBRATION_DIR/'so100_main.json').read_text())
    off = json.loads((CALIBRATION_DIR/'wrist_hand_eye.json').read_text())['robot']['model_joint_offsets_deg']
    grip = json.loads((CALIBRATION_DIR/'wrist_gripper_mapping.json').read_text())
    raw = read_raw_positions(port, [cal[nm]['id'] for nm in JOINT_NAMES], n)
    lo = np.array([cal[nm]['range_min'] for nm in JOINT_NAMES], float)
    hi = np.array([cal[nm]['range_max'] for nm in JOINT_NAMES], float)
    deg = (raw[:5] - (lo[:5] + hi[:5])/2)*360/4095
    pct = (raw[5] - lo[5])/(hi[5] - lo[5])*100
    return np.r_[np.deg2rad(deg + off), grip['reference_model_rad'] + (pct - grip['reference_motor_percent'])*grip['radians_per_percent']]


def read_raw_positions(port, ids, n=3):
    """Median of n Present_Position reads (no writes)."""
    import scservo_sdk as scs
    ph, pk = scs.PortHandler(port), scs.PacketHandler(0)
    if not ph.openPort() or not ph.setBaudRate(1000000):
        raise RuntimeError(f'cannot open {port}')
    try:
        reads = []
        for _ in range(n):
            row = []
            for i in ids:
                v, res, _ = pk.read2ByteTxRx(ph, int(i), PRESENT)
                if res != scs.COMM_SUCCESS:
                    raise RuntimeError(f'motor {i} on {port} did not answer')
                row.append(v)
            reads.append(row)
            time.sleep(.01)
        return np.median(np.array(reads, float), 0)
    finally:
        ph.closePort()


def robot_jobs_running():
    """Names of running jobs that use the arms / RealSense (do not touch the hardware while one runs)."""
    import subprocess
    out = subprocess.run(['pgrep', '-af', r'[s]coop_real.py|[c]alibrate_dish|[r]ealsense_ik_auto'],
                         capture_output=True, text=True).stdout
    return [ln for ln in out.splitlines() if ln.strip()]


# ------------------------------------------------------------------------------------------------------------ driver
class BowlArmIO:
    """Feetech driver for the bowl arm. write=False (default): reads only, every write raises.

    WRIST ROLL (Nov 29 fix). The roll servo reads one turn, 0..4095. Until Nov 29 its 0/4095 seam sat at model roll
    ~-88 deg, exactly where the side grip holds it, and the unwrap/clamp code around it went wrong several times (the
    wrist spun a full turn and wound its cable round). The seam is now moved in the servo itself (EEPROM homing offset,
    scripts/scratch_wheel/roll_reseam.py) to model roll ~-160 deg, a pose no plan uses, and the roll is an ordinary
    bounded joint: range [lo, hi] in the motor calibration, also written into the servo's own angle limits, so neither
    this code nor the servo can drive it across the seam. No unwrapping, no state files.

    SAFETY, every process, enforced here (not in the callers):
    - open(): every motor must answer (a missing motor = a loose cable: refuse to run);
    - a joint's Goal outside its calibrated range -> refused (RuntimeError);
    - a single Goal write more than MAX_STEP_DEG from where the joint is now -> refused (streams send small steps;
      a big jump is a bug or a stale value);
    - torque ON -> refused unless the joint is inside its range and its Goal register is within GOAL_TOL counts of
      where it is now (after a power cycle the Goal register reads 0: enabling torque would slam the joint there)."""

    MAX_STEP_DEG = 60.              # the loose roll lags its stream by up to ~35 deg during the tilt
    GOAL_TOL = 40                   # counts (~3.5 deg)
    SLACK = 30                      # counts a joint may rest / be held past its calibrated range end (~2.6 deg)

    def __init__(self, jm, port=PORT, write=False, rate_hz=30.):
        self.jm, self.port, self.write, self.dt = jm, port, write, 1/rate_hz
        self.ph = self.pk = None
        self.last = None            # last commanded raw goals (6)
        self.roll_id = int(jm.ids[4])
        self._j = {int(i): j for j, i in enumerate(jm.ids)}

    LOCK = '/tmp/bowl_arm_port.lock'   # one user of the bus at a time (scratch_wheel/hold_watch.py polls between commands)

    def open(self):
        import fcntl
        import scservo_sdk as scs
        self.scs = scs
        self._lk = open(self.LOCK, 'w')
        fcntl.flock(self._lk, fcntl.LOCK_EX)
        self.ph, self.pk = scs.PortHandler(self.port), scs.PacketHandler(0)
        if not self.ph.openPort() or not self.ph.setBaudRate(1000000):
            raise RuntimeError(f'cannot open {self.port}')
        missing = []
        for i in self.jm.ids:
            try:
                self._read(PRESENT, i)
            except RuntimeError:
                missing.append(int(i))
        if missing:
            self.close()
            raise RuntimeError(f'bowl arm motor(s) {missing} do not answer: check the cables (scripts/scratch_wheel/arm_check.py)')
        p = self._read(PRESENT, self.roll_id)
        if not self.jm.lo[4] <= p <= self.jm.hi[4]:
            print(f'[roll] WARNING wrist roll at raw {p}, outside its range [{self.jm.lo[4]:.0f}, {self.jm.hi[4]:.0f}]: '
                  'it was turned by hand past its limit; turn it back by hand (torque on and goals are refused)', flush=True)
        if self.write:
            # shoulder_pan hunts +-4 counts around its goal through gearbox backlash (load flipping sign; the new arm
            # visibly shook side to side, Nov 23); a 3-count deadband (CW/CCW dead zone, addr 26/27) stops it
            for a in (26, 27):
                self._write(a, self.jm.ids[0], 3, 1)
        return self

    def close(self):                # never disables torque: a held bowl / raised arm stays put
        if self.ph is not None:
            self.ph.closePort()
            self.ph = None
        if getattr(self, '_lk', None) is not None:
            self._lk.close()
            self._lk = None

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc):
        self.close()

    def _read(self, addr, i, nbytes=2):
        for _ in range(3):
            f = self.pk.read2ByteTxRx if nbytes == 2 else self.pk.read1ByteTxRx
            v, res, _ = f(self.ph, int(i), addr)
            if res == self.scs.COMM_SUCCESS:
                return v
        raise RuntimeError(f'bowl arm motor {i}: read of register {addr} failed')

    def _check(self, addr, i, v):
        """The safety rules of the class doc, for one write. Raises RuntimeError."""
        j = self._j.get(int(i))
        if j is None:
            return
        lo, hi = self.jm.lo[j], self.jm.hi[j]
        name = JOINT_NAMES[j] if j < 5 else 'gripper'
        if addr == GOAL:
            if not lo - self.SLACK <= v <= hi + self.SLACK:
                raise RuntimeError(f'{name} goal {v} outside its range [{lo:.0f}, {hi:.0f}]: refused')
            if j < 5:
                p = self._read(PRESENT, i)
                if abs(v - p)*360/4096 > self.MAX_STEP_DEG:
                    raise RuntimeError(f'{name} goal {v} is {abs(v - p)*360/4096:.0f} deg from where it is ({p}): refused')
        elif addr == TORQUE_ENABLE and v:
            p, g = self._read(PRESENT, i), self._read(GOAL, i)
            if j < 5 and not lo - self.SLACK <= p <= hi + self.SLACK:
                raise RuntimeError(f'{name} at raw {p}, outside its range [{lo:.0f}, {hi:.0f}]: torque on refused')
            if abs(g - p) > self.GOAL_TOL and j < 5:
                raise RuntimeError(f'{name} goal register {g} is {abs(g - p)} counts from where it is ({p}): '
                                   'torque on refused (write the goal first)')

    def _write(self, addr, i, v, nbytes=2):
        if not self.write:
            raise RuntimeError('dry run: motor writes are disabled')
        v = int(round(v))
        self._check(addr, i, v)
        f = self.pk.write2ByteTxRx if nbytes == 2 else self.pk.write1ByteTxRx
        for _ in range(3):
            res, err = f(self.ph, int(i), addr, v)
            if res == self.scs.COMM_SUCCESS:
                return
        raise RuntimeError(f'bowl arm motor {i}: write of register {addr} failed')

    def raw(self):
        return np.array([self._read(PRESENT, i) for i in self.jm.ids], float)

    def q(self):
        return self.jm.raw_to_q(self.raw())

    def lerobot(self):
        return self.jm.raw_to_lerobot(self.raw())

    def torque(self):
        return np.array([self._read(TORQUE_ENABLE, i, 1) for i in self.jm.ids])

    def load(self):
        v = np.array([self._read(LOAD, i) for i in self.jm.ids])
        return np.where(v & 1024, -(v & 1023), v)

    def hold_here(self):
        """Goal = present, then torque on, every motor (a Goal_Position write turns torque on: goal first)."""
        raw = np.clip(self.raw(), self.jm.lo - self.SLACK, self.jm.hi + self.SLACK)
        for i, p in zip(self.jm.ids, raw):
            self._write(GOAL, i, p)
            self._write(TORQUE_ENABLE, i, 1, 1)
        self.last = raw.astype(int)

    def set_jaw_torque_limit(self, v):
        self._write(TORQUE_LIMIT, self.jm.ids[5], int(v))

    def command(self, raw_goal, joints=range(6)):
        raw_goal = np.asarray(raw_goal).astype(int)
        for j in joints:
            self._write(GOAL, self.jm.ids[j], raw_goal[j])
        self.last = raw_goal.copy() if self.last is None else self.last
        for j in joints:
            self.last[j] = raw_goal[j]

    def stop(self):
        """Arm joints to where they are now (jaw command unchanged, so a clamp keeps squeezing)."""
        if self.write:
            raw = np.clip(self.raw(), self.jm.lo - self.SLACK, self.jm.hi + self.SLACK)
            for j in range(5):
                self._write(GOAL, self.jm.ids[j], raw[j])

    def follow(self, path_q, speed, jaw_rad, tracking_tol=.1, check=None, on_tick=None, max_speed=.3, joints=range(5), track=None):
        """Stream the dense arm path (N, 5 model rad) with one quintic timing (peak joint speed `speed` rad/s,
        capped at max_speed), the jaw command fixed at jaw_rad. Each tick: abort (stop + ValueError) when any arm
        joint is more than tracking_tol rad from the previous command, or `check(q_cmd)` returns a message.
        Returns the measured joints at the end. `joints`: the arm joints that are commanded and checked (a joint left
        out is not written at all, e.g. a wrist roll with its torque off that the held bowl turns)."""
        from .rekep.utils import quintic
        joints = list(joints)
        track = joints if track is None else list(track)     # joints held to tracking_tol (a loose joint is commanded but may lag)
        speed = min(float(speed), max_speed)
        q0 = self.q()
        path = np.vstack([q0[:5], np.atleast_2d(path_q)[:, :5]])
        L = np.r_[0, np.cumsum(np.max(np.abs(np.diff(path, axis=0)), axis=1))]
        if L[-1] < 1e-6:
            return q0
        duration = max(1.875*L[-1]/speed, .2)
        prev = path[0]
        t0 = time.monotonic()
        try:
            while True:
                t = time.monotonic() - t0
                s = quintic(min(1., t/duration))*L[-1]
                target = np.array([np.interp(s, L, path[:, j]) for j in range(5)])
                q = self.q()
                err = np.abs(q[:5] - prev)[track]
                if err.max() > tracking_tol:
                    raise ValueError(f'tracking error {np.rad2deg(err.max()):.1f} deg on {JOINT_NAMES[track[int(np.argmax(err))]]}')
                if check is not None:
                    why = check(np.r_[target, jaw_rad])
                    if why:
                        raise ValueError(why)
                self.command(self.jm.q_to_raw(np.r_[target, jaw_rad]), joints=joints)
                prev = target
                if on_tick is not None:
                    on_tick()
                if t >= duration:
                    break
                time.sleep(max(0., self.dt - (time.monotonic() - t0 - t)))
            # settle
            end = time.monotonic() + 3.
            while time.monotonic() < end:
                q = self.q()
                if np.max(np.abs(q[:5] - path[-1])[track]) < np.deg2rad(1.5):
                    break
                time.sleep(.05)
            return self.q()
        except BaseException:
            self.stop()
            raise

    def jaw_to(self, pct, torque_limit=None, seconds=1.5, speed_pct=40.):
        """Ramp the jaw goal to `pct` (0 = fully closed = range_min) at speed_pct %/s; with torque_limit set first.
        Returns the measured jaw percent after `seconds` of settling."""
        if torque_limit is not None:
            self.set_jaw_torque_limit(torque_limit)
        cur = self.lerobot()[5] if self.last is None else self.jm.raw_to_lerobot(self.last)[5]
        steps = max(1, int(abs(pct - cur)/speed_pct/self.dt))
        lo, hi = self.jm.lo[5], self.jm.hi[5]
        for p in np.linspace(cur, pct, steps + 1)[1:]:
            self._write(GOAL, self.jm.ids[5], int(round(lo + np.clip(p, 0, 100)/100*(hi - lo))))
            time.sleep(self.dt)
        if self.last is not None:
            self.last[5] = int(round(lo + np.clip(pct, 0, 100)/100*(hi - lo)))
        time.sleep(seconds)
        return float(self.lerobot()[5])


# ---------------------------------------------------------------------------------------------------- small IK helpers
def ik_pose(kin, q0, p_target, R_target, limits, jaw, rot_weight=1.):
    """5 arm joints putting kin's end-effector at p_target with orientation R_target (least squares: 1 mm ~ 1 deg
    x rot_weight), from q0 within limits. Returns (q5, position error m, rotation error deg)."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    lo, hi = limits[:5, 0], limits[:5, 1]

    def res(q):
        T = kin.T_base_gripper(np.r_[q, jaw])
        return np.r_[(T[:3, 3] - p_target)/.001,
                     rot_weight*Rotation.from_matrix(R_target.T @ T[:3, :3]).as_rotvec()/np.deg2rad(1.)]
    s = least_squares(res, np.clip(np.asarray(q0, float)[:5], lo + 1e-6, hi - 1e-6), bounds=(lo, hi), x_scale=.1)
    T = kin.T_base_gripper(np.r_[s.x, jaw])
    return s.x, float(np.linalg.norm(T[:3, 3] - p_target)), \
        float(np.degrees(np.linalg.norm(Rotation.from_matrix(R_target.T @ T[:3, :3]).as_rotvec())))


def straight_line(kin, q_from, delta, limits, jaw, step=.004):
    """Joint path moving kin's end-effector by `delta` (m, own frame) in a straight line, orientation kept.
    Returns (path (N, 5), worst position error m, worst rotation error deg)."""
    T0 = kin.T_base_gripper(np.r_[q_from[:5], jaw])
    n = max(2, int(np.ceil(np.linalg.norm(delta)/step)))
    q, path, pe, ae = np.asarray(q_from, float)[:5], [], 0., 0.
    for f in np.linspace(0, 1, n + 1)[1:]:
        q, e, a = ik_pose(kin, q, T0[:3, 3] + f*np.asarray(delta), T0[:3, :3], limits, jaw)
        path.append(q)
        pe, ae = max(pe, e), max(ae, a)
    return np.array(path), pe, ae


def relative_tilt(kin, q_flat, q_now, R_sb=np.eye(3)):
    """Bowl axis after the gripper (rigidly holding the bowl) moved from q_flat to q_now: the rotation since the flat
    pose applied to the vertical (spoon frame, through R_sb). Returns (axis in the spoon frame, angle deg)."""
    R = kin.T_base_gripper(q_now)[:3, :3] @ kin.T_base_gripper(q_flat)[:3, :3].T
    up_arm = R_sb.T @ [0, 0, 1.]
    axis = R_sb @ (R @ up_arm)
    return axis, float(np.degrees(np.arccos(np.clip(axis[2], -1, 1))))
