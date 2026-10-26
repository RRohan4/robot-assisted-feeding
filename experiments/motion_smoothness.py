#!/usr/bin/env python3
"""Compare command styles and servo gains for smooth arm motion; logs measured joint motion.

Drops anything in the gripper, goes to a free-space pose ~20 cm above the table
(collision-checked), then repeats the same out-and-back move under each setting.
Roughness = RMS of measured joint velocity minus its smoothed version (deg/s):
stop-start stepping and gain hunting both show up as high roughness.
Gains are restored to the configured values at the end.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'lerobot'/'src')]
from feeding.hardware_pickup import joint_route  # noqa: E402
from feeding.paths import CALIBRATION_DIR  # noqa: E402
from feeding.pickup.adapters.mujoco_model import JOINT_NAMES, MujocoKinematics  # noqa: E402
from feeding.pickup.adapters.so101_hardware import SO101Hardware  # noqa: E402
from feeding.pickup.adapters.so101_joint_mapping import motor_to_model  # noqa: E402

CENTER_DEG = [6.6, -36.1, 6.6, 91.7]  # calibration centre pose, motor degrees


class NoCamera:
    is_connected = False
    def connect(self): self.is_connected = True
    def async_read(self): return np.zeros((10, 10, 3), np.uint8)
    def disconnect(self): self.is_connected = False


def read(robot):
    return robot.joint_positions()


def sample(robot):
    load = robot.reader.robot.bus.sync_read('Present_Load', normalize=False, num_retry=2)
    return np.r_[read(robot), [load[n] for n in JOINT_NAMES[:5]]]


def stream(robot, start, goal, duration, period, log):
    """Quintic profile streamed as Goal_Position every `period` s; samples positions in between."""
    t0 = time.monotonic()
    next_command = t0
    while True:
        now = time.monotonic()
        if now >= next_command:
            f = min(1., (now-t0)/duration)
            blend = f**3*(10-15*f+6*f**2)
            robot.reader.robot.bus.sync_write('Goal_Position', robot.motor_targets(start+blend*(goal-start)))
            robot.last = start+blend*(goal-start)
            next_command += period
            if f >= 1.:
                break
        log.append((time.monotonic()-t0, sample(robot)))
    end = time.monotonic()
    while time.monotonic()-end < .6:
        log.append((time.monotonic()-t0, sample(robot)))


def roughness(log, joints=(0, 1, 2, 3)):
    """Velocity jerkiness on a 50 ms grid (above encoder quantisation) and load chatter, per joint."""
    t = np.array([a for a, _ in log])
    data = np.array([b for _, b in log])
    q, load = np.rad2deg(data[:, list(joints)]), data[:, [6+j for j in joints]]
    jump = np.r_[False, np.any(np.abs(np.diff(q, axis=0)) > 5, axis=1)]  # drop corrupted reads
    t, q, load = t[~jump], q[~jump], load[~jump]
    grid = np.arange(t[0], t[-1], .05)
    qg = np.stack([np.interp(grid, t, q[:, j]) for j in range(q.shape[1])], 1)
    v = np.gradient(qg, .05, axis=0)
    smooth = np.stack([np.convolve(v[:, j], np.ones(5)/5, 'same') for j in range(v.shape[1])], 1)
    jerk = np.sqrt(np.mean((v-smooth)[3:-3]**2, axis=0))
    ls = np.stack([np.convolve(load[:, j], np.ones(25)/25, 'same') for j in range(load.shape[1])], 1)
    chatter = np.sqrt(np.mean((load-ls)[25:-25]**2, axis=0))
    return jerk, chatter, float(np.max(np.abs(v)))


def main():
    load = lambda name: json.loads((CALIBRATION_DIR/name).read_text())
    saved = load('wrist_hand_eye.json')
    motor = load('wrist_motor_control.json')
    robot = SO101Hardware(NoCamera(), None, '/dev/ttyACM0', saved['robot']['id'],
                          saved['robot']['model_joint_offsets_deg'], load('wrist_gripper_mapping.json'), motor['motors'])
    model = MujocoKinematics()
    results = []
    try:
        robot.connect()
        robot.enable()
        bus = robot.reader.robot.bus
        q = read(robot)
        # Drop the block where it is.
        opened = q.copy(); opened[-1] = robot.jaw_to_model(60)
        stream(robot, q, opened, 1., .02, [])
        time.sleep(.5)
        q = read(robot)
        center = np.r_[motor_to_model([*CENTER_DEG, np.rad2deg(q[4])-robot.offsets[4]], robot.offsets), q[-1]]
        for point in joint_route(model, q, center, .005, model.joint_limits_rad):
            stream(robot, read(robot), point, 2.5, .02, [])
        a = read(robot)
        b = a.copy(); b[0] += .35; b[2] -= .15; b[3] -= .25
        for point in (b,):
            joint_route(model, a, point, .005, model.joint_limits_rad)  # raises if the test move is not clear
        settings = [('current: 50ms, P32/I1, acc 0', .05, (32, 1), 0),
                    ('50ms, P16/I0, acc 0', .05, (16, 0), 0),
                    ('20ms, P16/I0, acc 0', .02, (16, 0), 0),
                    ('20ms, P32/I0, acc 0', .02, (32, 0), 0),
                    ('20ms, P16/I0, acc 30', .02, (16, 0), 30),
                    ('50ms, P16/I0, acc 30', .05, (16, 0), 30)]
        print('per joint [pan, lift, elbow, wrist]: velocity jerk (deg/s), load chatter (raw units)', flush=True)
        for duration in (3., 1.5):
            for name, period, (p, i), acc in settings:
                for m in ('shoulder_lift', 'elbow_flex'):
                    bus.write('P_Coefficient', m, p, normalize=False)
                    bus.write('I_Coefficient', m, i, normalize=False)
                for m in JOINT_NAMES[:5]:
                    bus.write('Acceleration', m, acc, normalize=False)
                log = []
                stream(robot, read(robot), b, duration, period, log)
                stream(robot, read(robot), a, duration, period, log)
                jerk, chatter, peak = roughness(log)
                results.append(dict(setting=name, move_seconds=duration, jerk_deg_s=jerk.round(2).tolist(),
                                    load_chatter=chatter.round(1).tolist(), peak_deg_s=round(peak, 1)))
                print(f'{duration:.1f}s | {name:28s} | jerk {np.round(jerk, 1)} sum {jerk.sum():5.1f} | '
                      f'chatter {np.round(chatter, 0)} sum {chatter.sum():5.0f}', flush=True)
    finally:
        for m in JOINT_NAMES[:5]:
            robot.reader.robot.bus.write('Acceleration', m, 0, normalize=False)
        for m, gains in motor['motors'].items():
            for register, value in gains.items():
                robot.reader.robot.bus.write(register, m, value, normalize=False)
        robot.reader.close()
        (ROOT/'outputs/motion_smoothness.json').write_text(json.dumps(results, indent=1)+'\n')


if __name__ == '__main__':
    main()
