#!/usr/bin/env python3
"""Pickup planned from the external camera: Molmo point + depth gives grasp point and yaw.

Dry run by default: observes, plans every stage with the shared optimizer and
collision model, checks motor limits, saves the plan; no torque or motion.
--execute --pregrasp-only moves to the pregrasp above the object and stops.
The object is observed once with the arm out of view; later stages reuse that
observation because the gripper would hide the object from the external camera.
"""
import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for path in (HERE, ROOT/'src', ROOT/'lerobot'/'src'):
    sys.path.insert(0, str(path))

import external_grasp as eg  # noqa: E402
from feeding.hardware_pickup import PhysicalController, jaw_reference_for_width, joint_route  # noqa: E402
from feeding.paths import CALIBRATION_DIR  # noqa: E402
from feeding.pickup.adapters.mujoco_model import MujocoKinematics  # noqa: E402
from feeding.pickup.adapters.so101_hardware import SO101Hardware  # noqa: E402
from feeding.pickup.adapters.so101_joint_mapping import motor_to_model  # noqa: E402
from feeding.pickup.geometry import Reconstruction, TableGeometry  # noqa: E402
from feeding.pickup.optimizer import GraspSettings  # noqa: E402


class NoWristCamera:
    """The external camera is used directly; the adapter's wrist preview gets a blank frame."""
    is_connected = False

    def connect(self):
        self.is_connected = True

    def async_read(self):
        return np.zeros((240, 320, 3), np.uint8)

    def disconnect(self):
        self.is_connected = False


class ExternalCameraController(PhysicalController):
    # Faster than hardware_pickup's first-trial speeds; very slow moves stick-slip and rattle.
    travel_joint_speed = .55  # .8 let big wrist-roll swings lag the 0.1 rad tracking bound
    contact_joint_speed = .2

    def __init__(self, target, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.target = target
        local = self.optimizer.solve
        self.optimizer.solve = lambda current, position, axis, jaw, approach_tolerance=.25: solve_any_roll(
            local, current, position, axis, jaw, approach_tolerance)

    def acquire_target(self):
        return None, None, self.target

    def _move(self, goal, holding=False):
        super()._move(goal, holding)
        # The servos lag the streamed profile (acceleration limit); wait for them to arrive rather than
        # for a fixed time, so moves are fast but end where planned. A 3 deg shoulder error is ~1.5 cm.
        joints = slice(0, 5) if holding else slice(0, 6)
        start = time.monotonic()
        while np.max(np.abs((goal-self.robot.joint_positions())[joints])) > np.deg2rad(.5):
            if time.monotonic()-start > 3.:
                error = np.rad2deg(np.max(np.abs((goal-self.robot.joint_positions())[:5])))
                if error > 1.5:
                    raise ValueError(f'Arm did not settle within 3 s: worst joint error {error:.1f} deg')
                break
            self.robot.wait(.02)

    def _observe(self):
        return self.target


HALFWAY_DEG = [0., 0., 0., 0.]           # LeRobot calibration mid-range pose
REST_DEG = [9.9, -97.5, 96.4, 53.3]      # folded rest pose, motor degrees (measured)


def fold(robot, model, goal, table_z, settings, speed=.25):
    """Quintic joint move checked only for gripper height; for leaving or entering the self-contact rest pose."""
    start = robot.joint_positions()
    steps = int(np.ceil(1.875*np.max(np.abs(goal-start))/(speed*settings.step_seconds)))
    for f in np.linspace(0, 1, steps+1)[1:]:
        target = start + f**3*(10-15*f+6*f**2)*(goal-start)
        if model.T_base_gripper(target)[2, 3] < table_z + .02:
            raise ValueError('Fold would bring the gripper near the table')
        robot.command_joints(target, max_delta_rad=.1)
        robot.wait(settings.step_seconds)
    robot.wait(1.)


def solve_any_roll(solve, current, position, axis, jaw, tolerance):
    """The optimizer is local; wrist roll seeded far from the answer fails, so try several seeds near current."""
    for delta in np.radians([0, 45, -45, 90, -90, 135, -135]):
        seed = current.copy()
        seed[4] += delta
        try:
            return solve(seed, position, axis, jaw, approach_tolerance=tolerance)
        except ValueError:
            continue
    raise ValueError('No feasible grasp configuration for any wrist-roll seed')


def halfway_pose(robot, roll, jaw):
    return np.r_[motor_to_model([*HALFWAY_DEG, 0.], robot.offsets)[:4], roll, jaw]


def reset(controller, robot, model, table_z, settings):
    """Drop whatever is held, rise to the halfway pose, fold to rest, release torque."""
    controller.stages.append('RESET')
    q = robot.joint_positions()
    q[-1] = settings.open_jaw
    controller._command = robot.last.copy()
    controller._move(q)
    roll = q[4]
    controller._move(halfway_pose(robot, roll, settings.open_jaw))
    # Rest is in self-contact in the model, so this last fold checks only height above the table.
    fold(robot, model, np.r_[motor_to_model([*REST_DEG, 0.], robot.offsets)[:4], roll, robot.jaw_to_model(2)],
         table_z, settings)
    robot.reader.robot.bus.disable_torque(num_retry=2)
    robot.enabled = False
    print('Arm folded to rest; torque released.', flush=True)


def observe(target_name, T, K, out):
    image, depth = eg.capture()
    cv2.imwrite(str(out/'frame.png'), image)
    np.save(out/'depth.npy', depth)
    pixel, seconds = eg.molmo_point(out/'frame.png', f'Point to the center of the {target_name}.')
    g = eg.grasp_from_depth(depth, pixel, T, K)
    vis = image.copy()
    vis[g['mask']] = (.5*vis[g['mask']] + [0, 127, 0]).astype(np.uint8)
    cv2.circle(vis, tuple(np.round(pixel).astype(int)), 8, (255, 0, 255), 2)
    cv2.imwrite(str(out/'grasp.png'), vis)
    print(f'Molmo pixel {np.round(pixel)} ({seconds:.1f}s) | grasp point (m) {np.round(g["grasp_point"], 3)} | '
          f'yaw {g["yaw_deg"]:.1f} deg | {1000*g["length_m"]:.0f} x {1000*g["width_m"]:.0f} x {1000*g["height_m"]:.0f} mm '
          f'| axis ratio {g["axis_ratio"]:.1f}', flush=True)
    if g['axis_ratio'] < 1.5:
        raise SystemExit('Object long axis is ambiguous (axis ratio < 1.5); yaw would be unreliable')
    return g


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', default='purple block')
    parser.add_argument('--execute', action='store_true', help='Enable torque and move')
    parser.add_argument('--pregrasp-only', action='store_true', help='Stop at the pregrasp above the object')
    parser.add_argument('--port', default='/dev/ttyACM0')
    parser.add_argument('--reset-only', action='store_true', help='Just open, go to halfway and fold to rest')
    parser.add_argument('--no-reset', action='store_true', help='Hold the object at the end instead of dropping it and folding to rest')
    parser.add_argument('--contact-below-top-mm', type=float, default=5.)
    args = parser.parse_args()
    load = lambda name: json.loads((CALIBRATION_DIR/name).read_text())
    cal = load('external_camera.json')
    T, K = np.array(cal['T_base_camera']), np.array(cal['intrinsics'])
    out = ROOT/'outputs/external_pickup'/time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    out.mkdir(parents=True)

    plane = load('table_plane.json')
    if args.reset_only:
        g = dict(surface_normal=np.array(plane['normal']), surface_offset=plane['offset'], height_m=0.,
                 axis=np.array([1., 0, 0]), grasp_point=np.zeros(3), width_m=.02)
    else:
        g = observe(args.target, T, K, out)
    # The locally fitted support surface replaces the stored plane; the object's top is the observed height.
    table = TableGeometry(np.asarray(g['surface_normal']), g['surface_offset'], g['height_m'],
                          np.array(plane['workspace_min']), np.array(plane['workspace_max']))
    target = Reconstruction(np.empty((0, 3)), T[:3, 3], np.empty((0, 3)), g['axis'], g['grasp_point'])
    contact_height = max(.006, g['height_m'] - args.contact_below_top_mm/1000)

    saved = load('wrist_hand_eye.json')
    motor_settings = load('wrist_motor_control.json')['motors']
    # Servo-side acceleration smoothing with 20 ms command steps removed ~60% of load chatter
    # (outputs/motion_smoothness.json); gains themselves made little difference.
    for name in ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll'):
        motor_settings[name] = {**motor_settings.get(name, {}), 'Acceleration': 30}
    robot = SO101Hardware(NoWristCamera(), None, args.port, saved['robot']['id'],
                          saved['robot']['model_joint_offsets_deg'], load('wrist_gripper_mapping.json'), motor_settings)
    model = MujocoKinematics(table)
    settings = GraspSettings(open_jaw=.5, closed_jaw=-.1, contact_height=contact_height,
        pregrasp_height=.12, last_observation_height=.10, lift_height=.04,
        clearance=.005, joint_speed=.5, joint_acceleration=1., step_seconds=.02,
        joint_tolerance_rad=np.deg2rad(6.), settle_seconds=0.)  # gross check; _move then waits to 0.5 deg
    try:
        robot.connect()
        physical = np.deg2rad(robot.motor_limits+np.array(robot.offsets)[:, None])
        model.joint_limits_rad[:5, 0] = np.maximum(model.joint_limits_rad[:5, 0], physical[:, 0])
        model.joint_limits_rad[:5, 1] = np.minimum(model.joint_limits_rad[:5, 1], physical[:, 1])
        model.joint_limits_rad[-1, 0] = max(model.joint_limits_rad[-1, 0], robot.jaw_to_model(0))
        model.joint_limits_rad[-1, 1] = min(model.joint_limits_rad[-1, 1], robot.jaw_to_model(100))
        if args.reset_only:
            robot.enable()
            reset(ExternalCameraController(target, robot, None, model, table, None, settings),
                  robot, model, -table.offset, settings)
            return
        reference_jaw = jaw_reference_for_width(model, g['width_m'])

        def grip_resistance():
            return robot.grip_resistance(closed_jaw=settings.closed_jaw, reference_jaw=reference_jaw,
                                         minimum_resistance=min(.08, .5*(reference_jaw-settings.closed_jaw)))
        controller = ExternalCameraController(target, robot, None, model, table, grip_resistance, settings)
        q = robot.joint_positions()
        unfold = np.min(model.clearances(q)) < settings.clearance  # folded at rest: unfold before planning
        if unfold:
            q = halfway_pose(robot, q[4], settings.open_jaw)
        opened = q.copy(); opened[-1] = settings.open_jaw
        contact = target.grasp_point_base + table.normal*(contact_height-table.observed_surface_height)
        plans = joint_route(model, q, opened, settings.clearance, model.joint_limits_rad)
        q, stages = opened, []
        heights = [settings.pregrasp_height]
        if not args.pregrasp_only:
            heights += [*np.linspace(settings.pregrasp_height, 0, 13)[1:], *np.linspace(0, settings.lift_height, 9)[1:]]
        for height in heights:
            goal = controller.optimizer.solve(q, contact+table.normal*height, target.long_axis_base,
                                              settings.open_jaw, approach_tolerance=max(.25, 4*height))
            plans.extend(joint_route(model, q, goal, settings.clearance, model.joint_limits_rad))
            G = model.T_base_gripper(goal)
            stages.append(dict(height_mm=1000*height, gripper_mm=(1000*G[:3, 3]).round(1).tolist(),
                               closing_axis=G[:3, 2].round(3).tolist(), approach=G[:3, 0].round(3).tolist()))
            q = goal
        for p in plans:
            robot.motor_targets(p)  # raises if any waypoint exceeds the calibrated motor range
        pre = model.T_base_gripper(plans[len(plans)-len(heights)] if not args.pregrasp_only else plans[-1])
        # Site z is the finger closing direction; it should be perpendicular to the long axis.
        yaw_error = np.degrees(np.arcsin(min(1., abs(pre[:3, 2] @ target.long_axis_base))))
        (out/'plan.json').write_text(json.dumps({'grasp': {k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in g.items() if k != 'mask'}, 'contact_point_m': contact.tolist(),
            'contact_height_m': contact_height, 'stages': stages,
            'waypoints_model_rad': [p.tolist() for p in plans], 'settings': asdict(settings)}, indent=1)+'\n')
        print(f'Contact point (m) {np.round(contact, 3)} at {1000*contact_height:.0f} mm above the surface', flush=True)
        print(f'Pregrasp gripper (m) {np.round(pre[:3, 3], 3)} | approach {np.round(pre[:3, 0], 2)} | '
              f'finger closing axis off perpendicular to the block by {yaw_error:.1f} deg', flush=True)
        print(f'{len(plans)} waypoints planned and within limits. Plan saved: {out}', flush=True)
        if not args.execute:
            print('Dry run. No torque or motor goals sent.', flush=True)
            return
        if any(v != 0 for v in robot.reader.robot.bus.sync_read('Operating_Mode', normalize=False).values()):
            raise ValueError('All motors must already be configured in position mode')
        print('Starting pickup. Keep hands clear; Ctrl+C stops and holds.', flush=True)
        if not robot.enabled:
            robot.enable()
        robot.reader.robot.bus.write('Torque_Limit', 'gripper', 300, normalize=False)  # gentle grip, as in hardware_pickup
        if unfold:
            print('Unfolding from rest to the halfway pose', flush=True)
            fold(robot, model, opened, -table.offset, settings)
            controller._command = robot.last.copy()
        result = controller.run(stop_after_pregrasp=args.pregrasp_only)
        print('Result:', result.success, result.stages, result.reason, flush=True)
        if not args.no_reset:
            reset(controller, robot, model, table.normal @ np.zeros(3) - table.offset, settings)
    except BaseException:
        robot.stop()
        raise
    finally:
        robot.close()


if __name__ == '__main__':
    main()
