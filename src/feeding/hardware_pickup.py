"""One slow physical pickup using the shared perception, geometry and controller."""
import argparse
from dataclasses import asdict
import json
import time

import cv2
import numpy as np

from .paths import CALIBRATION_DIR, PROJECT_ROOT
from .camera_calibration import make_camera
from .pickup.adapters.mujoco_model import MujocoKinematics
from .pickup.adapters.so101_hardware import SO101Hardware
from .pickup.controller import PickupController
from .pickup.geometry import TableGeometry
from .pickup.interfaces import CameraCalibration
from .pickup.optimizer import GraspSettings
from .pickup.perception import ColorKeypoints
from .pickup.sensing import observe_target


def joint_route(model, start, goal, clearance, limits):
    """Try the direct path, then one nearby intermediate pose, before commanding."""
    def clear(a, b, count):
        return all(np.min(model.clearances(a+f*(b-a))) >= clearance
                   for f in np.linspace(0, 1, count))
    if clear(start, goal, 101):
        return [goal]
    rng = np.random.default_rng(7)
    for _ in range(180):
        middle = (start+goal)/2
        middle[:5] += rng.uniform(-.7, .7, 5)
        middle[:5] = np.clip(middle[:5], limits[:5, 0], limits[:5, 1])
        if (clear(start, middle, 21) and clear(middle, goal, 21)
                and clear(start, middle, 101) and clear(middle, goal, 101)):
            return [middle, goal]
    raise ValueError('No clear joint route from the current pose')


class PhysicalController(PickupController):
    """Use the shared staged controller with whole-move checks before execution."""
    allow_view_moves = False
    travel_joint_speed = .35
    contact_joint_speed = .08
    slow_contact_band_m = .04

    def _move_speed(self, goal):
        stage = self.stages[-1] if self.stages else ''
        if stage not in ('PREGRASP', 'VIEW/REACQUIRE', 'ALIGN/APPROACH', 'LIFT'):
            return self.settings.joint_speed
        gripper = self.kinematics.T_base_gripper(goal)
        height = float(self.table.normal @ gripper[:3, 3] + self.table.offset
                       - self.settings.contact_height)
        fraction = np.clip(height/self.slow_contact_band_m, 0., 1.)
        return self.contact_joint_speed + fraction*(self.travel_joint_speed-self.contact_joint_speed)

    def acquire_target(self):
        for attempt in range(3):
            try:
                return observe_target(self.robot, self.keypoints, self.kinematics, self.table)
            except ValueError as error:
                if 'clipped by the image boundary' not in str(error) or attempt == 2:
                    raise
                if not self.allow_view_moves:
                    raise ValueError('Target clipped; an executed viewing retreat is needed') from error
                current = self.robot.joint_positions()
                gripper = self.kinematics.T_base_gripper(current)
                camera = gripper @ self.robot.calibration.T_gripper_camera
                # Back along the optical axis contracts the image toward its
                # principal point, unlike lifting vertically with a tilted camera.
                for retreat in (.05, .025, .01):
                    position = gripper[:3, 3] - retreat*camera[:3, 2]
                    try:
                        goal = self.optimizer.solve(current, position, gripper[:3, 1], current[-1],
                                                    approach_tolerance=.6)
                        route = joint_route(self.kinematics, current, goal, self.settings.clearance,
                                            self.kinematics.joint_limits_rad)
                    except ValueError:
                        continue
                    break
                else:
                    raise ValueError('No feasible viewing retreat from the current pose')
                for point in route:
                    self.robot.motor_targets(point)
                if not self.robot.enabled:
                    self.robot.enable()
                self.stages.append('VIEW/REACQUIRE')
                print(f'Moving camera back {retreat*1000:g} mm to reacquire the full object', flush=True)
                self._move(goal, holding=True)

    def _observe(self):
        return self.acquire_target()[2]

    def _move(self, goal, holding=False):
        print('Stage:', self.stages[-1] if self.stages else 'PLAN', flush=True)
        start = self.robot.joint_positions()
        goal = goal.copy()
        if holding:
            goal[-1] = self._command[-1]
        route = joint_route(self.kinematics, start, goal, self.settings.clearance,
                            self.kinematics.joint_limits_rad)
        for point in route:
            super()._move(point, holding)


def hardware_result_summary(result, pregrasp_only):
    required_stages = {'CLOSE', 'LIFT', 'VERIFY'}
    proxy_passed = bool(not pregrasp_only and result.success
                        and required_stages.issubset(result.stages))
    if pregrasp_only and result.success:
        status = 'pregrasp_complete_no_pickup_attempted'
    elif proxy_passed:
        status = 'proxy_passed_visual_confirmation_required'
    else:
        status = 'pickup_not_confirmed'
    return {
        'sequence_completed': bool(result.success),
        'proxy_checks_passed': proxy_passed,
        'visually_confirmed_pickup': None,
        'pickup_status': status,
    }


def jaw_reference_for_width(model, width_m):
    """Estimated jaw angle from the same CAD tip-gap convention as calibration."""
    from scipy.optimize import brentq
    def gap(angle):
        q = np.zeros(6); q[-1] = angle
        frame = model.T_base_gripper(q)
        fixed = model.model.geom('fixed_jaw_sph_tip1').id
        moving = model.model.geom('moving_jaw_sph_tip1').id
        delta = model._data.geom_xpos[moving]-model._data.geom_xpos[fixed]
        return float(delta @ frame[:3, 2] - model.model.geom_size[fixed, 0]
                     - model.model.geom_size[moving, 0])
    return float(brentq(lambda angle: gap(angle)-width_m,
                       *model.joint_limits_rad[-1]))


def contact_geometry_is_validated(record):
    return (record.get('status') == 'validated'
            and record.get('planning_geometry_matches_hardware') is True
            and record.get('camera_frame_preserved') is True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true', help='Enable torque and run the planned pickup')
    parser.add_argument('--pregrasp-only', action='store_true', help='Execute only the above-table pregrasp for hardware commissioning')
    parser.add_argument('--raised-grasp-trial', action='store_true', help='Use the recorded stationary fingertip-height comparison for an elevated commissioning trial')
    parser.add_argument('--port', default='/dev/ttyACM0')
    parser.add_argument('--color', choices=['blue', 'purple'], default='purple')
    parser.add_argument('--height-mm', type=float, default=29.)
    parser.add_argument('--width-mm', type=float, default=14.)
    parser.add_argument('--contact-height-mm', type=float, help='Default: 2 mm below the observed top surface')
    args = parser.parse_args()
    load = lambda name: json.loads((CALIBRATION_DIR/name).read_text())
    saved = load('wrist_hand_eye.json'); intr = saved['intrinsics']; plane = load('table_plane.json')
    jaw = load('wrist_gripper_mapping.json')
    motor_control = load('wrist_motor_control.json')
    fingertip_geometry = load('wrist_fingertip_geometry.json')
    geometry_ready = contact_geometry_is_validated(fingertip_geometry)
    raised_trial = False
    if args.raised_grasp_trial:
        evidence = json.loads((PROJECT_ROOT/'outputs/hardware_fingertip_geometry/current_gap_comparison.json').read_text())
        predicted = min(evidence['modeled_tip_heights_mm'].values())
        contact_mm = args.height_mm-2 if args.contact_height_mm is None else args.contact_height_mm
        raised_trial = (evidence.get('raised_trial_authorized') is True
                        and abs(predicted-evidence['user_approximate_lowest_tip_gap_mm']) <= 3
                        and args.height_mm >= 29 and contact_mm >= 27)
        if not raised_trial:
            raise SystemExit('Raised trial requires matching measured fingertip height and contact at least 27 mm above the table.')
    if args.execute and not args.pregrasp_only and not geometry_ready and not raised_trial:
        raise SystemExit('Full physical pickup is disabled: fingertip/table geometry is unvalidated. '
                         'Validate or update the physical collision model while preserving the '
                         'gripperframe camera transform before enabling low descent.')
    size = intr['image_size']
    calibration = CameraCalibration(np.array(intr['camera_matrix']), np.array(intr['distortion_coefficients']),
        np.array(saved['T_gripper_camera']), size['width'], size['height'])
    table = TableGeometry(np.array(plane['normal']), plane['offset'], args.height_mm/1000,
        np.array(plane['workspace_min']), np.array(plane['workspace_max']))
    robot = SO101Hardware(make_camera('/dev/video0', size['width'], size['height']), calibration,
        args.port, saved['robot']['id'], saved['robot']['model_joint_offsets_deg'], jaw, motor_control['motors'])
    model = MujocoKinematics(table)
    contact_height = (args.height_mm-2 if args.contact_height_mm is None else args.contact_height_mm)/1000
    reference_jaw = jaw_reference_for_width(model, args.width_mm/1000)
    settings = GraspSettings(open_jaw=.5, closed_jaw=-.1, contact_height=contact_height,
        pregrasp_height=.12, last_observation_height=.10, lift_height=.04,
        clearance=.005, joint_speed=.15, joint_acceleration=.4, step_seconds=.05,
        joint_tolerance_rad=np.deg2rad(3.), settle_seconds=2.)
    keypoints = ColorKeypoints(args.color)
    output = PROJECT_ROOT/'outputs/hardware_pickup'/time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    output.mkdir(parents=True, exist_ok=True)
    try:
        robot.connect()
        # Intersect model limits with physical encoder limits in the model convention.
        physical_limits = np.deg2rad(robot.motor_limits+np.array(robot.offsets)[:, None])
        model.joint_limits_rad[:5, 0] = np.maximum(model.joint_limits_rad[:5, 0], physical_limits[:, 0])
        model.joint_limits_rad[:5, 1] = np.minimum(model.joint_limits_rad[:5, 1], physical_limits[:, 1])
        model.joint_limits_rad[-1, 0] = max(model.joint_limits_rad[-1, 0], robot.jaw_to_model(0))
        model.joint_limits_rad[-1, 1] = min(model.joint_limits_rad[-1, 1], robot.jaw_to_model(100))
        if args.execute:
            modes = robot.reader.robot.bus.sync_read('Operating_Mode', normalize=False)
            if any(value != 0 for value in modes.values()):
                raise ValueError('All motors must already be configured in position mode')
        def grip_resistance():
            return robot.grip_resistance(closed_jaw=settings.closed_jaw,
                                         reference_jaw=reference_jaw,
                                         minimum_resistance=min(.08, .5*(reference_jaw-settings.closed_jaw)))
        controller = PhysicalController(robot, keypoints, model, table, grip_resistance, settings)
        controller.allow_view_moves = args.execute
        observation, pixels, target = controller.acquire_target()
        cv2.imwrite(str(output/'initial.png'), cv2.cvtColor(observation.rgb, cv2.COLOR_RGB2BGR))
        q = observation.joints_rad.copy()
        opened = q.copy(); opened[-1] = settings.open_jaw
        print('Current model joint degrees:', np.round(np.rad2deg(q), 2),
              '| Current/open clearance mm:', model.clearances(q).min()*1000,
              model.clearances(opened).min()*1000, flush=True)
        plans = joint_route(model, q, opened, settings.clearance, model.joint_limits_rad)
        contact = target.grasp_point_base + table.normal*(settings.contact_height-table.observed_surface_height)
        # Preflight every stage against the initial target, before enabling torque.
        q = opened
        heights = [settings.pregrasp_height]
        if not args.pregrasp_only:
            heights += [*np.linspace(settings.pregrasp_height, 0, 13)[1:],
                        *np.linspace(0, settings.lift_height, 9)[1:]]
        for height in heights:
            goal = controller.optimizer.solve(q, contact+table.normal*height, target.long_axis_base,
                settings.open_jaw, approach_tolerance=max(.25, 4*height))
            plans.extend(joint_route(model, q, goal, settings.clearance, model.joint_limits_rad))
            q = goal
        for q in plans:
            robot.motor_targets(q)
        (output/'plan.json').write_text(json.dumps({'target_base_m': target.grasp_point_base.tolist(),
            'keypoints_px': pixels.tolist(), 'waypoints_model_rad': [q.tolist() for q in plans],
            'settings': asdict(settings), 'gripper_mapping': jaw, 'motor_control': motor_control,
            'object_height_mm': args.height_mm, 'object_width_mm': args.width_mm,
            'expected_grip_model_rad': reference_jaw,
            'hardware_speed_profile': {'travel_rad_s': controller.travel_joint_speed,
                'contact_rad_s': controller.contact_joint_speed,
                'slow_contact_band_m': controller.slow_contact_band_m},
            'fingertip_geometry_validation': fingertip_geometry,
            'raised_grasp_trial_evidence': evidence if raised_trial else None,
            'verification': 'gripper resistance proxy; visually confirm the object lifts'}, indent=2)+'\n')
        print('Plan saved:', output, '| Target mm:', target.grasp_point_base*1000, flush=True)
        if not args.execute:
            print('Plan only. No motor goals or torque changes sent.', flush=True)
            return
        print('Starting slow pickup. Keep hands clear. q/Esc in camera window or Ctrl+C stops and holds.', flush=True)
        if not robot.enabled:
            robot.enable()
        # Use the existing RAM torque limit for a gentle first gripper attempt.
        robot.reader.robot.bus.write('Torque_Limit', 'gripper', 300, normalize=False)
        result = controller.run(stop_after_pregrasp=args.pregrasp_only)
        summary = hardware_result_summary(result, args.pregrasp_only)
        (output/'result.json').write_text(json.dumps({**summary,
            'controller_result': asdict(result),
            'last_command_model_rad': robot.last.tolist(),
            'measured_joints_model_rad': robot.joint_positions().tolist(),
            'verification': 'pregrasp only; no pickup attempted' if args.pregrasp_only else
                f'proxy requires the closed command, resistance near the modeled {args.width_mm:g} mm '
                'width, and arm tracking; it does not visually confirm object lift'}, indent=2)+'\n')
        print('PICKUP STATUS', summary['pickup_status'], '|', result.reason,
              '| Torque remains enabled to hold the arm.', flush=True)
    except BaseException:
        robot.stop()
        raise
    finally:
        robot.close()
