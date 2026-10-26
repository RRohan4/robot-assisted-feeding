#!/usr/bin/env python3
"""Capture and fit fingertip-to-table contact evidence without moving the robot."""
import _bootstrap

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import cv2
import numpy as np

from feeding.camera_calibration import make_camera
from feeding.paths import CALIBRATION_DIR, PROJECT_ROOT
from feeding.pickup.adapters.lerobot_model import LeRobotKinematics
from feeding.pickup.adapters.so101_hardware import SO101Hardware
from feeding.pickup.diagnostics.fingertip_geometry import plane_contact_in_gripper
from feeding.pickup.geometry import TableGeometry
from feeding.pickup.interfaces import CameraCalibration


def calibration_data():
    load = lambda name: json.loads((CALIBRATION_DIR/name).read_text())
    hand_eye = load('wrist_hand_eye.json')
    intr = hand_eye['intrinsics']
    plane = load('table_plane.json')
    camera = CameraCalibration(np.array(intr['camera_matrix']),
        np.array(intr['distortion_coefficients']), np.array(hand_eye['T_gripper_camera']),
        intr['image_size']['width'], intr['image_size']['height'])
    table = TableGeometry(np.array(plane['normal']), plane['offset'], 0.,
        np.array(plane['workspace_min']), np.array(plane['workspace_max']))
    return hand_eye, plane, camera, table


def capture(args):
    hand_eye, plane, calibration, table = calibration_data()
    jaw = json.loads((CALIBRATION_DIR/'wrist_gripper_mapping.json').read_text())
    motor_control = json.loads((CALIBRATION_DIR/'wrist_motor_control.json').read_text())
    camera = make_camera(args.camera, calibration.width, calibration.height)
    robot = SO101Hardware(camera, calibration, args.port, hand_eye['robot']['id'],
        hand_eye['robot']['model_joint_offsets_deg'], jaw, motor_control['motors'])
    output = args.output or PROJECT_ROOT/'outputs/hardware_fingertip_geometry'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    try:
        robot.connect()
        observation = robot.observe()
        model = LeRobotKinematics(table)
        T_base_gripper = model.T_base_gripper(observation.joints_rad)
        T_base_camera = T_base_gripper @ calibration.T_gripper_camera
        image_path = output/'contact_pose.png'
        json_path = output/'capture.json'
        cv2.imwrite(str(image_path), cv2.cvtColor(observation.rgb, cv2.COLOR_RGB2BGR))
        record = {
            'status': 'read_only_contact_pose_capture',
            'motor_commands_sent': False,
            'image': image_path.name,
            'joints_model_rad': observation.joints_rad.tolist(),
            'T_base_gripper': T_base_gripper.tolist(),
            'T_base_camera': T_base_camera.tolist(),
            'intrinsics': calibration.intrinsics.tolist(),
            'distortion': calibration.distortion.tolist(),
            'image_size': [calibration.width, calibration.height],
            'table_normal': table.normal.tolist(),
            'table_offset': table.offset,
            'table_plane_source': plane['source'],
            'contact_assumption': 'Both physical fingertip contact pixels lie on the calibrated tabletop plane.',
        }
        json_path.write_text(json.dumps(record, indent=2)+'\n')
        print(f'Saved read-only capture: {json_path}', flush=True)
        print('No motor commands were sent; disconnect preserves the existing torque state.', flush=True)
    finally:
        robot.close()


def fit(args):
    capture_path = args.capture.expanduser().resolve()
    capture = json.loads(capture_path.read_text())
    if capture.get('status') != 'read_only_contact_pose_capture' or capture.get('motor_commands_sent') is not False:
        raise ValueError('Input is not a read-only fingertip contact capture')
    width, height = capture['image_size']
    results = {}
    for name, pixel in [('fixed', args.fixed_pixel), ('moving', args.moving_pixel)]:
        if not (0 <= pixel[0] < width and 0 <= pixel[1] < height):
            raise ValueError(f'{name} contact pixel must lie inside the captured image')
        base, gripper = plane_contact_in_gripper(pixel, capture['intrinsics'],
            capture['distortion'], capture['T_base_camera'], capture['table_normal'],
            capture['table_offset'], capture['T_base_gripper'])
        results[name] = {'pixel': list(pixel), 'point_base_m': base.tolist(),
                         'point_gripperframe_m': gripper.tolist()}
    output = args.output or capture_path.parent/'fingertip_geometry_candidate.json'
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        'status': 'candidate_unvalidated',
        'source_capture': capture_path.name,
        'frame': 'gripperframe',
        'fixed_fingertip_contact': results['fixed'],
        'moving_fingertip_contact': results['moving'],
        'method': 'Known table-plane contact pixels intersect calibrated wrist-camera rays, then transform through measured-pose FK.',
        'active_calibration_modified': False,
        'notes': 'Candidate coordinates depend on accurate pixel selection at the physical tip/table interface. Validate against the actual finger surfaces before using in collision planning.',
    }, indent=2)+'\n')
    print(f'Saved unvalidated geometry candidate: {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    capture_parser = modes.add_parser('capture', help='Read current pose and save one camera frame; sends no motor commands')
    capture_parser.add_argument('--port', default='/dev/ttyACM0')
    capture_parser.add_argument('--camera', default='/dev/video0')
    capture_parser.add_argument('--output', type=Path)
    fit_parser = modes.add_parser('fit', help='Convert visible contact pixels into gripperframe coordinates')
    fit_parser.add_argument('capture', type=Path)
    fit_parser.add_argument('--fixed-pixel', type=float, nargs=2, required=True, metavar=('U', 'V'))
    fit_parser.add_argument('--moving-pixel', type=float, nargs=2, required=True, metavar=('U', 'V'))
    fit_parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.mode == 'capture':
        capture(args)
    else:
        fit(args)


if __name__ == '__main__':
    main()
