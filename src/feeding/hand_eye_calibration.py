"""Checkerboard hand-eye calibration using OpenCV, LeRobot and existing robot FK.

The camera-to-rigid-gripper transform maps OpenCV camera coordinates into the
same `gripperframe` used by pickup. Capture is read-only: no motor goals, torque
changes, configuration writes, or automatic robot calibration.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import queue
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from .paths import PROJECT_ROOT, CALIBRATION_DIR, WRIST_CALIBRATION, WRIST_JOINT_OFFSETS
from .pickup.adapters.so101_joint_mapping import motor_to_model


def board_points(columns=6, rows=9, square_m=.025):
    points = np.zeros((columns*rows, 3), np.float64)
    points[:, :2] = np.mgrid[:columns, :rows].T.reshape(-1, 2)*square_m
    return points

"""
1. read the camera settings and checkerboard dimensions
2. for each image estimate the checkerboard position relative to camera using openCV
3. read the matching gripper pose 
4. estimate the fixed camera to gripper transform from all captures
5. check for consistency assuming the checkerboard stays in one place 
"""
def solve(session, camera_to_gripper=None):
    """Report board consistency; a supplied mount transform is held fixed."""
    from .pickup.adapters.mujoco_model import transform
    samples = session['samples']
    if len(samples) < 3:
        raise ValueError('Need at least three distinct poses, with rotations about different axes')
    intrinsics = session['intrinsics']
    K = np.array(intrinsics['camera_matrix'])
    D = np.array(intrinsics['distortion_coefficients'])
    points = board_points(**session['board'])
    gripper, boards, pixel_errors = [], [], []
    for sample in samples:
        corners = np.array(sample['corners_px'], dtype=np.float64)
        ok, rotation, translation = cv2.solvePnP(points, corners, K, D)
        if not ok:
            raise ValueError('OpenCV could not estimate a captured board pose')
        boards.append(transform(translation.ravel(), cv2.Rodrigues(rotation)[0]))
        gripper.append(np.array(sample['T_base_gripper']))
        projected, _ = cv2.projectPoints(points, rotation, translation, K, D)
        pixel_errors.append(float(np.sqrt(np.mean(np.sum((projected.reshape(-1, 2)-corners)**2, axis=1)))))
    validating = camera_to_gripper is not None
    if not validating:
        R, t = cv2.calibrateHandEye([T[:3, :3] for T in gripper], [T[:3, 3] for T in gripper],
                                  [T[:3, :3] for T in boards], [T[:3, 3] for T in boards],
                                  method=cv2.CALIB_HAND_EYE_PARK)
        camera_to_gripper = transform(t.ravel(), R)
    camera_to_gripper = np.asarray(camera_to_gripper)
    if not np.isfinite(camera_to_gripper).all():
        raise ValueError('Hand-eye solution is degenerate; capture more varied tilt and roll angles')
    base_boards = np.array([G @ camera_to_gripper @ B for G, B in zip(gripper, boards)])
    center = base_boards[:, :3, 3].mean(axis=0)
    rotations = Rotation.from_matrix(base_boards[:, :3, :3])
    mean_rotation = rotations.mean()
    translation_errors = np.linalg.norm(base_boards[:, :3, 3]-center, axis=1)
    angle_errors = np.rad2deg((mean_rotation.inv()*rotations).magnitude())
    return {'T_gripper_camera': camera_to_gripper.tolist(), 'maps': 'camera coordinates to gripperframe',
            'camera_axes': '+x right, +y down, +z forward', 'translation_units': 'metres',
            'method': 'Fixed-transform validation' if validating else 'OpenCV calibrateHandEye / PARK', 'views': len(samples),
            'board_reprojection_rms_px': float(np.sqrt(np.mean(np.square(pixel_errors)))),
            'stationary_board_translation_rms_mm': float(np.sqrt(np.mean(translation_errors**2))*1000),
            'stationary_board_translation_max_mm': float(translation_errors.max()*1000),
            'stationary_board_rotation_rms_deg': float(np.sqrt(np.mean(angle_errors**2))),
            'T_base_board_mean': transform(center, mean_rotation.as_matrix()).tolist(),
            'intrinsics': intrinsics, 'board': session['board'], 'robot': session.get('robot', {})}


def save_result(session, output, camera_to_gripper=None):
    result = solve(session, camera_to_gripper)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2)+'\n')
    print(f"Saved {output.resolve()}\nT_gripper_camera =\n{np.array(result['T_gripper_camera'])}")
    print(f"Board consistency: {result['stationary_board_translation_rms_mm']:.2f} mm RMS, "
          f"{result['stationary_board_rotation_rms_deg']:.2f} deg RMS; "
          f"image fit {result['board_reprojection_rms_px']:.3f} px")
    print('These are fit diagnostics; verify the stationary board at new poses before pickup.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera', default='/dev/video0')
    parser.add_argument('--port', default='/dev/ttyACM0')
    parser.add_argument('--robot-id', default='so100_main')
    parser.add_argument('--intrinsics', type=Path, help='Default: saved wrist intrinsics, or session intrinsics for --solve')
    parser.add_argument('--joint-offsets', type=Path, help='Default for capture: wrist_joint_offsets.json; explicit use with --solve recomputes saved FK')
    parser.add_argument('--columns', type=int, default=6, help='Inner corners across')
    parser.add_argument('--rows', type=int, default=9, help='Inner corners down')
    parser.add_argument('--square-mm', type=float, default=25.)
    parser.add_argument('--output', type=Path, default=CALIBRATION_DIR/'wrist_hand_eye.json')
    parser.add_argument('--solve', type=Path, help='Solve a saved session.json without hardware')
    parser.add_argument('--validate', nargs='?', type=Path, const=CALIBRATION_DIR/'wrist_hand_eye.json',
                        help='Check new poses with a saved transform held fixed; saves only a validation report')
    args = parser.parse_args()
    offsets_path = args.joint_offsets or (None if args.solve else WRIST_JOINT_OFFSETS)
    offsets = json.loads(offsets_path.read_text())['offsets_deg'] if offsets_path else [0.]*5
    calibration = json.loads(args.validate.read_text()) if args.validate else None
    if args.solve:
        session = json.loads(args.solve.read_text())
        if args.intrinsics:
            intrinsics = json.loads(args.intrinsics.read_text())
            session['intrinsics'] = {k: intrinsics[k] for k in ['camera_matrix', 'distortion_coefficients', 'image_size']}
        if args.joint_offsets:
            from .pickup.adapters.mujoco_model import MujocoKinematics
            model = MujocoKinematics()
            for sample in session['samples']:
                q = np.r_[motor_to_model(sample['joints_deg'], offsets), 0.]
                sample['T_base_gripper'] = model.T_base_gripper(q).tolist()
            session['robot']['model_joint_offsets_deg'] = offsets
        save_result(session, args.output if not calibration else args.solve.parent/'validation.json',
                    calibration['T_gripper_camera'] if calibration else None)
        return

    from .camera_calibration import make_camera
    from .pickup.adapters.mujoco_model import MujocoKinematics
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from lerobot.utils.keyboard_input import TerminalKeyListener

    intrinsics = json.loads((args.intrinsics or WRIST_CALIBRATION).read_text())
    intrinsics = {k: intrinsics[k] for k in ['camera_matrix', 'distortion_coefficients', 'image_size']}
    if calibration:
        intrinsics = calibration['intrinsics']
        offsets = calibration['robot']['model_joint_offsets_deg']
    size = intrinsics['image_size']
    camera = make_camera(args.camera, size['width'], size['height'])
    robot = SO101Follower(SO101FollowerConfig(port=args.port, id=args.robot_id,
                          calibration_dir=CALIBRATION_DIR, use_degrees=True,
                          disable_torque_on_disconnect=False))
    model = MujocoKinematics()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    directory = PROJECT_ROOT/'outputs/calibration'/f'{"validation" if calibration else "hand_eye"}_{stamp}'
    directory.mkdir(parents=True)
    session = {'intrinsics': intrinsics, 'board': {'columns': args.columns, 'rows': args.rows,
                'square_m': args.square_mm/1000}, 'robot': {'id': args.robot_id, 'port': args.port,
                'gripper_frame': 'gripperframe', 'joint_units': 'LeRobot normalized degrees',
                'motor_calibration': json.loads(robot.calibration_fpath.read_text()),
                'model_joint_offsets_deg': offsets}, 'samples': []}
    if calibration:
        session['validation_calibration'] = calibration
    keys = queue.SimpleQueue()
    listener = TerminalKeyListener(keys.put)
    pattern = (args.columns, args.rows)
    action = 'validate' if calibration else 'solve'
    status = f'Click this window; Space captures a pose, c to {action}.'
    def joints():
        readings = robot.bus.sync_read('Present_Position', num_retry=2)
        return np.array([readings[name] for name in model.joint_names[:5]])
    def detect(image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return cv2.findChessboardCornersSB(gray, pattern, cv2.CALIB_CB_NORMALIZE_IMAGE)
    def persist():
        (directory/'session.json').write_text(json.dumps(session, indent=2)+'\n')
    try:
        # Intentionally bypass Robot.connect(), which configures motors and may recalibrate.
        robot.bus.connect()
        if not robot.bus.is_calibrated:
            raise ValueError('Connected arm calibration does not match the chosen robot ID; no changes made')
        camera.connect()
        listener.start()
        print(f'Dataset: {directory}\nKeep board fixed; move arm by hand, then stop.\n'
              f'Space capture | u undo | c {action}/save | q quit. '
              f'Aim for {"5–8" if calibration else "15–25"} varied poses.\n'
              'Serial connection reads positions only; torque state is left unchanged.')
        while True:
            frame = camera.async_read()
            found, corners = detect(frame)
            preview = frame.copy()
            if found:
                cv2.drawChessboardCorners(preview, pattern, corners, found)
            cv2.putText(preview, f"{len(session['samples'])} views | {'Board found' if found else 'Show whole board'} | Space capture, c {action}",
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 220, 0), 2)
            cv2.putText(preview, status, (12, 56), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 220, 255), 2)
            cv2.imshow('Wrist hand-eye calibration', preview)
            code = cv2.waitKey(1) & 0xff
            if code != 0xff:
                keys.put({32: 'space', 27: 'esc'}.get(code, chr(code)))
            key = None if keys.empty() else keys.get_nowait()
            if key is not None:
                key = key.lower()
            if key in ('q', 'esc'):
                break
            if key == 'u' and session['samples']:
                session['samples'].pop()
                persist()
                status = f"Undid capture; {len(session['samples'])} views saved."
            if key == 'space':
                before = joints()
                time.sleep(.2)
                frame = camera.async_read()
                found, corners = detect(frame)
                after = joints()
                if not found or np.max(np.abs(after-before)) > .3:
                    status = 'Not captured: hold the arm still with the full board visible.'
                    print(status, flush=True)
                    continue
                q = np.r_[motor_to_model((before+after)/2, offsets), 0.]  # Jaw does not move the rigid gripperframe.
                number = len(session['samples'])+1
                image_name = f'view_{number:03}.png'
                cv2.imwrite(str(directory/image_name), frame)
                session['samples'].append({'image': image_name, 'corners_px': corners.reshape(-1, 2).tolist(),
                    'joints_deg': ((before+after)/2).tolist(), 'T_base_gripper': model.T_base_gripper(q).tolist()})
                persist()
                status = f'Captured view {number}. Move to a different angle, then press Space.'
                print(status, flush=True)
            if key == 'c':
                try:
                    save_result(session, directory/'validation.json' if calibration else args.output,
                                calibration['T_gripper_camera'] if calibration else None)
                except ValueError as error:
                    status = f'c received: {error}'
                    print(status, flush=True)
                else:
                    break
    finally:
        listener.stop()
        if camera.is_connected:
            camera.disconnect()
        if robot.bus.is_connected:
            robot.bus.disconnect(disable_torque=False)
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
