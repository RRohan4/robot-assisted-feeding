"""Live wrist RGB detection preview, using the same keypoint source as pickup."""
import argparse
import json
from types import SimpleNamespace

import cv2
import numpy as np

from .camera_calibration import make_camera
from .paths import PROJECT_ROOT, WRIST_CALIBRATION, CALIBRATION_DIR
from .pickup.perception import ColorKeypoints
from .pickup.geometry import TableGeometry, reconstruct
from .pickup.interfaces import CameraCalibration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera', default='/dev/video0')
    parser.add_argument('--color', choices=['blue', 'purple'], default='blue')
    parser.add_argument('--geometry', action='store_true', help='Read joints and show 3D reconstruction; no motor commands')
    parser.add_argument('--object-height-mm', type=float, default=14.)
    parser.add_argument('--port', default='/dev/ttyACM0')
    args = parser.parse_args()
    size = json.loads(WRIST_CALIBRATION.read_text())['image_size']
    camera = make_camera(args.camera, size['width'], size['height'])
    detector = ColorKeypoints(args.color)
    directory = PROJECT_ROOT/'outputs/hardware_preview'
    directory.mkdir(parents=True, exist_ok=True)
    first = True
    previous = None
    reader = None
    if args.geometry:
        from .pickup.adapters.so101_observation import JointReader
        from .pickup.adapters.lerobot_model import LeRobotKinematics
        saved = json.loads((CALIBRATION_DIR/'wrist_hand_eye.json').read_text())
        intr = saved['intrinsics']
        calibration = CameraCalibration(np.array(intr['camera_matrix']), np.array(intr['distortion_coefficients']),
            np.array(saved['T_gripper_camera']), intr['image_size']['width'], intr['image_size']['height'])
        plane = json.loads((CALIBRATION_DIR/'table_plane.json').read_text())
        table = TableGeometry(np.array(plane['normal']), plane['offset'], args.object_height_mm/1000,
            np.array(plane['workspace_min']), np.array(plane['workspace_max']))
        model = LeRobotKinematics()
        reader = JointReader(args.port, saved['robot']['id'], saved['robot']['model_joint_offsets_deg'])
    try:
        if reader:
            reader.connect()
        camera.connect()
        print('Live preview; s saves snapshot, q/Esc quits. No motor commands or torque changes.', flush=True)
        while True:
            pixels = None
            result = None
            try:
                observation = reader.observe(camera) if reader else SimpleNamespace(
                    rgb=cv2.cvtColor(camera.async_read(), cv2.COLOR_BGR2RGB))
            except ValueError as error:
                if str(error) != previous:
                    print(str(error), flush=True)
                    previous = str(error)
                if cv2.waitKey(1) & 0xff in (ord('q'), 27):
                    break
                continue
            frame = cv2.cvtColor(observation.rgb, cv2.COLOR_RGB2BGR)
            try:
                pixels = detector.pixels(observation)
                status = 'Detected | green: object axis | red: grasp centre'
                if reader:
                    result = reconstruct(pixels, observation, calibration, model, table)
            except ValueError as error:
                status = str(error)
            preview = frame.copy()
            if pixels is not None:
                a, b, center = [tuple(p.round().astype(int)) for p in pixels]
                cv2.line(preview, a, b, (0, 255, 0), 3)
                cv2.circle(preview, center, 7, (0, 0, 255), -1)
            cv2.putText(preview, status, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 220, 255), 2)
            cv2.putText(preview, 'Read-only 3D preview | s snapshot | q quit' if reader else 'Image detection only | s snapshot | q quit', (12, 56),
                        cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 220, 255), 2)
            if result is not None:
                x, y, z = result.grasp_point_base*1000
                cv2.putText(preview, f'Top centre in robot base (mm): X {x:.1f} Y {y:.1f} Z {z:.1f}',
                    (12, 84), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 220, 255), 2)
            cv2.imshow('Wrist object preview', preview)
            key = cv2.waitKey(1) & 0xff
            if first or key in (ord('s'), ord('S')):
                cv2.imwrite(str(directory/'latest.png'), preview)
                cv2.imwrite(str(directory/'latest_raw.png'), frame)
                (directory/'latest.json').write_text(json.dumps({'status': status,
                    'pixels': None if pixels is None else pixels.tolist(),
                    'object_height_mm': args.object_height_mm,
                    'points_base_m': None if result is None else result.points_base.tolist(),
                    'model_joints_rad': observation.joints_rad.tolist() if reader else None}, indent=2)+'\n')
                if result is not None:
                    print('Top centre in base, mm:', result.grasp_point_base*1000, flush=True)
                first = False
            if status != previous:
                print(status, flush=True)
                previous = status
            if key in (ord('q'), ord('Q'), 27):
                break
    finally:
        if camera.is_connected:
            camera.disconnect()
        if reader:
            reader.close()
        cv2.destroyAllWindows()
