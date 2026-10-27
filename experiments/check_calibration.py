#!/usr/bin/env python3
"""Live check of the external camera calibration; never changes motor torque.

Start with the arm folded at rest and unpowered (after `rekep_pickup.py --reset`);
the check refuses to run while the arm is powered. Lift and move the arm by hand. The red dot is where MuJoCo FK plus
external_camera.json put the claw tip; if it stays on the real tip everywhere,
the calibration is good. The blue line is the gripper's approach direction.
Click the real tip to print the error in pixels and millimetres at that pose.
q/Esc quits, s saves a frame to outputs/calibration_check/.
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'lerobot'/'src')]
from feeding.external_camera import project  # noqa: E402
from feeding.pickup.adapters.mujoco_model import JOINT_NAMES, MujocoKinematics  # noqa: E402
from feeding.pickup.adapters.so101_joint_mapping import motor_to_model  # noqa: E402
from feeding.pickup.adapters.so101_observation import JointReader  # noqa: E402


def main():
    import pyrealsense2 as rs
    calibration = ROOT/'config/calibration'
    camera = json.loads((calibration/'external_camera.json').read_text())
    T, K = np.array(camera['T_base_camera']), np.array(camera['intrinsics'])
    offset = np.array(camera['tip_offset_gripperframe_m'])
    saved = json.loads((calibration/'wrist_hand_eye.json').read_text())
    jaw = json.loads((calibration/'wrist_gripper_mapping.json').read_text())
    offsets = saved['robot']['model_joint_offsets_deg']
    reader = JointReader('/dev/ttyACM0', saved['robot']['id'], offsets)
    reader.connect()
    # Never switch torque off here: a powered arm holding a pose would fall. Hand-guiding needs it already off.
    if any(reader.robot.bus.sync_read('Torque_Enable', normalize=False).values()):
        reader.close()
        raise SystemExit('The arm is powered (holding a pose). Fold it first with '
                         '`.venv/bin/python scripts/rekep_pickup.py --reset`, then rerun this check.')
    model = MujocoKinematics()
    pipeline, config = rs.pipeline(), rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    pipeline.start(config)
    clicks = []
    cv2.namedWindow('Calibration check')
    cv2.setMouseCallback('Calibration check', lambda e, x, y, *_: clicks.append((x, y)) if e == cv2.EVENT_LBUTTONDOWN else None)
    print('Torque is OFF: support the arm and move it by hand. Click the real claw tip to measure; q quits.', flush=True)
    try:
        while True:
            image = np.asanyarray(pipeline.wait_for_frames().get_color_frame().get_data()).copy()
            values = reader.robot.bus.sync_read('Present_Position', num_retry=2)
            q = np.r_[motor_to_model([values[n] for n in JOINT_NAMES[:5]], offsets),
                      jaw['reference_model_rad'] + (values['gripper']-jaw['reference_motor_percent'])*jaw['radians_per_percent']]
            G = model.T_base_gripper(q)
            tip = G[:3, :3] @ offset + G[:3, 3]
            (uv,), (depth,) = project(T, K, tip)
            (ahead,), _ = project(T, K, tip + .05*G[:3, 0])
            if depth > 0:
                cv2.line(image, tuple(np.round(uv).astype(int)), tuple(np.round(ahead).astype(int)), (255, 0, 0), 2)
                cv2.circle(image, tuple(np.round(uv).astype(int)), 6, (0, 0, 255), -1)
            if clicks:
                u, v = clicks[-1]
                error_px = np.hypot(u-uv[0], v-uv[1])
                error_mm = 1000*error_px*depth/K[0, 0]  # pixels to millimetres at the tip's distance
                cv2.drawMarker(image, (u, v), (0, 255, 0), cv2.MARKER_CROSS, 18, 2)
                print(f'tip at {np.round(1000*tip).astype(int)} mm (base frame) | error {error_px:.1f} px '
                      f'= {error_mm:.1f} mm at {depth:.2f} m', flush=True)
                clicks.clear()
            cv2.putText(image, 'red = model tip | click real tip to measure | s save | q quit', (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 255), 2)
            cv2.imshow('Calibration check', image)
            key = cv2.waitKey(1) & 0xff
            if key in (ord('q'), 27):
                break
            if key == ord('s'):
                out = ROOT/'outputs/calibration_check'
                out.mkdir(parents=True, exist_ok=True)
                path = out/time.strftime('%Y%m%dT%H%M%S.png')
                cv2.imwrite(str(path), image)
                print('saved', path, flush=True)
    finally:
        pipeline.stop()
        reader.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
