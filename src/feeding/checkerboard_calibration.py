"""OpenCV checkerboard intrinsics calibration; no robot connection."""
import argparse
import json
import queue
from pathlib import Path

import cv2
import numpy as np

from .camera_calibration import make_camera
from .hand_eye_calibration import board_points
from .paths import CALIBRATION_DIR
from lerobot.utils.keyboard_input import TerminalKeyListener


def calibrate(corners, image_size, columns=6, rows=9, square_mm=25.):
    points = board_points(columns, rows, square_mm / 1000).astype(np.float32)
    rms, matrix, distortion, *_, errors = cv2.calibrateCameraExtended(
        [points] * len(corners), [np.asarray(c, np.float32).reshape(-1, 1, 2) for c in corners],
        image_size, None, None)
    return {'image_size': {'width': image_size[0], 'height': image_size[1]},
            'board': {'type': 'checkerboard', 'columns': columns, 'rows': rows, 'square_mm': square_mm},
            'views': len(corners), 'rms_reprojection_error_px': rms,
            'per_view_error_px': errors.ravel().tolist(), 'camera_matrix': matrix.tolist(),
            'distortion_coefficients': distortion.ravel().tolist(),
            'detections': [np.asarray(c).reshape(-1, 2).tolist() for c in corners]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera', default='/dev/video0')
    parser.add_argument('--width', type=int, default=1280)
    parser.add_argument('--height', type=int, default=720)
    parser.add_argument('--columns', type=int, default=6)
    parser.add_argument('--rows', type=int, default=9)
    parser.add_argument('--square-mm', type=float, default=25.)
    parser.add_argument('--output', type=Path, default=CALIBRATION_DIR/'wrist_checkerboard_intrinsics.json')
    args = parser.parse_args()
    camera = make_camera(args.camera, args.width, args.height)
    keys = queue.SimpleQueue()
    listener = TerminalKeyListener(keys.put)
    captures = []
    status = 'Space capture | u undo | c calibrate/save | q quit'
    pattern = (args.columns, args.rows)
    try:
        camera.connect()
        listener.start()
        print(status, flush=True)
        while True:
            frame = camera.async_read()
            found, corners = cv2.findChessboardCornersSB(
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), pattern, cv2.CALIB_CB_NORMALIZE_IMAGE)
            preview = frame.copy()
            if found:
                cv2.drawChessboardCorners(preview, pattern, corners, found)
            cv2.putText(preview, f'{len(captures)} views | Board {"found" if found else "not found"}',
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 220, 0), 2)
            cv2.putText(preview, status, (12, 56), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 220, 255), 2)
            cv2.imshow('Checkerboard intrinsics', preview)
            code = cv2.waitKey(1) & 0xff
            if code != 0xff:
                keys.put({32: 'space', 27: 'esc'}.get(code, chr(code)))
            key = None if keys.empty() else keys.get_nowait().lower()
            if key in ('q', 'esc'):
                break
            if key == 'space':
                if found:
                    captures.append(corners.copy())
                    status = f'Captured view {len(captures)}. Change angle and image position.'
                else:
                    status = 'Not captured: show the complete checkerboard.'
                print(status, flush=True)
            if key == 'u' and captures:
                captures.pop()
                status = f'Undid capture; {len(captures)} views remain.'
            if key == 'c':
                if len(captures) < 3:
                    status = 'Need at least 3 views; aim for 20 varied views.'
                    print(status, flush=True)
                    continue
                result = calibrate(captures, (frame.shape[1], frame.shape[0]),
                                   args.columns, args.rows, args.square_mm)
                result['camera'] = args.camera
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(result, indent=2)+'\n')
                print(f"Saved {args.output.resolve()} | RMS {result['rms_reprojection_error_px']:.3f} px", flush=True)
                print('Camera matrix:', result['camera_matrix'], flush=True)
                break
    finally:
        listener.stop()
        if camera.is_connected:
            camera.disconnect()
        cv2.destroyAllWindows()
