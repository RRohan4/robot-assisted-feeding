#!/usr/bin/env python3
"""Show where the mouth is relative to the wrist camera's optical axis. Does not move the arm.

python scripts/wrist_camera_mouth_tracking.py --camera /dev/video0

1. load the lens calibration, focal length, and cx,cy
2. download media pipe model
3. open camera
4. search for the face in small crops of the main iamge
5. once found, give  acrop of the face and then track the mouth
6. average the 8 inner lin points to get it
7. determine the direction to move

"""

import argparse
import json
import queue
import urllib.request
from pathlib import Path

from .paths import WRIST_CALIBRATION

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from lerobot.cameras import ColorMode
from lerobot.cameras.configs import Cv2Backends
from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
from lerobot.utils.keyboard_input import TerminalKeyListener

MODEL = Path.home() / ".cache/mediapipe/face_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
# MediaPipe face mesh indices: inner-lip corners, and three upper/lower inner-lip pairs (left, middle, right).
CORNERS = (78, 308)
UPPER, LOWER = (82, 13, 312), (87, 14, 317)
# --rotate: cv2.rotate code, and the 2x3 map from a W x H camera pixel [u, v, 1] to the rotated image.
ROTATIONS = {
    "none": (None, lambda w, h: [[1, 0, 0], [0, 1, 0]]),
    "cw": (cv2.ROTATE_90_CLOCKWISE, lambda w, h: [[0, -1, h - 1], [1, 0, 0]]),
    "ccw": (cv2.ROTATE_90_COUNTERCLOCKWISE, lambda w, h: [[0, 1, 0], [-1, 0, w - 1]]),
    "180": (cv2.ROTATE_180, lambda w, h: [[-1, 0, w - 1], [0, -1, h - 1]]),
}


class WristCamera:
    """The wrist camera and its lens calibration, with frames rotated upright to undo how it is mounted.

    The lens calibration belongs to the sensor, so it does not change when the camera is turned; points in the
    rotated image are mapped back to sensor pixels to undistort them, and the result is rotated again.
    """

    def __init__(self, device: str, calibration: Path, rotate: str):
        calib = json.loads(calibration.read_text())
        self.camera_matrix = np.array(calib["camera_matrix"])
        self.dist = np.array(calib["distortion_coefficients"])
        w, h = calib["image_size"]["width"], calib["image_size"]["height"]
        self.rotate, to_rotated = ROTATIONS[rotate]
        self.to_rotated = np.array(to_rotated(w, h), float)
        self.size = (h, w) if rotate in ("cw", "ccw") else (w, h)
        self.axis = self.to_rotated @ [*self.camera_matrix[:2, 2], 1]  # where the lens points, rotated pixels
        self.camera = OpenCVCamera(
            OpenCVCameraConfig(
                index_or_path=Path(device),
                width=w,
                height=h,
                color_mode=ColorMode.RGB,
                fourcc="MJPG",  # the camera only offers 720p+ as MJPG
                backend=Cv2Backends.V4L2,
            )
        )

    def read(self) -> np.ndarray:
        frame = self.camera.async_read()
        return frame if self.rotate is None else cv2.rotate(frame, self.rotate)

    def rays(self, pts: np.ndarray) -> np.ndarray:
        """tan(angle) right of and below the optical axis, per rotated-image pixel, with lens distortion removed."""
        turn, shift = self.to_rotated[:, :2], self.to_rotated[:, 2]
        sensor = (pts - shift) @ np.linalg.inv(turn).T
        rays = cv2.undistortPoints(sensor.reshape(-1, 1, 2), self.camera_matrix, self.dist).reshape(-1, 2)
        return rays @ turn.T


class FaceFinder:
    """Run MediaPipe on a crop around the face, found by searching crops of the frame.

    MediaPipe shrinks its input to 128 px, so through this wide lens a face beyond ~30 cm is too small to find
    in the full frame. Until a face is found, each frame tries the next search crop (full frame, then overlapping
    squares as wide as the short side, then overlapping 450 px squares). Once found, the crop follows the face at
    2.5x its size.
    """

    def __init__(self, width: int, height: int):
        self.landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(MODEL)))
        )
        self.size = np.array([width, height])
        self.search = [(0, 0, width, height)] + [
            (int(x), int(y), side, side)
            for side in (min(width, height), 450)
            for y in np.linspace(0, height - side, round(height / side) + (height > side))
            for x in np.linspace(0, width - side, round(width / side) + (width > side))
        ]
        self.tries = 0
        self.crop = None

    def __call__(self, frame: np.ndarray) -> np.ndarray | None:
        """Landmarks in frame pixels, or None if no face. self.z then holds MediaPipe's relative depth of each
        landmark (pixels, the same scale as x; smaller is nearer the camera)."""
        if self.crop is None:
            self.crop = self.search[self.tries % len(self.search)]
            self.tries += 1
        x, y, w, h = self.crop
        result = self.landmarker.detect(
            mp.Image(mp.ImageFormat.SRGB, np.ascontiguousarray(frame[y : y + h, x : x + w]))
        )
        if not result.face_landmarks:
            self.crop = None
            return None
        pts = np.array([[p.x * w + x, p.y * h + y] for p in result.face_landmarks[0]])
        self.z = np.array([p.z * w for p in result.face_landmarks[0]])  # relative depth, in pixels like x
        side = int(np.clip(2.5 * np.ptp(pts, axis=0).max(), 192, self.size.min()))
        x, y = np.clip((pts.min(0) + pts.max(0) - side) / 2, 0, self.size - side).astype(int)
        self.crop = (int(x), int(y), side, side)
        return pts


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--camera", default="/dev/video0")
    p.add_argument("--calibration", type=Path, default=WRIST_CALIBRATION)
    p.add_argument(
        "--rotate", choices=ROTATIONS, default="ccw", help="Turn the image upright (ccw: current mount)"
    )
    args = p.parse_args()

    if not MODEL.is_file():
        MODEL.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL)
    camera = WristCamera(args.camera, args.calibration, args.rotate)
    axis = camera.axis
    finder = FaceFinder(*camera.size)
    keys = queue.SimpleQueue()  # keys from the terminal too, since the window may not get focus under WSL
    listener = TerminalKeyListener(keys.put)
    camera.camera.connect()
    listener.start()
    try:
        while True:
            frame = camera.read()
            pts = finder(frame)
            image = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            cv2.drawMarker(image, tuple(axis.astype(int)), (255, 255, 0), cv2.MARKER_CROSS, 30, 2)
            text = "No face"
            if pts is not None:
                mouth = pts[[*CORNERS, *UPPER, *LOWER]].mean(0) # *unpacks (1,2) into 1,2
                # Undistort so the angle from the optical axis is exact: tan(angle) = pixel offset / focal length.
                x_norm, y_norm = camera.rays(mouth[None])[0]
                yaw, pitch = np.degrees(np.arctan([x_norm, y_norm])) # get the angles

                gap = np.linalg.norm(pts[list(UPPER)] - pts[list(LOWER)], axis=1).mean()
                mouth_open = gap / np.linalg.norm(pts[CORNERS[0]] - pts[CORNERS[1]])
                text = f"yaw {yaw:+.1f}  pitch {pitch:+.1f} deg | open {mouth_open:.2f}"
                for u, v in pts[[*CORNERS, *UPPER, *LOWER]].astype(int):
                    cv2.circle(image, (u, v), 2, (0, 200, 255), -1)
                cv2.arrowedLine(image, tuple(axis.astype(int)), tuple(mouth.astype(int)), (0, 0, 255), 2)
            cv2.putText(image, text, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 0), 2)
            cv2.imshow("Wrist camera mouth tracking", image)

            code = cv2.waitKey(1) & 0xFF
            if code != 0xFF:
                keys.put("esc" if code == 27 else chr(code))
            if not keys.empty() and keys.get_nowait() in ("q", "esc"):
                break
    finally:
        listener.stop()
        camera.camera.disconnect()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
