#!/usr/bin/env python3
"""Live check of the feeding face tracker on the external camera; does not touch the arm.

Draws the tracked mouth (keypoint 6, red), the feed point in front of it (keypoint 7, green) and the face
normal, projected back through the calibration, and prints both in the robot base frame. If the red dot
sits on the lips and the line comes straight out of the face, the tracker is ready. q/Esc quits.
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
from feeding.rekep.face_tracking import FaceTracker, feed_keypoints  # noqa: E402
from feeding.rekep.utils import get_config  # noqa: E402


def main():
    config = get_config()
    camera = json.loads((ROOT/'config/calibration/external_camera.json').read_text())
    T, K = np.array(camera['T_base_camera']), np.array(camera['intrinsics'])
    tracker = FaceTracker(config['feeding'], config['env']['camera'], K, T)
    tracker.start()
    last = 0.
    try:
        while True:
            face = tracker.latest()
            if tracker.last_rgb is None:
                time.sleep(.03)
                continue
            image = cv2.cvtColor(tracker.last_rgb, cv2.COLOR_RGB2BGR)
            if face is not None and time.monotonic()-face.time < .5:
                mouth, feed, _ = feed_keypoints(face, config["feeding"])
                (m, f, out), _ = project(T, K, np.array([mouth, feed, mouth+.08*face.normal]))
                cv2.line(image, tuple(np.round(m).astype(int)), tuple(np.round(out).astype(int)), (255, 255, 255), 2)
                cv2.circle(image, tuple(np.round(m).astype(int)), 6, (0, 0, 255), -1)
                cv2.circle(image, tuple(np.round(f).astype(int)), 5, (0, 255, 0), -1)
                if time.monotonic()-last > .5:
                    last = time.monotonic()
                    print(f'mouth {np.round(1000*mouth).astype(int)} mm | normal {np.round(face.normal, 2)} | '
                          f'eyes {1000*face.eye_distance:.0f} mm apart', flush=True)
            else:
                cv2.putText(image, 'no face', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.imshow('Face tracking check', image)
            if cv2.waitKey(30) & 0xff in (ord('q'), 27):
                break
    finally:
        tracker.stop()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
