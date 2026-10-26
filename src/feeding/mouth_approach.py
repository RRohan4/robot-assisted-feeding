#!/usr/bin/env python3
"""Keep the mouth centred in the wrist camera and slowly move the arm towards it.

    python scripts/wrist_camera_mouth_approach.py --port /dev/ttyACM0

Hold Space to move; let go and the arm holds still.
The arm starts from wherever it is, turns shoulder_pan and tilts wrist_flex to centre the mouth, and once
centred creeps forward until the gripper tip is about 10 cm from the face.
q / Esc / Ctrl+C: stop and release the motors where the arm is, so support it first.
"""

import argparse
import queue
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from .mouth_tracking import CORNERS, LOWER, ROTATIONS, UPPER, FaceFinder, WristCamera

from huggingface_hub import sync_bucket

from lerobot.model.kinematics import RobotKinematics
from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfig
from lerobot.utils.constants import HF_LEROBOT_HOME
from lerobot.utils.keyboard_input import TerminalKeyListener

from .paths import CALIBRATION_DIR, WRIST_CALIBRATION
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
# LeRobot's SO-101 model, fetched from its public HF bucket on first use (as in isaac_teleop_to_so101).
URDF_DIR = HF_LEROBOT_HOME / "robot-urdfs" / "so101"
TIP_AHEAD_M = 0.10  # gripper tip is ~10 cm in front of the lens
STOP_M = 0.10  # stop approaching when the tip is this far from the face
DT = 1 / 30  # assume the camera runs at 30 fps
FACE_WIDTH_M = 0.14  # cheek to cheek (MediaPipe points 234-454)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", default="/dev/ttyACM0")
    p.add_argument("--robot-id", default="so100_main")
    p.add_argument("--camera", default="/dev/video0")
    p.add_argument("--calibration", type=Path, default=WRIST_CALIBRATION)
    p.add_argument("--rotate", choices=ROTATIONS, default="ccw")
    p.add_argument("--turn-deg-s", type=float, default=10.0)
    p.add_argument("--approach-cm-s", type=float, default=1.0)
    args = p.parse_args()

    camera = WristCamera(args.camera, args.calibration, args.rotate) # create wrist camera object
    finder = FaceFinder(*camera.size) # create a facefinder sized for our camera
    # max_relative_target: the arm refuses any single command more than 5 degrees from where it is.
    robot = SO100Follower( # build a robot config, 
        SO100FollowerConfig(port=args.port, id=args.robot_id, calibration_dir=CALIBRATION_DIR, max_relative_target=5.0)
    )
    robot.connect()
    camera.camera.connect()
    # at this point all the hardware is wired

    # setup keyboard input
    keys = queue.SimpleQueue()
    listener = TerminalKeyListener(keys.put)
    listener.start()
    presses = deque(maxlen=2)  # space is held if repeated spaces commands are received


    if not (URDF_DIR / ".sync_complete").exists():
        sync_bucket("hf://buckets/lerobot/robot-urdfs/so101", str(URDF_DIR), quiet=True)
        (URDF_DIR / ".sync_complete").touch()
    
    # load the urdf into the kinematics model
    kinematics = RobotKinematics(str(URDF_DIR / "so101_new_calib.urdf"), "gripper_frame_link", JOINTS)

    # get our current state
    obs = robot.get_observation()
    targets = {j: obs[f"{j}.pos"] for j in JOINTS}

    def held() -> bool:
        return len(presses) == 2 and time.perf_counter() - presses[1] < 0.2 and presses[1] - presses[0] < 1.0

    def tick(status: str):
        """Send targets, show one frame, read keys; returns the face measurement or None."""
        
        robot.send_action({f"{j}.pos": v for j, v in targets.items()})
        frame = camera.read()
        pts = finder(frame) # points
        image = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        axis = tuple(camera.axis.astype(int))
        cv2.drawMarker(image, axis, (255, 255, 0), cv2.MARKER_CROSS, 30, 2) # draws a cross on the center of the camera
        m = None
        if pts is not None:
            mouth = pts[[*CORNERS, *UPPER, *LOWER]].mean(0) # get all the mouth coordinates and average them 
            (x, y), cheek1, cheek2 = camera.rays(np.vstack([mouth, pts[[234, 454]]])) # convert pixels to x,y
            m = {
                "yaw": np.degrees(np.arctan(x)),
                "pitch": np.degrees(np.arctan(y)),
                "distance": FACE_WIDTH_M / np.linalg.norm(cheek1 - cheek2), # distance = cheek width / normalized cheek width
            }
            status += f" | yaw {m['yaw']:+.1f} pitch {m['pitch']:+.1f} | ~{m['distance'] * 100:.0f} cm"
            cv2.arrowedLine(image, axis, tuple(mouth.astype(int)), (0, 0, 255), 2)
        cv2.putText(image, status, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 0), 2)
        cv2.imshow("Wrist camera mouth approach", image)
        code = cv2.waitKey(1) & 0xFF
        if code != 0xFF:
            keys.put({27: "esc", 32: "space"}.get(code, chr(code)))
        while not keys.empty():
            key = keys.get_nowait()
            if key in ("q", "esc"):
                raise KeyboardInterrupt
            if key == "space":
                presses.append(time.perf_counter())
        return m

    try:
        while True:
            m = tick("Tracking" if held() else "Hold space to track")
            if not held() or m is None:
                continue
            # Turning a joint by 1 deg moves the face ~1 deg the other way in the image, so correct directly.
            # adjust angle until we are aligned
            step = args.turn_deg_s * DT
            targets["shoulder_pan"] += np.clip(m["yaw"] * DT, -step, step)
            targets["wrist_flex"] += np.clip(m["pitch"] * DT, -step, step)
            centred = max(abs(m["yaw"]), abs(m["pitch"])) < 5.0

            if centred and m["distance"] > STOP_M + TIP_AHEAD_M:
                # Move the gripper tip along the way it points (its z axis), keeping its orientation.
                q = np.array([targets[j] for j in JOINTS])
                # get current pose from forward kinematics 
                pose = kinematics.forward_kinematics(q)
                pose[:3, 3] += pose[:3, 2] * args.approach_cm_s / 100 * DT  # propogate forward along z axis of the gripper 
                q = kinematics.inverse_kinematics(q, pose, orientation_weight=1.0) #ik to get new joint angles
                targets.update(zip(JOINTS, map(float, q))) # update state to that position
    except KeyboardInterrupt:
        pass
    finally:
        listener.stop()
        camera.camera.disconnect()
        robot.disconnect()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
