# Wrist camera calibration

The pickup uses camera intrinsics, motor-to-model joint offsets, and the fixed camera-to-gripper transform. At runtime, the model uses the measured joint angles to locate the gripper in the robot base frame; the saved camera mount transform then locates the camera from that gripper pose.

## Current results

- **Intrinsics:** 18 checkerboard views at 1280×720; reprojection RMS **0.262 px**. Active file: `config/calibration/wrist_camera_calibration.json`.
- **Joint offsets and hand–eye fit:** both were estimated from the same 25-view session. For each candidate shoulder/elbow offset pair, the gripper poses and camera mount transform were recalculated; SciPy adjusted the offsets to reduce how much the fixed checkerboard appeared to move across views. The fit gave shoulder **−6.023°** and elbow **−6.485°**. Position variation fell from **13.284 mm** to **3.074 mm RMS**; held-out splits measured **3.27–4.12 mm RMS**. Active files: `config/calibration/wrist_joint_offsets.json` and `config/calibration/wrist_hand_eye.json`.
- **New-pose validation:** with the saved transform held fixed, six later poses gave **2.675 mm RMS**, **3.962 mm maximum** position variation and **0.608° RMS** rotation variation. This checks consistency, not absolute accuracy.

## Capture a new hand–eye calibration

Use a flat, stationary **7×10-square board** (6×9 inner corners, 25 mm squares). Keep the wrist camera mounted. With torque off, move the arm by hand through 15–25 varied poses; hold still for each capture.

```bash
.venv/bin/python scripts/calibrate_wrist_hand_eye.py \
  --camera /dev/video0 --port /dev/ttyACM0 --robot-id so100_main
```

Press **Space** to capture, **u** to undo, **c** to solve and save, and **q/Esc** to exit. The session and images go to `outputs/calibration/hand_eye_<timestamp>/`. The active transform is written to `config/calibration/wrist_hand_eye.json`.

Validate a saved transform with 5–8 new poses; this reports board consistency without replacing the transform:

```bash
.venv/bin/python scripts/calibrate_wrist_hand_eye.py --validate
```

The capture reads joint positions only; it sends no motor goals and does not change torque. Recalibrate intrinsics if resolution, focus, or camera settings change; redo the coupled fit if joint offsets, camera mount, or gripper reference frame changes. The original fitting script was not retained, so the saved fit results cannot currently be reproduced from a dedicated command.
