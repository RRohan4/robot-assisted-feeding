# Local calibration

- `so100_main.json`: local robot motor calibration, read by the mouth-approach tool.
- `wrist_camera_calibration.json`: active checkerboard intrinsics (18 views, 0.262 px RMS); tracking and capture read this by default. Original ArUco result is preserved in `wrist_camera_calibration_aruco_previous.json`.
- `wrist_joint_offsets.json`: active motor-to-model corrections for the five arm joints; jaw excluded. Live hand-eye capture applies these before FK.
- `wrist_hand_eye_uncorrected_previous.json`: previous hand-eye result, preserved before activating the corrected transform. The active transform requires matching joint offsets and intrinsics; six new physical poses validated consistency at 2.675 mm RMS (3.962 mm maximum).
- `wrist_hand_eye.json`: camera-to-rigid-gripper transform from the checkerboard hand–eye tool; created only after capture and solve. See `docs/HAND_EYE_CALIBRATION.md`.
- `T_base_cam.npy`: legacy external-camera-to-base transform, read/written by the RealSense IK experiment.

These files are ignored at the project root and preserved in the local organization backup. Keep a separate backup before recalibrating. The named robot's Hugging Face cache calibration remains in its original location for the manual control tools.

- `wrist_motor_control.json`: measured shoulder/elbow P=32/I=1/D=32; applied only by the hardware pickup adapter. See `docs/HARDWARE_FINDINGS.md`.
- `wrist_gripper_mapping.json`: single-width motor-percent/model-angle reference from the measured 29 mm block.
- `table_plane.json`: checkerboard/table surface plane in the active CAD base frame.
