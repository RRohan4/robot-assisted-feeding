# Hardware findings and active configuration

This is the reference for physical SO-101 pickup. Update it when measurements
change. Robot ID `so100_main` selects a motor-calibration file; it does not select
the robot geometry or mean the physical model should be switched to SO-100.

## Models and conventions to use

| Item | Active choice | Reason / evidence |
| --- | --- | --- |
| Link geometry and FK | `sim/vendor/robotstudio_so101/so101.xml`, loaded by `MujocoKinematics` | One CAD model shared by simulation, hand-eye calibration and physical planning. Menagerie revision `3abca2e302625cec9429c49806121ea2855cef81`; original vendor files unchanged. |
| Old working IK | `experiments/realsense_ik.py`, reference only | Simplified planar geometry: L1 115.9 mm, L2 135 mm, gripper 180 mm, base height 80 mm; includes 14° shoulder / 22° elbow compensation. Its origin, TCP and angle definitions differ from the CAD model. Do not copy its offsets or mix its FK with the new camera transform. |
| Joint units | Shared logic: radians; motor bus: degrees for first five joints | `model = radians(motor_degrees + offsets_deg)`; use the inverse for commands. The jaw reports percentage and requires its own conversion. |
| Motor control | `config/calibration/wrist_motor_control.json` | Active shoulder/elbow P=32, I=1, D=32, measured below. Applied by hardware adapter after latching current goals and before enabling torque. Other joints retain their settings. |
| Joint corrections | `config/calibration/wrist_joint_offsets.json` | Shoulder -6.023°, elbow -6.485°, others zero. These are fitted effective corrections, not independent physical measurements of true servo zeros. |
| Grasp frame | CAD `gripperframe`, rigidly attached to the fixed gripper | Independent of moving-jaw opening. Camera extrinsics map into this exact frame. |
| Camera axes / transforms | OpenCV x-right, y-down, z-forward; `T_A_B` maps B to A | `T_base_camera(q) = T_base_gripper(q) @ T_gripper_camera`. Matrices use metres. |
| Planning collision backend | libccd through `mjDSBL_NATIVECCD` | Installed MuJoCo 3.8.1 native CCD returned false zero box distances that changed under a rigid base rotation; libccd passes the regression. Simulation physics remains unchanged. |

The hardware adapters contain unit conversion, offsets, motor commands and
stopping. Shared RGB perception, ray/plane geometry, optimization and pickup
stages remain independent of the physical motor bus.

## Active measured calibrations

| Item | File | Measurement / limitation |
| --- | --- | --- |
| Intrinsics | `config/calibration/wrist_camera_calibration.json` | Active copy of `wrist_checkerboard_intrinsics.json`: 18 views, 1280×720, 0.262 px reprojection RMS. K: fx 507.809, fy 505.534, cx 715.214, cy 392.877. Original ArUco file backed up as `wrist_camera_calibration_aruco_previous.json`. |
| Camera-to-gripper | `config/calibration/wrist_hand_eye.json` | Active copy of `wrist_hand_eye_corrected.json`; must be used with matching joint offsets and intrinsics. Previous uncorrected transform preserved. |
| Motor encoder calibration | `config/calibration/so100_main.json` | Device values matched this file. The mount/angle correction is a separate layer; matching this file alone does not establish model FK accuracy. |
| Table / checkerboard surface | `config/calibration/table_plane.json` | `n·p + d = 0`, upward normal `[0.0100063, 0.0018432, 0.9999482]`, d=0.0103034 m. Derived from fixed-transform validation. Sliding the board within the same plane is fine. Table Z is not zero in this robot frame. |
| Gripper | `config/calibration/wrist_gripper_mapping.json` | A 29 mm block was gently seated with torque off. Reading 17.3207% maps to model jaw 0.180530 rad; scale 0.0226778 rad/percent from calibrated encoder range. Model 0.5 rad opens to 31.4081%; -0.1 rad closes to 4.9504%. Single-width calibration: no independent full-stroke/tip geometry validation. |

The checkerboard has **7×10 squares / 6×9 inner corners**, with 25 mm squares.
Intrinsics capture may move the board. Hand-eye/validation capture must keep it
flat and stationary. Optical settings/focus and camera mount must remain as
calibrated. Changing the mount invalidates the saved mount transform.

## Measurements that explain previous failures

1. **Joint-to-model mismatch:** direct motor degrees originally gave 13.284 mm
   stationary-board RMS error over 25 poses. Fitting two joint-zero corrections
   reduced it to 3.074 mm, with 3.271–4.123 mm RMS on excluded captures.
2. **New physical poses:** six captures with the mount transform held fixed gave
   2.675 mm position RMS, 3.962 mm maximum and 0.608° orientation RMS. This is
   consistency across poses, not independently surveyed absolute accuracy.
   Evidence: `outputs/calibration/validation_20261025T192155Z/validation.json`.
3. **Intrinsics alone did not fix hand-eye inconsistency:** replacing the old
   intrinsics improved image reprojection fit but left position RMS near 13.3 mm.
   Comparing reprojection RMS from different datasets alone does not prove one
   calibration is more accurate; the new one is active and was used in the
   subsequent physical validation.
4. **False model collision:** native CCD falsely reported zero clearance for
   separated wrist/jaw boxes at some base rotations. Identical relative geometry
   gave positive clearance after base rotation. Switching the independent
   planning model to libccd fixed the observed case; see
   `tests/test_pickup_clearance.py`. Earlier collision messages based on those
   false zeros were not proof of physical contact.
5. **Pale-purple detection:** the original purple threshold was too narrow when
   colour changed with view/lighting. The RGB-only detector now estimates the
   top-face hue from the brighter half of the selected component. Blue detection
   remains the simulation default. Hue-shift regression tests and three saved
   physical images were checked; this remains a colour/rectangle detector.
6. **Pickup tracking failure:** a 3° arrival tolerance with 0.5 s settling still
   failed at PREGRASP. Shoulder was 3.33° and elbow 1.63° off command; FK predicts
   17.6 mm tool error, 16.9 mm lower than commanded. No descent/closure occurred.
   Evidence: `outputs/hardware_pickup/20261025T195513Z/result.json`.
7. **Precision versus tracking:** encoder resolution, static frame calibration,
   image detection and commanded-vs-measured joint tracking are different errors.
   Image smoothing cannot remove an encoder-measured joint-to-command error.
8. **Stop semantics matter:** stopping replaces arm goals with measured angles
   to arrest motion. The arm can settle lower again under load. A later read of
   `Goal_Position` therefore does not reproduce the original failed target. The
   original desired pose must be logged and reapplied for a fair settling test.
9. **Pickup false positive and contact geometry:** a later full attempt reached
   VERIFY and the raw controller result reported `success: true`, but the user
   confirmed the block remained on the board and the fingers pushed into the
   table. The raw result is preserved at
   `outputs/hardware_pickup/20261025T202219Z/result.json`; the explicit outcome
   is in the adjacent `outcome.json`. The jaw command was 0.4814 rad and measured
   position 0.4889 rad, essentially open. The CAD tip projections also disagree
   with the visible physical tips. The rough image fit is not a calibration;
   no height offset has been applied. Full hardware descent is interlocked until
   the active finger collision geometry and grasp frame are validated.

## Motor tracking experiments

Initial readings: P=16, I=0, D=32 on all six motors. Arm RAM torque limits=1000;
gripper=300 for the first attempt. No gains had been changed during pickup.
A read-only ten-second hold of the existing goal found shoulder error 1.055°
and elbow error 0.527° in both the first and last second, with no encoder
variation. Raw voltage readings were 124–126; temperatures were 34–38.
Evidence: `outputs/hardware_tracking/hold_baseline.json`.

Next, the isolated experiment reproduces the **original failed target**, moves
shoulder/elbow by ±3°, returns to center and records eight-second holds. This
separates transient settling from persistent error and directional effects.
The script is outside runtime control: `scripts/diagnose_motor_tracking.py`.
Gain tests, if run, save original settings and restore them afterward.
All four profiles completed all six poses, with the same sequence and eight-second holds.
The table reports worst absolute shoulder/elbow error from the last two seconds
of each hold, and the largest FK position discrepancy across the six poses.
These are encoder/FK tracking measurements, not independently surveyed end-effector errors.

| Shoulder/elbow gains (D=32 throughout) | Worst shoulder | Worst elbow | Worst FK tracking discrepancy |
| --- | ---: | ---: | ---: |
| P=16, I=0 baseline | 3.607° | 2.419° | 21.181 mm |
| P=24, I=0 | 1.761° | 1.551° | 7.576 mm |
| P=32, I=0 | 1.585° | 1.287° | 6.967 mm |
| **P=32, I=1 selected** | **0.343°** | **0.285°** | **2.990 mm** |

Evidence: `outputs/hardware_tracking/comparison.json`, raw `motion_*.json`,
and the [comparison chart](../outputs/hardware_tracking/comparison.png).
The profiles start from different prior states; the first center arrival is
not an independently randomized comparison. The repeated directional sequence
and the two one-joint reversals supply the more useful comparisons.

The baseline target error stayed unchanged between the first 0.5 s and the
last two seconds. Small movements toward one direction could leave the encoder
stationary while opposite-direction commands moved it: consistent with
load/friction and direction dependence, not a camera dropout. This does not
separately identify gearbox backlash versus stiction from encoder data alone.
With I=1 the residual errors decayed over seconds. No sustained oscillation was
observed during the recorded holds. Maximum sampled temperature was 39 for
all profiles; raw voltage ranged 115–126 across tests. These limited samples
do not establish power-supply adequacy over the entire workspace.

**Selected fix:** apply P=32/I=1/D=32 to shoulder_lift and elbow_flex only,
through `wrist_motor_control.json` in the hardware adapter. Keep the 3° arrival
limit and allow 2 s of settling. Simulation gains/timing remain unchanged.
Experimental runs restored their original gains; the subsequent hardware
verification applied and retained the selected active settings. Other LeRobot
scripts may overwrite gains through `configure()` with their own defaults;
this pickup adapter reapplies its selected settings on enable.

**Integrated verification:** `--execute --pregrasp-only` reached PREGRASP
successfully through the shared controller, with no descent or grasp.
`outputs/hardware_pickup/20261025T201237Z/result.json` records maximum arm-joint
error 0.732° and FK tool discrepancy 4.898 mm after 2 s settling. This is a
separate, shorter-settling verification; do not substitute the 2.990 mm
8-second benchmark figure for this result. The subsequent full pickup attempt
failed despite the raw controller result reporting success; see finding 9.

To reproduce (small above-table movements; arm already holding with torque on):

```bash
.venv/bin/python scripts/diagnose_motor_tracking.py --output outputs/hardware_tracking/new_baseline.json
.venv/bin/python scripts/diagnose_motor_tracking.py --p 32 --i 1 --output outputs/hardware_tracking/new_p32_i1.json
.venv/bin/python scripts/hardware_pickup.py --execute --pregrasp-only
```

The diagnostic script is separate from runtime control. It limits the gain
choices, checks clearance/position error, records all samples, and restores
tested gains. q/Esc or Ctrl+C stops and holds.

## Current physical pickup limits and remaining work

The physical launcher is `scripts/hardware_pickup.py`; without `--execute` it
only plans. The target is a light-purple prism, height 14 mm, width 29 mm.
Current settings: acceleration 0.4 rad/s², 5 mm modeled clearance, 120 mm
pregrasp, last observation 100 mm above contact, contact height 12 mm, 40 mm
lift, arrival tolerance 3°, settling 2 s. Hardware travel speed is height based:
up to 0.35 rad/s above the final 40 mm, tapering to 0.08 rad/s near contact.
Jaw closure remains at 0.15 rad/s. Simulation retains its own timing defaults.

q/Esc in the camera window or Ctrl+C stops and holds. After torque-enabled
execution, disconnect keeps torque enabled; do not assume it releases the arm.
The jaw verifier now requires the closed command, a measured jaw position near
the calibrated 29 mm reference, command-versus-measured resistance, and arm
tracking. This remains a proxy: it cannot independently prove object lift.
Hardware result files distinguish sequence completion, proxy checks, and visual
confirmation. Full physical descent currently stops before torque enable because
the finger-to-table geometry is unvalidated. `--pregrasp-only` and plan-only
inspection remain available. Do not mark
`config/calibration/wrist_fingertip_geometry.json` validated until the active
collision geometry matches the physical fingers and the camera extrinsic still
uses the same `gripperframe`. The separate, read-only
`scripts/diagnose_fingertip_geometry.py` can capture a fingertip/table contact
pose and fit candidate finger coordinates without commanding the robot.

The last attempt did not pick up the object, and the user observed the fingers
push into the table. Its raw controller `success: true` is a false positive and
must not be treated as a successful pickup. See the adjacent `outcome.json`.
Modeled collisions include the robot/table, not arbitrary nearby containers,
boxes or people. Plane workspace bounds are geometric preview bounds, not a
proof of reachability or environmental clearance.

Procedures: [hand-eye calibration](HAND_EYE_CALIBRATION.md),
[physical pickup implementation and first attempts](HARDWARE_PICKUP.md).


## Source references

- [Vendored geometry provenance](../sim/vendor/robotstudio_so101/PROVENANCE.json).
- [Local LeRobot angle normalization](../lerobot/src/lerobot/motors/motors_bus.py)
  and [SO follower configuration](../lerobot/src/lerobot/robots/so_follower/so_follower.py).
- [FEETECH manufacturer STS3215 specification](https://www.feetechrc.com/Data/feetechrc/upload/file/20200611/6372749961523760249976542.pdf).
- [OpenCV hand-eye conventions](https://docs.opencv.org/doc/doxygen/html/d4/d93/group__calib.html).
- Legacy `config/calibration/T_base_cam.npy` belongs to the fixed RealSense
  experiment, not the wrist camera. The older mouth-approach experiment uses a
  different URDF path; do not combine its FK with this calibrated transform.
- Current perception is RGB-only `ColorKeypoints('purple')`, not Molmo. A future
  keypoint model can replace that source while keeping the same geometry and control.


## Upright block configuration

The user rotated the same prism: **29 mm above the plane, 14 mm across the
gripper**. The physical launcher defaults to these dimensions. Its grasp-frame
target is now 27 mm above the table (2 mm below the top), instead of 12 mm.
This raises the requested contact pose by 15 mm; it does not independently
validate physical fingertip clearance. The original 29 mm gripper calibration
remains intact. The expected grip angle is estimated for the new 14 mm width
using the same CAD tip-gap convention, with a width-dependent resistance
threshold. Full descent remains disabled while fingertip geometry is unvalidated.

### Raised grasp commissioning trial (2026-10-25)

User corrected the stationary lowest-fingertip gap from roughly 100 mm to 136 mm. Encoder-based CAD prediction at this pose is 136.49 mm. Recorded in `outputs/hardware_fingertip_geometry/current_gap_comparison.json`. This is a single-pose height comparison, not full fingertip geometry calibration. A specifically selected `--raised-grasp-trial` permits contact at least 27 mm above the table for an object at least 29 mm tall when the recorded comparison agrees within 3 mm. Existing collision, route and motor-tracking checks remain active; the global fingertip calibration remains unvalidated.

Raised trial `outputs/hardware_pickup/20261025T211130Z` completed OBSERVE, PREGRASP, ALIGN/APPROACH, CLOSE, LIFT and VERIFY. Gripper resistance and tracking proxies passed. Final jaw command -0.1 rad, measured -0.02047 rad. After-lift wrist image shows purple object between fingers (`after_lift.png`); independent confirmation of table separation remains pending. Torque remains enabled holding the pose.

User visually confirmed that raised trial `20261025T211130Z` successfully picked up the block. Afterward, all six motor torque-enable registers were read back as zero following the user-requested torque shutdown. Electrical supply power was not disconnected by software.
