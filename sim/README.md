# SO-101 tabletop pickup

Milestones 1 and 2 from `../current_project.md` are implemented: wrist-camera
geometry and physical pickup using a small handwritten joint-space optimizer and
staged controller. Molmo and hardware execution are later milestones.

## Run

From the project root, using the existing Python 3.12 environment:

```bash
.venv/bin/python scripts/pickup_demo.py --viewer
.venv/bin/python scripts/pickup_demo.py --viewer --camera external
.venv/bin/python scripts/pickup_demo.py --record
.venv/bin/python scripts/evaluate_pickup.py
.venv/bin/python scripts/pickup_geometry_demo.py
PYTHONPATH=src .venv/bin/python -m pytest -q tests
```

Dependencies are already present in the current workspace. For a new environment:

```bash
python3.12 -m venv .venv-sim
.venv-sim/bin/python -m pip install -r sim/requirements.txt
.venv-sim/bin/python scripts/pickup_geometry_demo.py
```

The pickup demo supports `--viewer` for a live, paced simulation window that
stays open after the pickup. Close the window to exit. Live wrist and external RGB feeds appear on the right; the camera used for control is labeled. Display synchronization and camera previews run independently so graphics do not stall robot execution. The default object is a
blue rectangular block, detected directly from RGB; `--camera external` selects
a fixed calibrated camera. Use `--perception projected --object breadstick` to
run the older projected-keypoint baseline. The geometry demo viewer described below
shows a static snapshot.

The headless demo defaults to EGL and needs working EGL/OpenGL system libraries.
On a machine with OSMesa installed, `MUJOCO_GL=osmesa` selects software rendering.
On a desktop with a working display, open an interactive **snapshot viewer**:

```bash
.venv/bin/python scripts/pickup_geometry_demo.py --viewer
```

The viewer supports orbit/zoom. Physics runs for the configured settling duration
before that snapshot; the viewer does not execute task movements. The live pickup viewer and headless EGL rendering have been tested in this
workspace.

Artifacts appear in `outputs/pickup_geometry/`:

- `wrist_rgb.png`: wrist RGB observation.
- `wrist_keypoints.png`: visible endpoint/endpoint/grasp pixels, colored red/green/blue.
- `overview_rays.png`: reconstructed camera rays and points on the tabletop scene.
- `scene.xml`: generated scene with local absolute mesh paths, for inspection.
- `report.json`: reconstructed points, image pixels, and measured reconstruction errors.

`--config path.json` selects another configuration; `--output path` selects the
artifact directory. Invalid or occluded observations fail explicitly. Geometry
thresholds, settled-contact checks, configuration checks, and sensitivity probes
run only in `tests/`; the demo does not run a validation suite.
Generated output is ignored by Git and can always be regenerated.

## Separation between shared logic and environment

```text
src/feeding/pickup/
  interfaces.py                Observation, calibration, I/O and FK contracts
  geometry.py                  Pixel undistortion and ray-plane reconstruction
  sensing.py                   Shared observe -> keypoints -> reconstruct pipeline
  perception.py                RGB-only blue top-face detection and image keypoints
  optimizer.py                 Handwritten position/alignment costs and constraints
  controller.py                Shared pickup stages and bounded incremental execution
  adapters/
    mujoco_model.py            Model-only FK with isolated data, takes only joint angles
    mujoco_sim.py              Scene construction, physics, RGB capture, simulated I/O
    sim_keypoints.py           Simulation-only test perception and ground-truth scoring
    sim_visualization.py       Simulation-only rays and point overlays
    sim_verification.py        Lift height and bilateral finger support measurement
scripts/pickup_geometry_demo.py  Composition, evaluation, artifacts, optional viewer
config/pickup_sim.json           Scene and geometry assumptions
sim/vendor/robotstudio_so101/    Unmodified upstream robot assets and license
```

`geometry.py` and `sensing.py` do not import MuJoCo or access object poses. The
keypoint interface accepts an observation and returns only three pixels. The
default `ColorKeypoints` reads only `observation.rgb`. It has no simulator, robot,
calibration, dimensions, or object-pose input. The optional `ProjectedKeypoints`
mode remains a debugging reference and is never a fallback for failed detection.
Simulator object state is used only for projected test pixels, outcome verification,
and evaluation scoring; image-derived motion targets never use it.

For hardware, implement `RobotIO` with synchronized wrist RGB and measured joint
state, measured `CameraCalibration`, joint reads, bounded commands, waiting, and a
stop path. Supply collision queries through the `Kinematics` contract and a pickup
verification callback appropriate to the available hardware sensors. Supply a
perception implementation of `KeypointSource`, and call the same `observe_target`.
Model-based FK can stay: `MujocoKinematics` uses MuJoCo only as a kinematics library,
with its own robot-only model/data and no physics stepping. Alternatively replace
it with another implementation of the `Kinematics` protocol. No hardware adapter
is implemented or activated in this milestone.

## RGB perception and camera selection

`pickup_demo.py` and `evaluate_pickup.py` now default to `--perception color` and
`--object block`. The existing geometry demo intentionally stays in projected mode.
A blue HSV mask groups the object, including shadowed pixels. Bright top-surface
pixels exclude darker sides. The detector fits a quadrilateral (or a rectangle
for small extra contour vertices), and uses a planar homography for endpoint and
grasp pixels. Missing, ambiguous, clipped, or badly shaped observations fail
explicitly. The color thresholds are a small baseline for a brightly lit blue
block, not general object recognition. Shadows, partial occlusion, and bright side
faces can still bias or invalidate a detection. Molmo is not integrated yet.

For `--camera wrist`, reconstruction uses measured q and the fixed camera mount.
For `--camera external`, it uses `CameraCalibration.T_base_camera`; wrist FK is
not used to locate that camera. The simulated external camera is fixed at
[0.30, -0.38, 0.45] m, pointed at [0.23, 0, 0.02] m. Both modes retain the known
surface-plane assumption and produce the same target type for the same optimizer
and controller. A real fixed camera needs measured intrinsics/distortion and a
camera-to-base transform; a real wrist camera needs the measured mount transform.
No real-camera I/O or hardware motion is enabled here.

Each demo saves raw and annotated stage observations in `<output>/camera/`.
For reproducible separate evaluations:

```bash
.venv/bin/python scripts/evaluate_pickup.py --output outputs/rgb_wrist/evaluation.json
.venv/bin/python scripts/evaluate_pickup.py --camera external --output outputs/rgb_external/evaluation.json
```

The seed and placement domain match the previous evaluation, but the object is
now the blue block. This is not a direct success-rate comparison to the earlier
breadstick test. Results and failures are recorded without filtering placements.
Seed-7 RGB evaluation: **17/20 wrist-camera pickups** and **18/20 external-camera
pickups**, with all 20 placements kinematically reachable in each evaluation.
Failures were explicit shape/visibility rejections (wrist: one in OBSERVE and two
in ALIGN/APPROACH; external: two in ALIGN/APPROACH). The nominal image-driven
pickups succeeded with both cameras and held the block about 80 mm above its
starting height. All 30 tests pass. Tests also compare the image-derived grasp
point against truth for scoring only (maximum allowed error 5 mm), exercise RGB
perspective/shadow handling without any state fields, and ensure fixed-camera
geometry does not call wrist FK.

## Pickup behavior and results

`optimizer.py` uses SciPy SLSQP over five arm joints. Its written costs penalize
position error (5 mm scale), approach direction error (0.15 scale), closing-axis
alignment along the breadstick (0.10 scale), and joint changes (0.02 weight).
The closing axis should be perpendicular to the breadstick. Actual joint/actuator
limits and a 1 mm model clearance constrain the solution. A successful solver exit
alone is insufficient: position must be within 3 mm, closing-axis dot error within
0.15, and clearance feasible. Approach tolerance relaxes while high above the
object because the arm cannot always point vertically there.

The controller opens the jaw if necessary, observes, moves to a pregrasp 120 mm
above contact, observes again, and approaches in 10 mm waypoints. It reobserves at
80 mm above contact with RGB perception (40 mm with projected pixels), then
completes the remaining descent without depending on visibility near the fingers.
Closing is a bounded stage command for two seconds. Lift uses 10 mm waypoints to
80 mm above contact. Ten verification samples span a 0.5-second hold; each must
show at least 40 mm object rise and contacts with **both fingers**. Ground truth
is used only by the test pixel source and this outcome verifier.

Joint moves now use synchronized quintic trajectories at 50 Hz, with nominal
velocity limited to 0.5 rad/s and acceleration to 1.5 rad/s². Closing holds the
arm command fixed while advancing the jaw. The viewer does not fast-forward
after slow rendering or optimization. Each short joint move
is checked at its beginning, midpoint, and end against robot/table and self
collision geometry. This sampling is not a general continuous-motion guarantee.
The collision model contains the robot and known table, not clutter or an object
pose estimated from ground truth. The physical-pickup test also checks that the
executed trajectory has no unintended table, robot, or non-finger object contact.
Infeasible optimization, invalid perception, collisions, and motion timeouts
produce a clear FAILED result and call the stop path. There are no automatic
retries. Verification is a task outcome, not a startup validation suite.

The breadstick finger contact height is **12 mm above the table**. The blue-block
preset is 55 x 25 x 25 mm and uses **16 mm** contact height and **25 mm** observed
surface height. The previous
9 mm setting left too little clearance under loaded servo tracking error. The
upstream robot gains and contact/friction parameters remain unchanged; no object
attachment, teleportation, or gravity compensation is used.

Run `pickup_demo.py --record` for `outputs/pickup/pickup.mp4` and `report.json`.
Run `evaluate_pickup.py` for `outputs/pickup/evaluation.json`. The default evaluation
uses seed 7 and 20 placements sampled uniformly from x = [0.21, 0.25] m,
y = [-0.025, 0.025] m and yaw = [-0.65, 0.65] rad. It separately checks idealized
pregrasp/contact reachability for scoring, without passing those plans to the
controller, and reports every trial without filtering failures.

Historical projected-keypoint breadstick result: **19/20 successful physical pickups**, with all 20 placements
passing the separate idealized pregrasp/contact reachability evaluation. One trial stopped in
OBSERVE because a breadstick keypoint was occluded. The default placement rose
about 80 mm and remained in contact with both fingers throughout the hold. This
is a narrow, clean-workspace evaluation with projected keypoints, fixed object
dimensions, and ideal simulated calibration. It does not establish hardware or
Molmo performance. Initial visibility remains required; no search motion is added.

## Frames and model conventions

All geometry uses metres; all six joint readings use radians in this order:
`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`.
The first five joints position/orient the arm; the last joint operates the jaw.
There are not six independent arm pose degrees of freedom. Limits are read from
the actual model, including its calibrated elbow convention. Motor degrees,
normalized gripper commands, signs, and offsets must be converted by a hardware
adapter rather than passed through unchanged.

`T_A_B` maps B coordinates into A. Base is the upstream robot base frame, matching
world in this scene. The upstream `gripperframe` site defines the nominal grasp
frame at `[0.012, -0.000218, -0.098127]` m in the fixed gripper body, with quaternion
`[1, 0, 1, 0]` (MuJoCo normalizes it). This is a nominal rigid frame, not a claim
that the rotating jaw's contact center is fixed for every jaw opening. Physical
contact geometry has been exercised with the rigid-box pickup tests; hardware
finger geometry still needs measurement.

The native `wrist_cam` mount and 61-degree vertical field of view define simulation
calibration. MuJoCo's camera axes are converted into OpenCV axes (+x right, +y down,
+z forward); `T_gripper_camera` is fixed. Pixels use a top-left origin. The shared
module supports OpenCV Brown-Conrady distortion; the simulated camera has zero
distortion. External mode uses a separate fixed camera with a 45-degree field of
view. No learned depth is used.

The table surface is z = -0.0024 m, so its upward plane is `z + 0.0024 = 0`.
Base origin and table surface are deliberately distinct. The breadstick is a rigid
120 x 18 x 18 mm box, mass 25 g, initially flat. Endpoint pixels correspond to
points 10% inward from each end on the visible top surface. The observation-plane
height is 18 mm; nominal finger contact height is separately configured at 12 mm.
Gripper closing is a stage command; the optimizer does not simulate contact. The
breadstick has a free joint and normal contacts; it is neither
attached to the gripper nor teleported during the demo.

The arm is initialized directly at a configured, collision-free observation pose
with an open jaw and held by the upstream position actuators while physics settles
for one second. This does not validate a motion from a hardware home pose.

## Actual validation

Tested with Python 3.12.14, MuJoCo 3.8.1, NumPy 2.2.6 and EGL rendering:

- Default-scene maximum reconstruction error: **0.1122 mm**, tolerance 0.5 mm.
- Only the breadstick/table contacts are present after settling.
- Physics contact compliance lowers the box surface by about 0.108 mm relative to
  the assumed 18 mm surface height; this accounts for the nominal residual.
- Surface-height assumption -2 mm / +2 mm: maximum errors **1.970 / 2.194 mm**.
- Camera mount translation +2 mm in grasp-frame x: **1.566 mm** maximum error.
- Shoulder-lift reading +1 degree: **2.538 mm** maximum error.

These are geometry probes on this scene, not grasp success rates or a robustness
study. Tests cover independently constructed transforms, nonzero table offset,
distortion, invalid pixels, parallel/behind-camera rays, workspace rejection,
degenerate points, grasp-pixel reconstruction, independent FK/camera consistency,
settled geometry/contact checks, joint limits, and bounded command handling.
Runtime guards reject invalid observations, unsafe commands, infeasible solver
results, collision paths, motion timeouts, and failed pickup verification. Calibration/configuration assumptions are checked in tests;
FK and visualization do not repeat those checks. All **30 tests pass**. Pickup
tests additionally cover physical lift/support, release and fall,
unreachable/table-colliding targets, and failure before motion on invalid perception.

## Inventory and asset provenance

The workspace already provided MuJoCo, NumPy, OpenCV, SciPy, pytest, script
bootstrapping, and an existing LeRobot checkout. Existing feeding scripts operate
physical hardware, and were left separate. The retained XLeRobot MuJoCo model uses
SO-ARM100 classes in a mobile dual-arm scene. Its `SO101Robot.py` also contains a
simplified two-link IK routine that scales unreachable goals; it was not reused
for this baseline's model-based geometry.

The selected SO-101 assets come from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/3abca2e302625cec9429c49806121ea2855cef81/robotstudio_so101),
commit `3abca2e302625cec9429c49806121ea2855cef81`. The upstream README describes
derivation from The Robot Studio SO-101 model. Its **Apache-2.0** license is
preserved in `vendor/robotstudio_so101/LICENSE`; source and commit are recorded in
`PROVENANCE.json`. Upstream model files are unchanged; scene additions are made
in `mujoco_sim.py`. The upstream preview PNG was omitted. These assets were loaded,
their joints inspected, and their rendering/FK exercised locally.

## Motion smoothing validation

The original position steps produced accumulated reverse travel of 78.32 mm
during the nominal external-camera block descent and 35.16 mm during lift.
With synchronized quintic timing, the measured values were 0.052 mm and
0.017 mm respectively, with successful physical pickup. All 30 tests pass,
including a trajectory regression that limits reverse travel to 1 mm and arm
command jumps to 0.011 rad. Traces are in `outputs/motion_diagnosis/`. The seeded
RGB success counts above were recorded before this motion-timing change.

## Live display performance

Two full camera renders took about 435 ms per pair on this machine. Synchronous
camera panels and detailed overview synchronization slowed a roughly 15-second
simulation to 98 seconds of wall time. The live viewer now mirrors snapshots
into an independent model/data copy and synchronizes it on a display thread.
Only the overview meshes are simplified; collision geometry, physics, and the
controller camera model remain untouched. Camera previews render in a separate
process at available graphics speed and may lag the motion. Control observations
remain fresh, full-resolution renders taken at the controller observation stages.
The measured revised pickup succeeded in 17.05 wall seconds for 14.90 simulation
seconds. Timing is saved in `outputs/motion_diagnosis/display_speed.json`.
