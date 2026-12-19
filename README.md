# Robot-assisted feeding with two low-cost arms

**Two low-cost SO-101 arms work together to feed: one grips the bowl's wheel and tilts the bowl so the last beans
pool, the other scoops them out with a 3D-printed spoon.** No learned end-to-end policy: every motion is a
constraint program (ReKep) over camera keypoints, solved and executed with classical control, with simulation used to
design the spoon, the motions and the pooling strategy before they touch the robot.

<p align="center">
  <img src="docs/media/real_scoop_ride.gif" width="720" alt="Real robot: wrist camera, RealSense view and spoon-tip path during a scoop"><br>
  <sub><b>Real robot (run 231438, 3.5x speed).</b> Wrist camera on the spoon (left), RealSense scene view (top
  right), spoon-tip path (bottom right). The bowl arm has gripped and tilted the bowl; the spoon aims at the bean pile
  with the wrist camera, drags through it, then keeps pushing forward and rides up the wall and out over the rim.</sub>
</p>

| | |
|---|---|
| **Hardware** | 2 x SO-101 (5-DoF + gripper) · Intel RealSense · ZED stereo · wrist camera on the spoon · printed PETG spoon |
| **Perception** | Molmo pointing · SAM segmentation · two-camera triangulation (RealSense 3D + ZED pixels) · AprilTags |
| **Planning** | ReKep keypoint-constraint programs (SLSQP) · MuJoCo simulation · Bayesian optimisation of motions and spoon shape |
| **Control** | Joint-space servoing with live joint-load contact sensing, torque caps, wrist-camera visual servoing |
| **Scale** | ~40 commits · ~500 tracked files · ~6 weeks |

---

## Progression

### 1. A scooping simulator and an optimised scoop

A MuJoCo scene of the arm, a spoon, a bowl and ~1000 capsule beans, with spoon IK, a scoop planner and a trial runner,
run as batch sweeps on the lab server. Bayesian optimisation over the scoop (entry angle, insert depth, sweep, pitch
timing) and a placement sweep set the hardware layout.

| Sim scene | Scoop frames | BO convergence |
|---|---|---|
| <img src="docs/media/scoop_sim_scene.jpg" width="280"> | <img src="docs/media/scoop_sim_frames.jpg" width="280"> | <img src="docs/media/bo_convergence.png" width="280"> |

- **BO scoop: 5.4 g vs 1.3 g** for the hand-set scoop. The robust preset (`bo_top2`) gives **6.5 ± 1.2 g over 24
  trials**, near the dish's level-full ~8 g.
- A straight spoon can't be held level near the table (shoulder limit), so the spoon got a 20° neck bend.
- Bowl placement: ~0.40 m from the base, directly on the table; a 5 cm platform halves the feasible scoops.

<p align="center"><img src="docs/media/sim_bowl_emptying.gif" width="480"><br>
<sub><b>Sim:</b> repeated scoops emptying a full bowl (3x speed).</sub></p>

### 2. Designing and printing the spoon

A parametric spoon generator (`scripts/make_spoon_stl.py`) that slides over the gripper's fixed jaw as a sleeve. v1
cracked at the neck–dish joint; v2 added a keel and was printed on its side in PETG. A GPU physics BO then searched the
shape itself (drop, bend, neck length).

| Shape variants | Sleeve over the fixed jaw | Side-mount drop/bend/neck |
|---|---|---|
| <img src="docs/media/spoon_variants.jpg" width="280"> | <img src="docs/media/spoon_sleeve_concept.jpg" width="280"> | <img src="docs/media/spoon_side_drop.jpg" width="280"> |

- **Best shape (sim, bowl at 0.30 m): drop 47.5 mm, bend 37.5°, neck 31 mm: ~16 g per full scoop at real planner
  margins, ~2x the v2 spoon**, and robust to ±5 mm / ±5°.

### 3. The last layer of beans

A full bowl is easy; the last single layer is not. In sim, the normal insert-drag-lift scoop gets **0 g** from a single
layer. We tried:

| Approach | Result (sim) |
|---|---|
| Floor-following scrape with a 20 % torque cap | ~0.9 g / scoop at ~10 N worst case (stiff arm: 50 N+) |
| Wrist-camera depth as a touch-off trigger | ±3 mm, 85–95 % of the time; prevents over-insertion |
| TRANSIC-style learned residual on the scrape | +0.5 g / scoop, almost all of it a fixed 4–5° steeper entry |
| **Second arm tilts the bowl** (10° diagonal) | **37–38 % of the last layer removed in 10 scoops** vs 8–22 % flat |

| Tilt 30°: beans pool but the spoon can't reach | Tilt 20° sideways: best scoop | Floor scrape with torque cap |
|---|---|---|
| <img src="docs/media/bimanual_tilt30.jpg" width="280"> | <img src="docs/media/bimanual_tilt20_side.jpg" width="280"> | <img src="docs/media/floor_scrape.jpg" width="280"> |

That made the project **bimanual**: the bowl arm's job is to pool the beans where the spoon can get them.

### 4. Two cameras, calibrated against ground truth

Both arms and cameras moved to the lab server. The RealSense and the ZED were calibrated together into the bowl arm's
frame: RealSense for 3D, ZED for pixels, triangulated where both see a point (**4.5 mm held-out error; the two cameras
agree to ~2 mm median over the table**). A checkerboard settled the depth scale: raw RealSense reads ~10 % long and
ZED ~2 % short, fixed by calibration rather than by tuning constants.

### 5. Gripping and tilting the bowl

The bowl sits on a wheel; the bowl arm grips the wheel from the side and tilts the bowl "in place" (ReKep plan,
rendered and checked before every run). First full end-to-end run: grab, tilt to 45°, lower, scoop, release.

<p align="center"><img src="docs/media/rekep_side_grip_plan.gif" width="560"><br>
<sub><b>ReKep side-grip plan</b>, rendered and checked before the arm moves. The real grip and tilt are in section 6.</sub></p>

**Few-bean simulator.** A controller that traces the inside of the bowl in contact, with wrist-camera sideways aim, a
slide test with hops, a ladle-and-tuck exit, and re-pooling between scoops. Validated with the camera estimate off by
up to 2 cm / 5° / 15° / 8 mm:

| Beans left | Cleared |
|---|---|
| 1 bean | 75 % first scoop, **92 % within 3** |
| 2–3 beans | ~82 % within 4 scoops |
| 5 / 10 / 20 beans | 86 % / 76 % / 69 % |

**Radial-line pooling.** Tilting the low side ±90° from the spoon's radial line, pooling high then lowering, puts
**99–100 % of 3–20 beans into one 4 cm corridor**, so one outward drag can collect them.

| Few-bean clearing (sim, 2x) | Radial-line pooling (sim) | Pool lines over 20 beans |
|---|---|---|
| <img src="docs/media/few_beans_sim.gif" width="280"> | <img src="docs/media/radial_pool_sim.gif" width="280"> | <img src="docs/media/radial_lines.png" width="280"> |

### 6. Full bimanual runs on the robot

Everything together on the real arms, one command per run:

1. Locate the bowl and wheel (two cameras), plan the side grip in ReKep, grip (jaw closure confirms both sides of the
   wheel).
2. Tilt to 45° to pool the beans, then lower to ~8–12°.
3. Place the bowl for the spoon (camera closed-loop ReKep place, or a plain pan).
4. Find the pile with SAM, aim the spoon with the wrist camera, land in contact, drag through the pile.
5. Exit: tuck and lift, or (newest) keep pushing and ride up the wall and out.
6. Lower and release the bowl.

**The bowl arm's half: grip, tilt, pool.**

<p align="center"><img src="docs/media/bowl_tilt_real.jpg" width="860"></p>

**The spoon arm's half: one scoop, start to finish** (run 231438, wrist camera on the spoon):

<p align="center"><img src="docs/media/scoop_strip.jpg" width="860"></p>

| Wrist-camera aim (SAM pile mask) | Spoon-tip trajectory |
|---|---|
| <img src="docs/media/run14_aim.jpg" width="420"> | <img src="docs/media/run14_traj.png" width="420"> |

**Sample runs** (full record with videos and trajectories in [docs/sample_runs.md](docs/sample_runs.md)):

| Run | What was new | Result |
|---|---|---|
| 222840 | First full strip run: pool 45 → 12, wrist aim, straight drag | Drag 63 mm to the rim |
| 172958 | ReKep bowl place, camera closed-loop (6 → 2 mm off the target) | **~6 beans on the spoon** |
| 222500 | Turned placement + measured-Jacobian wrist-aim fallback | **~6 beans from a pile of ~25** |
| 231438 | Taught grasp, 30° pan, **ride up the wall** instead of backing out | Drag 113 mm (was 24–31), lip 61 mm over the rim |
| 232111 | Repeat, recorded at the rig | Drag 95 mm, lip 44 mm over the rim |

---

## Aside: where it started

Before the bowl scooping, the project began with single-arm pick-up and feeding.

**Pick-up with a single arm.** Simulated and physical SO-101 pick-up: automated hand-eye calibration of an external camera, Molmo points at the object,
depth lifts them to 3D, and the grasp is solved as a ReKep program (keypoint constraints rather than a scripted path).
Ended in a demo-ready ReKep pick-up.

| Real grasp from the external camera | Geometry in sim | Wrist keypoints |
|---|---|---|
| <img src="docs/media/pickup_real.jpg" width="280"> | <img src="docs/media/pickup_sim.jpg" width="280"> | <img src="docs/media/pickup_keypoints.jpg" width="280"> |

**Feeding with ReKep.** Face tracking and closed-loop feeding to the mouth, with SAM segmentation. This is where the project pivoted to
**scooping**: dried kidney beans first (countable, forgiving), then LEGO, then real food.
