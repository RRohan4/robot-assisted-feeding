# Control notes: how feeding is formulated

How the SO-101 gets a breadstick from the table to a moving mouth, why each part of the formulation is the way
it is, and what went wrong on the way there. Code: `main.py` (loop), `constraint_generation.py` (the ReKep
program), `subgoal_solver.py` / `path_solver.py` (optimizers), `utils.py` (`food_clearance`, `smooth_hinge`),
`environment.py` (motor-level following). Numbers are from `configs/config.yaml`.

## 1. Requirements

What the formulation has to deliver, in roughly the order they came up:

| Requirement | Where it lands |
|---|---|
| Grasp near one end so the long part sticks out, and feed that part | grasp keypoint 4 (inset from end 1); free end 2 is what is fed |
| Food level and pointing into the mouth | sub-goal constraints c2 (aim within 30°), c3 (level within 25°) |
| No part of the food closer than ~4 cm to the face, and as a heavy cost, not a separate rule | c4 (and the matching path constraint), 4.5 cm, weighted 10x |
| Never come in low and rise ("in then up") | two stages: line up 12 cm out, then straight in along a corridor |
| Fast; lock once right, re-align only if it goes wrong | background re-planning, 50 Hz following, lock / unlock hysteresis |
| Face only needed at the end; wait for it indefinitely; survive occlusion | `_wait_for_face`, face-lost hold / freeze |
| After feeding: hold 5 s, open, fold | `hold_at_mouth`, then `open_gripper`, `fold_to_rest` |
| Safety: never drop the arm, rise rather than fall, stop on q | torque never released away from rest, collision checks, q/Esc |

The 5-DoF arm makes some of these conflict. With the food grasped top-down it lies across the jaws, and a
horizontal claw always points radially from the base, so *level food* ends up pointing perpendicular to the
radial direction. Level and aimed is only reachable for some face positions (a sweep over 15 face poses:
10°/20° level/aim limits reached 2, 25°/30° reached 7, 35°/35° reached 12). So the constraints are **best
effort**: the optimizer trades them off by weight instead of failing.

## 2. Keypoints

ReKep describes a task with keypoints and constraint functions over them.

| # | Point | Moves with |
|---|---|---|
| 0 | object centre (top) | gripper once grasped |
| 1, 2 | object ends (1 nearer the base, 2 is fed) | gripper |
| 3 | table under the centre | fixed (the lift is measured from it) |
| 4, 5 | grip points, 1.5 cm in from each end | gripper |
| 6 | mouth (centre of the lips on the fitted face mesh) | face tracker |
| 7 | feed point, 5.5 cm out from the mouth | face tracker |
| 8 | line-up point, 12 cm out from the mouth | face tracker |

"Out" is the face normal **made horizontal**, so the food comes in level whatever the head tilt (and the noise
in the estimated tilt).

## 3. The ReKep program (stages and constraints)

Each constraint returns a number that is ≤ 0 when satisfied.

1. **Grasp**: end effector at keypoint 4.
2. **Lift**: centre 6 cm above its table point; path: keep grasping.
3. **Line up** (tracked):
   - c1 free end within 1.5 cm of the line-up point (8)
   - c2 aim: `cos(30°) − unit(2−4)·unit(6−7)`
   - c3 level: `|stick_z|/|stick| − sin(25°)`
   - c4 clearance: `10·(4.5 cm − food_clearance)`
   - path: keep grasping; clearance (same as c4)
4. **Approach** (tracked): c1 with the feed point (7) instead, within 1 cm; c2–c4 as in stage 3
   - path: keep grasping; clearance; **corridor**: free end within 1.5 cm of the line 8 → 6

The corridor is what makes "line up, then straight in" a constraint the optimizer sees, instead of a rule on
top of it.

## 4. The optimization problems

**Sub-goal** (where to be at the end of the stage). Decision variables: the 5 joint angles (ReKep optimizes a
6-DoF pose plus an IK cost; most 6-DoF poses are unreachable on 5 joints, so we optimize joints directly).

```
cost = 200 · Σ hinge(subgoal constraints) + 200 · Σ hinge(path constraints at the goal)
     + 0.8 · collision + 1.0 · stay near the current gripper pose + 0.2 · stay near the halfway pose
```

**Path** (how to get there). Decision variables: 1–4 interior control points in joint space between the
current joints and the sub-goal; the path is sampled densely between them.

```
cost = 0.5 · collision + 4.0 · joint-space length + 200 · Σ hinge(path constraints at every sample)
```

Held keypoints move with the gripper in both, so "food clearance along the path" is evaluated with the food
where it would be at each sample.

**Solvers** (as ReKep): `dual_annealing` (global, ~1 s) when there is no previous solution; SLSQP (local,
milliseconds) warm-started from the previous solution otherwise. SLSQP gets its gradients by finite
differences: it nudges each variable by ~1e-8 and looks at how the cost changes. That is why smoothness
(section 6) matters.

**Line-up as a back-off.** The arm can hold the food 12 cm out in several joint configurations, and from some
of them sliding in to 5.5 cm runs a joint into its limit (it stuck 6 cm short). So the line-up is solved by
first solving the *feed* pose, then backing off from it: both are the same configuration, and going in is the
reverse of the back-off. Same idea as the grasp, which plans the grasp and backs off 10 cm above it.

## 5. The closed loop

```
background thread (TrackedSolver), as fast as it can:
    snapshot (keypoints, joints) -> sub-goal solve (warm) -> path solve (SLSQP from the straight line)
    -> publish (goal, path)

control loop, every 20 ms:
    read joints and face; update keypoints 6-8
    face lost? -> hold (or keep the target if close and only briefly lost)
    locked? -> hold; unlock if a constraint is off by > 0.02; done after 5 s
    all constraints met (3 mm), or reached the goal with everything within 0.02? -> lock
        (stage 3: on to stage 4 instead)
    new path? -> join it at the point nearest where the arm is headed
    advance along the path at up to 1 rad/s, never more than 4° ahead of the measured joints
    collision check only, then command
```

Design decisions:

- **Re-plan in the background, follow in the foreground.** The control rate never depends on solve time;
  solve time only sets how quickly the arm reacts to the face moving.
- **One definition of "good".** Every constraint, including clearance and the corridor, lives in the
  optimizer as a cost. The follower doesn't second-guess the path; it only checks collisions, which are the
  one thing that must never be traded off.
- **Lock with hysteresis.** Lock when the constraints hold (or the best reachable pose is reached), unlock only
  when they are off by more than `unlock_slack`. Otherwise face jitter keeps the arm moving forever.
- **Line up, then approach as separate stages.** Coming straight in is only possible from in front.

## 6. Smoothness: what the optimizer needs, and the clearance cost

Finite-difference gradients break in three ways:

- a **jump** in the cost gives a huge fake slope (jump ÷ 1e-8)
- a **flat region** gives zero slope, so no direction to move in
- a **kink** (slope changes instantly) makes it zig-zag and stop early

The first clearance cost had all three:

```
near  = food points within 8 cm sideways of the mouth line   <- jump when a point crosses 8 cm
clear = min over near points of "distance in front"           <- kink when the nearest point changes
no point near -> -1                                           <- flat, with a cliff at its edge
cost  = 200 · max(c, 0)                                       <- kink at the boundary
```

It also counted points *behind* the face plane (the 8 cm cylinder is infinite both ways), the likely source
of a −3.5 cm reading with the food 11 cm away.

The smooth version (`utils.food_clearance`), against the person's actual face (section 6a):

- **Head as a convex shape**: the convex hull of the fitted face mesh (plus the jaw line extruded 10 cm down
  for the neck), as planes. Outside a convex shape the signed distance is about the largest of the distances
  to its planes; inside it is negative. It never over-estimates (conservative), and the max is taken as a
  **soft-max** (1 mm temperature) so it stays smooth. A first version used a fixed capsule centred on the
  lips; it ignored the nose and chin (which stick out ~2 cm further) and didn't tilt or turn with the head.
- **Food as a segment**: 10 points from end 1 to end 2, so the nearest point slides along the food.
- **Soft-min** over those points, `m − τ·log Σ exp(−(dᵢ − m)/τ)` with τ = 3 mm. Smooth, and at most
  τ·ln 10 ≈ 7 mm below the true minimum (conservative).
- **Softplus hinge** for every constraint penalty (`utils.smooth_hinge`), `s·log(1 + exp(c/s))`, s = 1 mm.
  The slope ramps from 0 to 1 over a few mm instead of jumping.

## 6a. The face model: mesh fitted to depth, One Euro filtered

**Fit.** MediaPipe gives 478 landmarks per frame: pixels plus its own *relative* depth per landmark (same
scale as pixels). Put at the face's depth, that is a 3D face shape, but its scale and depth are only
approximate. The RealSense gives metric depth at each landmark, but noisily, with holes at the edges, and wrong
wherever the food is in front of the face. So the mesh is fitted to the depth: one scale, rotation and
translation (Umeyama least squares) from the mesh to the depth points of landmarks away from the lips,
refitted three times dropping landmarks more than 1.5 cm off. Depth sets scale and position from hundreds of
points; the mesh fills in what the camera can't see. The mouth (keypoint 6) is the centre of the fitted lips;
the face normal comes from the fitted eyes, chin and nose.

**Filter.** A **One Euro filter** on the face pose (mouth position and face rotation, the rotation filtered as
a rotation, not component-wise). It is a low-pass whose cutoff rises with speed: about 1 Hz when the face is
still (jitter suppressed, so the arm settles and locks), opening up by 20 Hz per m/s (and 2 Hz per rad/s) when
it moves, so it follows with little lag. Filtering the pose rather than each landmark keeps the face rigid.
The face's *shape* (mesh in its own frame) is averaged separately and slowly, then placed at the filtered
pose. Before this it was a fixed exponential average, which always traded jitter against lag.

**Where it plugs in.** Constraint programs only see keypoints, so the shape is kept in the face frame
(origin at keypoint 6, x along 6 → 7, z up) and `food_clearance(keypoints)` reads it there: the program stays
ReKep-style, and the shape moves with keypoints 6 and 7. Dry runs, and the time before the first fit, use a
generic head (half-ellipsoid with a nose).

## 7. Motor level

The shoulder and elbow run P = 32, I = 0, D = 32 (I = 1 removed sag but made them jitter). Consequences:

- **Gravity sag** of about 1.5° at rest. A "settled" test of 0.5° never passed and sat out a 3 s timeout
  after every move; a move now ends once the arm stops within 3°.
- **Lag while moving**, proportional to speed. The safety stop trips if a command is more than 0.1 rad (5.7°)
  from the measured position. `execute_path` slows its clock when a joint lags (full speed under 2°, paused
  at 4.5°); the feeding follower never commands more than 4° ahead of the measured joints.

## 8. What went wrong, and what it taught

| Symptom | Cause in the formulation | Fix |
|---|---|---|
| Stuck 6 cm short of the mouth | line-up solved independently, in a configuration that can't slide in | line-up = back-off from the feed pose |
| Crawled toward the face | solve, then move 0.1 s, serially: the arm moved ~10% of the time | solver in a background thread |
| Froze near the face | follower had its own hard checks ("no closer than now", "no further out of the corridor than now") that disagreed with the optimizer's soft costs; a refused step ran a slow global path search inside the loop | ReKep's path solve in the background; follower checks collisions only |
| "No worse than now" trapped the arm | a straight joint-space line is curved in space, so good moves often get briefly worse; and the constraints moved whenever the face estimate jumped | gone with the hard checks |
| Clearance read −3.5 cm with the food far away | discontinuous, two-sided clearance cylinder | convex face hull, soft-max/soft-min, softplus |
| Clearance measured from the lips only | fixed capsule head: nose and chin stick out ~2 cm further | fitted face mesh |
| Grasp solve 0.2 mm short with `ftol` 1e-4 | the hinge's kink at the boundary: SLSQP stops early there | `ftol` 1e-6 for pickup; smooth hinge |
| Elbow tripped the 5.7° tracking stop | P-only lag plus a large step per slow loop tick | commands capped at 4° ahead of measured |
| 3 s pause after every move | settle test tighter than P-only sag | settle = stopped within 3° |

The general lesson: **state every requirement once, as a cost in one optimization**, and keep the real-time
layer simple and bounded-time. Each hard rule added outside the optimizer (the retreat rule, the per-step
checks) produced a new way to get stuck.

## 9. Open questions

- Only the face (and an extruded neck) is modelled; shoulders and body are not. The hull also fills the
  space under the nose, which is conservative.
- The aim term is a sub-goal constraint only, so mid-path the food can swing (clearance still covers the
  whole food). Adding it as a path constraint would keep it pointed at the person the whole way.
- ReKep warm-starts the path from the previous path; this starts from the straight line (the number of
  control points changes with distance).
- The face estimate is noisy, and every jump moves the target. Freezing it during the final approach unless
  the face really moves (e.g. > 2 cm) would add hysteresis on the input side too.
- A stage-1 grasp failure (`grasp_axis_error` ~0.5 on a block ~73° from radial) is unexplained; wrist roll
  range (±160°) is not the cause.
- The depth scale against the calibration moved between 0.973 and 1.006 across recalibrations; set
  `depth_scale_correction` from each calibration's depth check.
