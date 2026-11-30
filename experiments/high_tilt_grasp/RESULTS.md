# High tilt with the wrist roll: which grasp, which bowl placement (Nov 28 2026, planning sim only)

**Question (Rohan):** with the wheel pinched so it spins in the jaws, the wrist can roll as the arm raises. Can the
bowl go well past 30° that way, with no shake? Which grasp orientation should we use?

**Method:** forward kinematics in joint space only (no IK), using the unchanged ReKep solvers and the `wheel_tilt`
program. Nothing touched the robot. The bowl placements are synthetic: the live `/tmp/wheel_arm.json` rotated and
shifted on the table. The arm uses the calibrated joint ranges shrunk by a 3° margin.

1. `sweep.py`: the current grasp picker (approach preferred from above) plus a warm tilt ladder. It is too pessimistic,
   because it follows one branch only. At the current facing that branch's grasp already has the wrist flex and
   wrist roll about 3° from their limits, and it stalls at about 17°.
2. `sweep2.py`: enumerates every arm configuration per 2.5° rung and keeps 1 cm of pinch-line slack at every rung.
   **Too optimistic, discarded.** The slack let the axle twist about 6° in the jaws at every rung, which the real
   pinch cannot do.
3. `sweep3.py` (**the one to use**):
   - Grasps are enumerated with the pinch line within 10° of the axle (the real grasp acceptance).
   - Then, per grasp, the line is re-tracked onto the actual closing axis. The exact stage-2 program runs per rung,
     seeded from the previous rung plus random seeds, and the longest chain is kept.
   - Grid: 24 facings × 3×3 bowl shifts (±4 cm). Table: `summarize3.py outputs/high_tilt_grasp/s3.jsonl`.
4. `verify.py`: the exact robot pipeline from a chosen grasp:
   - the grasp sub-goal with the axle error check
   - the ReKep hover and vertical descent
   - `wheel_tilt.tilt_step` (the closed-loop `ctilt` step: sub-goal SLSQP, dual annealing on failure, then
     PathSolver) in 2.5° steps.

## Result

**The tilt reaches 85° in the exact pipeline, with 0 mm foot drift and every joint at least 14° from its limits,
from one specific grasp and wheel facing.**

| `verify.py` run | wheel facing (`place_guide` / `wheel_tilt` convention) | bowl shift | grasp approach from down | reached |
|---|---|---|---|---|
| a | 90 / 100 | 0 (where it is now) | 25° | **85°** |
| b | 92 / 102 | +4 cm y | 22° | 85° |
| e | 88 / 98 | +4 cm x | 35° | 85° |
| c | 74 / 84 | −4 cm y | 68° (side) | 85°, but joints at the 3° margin from 15° to 45° |
| d | mirror band, −126 / −116 | +4 cm x | 26° | 85° |
| current bowl (`wheel_arm.json`) | 78 / 89 | 0 | any | 10–20° |

**Facing tolerance with grasp a's joints** (same bowl position): `place_guide` facing 81, 86, 90 → 85°. At 94 or
more the grasp cannot get the jaws within 10° of the axle, so the grasp fails. **Aim for 86 ± 4.** The bowl is at 78
now: **turn it about 8° counterclockwise, seen from above**, and keep the centre where it is.

```bash
python scripts/scratch_wheel/place_guide.py --bowl <current centre> --facing 86
```

**The grasp (run a), model joints in degrees:**
- grasp `[59.1, 17.5, -26.0, 68.6, -73.1]`, hover `[59.4, 23.6, -49.2, 85.5, -72.8]`
- the jaws close along the axle, with sign +1
- the approach is 25° off vertical: nearly from above, tipped toward the arm-plane side
- the wrist roll starts at −73°

**What the tilt does (run a):**

| tilt | 15° | 30° | 45° | 60° | 75° | 85° |
|---|---|---|---|---|---|---|
| wrist roll | −64° | −50° | −35° | −18° | −3° | +7° |
| wrist flex | −11° | −41° | −50° | −51° | −47° | −42° |
| wheel turned in the jaws | 44° | 62° | 72° | 79° | 86° | 90° |
| pinch height (mm) | 119 | 149 | 168 | 176 | 171 | 162 |

- The wrist roll travels +80° over the tilt: that is the roll-as-you-raise motion.
- The first 15° is the big wrist swing: wrist flex goes from 68.6° to −11°, and the wheel turns 44° in the pinch.
- Plan file: `outputs/high_tilt_grasp/verify/plan_a.json`, with `q_grasp`, `q_hover`, `path_down`, the per-step
  tilt paths and the keypoints. Picture: `outputs/high_tilt_grasp/verify/plan_a.png`.

**Why the current placement stalls:** at facing 78 every grasp needs the wrist roll at about −85°, and its
calibrated lower limit is −88°. There is no roll left to turn as the bowl rises. Rotating the bowl about 8° puts
the roll at −73°, with 160° of room.

## Caveats (not modelled)

- **The wheel turns 44° to 90° in the jaws.** The plan assumes it spins freely about the pinch line, as designed. The
  real pinch's friction resists that turn and could drag the bowl. The first 15° (44° of turn) is the step to watch
  on camera.
- **The bowl tips over its foot at high tilt.** Its centre of mass passes over the foot somewhere around 60–65°. That
  is a rough estimate (centre of mass about 2 cm up, foot 4.5 cm out), not computed. Beyond that the bowl wants to fall forward, and the pinch must hold it instead of lifting
  it. The planner does not model forces.
- **Spill and scoop access:** see the bean-pooling sim (`experiments/high_tilt_pool/`). How high is actually useful
  is set by spill and by the spoon reaching the low corner, not by the bowl arm.
- The bowl-arm grasp picker in `wheel_tilt.solve` / `rekep_tilt_plan.py` chooses its own grasp by grasp cost. To use
  this result on the robot, seed it with grasp a's joints and raise `theta1`. Not wired in yet.
