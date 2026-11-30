# Can Molmo pick the scoop entry on a thin bean layer? (pilot, 2026-11-16)

**Every result here is from MuJoCo sim renders (capsule beans, red bowl), not real photos.** There are 20 scenes and one Molmo run per image (greedy decoding).

## Method
- **Scenes** (`gen_scenes.py`, run on Macchiato). I reused `ScoopScene`: the scanned bowl at (0.40, 0) and the `scoop_real.py --sim` external camera.
  - Each scene has 40–150 beans, placed by hand in clusters and then settled for 1.5 s with full physics.
  - Layouts: centre ×2, off-centre ×3, wall ×6, two clusters ×4, cluster plus scatter ×3, scatter only ×2.
  - The layout names describe the placement before settling. Wall clusters partly slide down onto the floor edge.
  - Every scene is a single layer, with small 2-bean mounds at most (bean tops ≤ 15 mm above the floor).
- **Wrist view** (`wrist_scenes.py`). The camera is the `wrist_cam` on `camera_mount` in so101.xml, rendered at 640×480 with a 61° field of view.
  - Look pose: the joints are solved on MuJoCo forward kinematics within the joint limits. They put the camera 10 cm towards the robot and 17 cm above the rim, looking at the bowl-floor centre.
  - The solution is `q = [0.007, -0.475, 0.312, 0.754, -1.538]`, reached exactly. It is the same pose in all 20 scenes.
- **Molmo** (`point_many.py`, Molmo2-4B on Macchiato, about 1.8 s per query). Each image was asked three prompts:
  - **P1** "Point to the largest cluster of beans in the bowl."
  - **P2** "Point to where a spoon should scoop to pick up the most beans."
  - **P3** "Point to the spot in the bowl with the most beans."

  The external view was asked twice: as the full 640×480 frame, and as a fixed 2.5× crop around the bowl. Only the first point is used, as `keypoint_proposal.py` does. Every query returned exactly one point.
- **Scoring** (`score.py`).
  - Each pixel is ray-cast to the bowl's inner surface; a point that hits the table or the rim counts as outside the bowl.
  - Score = ground-truth bean centres inside a 60×40 mm footprint centred on the point. The long axis points radially from the robot base, which is the drag direction.
  - Best entry = the highest count over a 2 mm grid of centres within 60 mm of the bowl axis. The distance to the best entry is measured to the nearest tied best centre.
- **Baselines.**
  - **Bowl centre**: roughly what the planner does now.
  - **Random in-bowl point**: the expected value over all candidate centres.
  - **Depth heuristic**: no VLM. It takes the hardware bean-height map (`real.bean_depth_map`, 1.5 mm depth noise) from the same camera and picks the footprint with the largest summed bean height.

## Results (20 scenes)
For each scene, the best footprint holds 40.1 beans on average and the median candidate location holds 15.8.

**Molmo, by view** (cells: mean beans under the point (% of best) / median distance to the best entry in mm / share of scenes within 20 mm of it):

| Prompt | External, full frame | External, 2.5× bowl crop | Wrist camera |
|---|---|---|---|
| P1 largest cluster | 21.1 (54%) / 43 mm / 15% | 25.1 (63%) / 38 mm / 30% | **32.1 (81%) / 9 mm / 80%** |
| P2 where a spoon should scoop | 18.9 (49%) / 48 mm / 15% | 25.4 (64%) / 36 mm / 30% | 31.2 (79%) / 13 mm / 70% |
| P3 spot with most beans | 19.5 (50%) / 45 mm / 15% | 26.1 (66%) / 34 mm / 30% | 31.6 (80%) / 10 mm / 75% |
| Median pixel distance to the best entry (P1/P2/P3) | 23 / 27 / 27 px | 21 / 22 / 21 px (full-frame pixels) | 13 / 21 / 16 px |
| Beats the median location (P1/P2/P3) | 50 / 50 / 55% | 90 / 95 / 95% | 100 / 100 / 100% |
| Point lands inside the bowl | 100% | 100% | 100% |

**Baselines:**

| Method | Beans (% of best) | Median distance to best | Within 20 mm | Beats median |
|---|---|---|---|---|
| Bowl centre | 22.8 (58%) | 31 mm | 20% | 95% |
| Random in-bowl point (expected) | 17.1 (44%) | 47 mm | – | – |
| Depth heuristic, external camera | 32.6 (80%) | 13 mm | 65% | 95% |
| Depth heuristic, wrist camera | 36.5 (89%) | 4 mm | 95% | 95% |

The two depth-noise draws gave 30.4 and 32.6 beans for the external heuristic, so its numbers move by about ±2 beans.

**Paired comparisons, per scene (wins / ties / losses):**

| Comparison | Result |
|---|---|
| Molmo wrist P1 vs bowl centre | 17 / 2 / 1, +9.4 beans mean |
| Molmo wrist P1 vs random point | +15.0 beans mean |
| Molmo wrist P1 vs external full-frame P1 | 17 / 2 / 1 |
| Molmo wrist P1 vs wrist depth heuristic | 3 / 1 / 16 |
| Molmo external full-frame P1 vs bowl centre | 8 / 0 / 12 |
| Molmo external crop P3 vs bowl centre | 11 / 1 / 8 |

**How much each camera sees:**

| | Wrist (look pose) | External |
|---|---|---|
| Bowl interior visible (top-down area) | **89%** (88–89%) | 55% (51–58%) |
| Bean centres visible | 90% | 36% |
| Scenes with the best footprint ≥50% visible | 19/20 | 6/20 |

From the external camera the near wall hides the near half of the floor, and the spoon hides part of the right wall in the wrist view.

On the 6 scenes where the external camera can see the best spot, external Molmo does much better: 67–72% of best with the full frame and 78–84% with the crop, against 62% for the bowl centre. Its external failures are therefore mostly occlusion, not pointing.

Full tables, including that subset: `data/summary_tables.md`. Per-scene data: `data/scenes/scores.json`.

## Overlays
Each overlay shows the external view (2× crop) on the left and the wrist view on the right.

| Marker | Meaning |
|---|---|
| Green box | Best 60×40 footprint |
| Grey cross | Bowl centre |
| White dots | Ground-truth bean centres, drawn even where the beans are occluded |
| Star | Molmo's point on the full image |
| X | Molmo's point on the crop |
| Colour | Prompt: cyan = P1, orange = P2, magenta = P3 |

- `overlays/scene03.jpg`: wall cluster hidden from the external camera. External Molmo gets 8 of 40 beans; wrist Molmo gets 36 of 40, 8 mm from the best entry.
- `overlays/scene12.jpg`: the same pattern. External gets 14 of 54 and the crop 23; wrist gets 37.
- `overlays/scene15.jpg`: a visible wall cluster that both views get roughly right. External 34, crop 43, wrist 42, out of 50.
- `overlays/scene07.jpg`: sparse cluster plus scatter of 46 beans. Wrist Molmo gets 19 of 22, against 8 at the bowl centre.
- `overlays/scene05.jpg`: a failure. Two clusters had spread into one smear, and wrist Molmo points between them: 25 of 34, 30 mm off.
- `overlays/scene16.jpg`: a failure. Two clusters; wrist Molmo picks the wrong one: 23 of 40, 28 mm off, barely above the bowl centre's 20.

## Stretch: actual sim scoops (`stretch_scoop.py`, `data/stretch.json`)
`run_trial` already takes `entry_override`, so no planner change was needed.

- **Setup.** Preset `kidney_beans_sim`, sim margins, and the drag centred on the target point. The insert depth is set to the deepest one that `Planner.insertion_feasible` accepts, because the preset's 27 mm is below the floor here. Targets: the bowl centre, Molmo P1 (wrist), Molmo P1 (external) and the ground-truth best.
- **Result: 0.0 g for every target in all 20 scenes.** The comparison carries no information.
  - The unchanged planner (`select_entry`) found no valid entry in 20/20 scenes; it needs insert depth + 3 mm of beans.
  - The ground-truth best entry was infeasible in 11/20 scenes, since the best spot is often near the wall. One more scene aborted on an arm–bowl hit.
  - Every run that did execute kept the tip about 9 mm above the floor, above the 7 mm beans. This matches the overnight finding that a single layer gives ≤2 g with this motion.
- So on a thin layer the motion is the bottleneck, not where the scoop enters. A better entry point only helps once there is a motion that can pick up a single layer, such as pushing beans against the wall.

## Verdict
**From the wrist camera, Molmo's pointing is clearly better than either baseline. From the external camera it is not.**
- **Wrist camera.** The three prompts land on 79–81% of the best footprint's beans, a median 9–13 mm from the best entry. That compares with 58% and 31 mm for the bowl centre and 44% and 47 mm for a random point: about +9 beans (+40% relative) over the centre, which it beats in 17 of 20 scenes. Prompt wording barely matters, and P1 "largest cluster" is marginally best.
- **External camera.** From the fixed camera Molmo is no better than the bowl centre: 49–54% of best, below the centre's 58%. A 2.5× crop raises it to 63–66%. The cause is mostly occlusion: that camera sees only 36% of the bean centres, and in 14 of 20 scenes the best spot is hidden behind the near wall.
- **Geometry-only alternative.** Molmo still loses to a depth heuristic with no VLM (89% of best and 4 mm from the wrist camera; it beats Molmo in 16 of 20 scenes). So Molmo is good enough as a cheap, noisy stand-in for a human's "aim here instead" label on wrist images, but on its own it is not the best way to find bean clusters in sim.

## Caveats
- These are clean sim renders with uniform lighting, perfect segmentation colours and capsule beans. Real photos of dark kidney beans in a red bowl may be harder.
- The look pose was checked for reach only, not for bowl clearance. The spoon is in the wrist frame and hides part of the right wall. If the real spoon is side-mounted (`mount_roll`), the wrist view will differ.
- The crop uses the known bowl position. On the robot it would come from the rim fit.
- The footprint count is a 2D proxy for scoopability. The stretch test shows that a high count does not mean grams with the current motion.
- `data/` holds the scene images, ground truth (`scene.npz`), Molmo outputs and scores. The Molmo JSON keys are paths on Macchiato (`~/molmo_thin/scenes/...`).

## Reproduce
On Macchiato:
1. Copy `src`, `config` and `sim/vendor` to `~/molmo_thin`.
2. `MUJOCO_GL=egl ~/scoop_sim/.venv/bin/python gen_scenes.py ~/molmo_thin/scenes 20`, then `wrist_scenes.py ~/molmo_thin/scenes`.
3. Make the crops: `rgb[120:320, 200:456]`, resized ×2.5 with cubic interpolation, saved as `crop.png` (this matches `CROP` in `score.py`).
4. `~/molmo_exp/.venv/bin/python point_many.py OUT.json IMAGES...`

Locally: `.venv/bin/python score.py data/scenes data/molmo_ext.json data/molmo_wrist.json`.
