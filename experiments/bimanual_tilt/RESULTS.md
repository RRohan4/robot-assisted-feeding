# Bimanual tilt-then-scoop (sim only), 2026-11-19

**Everything here is MuJoCo Warp sim: capsule beans (friction 0.5), idealised position servos, an exact torque clamp for
the 20% cap, and a scanned bowl built from 4 mm boxes. It is not the robot.** Read grams as a ranking. The real
kidney-bean/ceramic friction is unknown. **Treat bean friction 0.5 as one sensitivity point**: it sets the friction
angle (atan 0.5 ≈ 27°), and that angle decides how far beans pool at a given tilt.

Setup:
- **Scooping arm and spoon:** the printed spoon (sideways mount, drop 10, bend 20, neck 31 = `transic.DES`). Bowl at
  0.30 m.
- **Scoop primitive:** the floor-following scrape (`soft.py` PressPlanner, press 3 mm, real claw/camera margins
  20/25 mm), α = transic α + 4°, and the 20% torque cap on shoulder lift, elbow and wrist flex (`thin.py`).
- **Normal scoop:** the transic base motion at real margins, stiff.
- **Scenes (25):** transic thin 0–15 (1501 beans), plus near-empty bowls of 40 / 80 / 150 beans scattered over the
  floor, 3 seeds each (810 beans).
- **Tilted bowl:** rigid rotation about a hinge on the foot rim (r = 45 mm, where the outer profile meets the table),
  low side toward `away` (+x, the far wall), `toward` (the scooper), `sidep` (+y) or `sidem` (−y). The bowl is then
  raised so its outer surface clears the table. The flat-settled beans are carried rigidly into the tilt and
  re-settled for 3 s.
- **Planner:** the planner uses the tilted geometry. `TiltedBowl.floor()` is a 0.5 mm height field of the tilted scan
  (inner surface, rim, outer wall), dilated 5 mm like `Bowl.floor`. At 0° it matches `Bowl.floor` to within
  0.1–0.7 mm (median). Under an inward-leaning high wall the field is treated as solid.
- **Bean removal:** lifted = above the tilted rim's highest point + 2 cm after the 2 s hold. Spill = on the table
  outside the tilted footprint.
- **Code:** all code is in this folder; `src/feeding/scoop` is untouched and nothing is committed.

## Verdict

- **A fixed tilt does not make the last layer clearable with our current scoop, at any angle or direction.**
  - The tilt works physically: beans pool, increasingly with angle.
    - At 20°, 33% of beans end up within 2 cm of the low wall (flat: 18%).
    - At 25°: 46%. At 30°: 59%. At 35° away: 71%.
    - A jiggle (±2.5° at 3 Hz for 1 s) adds 3–6 points.
  - The flat-bowl scrape cannot follow the tilted bowl to the pool, so yield falls with tilt.
  - **10-scoop emptying:**
    - flat + default entry: 22% of beans lifted (78% left; thin only 77%, matching scrape_transic's 83%);
    - best tilt, `sidem20` with the heightmap pool entry: 21% lifted, but it also pushes 7% of beans out over the
      lowered rim;
    - every other tilt ≥ 10°: 0–18% lifted.
  - `away` tilts score 0 g at every angle:
    - the near rim rises 2–5 cm, and the claw/camera margin keeps the dish off the floor (frac press 0–0.08);
    - the spoon cannot reach the pool at the far wall (keyframe 2);
    - the normal scoop (15 mm wall margin) never plans in a tilted bowl.
- **The leader arm is strong enough; geometry and holding are the problems.**
  - Holding 20° with an L-hook under a rim tab needs about 1.2 N of hook force (ceramic estimate, 0.312 kg + 75 g
    beans).
    - Worst joint: elbow at 38–44% of the leader limit. Torque margin 0.56–0.65 for every reachable placement.
    - That load is mostly the arm's own weight.
  - A straight horizontal paddle almost never reaches. The L-hook (shaft down the outside, toe under the tab)
    reaches from most placements.
  - The binding constraint is clearance to the scooping arm.
    - Only 90° side placements hooking the near (high) side, for a sideways tilt, keep ≥ 10 mm from the scooper on
      ≥ 93% of its planned scrapes: `side±0.25/0.30` with `sidem`/`sidep`.
    - `toward` and `away` tilts collide with the scooper's path from every placement on most entries.
- **Holding is not stable during the scoop (exp 3).**
  - Setup: free 0.312 kg bowl on its foot, leader-arm L-hook on a rim tab at `side+0.30`, held at 20° `sidem`.
  - The tilt itself is reproducible: a 16° command holds at 20.0° on the empty bowl.
  - But the capped scrape (6–10 N on the bowl) slides the bowl 12–29 mm across the table. The tab walks off the
    20 mm toe.
  - The bowl dropped back flat in **100/100 worlds**:
    - median during scoop 3 with the default entry;
    - median during scoops 1–2 with the pool entry, which pushes into the low wall;
    - the same at table friction 0.3 and 0.5.
  - Yield over 8 scoops: 1.3–3.3 g per bowl, against about 10 g for the flat default.
  - A hook that only lifts cannot hold the bowl against the scoop. It needs a grip or a clamp, or the bowl must be
    restrained in xy.
- **Bearing on "tilt during the scoop / RL over primitives" (later):**
  - The tilt is cheap for the leader arm. The scoop motion, the holding contact and the arm placement are the hard
    parts.
  - Tilting *during* the scoop would load the hook in the same way.
  - Rigid rim grips (follower gripper) can only tilt about axes perpendicular to the second arm's radial line
    (motion check: tilt residual 0.52 about the other axes). A tilt-while-scooping policy would have to place that
    arm accordingly.
  - The beans' friction angle sets how much tilt is needed (pooling starts in earnest at 25°+). Measure the real
    friction before tuning anything.

![sidem20, thin12, pool entry: the best tilted scrape (3.1 g, 10.9 N)](out/key_sidem20_thin12_+15_-40.png)

*Keyframe 1:* `sidem20`, thin 12, pool entry. Panels: settled tilted bowl, insert end, mid-drag, lift. 3.1 g, 10.9 N.
The flat-bowl default on the same scene gets 2.4 g (`out/key_flat_thin12_+8_+0.png`).

![away30, thin12: pooled at the far wall, unreachable](out/key_away30_thin12_+52_+10.png)

*Keyframe 2:* `away30`, thin 12. The beans pool at the far (low) wall. The raised near rim holds the claw, so the dish
stays above the pool: 0 g.

## 1. Fixed tilt (exp 1; `bt.py`, tables in `out/tables_main.md` and `out/tables_extra.md`)

### 1a. Pooling (25 scenes per state, 3 s settle; all states pass the geometry check: settled beans sit 4.0–4.6 mm above the planner's tilted floor)

| tilt | beans within 2 cm of the low wall | median downhill move (mm) | beans moved > 20 mm |
|---|---|---|---|
| flat | 18% | 0 | 0% |
| 5° (any direction) | 19–21% | 2 | 1–2% |
| 10° | 22–24% | 4–5 | 2–3% |
| 15° | 26–28% | 7–8 | 6–8% |
| 15° + jiggle (±2.5°, 3 Hz, 1 s) | 29–31% | 13–14 | 18–23% |
| 20° | 33–34% | 12–14 | 19–26% |
| 20° + jiggle | 38–39% | 18–20 | 41–45% |
| 25° | 44–46% | 21–22 | 46–51% |
| 30° away | 59% | 29 | 70% |
| 35° away | 71% | 34 | 84% |

Below the friction angle the beans creep rather than slide: capsules roll when their axis lies across the slope. The
jiggle helps about as much as 5° more tilt.

### 1b. Single scoops (scrape with the 20% cap; mean over 25 scenes, unplannable = 0 g)

| state | scrape, default entry: g · frac press | scrape, pool entry (wrist heightmap): g · frac press | normal scoop (default / pool) |
|---|---|---|---|
| flat | **1.49** · 1.00 | 0.58 · 0.53 | 0 / 0 (0–3 of 25 planned) |
| away 5 / 10 / 15 / 20 / 25 / 30 / 35 | 1.03 / 0 / 0 / 0 / 0 / 0 / 0 · ≤ 0.45 | 0.30 / 0.23 / 0.11 / 0 / 0 / 0 / 0 · ≤ 0.43 | 0 (never planned at ≥ 10°) |
| toward 5 / 10 / 15 / 20 / 25 | 1.53 / 1.54 / 0.78 / 0.11 / 0 · 1.00 | 0.84 / 1.11 / 0.45 / 0.36 / 0.49 · 0.7–1.0 | 0 (planned 1–19 of 25, all 0 g) |
| sidep 5 / 10 / 15 / 20 / 25 | 1.36 / 0.87 / 0.52 / 0 / 0 | 0.54 / 0.63 / 0.54 / 0.59 / 0.50 | 0 |
| sidem 5 / 10 / 15 / 20 / 25 | 1.37 / 1.00 / 0.89 / 0.55 / 0.14 | 0.56 / 0.67 / 0.82 / **1.28** / 0.98 | 0 |
| jiggle 15 / 20: away, toward, sidep | away 0 / 0; toward 0.55 / 0.04; sidep 0.56 / 0 | away 0.23 / 0; toward 0.55 / 0.29; sidep 0.69 / 0.93 | 0 |

Peak spoon–bowl force stays 7–14 N (50 ms filtered) everywhere, as set by the cap.

Feasible scrape entries (of 221) fall with tilt:
- away: 132 → 116 → 94 → 78 → 52 → 30 → 20 → 19 (0–35°);
- toward: still 94 at 25°.

`toward` keeps full press (frac 1.0), but the pool is at the near wall where the drag *starts*, and the drag runs
away from it, uphill.

The sideways mount makes `sidem` and `sidep` behave differently. `sidem` (dish side toward the low side) is the only
tilt where the pool entry reaches the yield of the flat default.

### 1c. 10-scoop emptying (lifted beans counted separately from beans pushed out of the bowl)

| state | entry | g/scoop, rounds 1 → 10 | lifted | pushed out | left |
|---|---|---|---|---|---|
| **flat** | **default** | 1.49 … 0.83 (10.5 g/scene) | **512 / 2311 (22%)** | 0 | 78% (thin only 77%) |
| flat | pool | 0.51 … 0.29 | 246 (11%) | 29 | 88% |
| away5 / sidep5 | default | about 1.0 flat | 484 / 502 (21–22%) | 0–1 | 78–79% |
| **sidem20** | **pool** | 1.17, 1.10, 0.86, 0.99, 0.99, 0.74, 1.11, 1.01, 0.98, 0.99 | **478 (21%)** | 159 (7%) | 72% |
| sidep10 | pool | 0.56 … 0.86 | 408 (18%) | 135 | 77% |
| sidem25 | pool | | 381 (16%) | 176 | 76% |
| away10 / 15 / 20 / 25 | pool | | 222 / 223 / 99 / 14 | 447 / 231 / 73 / 25 | 71% / 80% / 93% / 98% |
| away ≥ 10 | default | 0 | 0 | 0 | 100% |
| away30 / 35 (extra) | either | 0 | 0 | 0 | 100% |
| toward 10 / 15 / 20 / 25 | best entry | | 274 / 174 / 68 / 58 | ≤ 33 | 88–97% |
| jiggle 15 / 20 (extra) | best entry | | ≤ 210 (9%) | up to 286 | 79–97% |

- The only tilt that matches flat is `sidem20` with the pool entry.
- It lifts beans at a steadier rate (about 1 g/scoop through round 10, against flat's decay from 1.5 to 0.8 g).
- But it pushes 7% of the beans out over the lowered rim.
- `away` tilts with a pool entry mostly push beans out over the low rim instead of lifting them.

## 2. Second arm: reachability and statics (exp 2; `reach.py`, `out/reach.jsonl`)

Placements: second-arm base at
- 90° to the side, `side±D` = (0.30, ±D), D = 0.20 / 0.25 / 0.30, facing the bowl;
- side by side, `sbs±Y` = (0, ±Y), Y = 0.15 / 0.20 / 0.25, facing +x;
- across, `across D` = (0.30 + D, 0), facing the scooper.

Each placement was checked for every tilt direction at 10–25°, IK along the whole arc in 2.5° steps.

| mechanism | reach | torque margin (leader: pan 1.63, lift 2.94, elbow 1.63, wrist 1.25 N·m) | force (sim bowl 0.258 kg / ceramic 0.312 / 0.5 kg; + 75 g beans) |
|---|---|---|---|
| L-hook lifting a rim tab on the high side | reached in most cases where the high side faces the arm, plus some across-bowl reaches | 0.56–0.65 | 1.05 / 1.22 / 1.81 N |
| straight paddle under the tab (horizontal) | reached only from `sbs` | 0.54–0.58 | same |
| paddle pressing the low rim down (pivot on the low foot) | broad | 0.66–0.89 | 3.1 / 3.6 / 5.3 N |
| follower gripping the rim (rigid, 6-D IK) | only when the tilt axis is perpendicular to the arm's radial line | 0.63–0.72 (follower) | about 1.3 N |

- **Torque is not binding.** The worst joint is the leader elbow at about 0.65 N·m (40%). Its own arm weight
  dominates, so the result is insensitive to bowl mass up to 0.5 kg.
- **Bowl mass:** the sim bowl is 0.258 kg (box geoms at density 1000). The mesh volume (130 cm³ with the scan's
  assumed 3 mm wall) gives 0.312 kg ceramic or 0.12 kg polypropylene.
- **Clearance to the scooper is binding.** It is the minimum distance from the second arm, holding at the target
  tilt, to the scooping arm along its planned scrapes, over up to 25 feasible entries.

  | tilt | placement + mechanism | clearance at 15° | clearance at 20° |
  |---|---|---|---|
  | `sidem` | `side+0.25/0.30` L-hook | +18–19 mm on 100% of entries | −6 mm worst, 93% of entries clear by > 10 mm |
  | `sidep` | `side−0.25/0.30` L-hook | +9–14 mm, 94–100% | same range |
  | `sidep`/`sidem` | `sbs±0.25` press or straight paddle | +15–24 mm, 100% | same range |
  | `toward` | best (across L-hook) | 55–61% of entries clear | same |
  | `away` | best | ≤ 4% clear (the hook sits on the near rim, under the scooper) | same |

- **Rigid grip:** cannot follow a tilt about an axis that is not perpendicular to the arm's radial line. The 6-D
  residual is 0.52–0.54 for those tilts, so a 5-DOF arm can't produce them.
- **Hook drags and rotations:** with a point contact the arm can move the contact point in any direction (Jacobian
  rank 3, residual 0). But the hook only pulls up or outward. Drags toward the hook, or spinning the bowl, depend on
  friction at the toe.

Reachability map (20°, ✓ = reachable with margin ≥ 0.56 and ≥ 90% of scooper entries clear by > 10 mm; ~ = reachable,
but clear on only 40–90% of entries; ✗ = unreachable or ≤ 40% clear):

| placement | away | toward | sidep | sidem |
|---|---|---|---|---|
| side+0.25 / 0.30 | ✗ | ~ (hook 39%) | ✗ | **✓ L-hook** (also press at 92% on sidep) |
| side−0.25 / 0.30 | ✗ | ~ | **✓ L-hook** | ~ (press 70–93%) |
| sbs±0.20 / 0.25 | ✗ | ~ (press 64–68%) | ✓ press / paddle (sbs+); hook (sbs−) | ✓ hook (sbs+); press (sbs−) |
| across 0.25 / 0.30 | ✗ | ~ (hook 56–61%) | ~ | ~ |
| side±0.20, across 0.20 | ✗ | ✗ | ✗ | ✗ (arm within 1–6 mm of the bowl) |

## 3. Two-arm sequence (exp 3; `seq3.py`, `out/seq3_sidem20_side+0.30.jsonl`)

**Setup:**
- The bowl is a free body: 0.312 kg, COM 28 mm up, standing on 16 foot spheres at r = 45 mm, table friction 0.5 or
  0.3.
- A printed tab on the high rim: 28 × 24 × 3 mm.
- Leader arm at `side+0.30`:
  - leader torque limits;
  - no claw contacts;
  - L-hook: 25 mm shaft and 20 mm toe, the toe within 25° of radial and the shaft 6 mm beyond the tab.
- Arm 2 tilts the bowl over 3 s and holds.
- The scooper then runs 8 exp-1 scrapes, planned on the nominal `sidem20` bowl (default and pool entry), with lifted
  beans removed between scoops.
- 25 scenes × 2 entries × 2 frictions = 100 worlds.

**How the setup was found:**
- From the side, the hook wedged the tab between shaft and toe (25–60 N). The bowl over-tilted to 28–35° and slid
  3–15 cm.
- Facing the high side straight on, with the toe radial and a gap past the tab, the empty-bowl hold is clean: toe
  force 0.6–1 N, drift < 1°.
- The bowl tilts about 25% more than the IK arc, because the toe contacts inboard of the IK point. A CPU calibration
  sets the command: 16° holds at 20.0°.

| table μ | entry | tilt after ramp | slip during scoops | g/scoop, scoops 1 → 8 | lifted over 8 scoops (all 25 bowls) | bowl dropped back flat |
|---|---|---|---|---|---|---|
| 0.5 | default | 20.0° | 15 mm median (max 23) | 0.39, 0.09, 0.02, 0, … | 29 beans | 25/25, median during scoop 3.5 |
| 0.5 | pool | 20.0° | 23 mm (max 29) | 0.57, 0.52, 0.20, 0.12, 0.18, 0.08, 0.07, 0.13 | 104 | 25/25, median during scoop 0.7 |
| 0.3 | default | 20.0° | 19 mm (max 22) | 0.41, 0.19, 0.04, 0, … | 37 | 25/25, median 3.4 |
| 0.3 | pool | 20.0° | 28 mm (max 29) | 0.43, 0.57, 0.32, 0.09, … | 89 | 25/25, median 1.4 |

- The leader arm never saturates. Its max torque is 0.56–0.93 N·m, on the elbow.
- The failure is the contact. Each capped scrape pushes the bowl 1–2 cm along the table, which drags the tab out of
  the toe. After that the bowl sits flat: about 0 g/scoop, because the plans are for a 20° bowl.
- Every first scoop runs while the bowl is still held. The first-scoop yields (0.4–0.6 g) are already below the
  fixed-tilt exp-1 numbers for the same state, because the bowl has already moved 1–3 cm from where the plan assumes.

## Caveats / what broke

- **Sim only.** Capsule beans of one size with friction 0.5. The torque cap is an exact clamp. The bowl is boxes;
  the outer wall is the inner wall + 3 mm (the scan's assumption). The tab and hook in exp 3 are invented geometry.
- **Exp 1:**
  - "Pool entry" is chosen from a rendered wrist heightmap: the feasible entry whose drag path covers the most bean
    height. It is not privileged.
  - "Default" is the feasible entry closest to the tilted floor centre.
  - One rollout per cell, with GPU run-to-run noise of about ±0.3 g on a single thin scoop (a keyframe re-run gave
    3.1 g against 3.6 g).
- **Exp 2:**
  - Kinematics and statics only. The leader is modelled with the follower's link masses and the follower's
    gripper/wrist as the handle.
  - The hook face/toe constraints are design choices. The exp-2 tab (5 mm) is smaller than the exp-3 tab (28 mm).
  - Clearance is a minimum over the scooper's entries, so the scooper can avoid the bad ones.
- **Broke and fixed:**
  - mujoco_warp ignores batched `body_pos` on a static body, so the first smoke run silently settled beans on a flat
    bowl. The bowl is now a mocap body, and an assertion checks the settled bean-to-floor gap in every state.
  - A parallel EGL render init raced on the STL cache; it is now built once before forking.
  - Exp-3 hook geometry needed two redesigns, described above.
  - Macchiato SSH was down for about 2 h. The tmux jobs kept running.

## Files

- `bt.py`: exp 1 (TiltedBowl, tilted GPU runner, settle with jiggle, render, library, single, seq, keyframes).
- `reach.py`: exp 2.
- `seq3.py`: exp 3.
- `dbg3.py`: CPU hold check.
- `report.py`: tables.
- `run.sh` and `run_x.sh`: the queues as run.
- `out/`:
  - `single.jsonl`, `seq.jsonl`: main grid;
  - `reach.jsonl`, `seq3_*.jsonl`;
  - `tables_main.md`, `tables_extra.md`;
  - keyframes.
- `out_x/`: the 30/35° and jiggle follow-up.
- `logs/`.
- Large files (settled piles, heightmaps, plan libraries, exp-3 trajectories) are on Macchiato in
  `~/bimanual_tilt/out*`.

## 4. Exp 4: a scoop adapted to the tilt, optimised per state (`tilt4.py`, `out4/`)

**Setup:**
- **States:** flat; toward 10/15/20/25; sidem and sidep 15/20/25. Away tilts were dropped at Rohan's request.
  Each tilt also has a jiggle version, evaluated with its base state's best motion.
- **Motion family:**
  - the drag ends at the bean-height centroid of the rendered wrist heightmap, plus a radial (±35 mm) and lateral
    (±45 mm) offset;
  - drag types: radial **push**, radial **pull toward the base** (into the near wall), or a **pan sweep** on the arc
    about the robot base. The arc does not follow the bowl wall, so every waypoint is clamped to the tilted floor;
  - dish pitch = the local tilted-floor slope + an offset ramped during the drag;
  - wrist roll ±30°; press 0–8 mm (20% cap); spoon pointing out or in;
  - lift pitch and timing;
  - optional **flick**: wrist-flex pitch-up 0–25° over 0.05–0.3 s at −0.2…+0.1 s from the drag end. The cap ramps
    out over the 50 ms before it (full torque). Commanded joint speed is capped at **4.0 rad/s**, from the STS3215
    7.4 V datasheet figure 0.222 s/60° ≈ 4.7 rad/s no-load. That number is not in the repo; verify it.
- **Search:** real claw/camera margins (20/25 mm). Random (48) + 2 CEM rounds (32 each) on 8 training scenes,
  privileged sim scoring. The top 3, plus no-flick twins, were confirmed on 25 scenes × 2.

| state | confirmed best g/scoop | spill | frac press | peak F med/max (N) | best motion |
|---|---|---|---|---|---|
| **flat** | **0.77** | 0.02 | 0.93 | 10.8 / 11.9 | radial push, α ≈ 40°, no flick |
| toward10 | 0.52 | 0.01 | 0.44 | 6.5 / 18.9 | radial **pull**, no flick |
| toward15 | 0.31 | 0 | 0.55 | 10.4 / 20.8 | pan sweep, no flick |
| toward20 | 0.20 | 0 | 0.11 | 8.9 / 26.3 | pan sweep |
| toward25 | 0.00 | 0 | 1.00 | 4.8 / 18.3 | (presses at the near wall, lifts nothing) |
| sidem15 / 20 / 25 | 0.36 / 0.36 / 0 | ≤ 0.03 | 0.02 / 0.12 / – | ≤ 10 | radial push |
| sidep15 / 20 / 25 | 0.25 / 0 / 0.21 | ≤ 0.01 | ≤ 0.02 | ≤ 9 | sweep (15), push (25) |
| jiggle versions | 0–0.52 (≤ their base state, except sidep15 0.34 and sidep25 0.29) | | | | same motion |

- **No tilt beats flat.**
  - Caveat: this planner's flat optimum (0.77 g) is about half of the exp-1 flat scrape (1.49 g). The vertical
    insert plus centroid-based entry is a weaker family than exp 1's straight insertion along the spoon axis.
  - The comparison within Exp 4 is fair; its absolute numbers are low.
- **Why tilt loses:** with the 20/25 mm claw/camera margin, the dish only presses where it is ≥ 30–40° nose-down
  and the floor under it is higher than under the claw. A dish parallel to the (tilted) floor is held about 20 mm up
  by the claw margin (frac press 0–0.12 on side tilts).
- **Sweep vs pull (best training score per drag type):**

  | state | best type | radial pull | sweep | push |
  |---|---|---|---|---|
  | toward10 | pull | **0.76** | 0.40 | 0.49 |
  | toward15 | sweep | 0.32 | **0.56** | 0.05 |
  | toward20 | sweep | infeasible (2 of 2) | **0.63** | infeasible |
  | sidep15 | sweep | | **0.47** | 0.30 |
  | sidem15/20, sidep20/25, flat | push | | lower | **best** |

  Confirmed values are about half the training values.
- **Flick:** never helps. Paired, on the same motion over 25 scenes × 2, the flick changes yield by **−0.02 to
  −0.25 g**, adds spill (+0.01–0.07 g), and in two cases spikes the peak force (flat 56 N, sidep20 38 N), because the
  cap is off during it. No confirmed optimum uses one. Capsule beans may bounce differently from real kidney beans.
- **10-scoop emptying with the per-state best:**
  - flat: 6% of beans lifted (94% left);
  - every tilt: 0–4% lifted;
  - all far below the exp-1 flat scrape's 22%.
- **Simple rule?** No.
  - The optima are "radial push at about 40° nose-down, no flick, level lift" for flat and side tilts, and
    "pull/sweep at the near wall" for toward 10–20°.
  - None of them is "dish parallel to the floor", because the claw margin makes that pose unpressable with this
    spoon.

**Exp 2 clearance re-check with the Exp-4 toward motions (`out4/recheck2.jsonl`):**
- The scooper now stays on the near side, so an **across-the-bowl L-hook (`across0.25` / `across0.30`) clears the
  scooper on 100% of plans at toward 15° and 20° (13–18 mm)**. In exp 2, with far-side scrapes, it cleared only
  55–61%.
- Side placements: 0–70%.
- Press paddles: never.
- toward10 and toward25: no clean placement.
- Torque margin unchanged (0.60–0.65).
