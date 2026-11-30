# Thin-layer fixes: torque cap and spoon geometry (sim only), 2026-11-17

**Everything here is MuJoCo Warp sim with capsule beans and idealised position servos, not the robot.** The torque cap
is modelled as an exact clamp on the actuator output, with no current-loop dynamics, deadband or backlash. Grams are a
ranking, not a real-yield prediction. Entries are privileged (picked with the true pile), as in the soft-scrape pilot.
The motion is the soft-scrape floor-following `PressPlanner`: spoon margin −press, real claw/camera margins 20/25 mm.
Scenes: transic_sim thin 0–15 (one bean deep), medium 0–7, full 0–7. Bowl at 0.30 m.

## Verdict

- **Safest configuration with non-zero thin-layer yield that a real STS3215 can do:**
  - **Spoon:** drop 25 mm, bend 20°, neck 31 mm, sideways mount.
  - **Motion:** floor-following scrape, press 3 mm.
  - **Torque limit:** shoulder lift, elbow and wrist flex limited to **20% of nominal** (0.59 N·m) from the insert to 0.4 s
    into the lift, then restored over 0.6 s. kp unchanged.
  - **Thin-layer yield:** **1.78 g** with no tip error, **2.54 g** with the tip 10 mm low, **0.58 g** with the tip 10 mm high
    (16 scenes). The current spoon in the same setup gets 0.88 / 1.27 / 0.23 g; the normal scoop gets 0 g.
  - **Peak spoon–bowl force (50 ms filtered):** **4.4 N median / 9.9 N max** with no error, **10.2 N median / 13.3 N max** with the
    tip 10 mm low, ~0 N with the tip 10 mm high. The stiff arm gets 27–50 N (current spoon: 54 / 61 N).
  - **Full pile:** 15.2–16.2 g (current spoon 15.2–15.9 g), so no regression.
  - **Feeding:** the bend is unchanged, so feeding reach is identical to the current spoon (see section 2c). With the
    dish within ±10° of level, 6/9 mouth targets are reachable; 9/9 with the tip up to 20°. Claw is 20° down when
    the dish is level, and ≥ 47 mm from the face sphere.
- **It is not ≤ 5 N under ±10 mm.** The 20% cap bounds the force at about 10–16 N regardless of overtravel. That is
  4× lower than stiff, but over the 8 N abort.
  - Going lower needs a cap below the elbow's gravity torque (0.45 N·m = 15% of the limit). At 10% the arm cannot hold
    itself: it sags 28–38 mm in free air and drops onto the floor. That gives ≤ 7 N everywhere and still about 1 g, but
    the arm is in free fall, not under control.
  - A gravity-compensated cap (actuator output limited to gravity ± 10%) gets 3–4 N median (max 6 N) with 0.55–0.8 g.
    The stock STS3215 can't do this: its torque limit caps total output. It would need host-side torque control.
- **Geometry matters more through the drop than the bend.**
  - Drop 25–40 mm lifts the claw so the dish is at full press for 58–73% of the drag (current spoon: 33%). That
    doubles thin yield at every safety setting.
  - A steeper bend helps less (40°: 53%, +20% yield) and costs feeding reach. At 40° no mouth target is reachable with a
    level dish. At 50° the full-pile scoop has no plan at all.
- **Emptying a thin layer is slow even with the fix.** See section 3. Current spoon + 20% cap: 8 scoops leave **91%**
  of the beans (1364/1501). The drop-25 spoon with the same cap: 8 scoops leave **79%** (1186/1501), about 2.3× as many beans removed (315 against 137). The full-bowl reference is 60% left at real margins after
  40 scoops. For the last layer, the floor scrape removes only about 1–3 beans per scoop per bowl in sim.

## 1. Torque cap (current spoon: drop 10, bend 20)

How it's modelled: in the ctrl kernel, `u = kp·s·(target − q) − kv·q̇`, clamped to ±cap·2.94 N·m, and
`ctrl = q + (u + kv·q̇)/kp`, so the position actuator outputs exactly the clamped u (per world, per step). The cap ramps in
over 0.15 s at the insert start, holds through the drag and 0.4 s of the lift, then ramps out over 0.6 s. Shoulder lift,
elbow and wrist flex are capped; pan, wrist roll and the jaw are not. Grid: 11 configs × press 0/3/6 mm × tip error
none/low10/high10 × 16 thin + 8 medium scenes = 2376 worlds. All finite, 0 GPU failures (one batch crashed on a script
bug and was re-run).

### Gravity check (`out/grav.json`, CPU MuJoCo, scrape poses 30 mm above the floor, 2 s hold)

| | shoulder lift | elbow | wrist flex |
|---|---|---|---|
| gravity torque at the scrape pose | 0.26–0.36 N·m (9–12%) | 0.44–0.46 N·m (**15%**) | 0.08–0.10 N·m (3%) |

| cap (kp ×1) | 100–20% | 15% | 10% |
|---|---|---|---|
| tip sag in free air | 0.2–0.3 mm | 0.3–0.8 mm | **28–38 mm (collapses; elbow saturated)** |

- kp ×1/32 sags 6–8 mm at any cap ≥ 15%, because of its low gain rather than the cap.
- **20% is the lowest total cap that holds the arm up.**
- I did not run a gravity feedforward through a position target: with a total-output cap it doesn't change what the
  arm can hold. Instead I tested a "gravity-compensated cap" (output limited to gravity ± cap). That would need torque
  mode on the servo.

### Thin layer, press 3 mm (16 scenes)

Grams mean; peak spoon–bowl force, 50 ms low-pass, median / max (raw median in brackets); fraction of scenes under 5 / 8 N.

| config | none: g | low10: g | high10: g | none: N | low10: N | high10: N | < 5 / < 8 N (none; low10) |
|---|---|---|---|---|---|---|---|
| kp ×1, cap 100% (stiff) | 0.74 | 1.27 | 0.10 | 29.6 / 53.7 (35) | 53.5 / 61.0 (56) | 0 | 31/31%; 0/0% |
| kp ×1, cap 50% | 0.90 | 1.74 | 0.10 | 18.6 / 26.9 (21) | 29.2 / 35.5 (32) | 0 | 31/44%; 0/0% |
| kp ×1, cap 30% | 1.14 | 1.58 | 0.13 | 11.4 / 18.2 (13) | 17.7 / 22.5 (21) | 0 | 44/44%; 6/19% |
| **kp ×1, cap 20%** | **0.88** | **1.24** | **0.29** | **8.4 / 13.3 (11)** | **11.1 / 15.8 (13)** | 0 / 1.1 | 44/50%; 12/25% |
| kp ×1, cap 10% (sags) | 0.82 | 1.35 | 0.31 | 4.5 / 7.0 (6) | 5.3 / 6.9 (6) | 3.4 / 6.9 | 50/100%; 44/100% |
| kp ×1, cap 10% g-comp* | 0.55 | 0.80 | 0.16 | 2.9 / 5.2 (4) | 4.2 / 5.9 (5) | 0 | 81/100%; 75/100% |
| kp ×1, cap 5% g-comp* | 0.27 | 0.43 | 0.18 | 0.0 / 2.7 | 0.1 / 2.6 | 0 / 0.3 | 100%; 100% |
| kp ×1/8, cap 20% | 0.94 | 1.48 | 0.22 | 7.7 / 11.1 (9) | 10.9 / 15.4 (12) | 0 | 44/50%; 12/25% |
| kp ×1/32, cap 30% | 1.34 | 1.72 | 0.42 | 7.5 / 14.6 (8) | 14.2 / 21.8 (16) | 0 / 0.4 | 50/50%; 12/25% |
| kp ×1/32, cap 20% | 1.21 | 1.43 | 0.27 | 6.5 / 11.2 (8) | 9.6 / 13.0 (11) | 0 / 0.4 | 50/50%; 25/31% |

\* hypothetical: output limited to gravity torque ± cap; not possible with the stock STS3215 torque limit.

- **The cap works as a force bound.** At low10 the force falls from 54 N to 29 → 18 → 11 → 5 N as the cap goes
  100 → 50 → 30 → 20 → 10%. Yield holds through 20%, about the same as stiff.
- **Press depth barely matters** (0/6 mm tables in `out/tables.md`). At 20%, the low10 force is 10.0 / 11.1 / 10.8 N
  at press 0 / 3 / 6 mm. The force is set by the cap, not the overtravel.
- **Adding softness on top helps a little.** kp ×1/32 with a 20% cap: 9.6 N and slightly more grams. But it sags 7 mm in
  air, which is the lag/sag problem from the pilot.
- **Where the force comes from (per-phase peaks, geometry runs).** All of it is in the drag. The insert ends above a
  thin layer. Even pressing the floor, a 20% cap still leaves 8–11 N of summed contact normal force: the cap-plus-gravity
  statics predict about 4.5–5 N vertical, and the rest comes from the radial push toward the far wall, where the floor
  curves up.
- **Medium (8 scenes, press 3 mm):** stiff 8.6 / 12.4 / 3.4 g at 24 / 47 N; 20% cap 7.4 / 10.3 / 3.5 g at
  6.3 / 10.3 N (max 10.7 N); 10% 7.5 / 8.8 / 4.8 g at ≤ 5.5 N.

### Tip deflection (actual tip − FK of commanded joints, thin, median over scenes and presses, mm)

| config | err | held above command (dz+) | below command (dz−) | horizontal | lag in capped lift |
|---|---|---|---|---|---|
| stiff | none / low10 / high10 | 1.8 / 12.2 / 0.3 | −0.6 / −0.9 / −0.4 | 2.5 / 7.6 / 0.3 | −1.5 / −4.5 / −1.5 |
| cap 20% | none / low10 / high10 | 1.9 / 12.4 / 0.1 | −6.6 / −3.7 / −4.6 | 11.1 / 10.7 / 4.7 | **−36 / −26 / −47** |
| cap 10% | none / low10 / high10 | 1.9 / 12.2 / 0.0 | −15 / −9 / **−26** | 15 / 12 / 19 | −49 / −36 / −62 |
| kp ×1/32 + cap 20% | none / low10 / high10 | 2.0 / 12.2 / 0.0 | −6.8 / −5.8 / −8.6 | 12 / 11 / 8 | −41 / −30 / −50 |

- With the tip 10 mm low, every config gets held about 12 mm above its command (10 mm error + 3 mm press, minus about
  1 mm). At stiff that holding costs 54 N; at 20% it costs 11 N.
- **The capped arm lags 3–5 cm behind the lift command.** 20% leaves only 0.14 N·m of elbow margin over gravity to lift
  the arm and beans. Lift-phase force stays low: raw median 3 N, max 30 N at 20%, against 61 N stiff. On the robot, restore
  the limit *before* the lift and ramp it over ≥ 0.5 s, or slow the lift.
- The 5–11 mm horizontal deflection at 20% is the radial drag lagging (pan is not capped).

## 2. Spoon geometry (sideways mount, neck 31 mm)

Per design:
- (a) the 16 thin scenes with privileged entries re-chosen for that spoon, press 3 mm, stiff / 20% / 10% cap, tip error
  none / low10 / high10;
- (b) the normal scoop on 8 full piles with the transic motion and the 0.30 m winner motion (stiff, no abort);
- (c) the feeding IK check.

Built with the existing geometry pipeline (`bo_design.Geometry.points/spoon_cfg` + `overnight.make_scene`); no new mesh.

| drop | bend | stiff: g none/low/high · N low10 med/max | **cap 20%: g none/low/high · N low10 med/max** | cap 10%: g · N | full-press frac | full pile g (transic / win30) | feeding: level / ±10° / ±20° (of 9) |
|---|---|---|---|---|---|---|---|
| 10 | 20 (current) | 0.74/1.39/0.10 · 54/61 | 0.88/1.27/0.23 · 11.1/15.8 | 0.85/1.17/0.38 · 5.3/6.9 | 0.33 | 15.2 / 15.9 | 4 / 6 / 9 |
| 10 | 30 | 1.01/1.97/0.20 · 44/51 | 1.00/1.44/0.36 · 9.2/11.5 | 0.61/1.11/0.63 · 4.8/7.1 | 0.40 | 15.4 / 16.1 | 3 / 5 / 7 |
| 10 | 40 | 1.33/2.14/0.31 · 37/45 | 1.07/1.67/0.49 · 9.4/11.8 | 0.61/1.08/0.63 · 6.1/8.6 | 0.53 | 15.6 / 16.0 | 0 / 3 / 6 |
| 10 | 50 | 1.59/2.16/0.23 · 33/39 | 0.95/1.44/0.33 · 10.0/20.2 | 0.71/1.15/0.34 · 4.6/13.4 | 0.61 | **0 (no plan)** | 0 / 0 / 3 |
| **25** | **20** | 1.79/2.52/0.46 · 27/50 | **1.78/2.54/0.58 · 10.2/13.3** | 1.45/2.16/1.11 · 5.7/11.3 | 0.58 | 15.2 / 16.2 | **3 / 6 / 9** |
| 25 | 30 | 1.93/2.49/0.53 · 28/42 | 1.85/2.25/0.91 · 8.1/9.4 | 1.98/2.08/1.54 · 5.0/7.5 | 0.67 | 15.7 / 16.4 | 2 / 3 / 6 |
| 25 | 40 | 1.87/2.64/0.54 · 27/36 | 1.89/2.33/0.90 · 8.0/10.8 | 0.97/1.65/1.29 · 5.1/12.4 | 0.71 | 15.6 / 15.9 | 0 / 3 / 5 |
| 25 | 50 | 1.82/2.70/0.00 · 27/158 | 1.91/2.35/0.00 · 7.2/**288** | 0.82/0.76/0.04 · 4.6/228 | 0.73 | **0 (no plan)** | 0 / 0 / 3 |
| 40 | 20 | 2.00/1.31/0.60 · 28/45 | 1.92/1.20/0.80 · 7.9/10.1 | 2.55/1.58/2.27 · 5.6/21.4 | 0.73 | 14.9 / 16.2 | 3 / 6 / 7 |
| 40 | 30 | 1.85/1.37/0.61 · 28/38 | 1.63/1.32/0.93 · 8.2/10.0 | 1.84/1.05/2.02 · 5.1/8.1 | 0.73 | 15.6 / 16.2 | 0 / 3 / 6 |
| 40 | 40 | 2.03/1.41/0.57 · 26/36 | 1.69/1.28/1.09 · 7.5/14.1 | 0.64/0.72/1.78 · 5.0/21.3 | 0.73 | 15.6 / 15.8 | 0 / 1 / 3 |
| 40 | 50 | 2.15/2.82/0.00 · 25/26 | 1.34/1.64/0.00 · 6.5/23.6 | 0.17/0.47/0.00 · 5.6/28.1 | 0.82 | **0 (no plan)** | 0 / 0 / 3 |

- **Hypothesis confirmed, but through drop more than bend.**
  - Drop 25–40 mm raises the fraction of drag waypoints at full planned press from 0.33 to 0.58–0.73 and doubles thin
    yield.
  - Bend alone gets 0.40 at 30° and 0.53 at 40°.
  - Even the stiff force drops (54 → 27 N at low10), because the dish rides the floor instead of the claw lifting it
    off.
- **Drop 25 / bend 20 is the pick.**
  - Best thin yield at 20% that keeps the feeding pose of the current spoon. It is also the best low10 (2.54 g) and has
    no full-pile regression.
  - **Drop 40 loses with the tip 10 mm low** (1.2–1.4 g). The dish digs in and the cap stalls the drag. Its 10% cap has
    21 N outliers.
- **Bend 50°: drop it.** No full-pile plan (the claw hits), only 3/9 mouth targets reachable even with the tip 20° up, and a 288 N outlier at drop 25 /
  low10 (the planner/physics mismatch). Bend 40°: no mouth target reachable with a level dish.
- **(c) Feeding check** (`out/feed.json`).
  - **Setup:** IK with the dish centre at the mouth target, x 0.25 / 0.30 / 0.35 m and z 0.25 / 0.30 / 0.35 m above the
    table. The spoon points radially at pitch −20…+20° in 5° steps. The face is a 5 cm sphere touching the target from
    beyond.
  - **What binds is wrist-flex range, not the face.** At a level dish the claw points down by the bend angle, so the
    wrist must flex (bend) further. Reach fails first at the high targets: z 0.35 m needs the tip raised 15–20° even
    with the current spoon.
  - **Claw clearance is never the problem:** 33–49 mm from the face sphere for every design. The neck plus dish keep the
    claw ≥ 3 cm back.
  - **Claw angle at a level dish = −bend:** −20° for the current spoon and drop 25 / bend 20, −28 to −30° at bend 30.

## 3. Thin-layer emptying (16 thin scenes, 1501 beans total, 8 scoops each)

Each round: privileged entry on the current beans, floor-following scrape at press 3 mm with the 20% cap. Lifted,
spilled and out-of-bowl beans are removed, and the next round starts from the resulting state. No tip error.

| spoon | g / scoop, rounds 1–8 (mean over scenes) | beans left after 8 | peak force median / max |
|---|---|---|---|
| current (drop 10, bend 20) | 0.84, 0.81, 0.36, 0.41, 0.46, 0.59, 0.49, 0.49 | **1364 / 1501 (91%)** | 8–10 / 13.2 N |
| drop 25, bend 20 | 1.84, 1.42, 1.35, 1.27, 1.38, 0.98, 0.84, 1.11 | **1186 / 1501 (79%)** | 4.7 / 10.0 N |

- The normal scoop gets 0 g on these layers (unplannable), i.e. 100% left.
- For reference, the full-bowl emptying at real margins left 60% after 40 scoops (628 / 1050).
- A thin layer of about 94 beans per bowl comes out at 1–3 beans per scoop.

## 4. Keyframes

![drop 25 / bend 20, thin 14, cap 20%, press 3 mm, no error](out/key_d25_b20_thin14_cap20_p3_none.png)

- Drop 25 / bend 20 spoon, thin scene 14, 20% torque cap, press 3 mm, no tip error: **3.6 g, 4.5 N peak** (filtered).
  Side camera. Panels: insert end, mid-drag, lift, hold.
- Same scene with the tip 10 mm low (`out/key_d25_b20_thin14_cap20_p3_low10.png`): 4.7 g at 10.9 N.

## Caveats / what broke

- **Idealised servo:** exact torque clamp. A real STS3215 torque limit acts through its current loop with its own
  dynamics, and its 0–1000 register's linearity is unknown. Bench-test: measure the force at the spoon vs the register
  value and the free-air sag at 15–25% before trusting any number here.
- **Force metric:** the sum of spoon–bowl contact normal forces with a 50 ms low-pass. Raw peaks run 1–5 N higher.
  Beans pinched between spoon and floor are not counted.
- **Privileged entries,** one rollout per cell, no jitter. Thin cells are noisy at about ±0.3 g. The geometry table
  re-picks entries per spoon, so yield differences include easier entries (25–27 feasible of 35 for drop ≥ 25, against
  20 for the current spoon).
- **Full-pile check:** no abort, motions not re-optimised per design. It is enough to show "no regression", not to
  rank designs.
- **Feeding check:** kinematic only. Claw and face sphere; arm links and the wrist camera body other than the claw
  points are not checked; no dynamics.
- **Broke:**
  - One exp-1 GPU batch (3 thin scenes) crashed on an off-by-one in the tip-deflection frame count. Fixed and re-run.
  - Lift-phase lag with the cap (3–5 cm) is real in sim and needs a lift-time policy on the robot.
  - The drop-25 / bend-50 design had a 288 N contact outlier.

## Files

- `thin.py`: all experiments. Subcommands:
  - `grav`: gravity check;
  - `grid`: exp 1;
  - `feed`: feeding IK;
  - `geo`: exp 2;
  - `seq`: exp 3;
  - `render` / `renderimg`: keyframes.

  It imports `~/soft_scrape/soft.py` and `~/transic_sim/transic.py`. No tracked file was modified.
- `report.py`: builds `out/tables.md` (all presses, medium, joint loads, lift forces, geometry).
- `out/cap_grid.jsonl`, `out/geo_thin.jsonl`, `out/geo_full.jsonl`, `out/seq_*.jsonl`, `out/grav.json`,
  `out/feed.json`: raw data.
- Remote copies are in `~/thin_layer_fixes/` on Macchiato.
