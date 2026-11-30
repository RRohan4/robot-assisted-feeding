# Tilt-assisted last-layer scooping: morning summary (2026-11-20)

**All of this is sim** (MuJoCo Warp, capsule beans, bean friction 0.5 unless noted). The bowl tilt is held by a rigid
kinematic pose (a wedge), not by a second arm. Data comes from 25 thin or near-empty scenes, unless noted.

## Bottom line

**Tilt the near-empty bowl 15° on a wedge, with the low side diagonally away from the scooper (azimuth −45°), and use
the plain radial floor scrape with the printed drop-10 spoon.** Over 10 scoops this lifts **about 40%** of the last
layer. Flat lifts about 18%. It still lifts **33–44%** under realistic wedge-placement errors (tilt ±3°, wedge
direction ±10°, bowl ±1 cm). No new spoon print is needed.

| 10-scoop emptying (printed drop-10 spoon) | beans lifted |
|---|---|
| **15° tilt, azimuth −45°, robust recipe, nominal** | **40%** |
| same, tilt +3° / −3° | 44% / 36% |
| same, wedge direction +10° / −10° | 38% / 40% |
| same, bowl x +1 / −1 cm | 40% / 35% |
| same, bowl y +1 / −1 cm | 37% / 33% |
| flat (tuned radial scrape), nominal / bowl x −1 cm | 18% / 18% |

**Why it works.** On a flat bowl the yield decays: about 1.3 g on the first scoop, then about 0.7 g. Once the spoon
has cleared its spot, the remaining beans are too spread out. On the tilted bowl the beans slide back to the low point
after every scoop, so the yield stays at **about 1.5–2.3 g per scoop for all 10 scoops**.

## How we got here (overnight)

1. **Exp 5c** (roll-scoop debugging). Three bugs were found and fixed:
   - the dish never reached the floor;
   - the roll sign was inverted;
   - the scoop aimed at the wrong pool point.

   The lip-down roll-scoop then works, but only on sideways tilts (about 1.4 g per scoop). The corner-only roll, the
   dustpan and the flick get 0 g.
2. **Fair flat baseline:** the tuned flat radial scrape empties 18–20% in 10 scoops.
3. **Printed spoon on diagonal tilts:** it works. 15° at azimuth −45° gives 43%, and 10° gives 37%.
4. **Tilt map** (drop-25 spoon), over azimuth ±22/±45/±68° and tilt 5/10/15°:
   - the diagonal-away tilts win, at 31–38%;
   - toward-the-scooper tilts and steep near-sideways tilts can't be planned (the claw or camera hits the rim).
5. **Progressive tilt** (start 5°, add 3° every 2 scoops): worse. Once the tilt passes about 17°, the plan becomes
   infeasible and the yield drops to 0. A fixed 10° tilt over 15 scoops lifts 49%.
6. **Drop-40 spoon:** no gain (38%).
7. **Robustness of the first tuned recipe** (drop-25, margin 3.6 mm): it fell to 0 g under +2° tilt or a −1 cm bowl
   shift, because the claw or camera hit the rim (12–75 N arm-bowl force).
   - Margin sweep: the drop-25 spoon stays fragile at any margin.
   - **The printed drop-10 spoon at 15° stays robust** with a 4–8 mm margin. A 16 mm margin is too much: the dish
     never reaches the floor.
8. **Robust recipe search:** 12 candidates around the best printed-spoon recipe, each scored on its worst case over 9
   setup errors. Winner (candidate 9), in the planner's parameters:

   | parameter | value |
   |---|---|
   | dr | −5.6 mm |
   | dt | −1.7 mm |
   | press | 1.8 mm |
   | d0 | −0.8° |
   | margin | 7 mm |
   | drag L | 40 mm |
   | torque cap | 20% |
   | entry | the bowl's geometric low point |

   That gave the table above.
9. **Roll-scoop as a finisher** after scoop 6: worse (27–28% against 38%).

## Stress test: twice the errors, 20 scoops (13 scenes)

| condition | lifted after 5 / 10 / 15 / 20 scoops |
|---|---|
| nominal | 21% / 42% / 56% / **66%** |
| tilt +6° / −6° | 63% / 49% after 20 |
| wedge direction +20° / −20° | 56% / 60% after 20 |
| bowl x +2 cm / −2 cm | 49% / 46% after 20 |
| bowl y −2 cm | 47% after 20 |
| **bowl y +2 cm** | **21% after 20** (10% after 10, worse than flat) |

- Twenty scoops on the wedge clear about two-thirds of the last layer.
- The recipe tolerates large tilt and wedge-direction errors.
- It is **sensitive to one direction of bowl offset: +2 cm in sim y**. Keep the bowl within about 1 cm of its nominal
  spot, using a fixture or wrist-camera localisation. A fix attempt (bigger margin, entry shift) is in the next
  section.

## 20-scoop flat baseline and the y fix (13 scenes)

| condition | lifted after 5 / 10 / 15 / 20 scoops |
|---|---|
| **flat (tuned radial scrape)** | 11% / 19% / 24% / **28%** |
| wedge 15°, nominal, margin 7 mm | 21% / 42% / 56% / **66%** |
| wedge 15°, nominal, margin 10 mm | 21% / 41% / 55% / 64% |
| bowl y +2 cm, base recipe | 21% after 20 |
| bowl y +2 cm, margin 10 mm | 22% after 20 |
| **bowl y +2 cm, entry shifted dt +8 mm** | **54% after 20** |
| bowl y +2 cm, entry shifted dt −8 mm | 1% after 20 |

- Over 20 scoops the wedge clears **2.4× as much as flat** (66% against 28%).
- The y +2 cm failure is an **entry-point miss, not a clearance problem.** Shifting the entry 8 mm with the bowl
  offset recovers it. On hardware, this means locating the bowl (wrist camera) and moving the entry with it.
- A 10 mm margin costs almost nothing (64% against 66%) and gives more rim clearance.

## Final pick: a fixed entry shift for an unlocated bowl (13 scenes, margin 10 mm)

| recipe | nominal (10 / 20 scoops) | y +2 cm | y −2 cm | x −2 cm | worst, 20 scoops |
|---|---|---|---|---|---|
| dt +4 mm | 39% / 62% | 39% | 41% | 49% | 39% |
| **dt +8 mm** | 41% / **61%** | 53% | 39% | 50% | **39%** |

Over 20 scoops, flat clears 28%.

**Recommended recipe: dt = +6.3 mm absolute** (the robust recipe's −1.7 mm plus 8), **margin 10 mm**. Over 20 scoops
it clears 61% with the bowl where planned, and at least 39% with the bowl up to 2 cm off in any direction tested. Both
beat flat (28%).

## Final recipe check (dt +6.3 mm, margin 10 mm; 13 scenes)

| condition | lifted after 10 / 15 / 20 / 30 scoops |
|---|---|
| wedge 15° (planned) | 40% / 52% / 60% / **70%** |
| wedge actually 12° | 37% / 50% / 60% / 71% |
| wedge actually 18° | 36% / 47% / 54% / 62% |
| bean friction 0.3 | 38% / 51% / – / – |
| bean friction 0.7 | 44% / 56% / – / – |

- The recipe holds within ±3° of wedge angle and across bean friction 0.3–0.7.
- Thirty scoops clear about 70% of the last layer.

## Headline confirmation (final recipe against flat, all 25 scenes, 20 scoops)

| | lifted after 5 / 10 / 15 / 20 scoops | g/scoop, scoops 1–5 | g/scoop, scoops 16–20 |
|---|---|---|---|
| **wedge 15°, final recipe** | 22% / 41% / 53% / **62%** | 1.7–2.3 | 0.6–0.85 |
| flat | 10% / 17% / 22% / **26%** | 0.8–1.4 | 0.3–0.5 |

**The wedge clears 2.4× as much as flat over 20 scoops, on all 25 scenes.** The per-scoop yield also roughly doubles
late in the sequence, once only scattered beans are left.

## What to test on the real robot

1. **Wedge:** put the bowl on a rigid wedge, 15° (anywhere in 12–18° is OK), with the low side diagonally away from the
   scooper, about 45° off its radial line, toward the side the spoon's side lip faces (azimuth −45° in sim).
2. **Spoon and motion:** use the printed spoon (drop 10, bend 20, sideways mount) and the radial floor scrape (V10):
   - entry at the bowl's lowest point, about 43° nose-down;
   - entry offsets dr −5.6 mm and dt +6.3 mm;
   - 40 mm drag, 2 mm press;
   - 10 mm claw/camera margin;
   - 20% torque cap on shoulder lift, elbow and wrist flex.
3. **Measure:** run 10–20 scoops and count the beans left. Then repeat flat with the same bean count.
4. **Expected (sim):** 41% against 19% lifted after 10 scoops, and 61% against 28% after 20.

   If the claw or camera touches the rim, increase the margin first (up to about 12 mm). Above about 16 mm the dish
   stops reaching the floor.
5. **Second arm:** only after the wedge test passes. It must clamp the bowl rigidly; a lift-only hook loses the bowl
   within 1–3 scoops (Exp 3).

## Caveats

- **Sim only.** Capsule beans of one size; idealised servos; an exact torque clamp. The real tip error is about 1 cm.
  Only ±1 cm was tested here (and ±2 cm in the stress run below).
- **Entry point.** It uses the known geometric low point of the wedge-tilted bowl. That's deterministic for a fixed
  wedge, but needs the bowl's real position (wrist camera or a fixture).
- **Friction.** It was tested at 0.3 and 0.7 on the earlier drop-25 recipe: 37% and 41%. The real kidney-bean value
  is unknown.

## Files

All in `experiments/bimanual_tilt/`:
- `RESULTS_overnight.md` (items 1–7);
- `RESULTS_exp5c.md`;
- `RESULTS.md` (Exp 1–4);
- keyframes in `out8/`.

Raw data, and the scripts `tilt9.py`, `tilt10.py`, `tilt11.py` and `tilt12.py`, are on Macchiato in
`~/bimanual_tilt/out9_*`, `out10*` and `out11`.
