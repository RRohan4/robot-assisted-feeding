# High-tilt pooling (2026-11-28) — SIM ONLY

**Everything here is simulation** (MuJoCo Warp on Macchiato). No robot moved and no serial port was opened.

**Question.** If the bowl arm tilts the bowl about its foot to 30–70° with no shaking:

- Do the beans slide into the low corner (where the floor meets the wall on the low side)?
- At what tilt do beans spill over the low rim?
- Does a slow ramp behave differently from a fast raise?
- Does lowering back to 30° keep the pile in the corner?

## Setup

The study reuses `~/bimanual_tilt/bt.py`:

- **Bowl:** the real scanned profile, about 6.8 cm deep inside with an 8.7 cm rim radius.
- **Tilt:** `tilt_tf` rotates the bowl about a hinge on the foot rim of the low side. It then lifts the bowl so its rounded
  outer wall never goes below the table, so the bowl effectively rolls onto its outer wall. The hinge rises 3 mm at 30°,
  10 mm at 50° and 22 mm at 70° (`out/geom.md`).
- **Beans:** capsules, 3.5 mm radius and 4 mm half-length, 0.5 g, friction 0.5 (as in `config/scoop_sim.json`).
- **Bowl motion:** the bowl is a kinematic (mocap) body that follows θ(t) step by step.
- **Low side:** +x. The bowl is axisymmetric, so which side is low does not change the pooling.
- **Fills:**
  - `n20`: 20 beans scattered (near-empty).
  - `n150`: 150 beans scattered (thin layer).
  - `n450`: transic "medium" pile.
  - `n1050`: transic "full" pile.
- **Repeats:** 3 seeds for each cell.

**Schedules.** Every schedule starts with 1 s flat.

| name | motion |
|---|---|
| `slow` | cosine ramp at an average of 5°/s up to θ, then hold 3 s |
| `fast` | **instant** raise with the beans carried rigidly (the limit of a raise too fast for any bean to slip), then hold 3 s |
| `*_lower` | the same raise, hold 1 s at θ, lower to 30° at 5°/s, hold 3 s |

At the end of each hold the median bean speed is at most 4 mm/s, so the beans have settled.

**Why the fast raise is instant.** A finite fast ramp (60–90°/s) on the kinematic bowl pushed beans *through* the bowl
shell. In MuJoCo a mocap body has zero contact velocity. The leak showed up as 8–28% "spill" on the high side even at
20°, so those runs were discarded. With the rigid-carry version, high-side leak is 0–1% everywhere; the tables show it in
parentheses.

**Metrics** (bowl frame; "corner" = the low-side point where the inner wall first gets steeper than 45°, at r = 63 mm,
60 mm below the rim):

- **pooled < d:** the fraction of beans whose centre is within d of the corner.
- **left on high half:** the fraction of beans still in the bowl on the high half (x < 0).
- **spilled:** the fraction of beans outside the bowl.
- **corner pile depth:** the top of the beans within 3 cm of the corner, minus the lowest inner-surface point. For the
  450 and 1050 fills this saturates near 30–33 mm because of the 3 cm radius.

## Geometry (`out/geom.md`)

**Inner wall angle vs horizontal:**

| r (mm) | 50 | 55 | 60 | 65 | 70 | 75 | 80 | 83 |
|---|---|---|---|---|---|---|---|---|
| angle (°) | 15 | 23 | 37 | 51 | 54 | 63 | 70 | 79 |

The rim top is rounded: 38° at 85 mm and 6° at 86.5 mm.

**Low-side rim lip height above the lowest inner point:**

| tilt (°) | 0 | 30 | 40 | 50 | 55 | 60 | 70 | 75 |
|---|---|---|---|---|---|---|---|---|
| lip height (mm) | 68 | 41 | 30 | 20 | 16 | 11 | 4 | 1 |

Above about 55° the lower corner wall (51–63°) slopes downward. The pool then moves up into the steep band just under
the rim, so the margin against spilling collapses.

## Main table: slow 5°/s ramp, then hold

Each cell is pooled < 3 cm / left on high half / spilled / corner pile depth (mm). The 2 cm and 4 cm columns are in
`out/tables.md`.

| tilt | n20 (near-empty) | n150 (thin layer) | n450 (medium) | n1050 (full) |
|---|---|---|---|---|
| 20 | 35% / 5% / 0% / 11 | 23% / 21% / 0% / 18 | 18% / 24% / 0% / 32 | 8% / 32% / 0% / 33 |
| 30 | 60% / 0% / 0% / 12 | 32% / 11% / 0% / 21 | 19% / 13% / 0% / 33 | 9% / 23% / 0% / 33 |
| 40 | 70% / 0% / 0% / 13 | 37% / 2% / 0% / 23 | 20% / 6% / 0% / 31 | 10% / 15% / 2% / 31 |
| 45 | 68% / 0% / 0% / 14 | 37% / 0% / 0% / 23 | 20% / 4% / 0% / 31 | 10% / 10% / 8% / 32 |
| 50 | 75% / 0% / 0% / 13 | 38% / 0% / 0% / 23 | 20% / 2% / 0% / 30 | 10% / 6% / 16% / 32 |
| 55 | 78% / 0% / 0% / 14 | 38% / 0% / 0% / 23 | 20% / 1% / 0% / 33 | 10% / 3% / 25% / 33 |
| 60 | 72% / 0% / 0% / 13 | 38% / 0% / 0% / 27 | 19% / 0% / **3%** / 33 | 9% / 1% / 32% / 34 |
| 70 | 70% / 0% / 0% / 16 | 37% / 0% / 0% / 33 | 18% / 0% / **15%** / 37 | 9% / 0% / 39% / 37 |

For 20 beans, 92–100% are within 4 cm of the corner from 40° up. For 150 beans, about 60% are within 4 cm. 150 beans
take more room than a 3 cm ball, so the useful signal for the larger fills is the **left on high half** column: it
reaches 0 at about 45° for n150 and about 60° for n450.

## Lowering back to 30° (slow up, hold 1 s, down at 5°/s)

Each cell is pooled < 3 cm / left on high half / spilled, measured at 30° after lowering. The first column is a slow
ramp straight to 30° for comparison.

| fill | straight to 30 | max 40 → 30 | max 50 → 30 | max 55 → 30 | max 60 → 30 | max 70 → 30 |
|---|---|---|---|---|---|---|
| n20 | 60 / 0 / 0 | 67 / 0 / 0 | 80 / 0 / 0 | 73 / 0 / 0 | 82 / 0 / 0 | 90 / 0 / 0 |
| n150 | 32 / 11 / 0 | 36 / 3 / 0 | 38 / 0 / 0 | 40 / 0 / 0 | 40 / 0 / 0 | 42 / 0 / 0 |
| n450 | 19 / 13 / 0 | 20 / 8 / 0 | 20 / 5 / 0 | 20 / 4 / 0 | 20 / 2 / 2 | 19 / 0 / 17 |
| n1050 | 9 / 23 / 0 | 10 / 19 / 1 | 10 / 13 / 9 | 10 / 9 / 18 | 9 / 6 / 30 | 9 / 0 / 48 |

**Lowering keeps the pile pooled.** "Pooled < 3 cm" just before lowering and after lowering are within a few points.
For example, n150 at 55° goes from 37% to 40%. The pile does not slide back up at 30°, because 30° is still steeper
than the beans' slip angle on the floor.

Raising past 30° and then lowering also beats going straight to 30°: fewer beans stay stranded on the high half, and
for near-empty bowls the pool is tighter.

## Fast (instant, rigid carry) vs slow ramp

- **Spill:** about the same as slow for 20–450 beans. Spill starts at about 60–70° (2% at 70° for n20 and n150; 2% at
  60° and 15% at 70° for n450). The full bowl spills *less* when raised instantly (1/6/16/22% at 45/50/55/60°, against
  8/16/25/32% slow).
- **Pooling, near-empty bowl:** the instant raise pools tighter at 40–45° (87% within 3 cm, against 70%). Above 55° the
  beans slide fast and overshoot past the corner toward the rim, and pooling within 3 cm falls to 57% at 60° and 32% at
  70°. The slow ramp keeps 70–78%.
- **Pooling, thin and medium layers:** the instant raise leaves more beans on the high half at 20–30° (40% against 21%
  for n150 at 20°), and matches slow from 45° up.
- **Overall:** ramp speed matters much less than the maximum angle. Slow is the safer choice at steep angles.

## Recommendation (sim)

- **Maximum tilt with essentially no spill: 55°**, with a slow (about 5°/s) ramp and no shake. This covers near-empty
  through medium fills (≤ 450 beans):
  - 0% spill in every seed;
  - 0–1% of beans left on the high half;
  - 16 mm of rim-lip margin.
- 60° is still 0% spill for ≤ 150 beans, but n450 starts spilling (3%) and the lip margin is only 11 mm.
- A **full bowl** must stay at **≤ 35–40°**: 2% spill at 40° and 8% at 45°.
- **Then lower to 30°.** The pile stays in the corner, and the result is better than tilting straight to 30°. This is
  the suggested motion for last-bean scooping: up to 50–55° at 5°/s, hold about 1 s, down to 30° at 5°/s.

## Caveats

- This is sim only. The bowl is kinematic, so the bean–bowl friction coupling during motion is approximate. This is why
  the fast raise is modelled as rigid carry.
- The tilt model lets the bowl roll onto its rounded outer wall, so the pivot moves outward with tilt. A fixed hinge at
  the foot would give a slightly different bowl height.
- The glued wheel on the rim is not modelled. In the real rig the wheel side rises.
- Results come from 3 seeds for each cell, with bean friction 0.5. The spill onset depends on the friction angle, so
  check it against real beans.
- Not checked here: whether the spoon or claw can reach a corner pool at 30° or 55°. Earlier work found the scoop
  planner becomes infeasible above about 17–25°.

## Files

- `hp.py`: the study (`geom`, `run FILL SCHED`, `report`, `render`).
- `run.sh`: the self-contained Macchiato driver (tmux). The full sweep took about 25 min on the 3090 Ti.
- `out/tables.md`: every schedule and fill, with all metrics.
- `out/metrics.json`: per-world metrics.
- `out/geom.md`: wall angles and rim-lip heights.
- Keyframes (columns: flat, mid-ramp, top, after lowering; top row = side view, low side on the right; bottom row = view
  into the bowl from the low side, low corner at the bottom of the image):
  - `out/key_n20_slow_lower_55_s0.png`
  - `out/key_n150_slow_lower_55_s0.png`
  - `out/key_n450_slow_lower_55_s0.png`
  - `out/key_n150_slow_30_s0.png`: straight to 30°, for comparison
  - `out/key_n1050_slow_55_s0.png`: full bowl at 55°, showing the spill
- The raw snapshots (`*_*.npz`) are only on Macchiato, in `~/high_tilt_pool/out/`.
