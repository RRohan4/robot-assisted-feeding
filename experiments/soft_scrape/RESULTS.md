# Soft-servo floor scrape pilot (sim only), 2026-11-17

**Everything here is MuJoCo Warp sim (capsule beans, idealised position servos), not the robot.** Chosen sideways spoon
(drop 10 mm, bend 20°, neck 31 mm), bowl 0.30 m, transic_sim scenes: thin scenes 0–15, medium scenes 0–7.

## Verdict

- **No softness/press pair gives thin-layer yield with force below ~5 N when the tip is 10 mm lower than modelled.**
  The softest setting that still scoops on thin layers (kp ×1/64 on shoulder lift + elbow + wrist flex) has a median
  sustained contact force of 12–21 N at +10 mm, max 19–29 N. At ×1/128 the median drops to about 7–8 N, but the
  servos lag and sag so much that the nominal thin yield falls to about 0.1–0.2 g.
- **Thin-layer yield does not come from the press.** It comes from letting the spoon reach the floor at all: with the
  spoon-to-bowl margin set to 0 and the dish *following the floor contour*, every thin scene is plannable (16/16,
  against 0/36 for the current scoop) and gets about 1 g at kp ×1, press 0. Pressing deeper adds nothing (stiff: it
  lowers yield, 0.97 → 0.56 g; ×1/8: 1.17 → 1.30 g). But at kp ×1 that scrape already carries 13 N of sustained
  contact (max 22 N) at press 0, so it would trip the 8 N abort.
- **Is the force bounded and linear when soft?** Roughly yes from ×1/32 down. At ×1/64 the median goes 5 → 7 → 7 → 9 N
  for 0/3/6/10 mm press and 12 → 14 → 18 → 21 N with the tip 10 mm low. That is about 0.8 N per mm of overtravel, or
  roughly 0.8 kN/m. **Stiff (×1 to ×1/8) is not linear.** It jumps to 30–55 N at 3 mm and plateaus at 50–62 N, where
  shoulder lift, elbow and wrist all sit at the 2.94 N·m torque limit. So the stiff force is bounded only by the servo
  torque limit.
- **The ×1/2 to ×1/8 range is too stiff to matter.** The tip's vertical stiffness at kp ×1 is about 11 kN/m, and ×1/8
  on all three pitch joints still gives about 1.4 kN/m (about 18 N at 13 mm). The task asked for ×1/8 at most, so I
  added ×1/32, ×1/64 and ×1/128.

Bottom line: in sim, soft servos turn a 50–60 N torque-limited crash into a 10–20 N press, but not into a ≤ 5 N press
across ±1 cm of tip error while still scooping. Getting there needs a tip-height measurement (touch-off) or a torque
cap (the STS3215 torque-limit register, which this test did not model), not lower kp alone.

## What was run

- **Motion.** `soft.py` → `PressPlanner`, a copy of `Planner.plan`. It keeps the current insert → drag → lift. The insert
  end and every drag waypoint put the spoon's lowest point at `floor − press`, following the bowl contour rather than
  a flat drag that can only be raised. Spoon-to-bowl margin = −press. Claw and camera margins stay at the real
  **20 / 25 mm**. Lift waypoints use a +4 mm spoon margin. Motion parameters are the transic base (α 39.3°, sweep 50 mm,
  pitch timing 0.21, extra pitch 2.5°).
- **Entry.** Per scene, a privileged choice among 35 entries (dx −45…+15 mm, dy ±30 mm). It is the feasible entry
  whose drag path passes the most beans, fixed across all kp / press / error cells.
- **Softness.** The ctrl kernel sets `ctrl = q + s·(target − q)`. For a MuJoCo position actuator this equals kp·s,
  which is exactly what `overnight.py` `kp_scale` does (the "servos 2×/4× softer" path). Doing it in the kernel allows it
  per world and per step.
  - Kv (2.73) and the ±2.94 N·m force limit are unchanged.
  - Softness ramps in over 0.15 s at the insert start, stays on through the drag and the first 0.4 s of the lift, then
    ramps out over 0.15 s.
  - A first version re-stiffened while the arm was still commanded below the floor, which gave stiff-arm spikes at
    every kp. That data is kept in `out/grid_v1_rampbug.jsonl` on Macchiato.
- **Which joints.** The probe (`soft.py probe`, mid-drag pose) gave these values:

  | joint | lever for vertical tip motion | gravity torque | vertical tip stiffness, this joint alone at ×1 |
  |---|---|---|---|
  | shoulder lift | 167 mm/rad | 0.22 N·m | 36 kN/m |
  | elbow | 228 mm/rad | 0.45 N·m | 19 kN/m |
  | wrist flex | 93 mm/rad | 0.09 N·m | 116 kN/m |
  | pan | ≈ 0 | – | – |
  | wrist roll | 7 mm/rad | – | – |

  - Compliance adds in series, so softening the wrist alone does almost nothing: ×1/8 still gives 6.7 kN/m.
  - I first ran elbow + wrist flex on 2 scenes (`out/mini_softJ23.jsonl`). The force did not drop: 38–56 N at every kp,
    with shoulder lift saturated (τ = 1.0) and deflected 0.05–0.1 rad.
  - So the main grid softens **shoulder lift + elbow + wrist flex**. Pan and wrist roll stay stiff, because they hardly
    move the tip vertically.
  - On 2 scenes, the 3-joint set gives 4–14 N at ×1/32–×1/64, against 33–42 N for 2 joints (`out/mini_softJ123.jsonl`).
- **Grid.**
  - kp ×{1, 1/2, 1/4, 1/8, 1/32, 1/64, 1/128}, press {0, 3, 6, 10} mm.
  - Tip error {none, low10, high10}: `ik.correction` dz = ∓10 mm. low10 means the true tip is 10 mm *lower* than
    modelled (the force danger); high10 means 10 mm higher (the yield danger).
  - 16 thin and 8 medium scenes, plus a side check of 8 thin scenes at sim claw margins (6 / 15 mm).
  - 2688 worlds in total, about 30 min on the GPU. The abort was off.
- **Recorded.**
  - Grams lifted (beans > 2 cm above the rim after the 2 s hold).
  - Peak spoon–bowl normal force (sum over contacts), both raw per step and with a 50 ms low-pass. The tables use the
    low-pass value: the raw peak includes one-step capsule-contact spikes and runs 0–10 N higher.
  - Peak |actuator force| / limit and peak |cmd − q| per joint during insert + drag.
  - Force during the lift.
  - All worlds were finite and there were no GPU failures.
- **Variant dropped.** "Drag toward the wall and pitch up along it" (sweep 70 mm, all pitch during the drag) was easy to
  express, but in the smoke run the 20 mm claw margin kept the spoon ≥ 21 mm above the floor along the whole path, so it
  got 0 g and 0 N. I dropped it.

## 1. Grams, thin layer (16 scenes)

The current scoop gets 0 g on thin layers at both real and sim margins (unplannable, transic E1). On medium it gets
1.5 g at real margins.

**grams, tip error none**

| kp \ press | 0 mm | 3 mm | 6 mm | 10 mm |
|---|---|---|---|---|
| ×1 | 0.97 | 0.79 | 0.61 | 0.56 |
| ×1/2 | 1.22 | 0.84 | 0.78 | 0.58 |
| ×1/4 | 1.10 | 0.97 | 0.93 | 0.71 |
| ×1/8 | 1.17 | 1.35 | 1.33 | 1.30 |
| ×1/32 | 1.13 | 1.17 | 1.14 | 1.13 |
| ×1/64 | 1.02 | 0.97 | 0.96 | 0.92 |
| ×1/128 | 0.09 | 0.09 | 0.22 | 0.16 |

**grams, tip error low10**

| kp \ press | 0 mm | 3 mm | 6 mm | 10 mm |
|---|---|---|---|---|
| ×1 | 1.52 | 1.40 | 1.45 | 1.14 |
| ×1/2 | 1.36 | 1.42 | 1.52 | 1.35 |
| ×1/4 | 1.54 | 1.63 | 1.60 | 1.71 |
| ×1/8 | 2.22 | 2.11 | 1.99 | 1.98 |
| ×1/32 | 1.30 | 1.26 | 1.50 | 1.31 |
| ×1/64 | 0.44 | 0.53 | 0.75 | 1.29 |
| ×1/128 | 0.50 | 0.61 | 0.72 | 1.00 |

**grams, tip error high10**

| kp \ press | 0 mm | 3 mm | 6 mm | 10 mm |
|---|---|---|---|---|
| ×1 | 0.02 | 0.10 | 0.16 | 0.30 |
| ×1/2 | 0.02 | 0.10 | 0.16 | 0.25 |
| ×1/4 | 0.06 | 0.13 | 0.22 | 0.41 |
| ×1/8 | 0.06 | 0.19 | 0.25 | 0.42 |
| ×1/32 | 0.29 | 0.42 | 0.45 | 0.61 |
| ×1/64 | 0.37 | 0.49 | 0.59 | 0.48 |
| ×1/128 | 0.15 | 0.07 | 0.17 | 0.13 |

- About 55% of thin scenes give > 0.3 g at any kp ≤ ×1/64.
- The scene with the most beans gave 4.4 g (scene 12, ×1/32, press 6 mm).
- The sim-claw-margin side check (6 / 15 mm) is about the same: 0.5–1.6 g nominal (see `out/tables.md`). The claw
  margin is not what limits yield once the spoon follows the floor. The spoon is at full planned press for only about
  30% of the drag at real claw margins and about 40% at sim claw margins; the claw lifts it for the rest.

## 1b. Grams, medium (8 scenes)

**grams, tip error none**

| kp \ press | 0 mm | 3 mm | 6 mm | 10 mm |
|---|---|---|---|---|
| ×1 | 9.49 | 9.00 | 8.94 | 9.25 |
| ×1/2 | 8.60 | 8.91 | 8.42 | 8.57 |
| ×1/4 | 9.07 | 8.87 | 8.62 | 8.83 |
| ×1/8 | 9.64 | 9.75 | 9.58 | 9.63 |
| ×1/32 | 6.66 | 7.06 | 7.01 | 7.23 |
| ×1/64 | 3.21 | 3.32 | 3.04 | 3.06 |
| ×1/128 | 5.16 | 4.86 | 4.14 | 3.27 |

**grams, tip error low10**

| kp \ press | 0 mm | 3 mm | 6 mm | 10 mm |
|---|---|---|---|---|
| ×1 | 12.21 | 12.45 | 12.34 | 12.02 |
| ×1/2 | 12.12 | 12.74 | 12.23 | 11.83 |
| ×1/4 | 12.54 | 12.48 | 12.32 | 12.67 |
| ×1/8 | 12.39 | 12.10 | 12.67 | 11.88 |
| ×1/32 | 8.97 | 9.21 | 9.37 | 8.93 |
| ×1/64 | 10.61 | 10.50 | 10.47 | 9.93 |
| ×1/128 | 11.45 | 11.08 | 11.65 | 11.90 |

**grams, tip error high10**

| kp \ press | 0 mm | 3 mm | 6 mm | 10 mm |
|---|---|---|---|---|
| ×1 | 3.20 | 3.71 | 3.77 | 3.65 |
| ×1/2 | 3.06 | 4.06 | 4.64 | 4.71 |
| ×1/4 | 3.87 | 4.07 | 4.67 | 4.75 |
| ×1/8 | 4.25 | 4.73 | 4.75 | 4.77 |
| ×1/32 | 3.94 | 4.37 | 4.24 | 4.48 |
| ×1/64 | 0.50 | 0.45 | 0.39 | 0.34 |
| ×1/128 | 0.17 | 0.05 | 0.14 | 0.17 |

- Following the floor at a spoon margin of 0 or below gives about 9 g on medium, against the current 1.5 g.
- That lines up with the transic E1 finding that "deeper + tighter" is what helps. The entry choice here is privileged,
  so read it as a ceiling.
- Softness of ×1/64 or softer costs medium yield: 3–5 g nominal, and 0.2–0.5 g with the tip 10 mm high, because the soft
  arm lags (wrist error 0.1–0.16 rad) and sags.

## 2. Peak contact force (50 ms low-pass, N, median / max over scenes): thin

**peak spoon–bowl normal force during insert+drag, 50 ms low-pass, N (median / max over scenes), tip error none**

| kp \ press | 0 mm | 3 mm | 6 mm | 10 mm |
|---|---|---|---|---|
| ×1 | 13.1 / 22.5 | 29.6 / 54.4 | 42.3 / 58.1 | 47.6 / 59.0 |
| ×1/2 | 10.2 / 21.6 | 29.8 / 53.7 | 41.8 / 58.0 | 46.3 / 59.0 |
| ×1/4 | 6.3 / 17.8 | 29.3 / 51.1 | 40.4 / 57.5 | 43.9 / 59.5 |
| ×1/8 | 6.5 / 15.7 | 19.7 / 40.4 | 35.4 / 50.5 | 39.9 / 59.4 |
| ×1/32 | 4.3 / 10.4 | 7.5 / 14.7 | 11.5 / 19.3 | 16.9 / 26.6 |
| ×1/64 | 5.1 / 9.7 | 6.6 / 12.4 | 6.7 / 14.6 | 8.5 / 16.7 |
| ×1/128 | 2.9 / 6.7 | 3.4 / 9.0 | 5.7 / 10.5 | 6.9 / 12.2 |

**peak spoon–bowl normal force during insert+drag, 50 ms low-pass, N (median / max over scenes), tip error low10**

| kp \ press | 0 mm | 3 mm | 6 mm | 10 mm |
|---|---|---|---|---|
| ×1 | 52.9 / 60.0 | 53.5 / 61.1 | 55.3 / 61.9 | 55.7 / 61.9 |
| ×1/2 | 51.8 / 60.0 | 52.6 / 61.0 | 55.0 / 62.1 | 55.5 / 61.8 |
| ×1/4 | 49.5 / 60.0 | 50.0 / 61.0 | 53.7 / 62.0 | 55.7 / 62.1 |
| ×1/8 | 45.5 / 59.5 | 46.9 / 60.6 | 51.1 / 61.8 | 53.6 / 62.6 |
| ×1/32 | 18.9 / 29.4 | 26.9 / 36.5 | 33.0 / 46.9 | 37.6 / 52.8 |
| ×1/64 | 11.8 / 19.0 | 13.8 / 20.6 | 17.6 / 25.4 | 21.4 / 29.2 |
| ×1/128 | 7.1 / 12.4 | 7.6 / 14.9 | 7.5 / 16.3 | 8.2 / 18.6 |

**peak spoon–bowl normal force during insert+drag, 50 ms low-pass, N (median / max over scenes), tip error high10**

| kp \ press | 0 mm | 3 mm | 6 mm | 10 mm |
|---|---|---|---|---|
| ×1 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 1.0 |
| ×1/2 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 1.0 |
| ×1/4 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 1.0 |
| ×1/8 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 2.4 |
| ×1/32 | 0.0 / 0.0 | 0.0 / 0.4 | 0.0 / 1.4 | 1.9 / 9.9 |
| ×1/64 | 0.0 / 1.0 | 0.0 / 1.4 | 0.6 / 2.9 | 3.4 / 8.3 |
| ×1/128 | 1.0 / 2.0 | 1.4 / 3.1 | 1.9 / 3.4 | 2.3 / 6.4 |

Medium shows the same pattern, a little lower: ×1/64 gives 2–3 N nominal and 7–16 N at low10; ×1 gives 16–34 N nominal
and 39–49 N at low10.

**peak spoon–bowl normal force during insert+drag, 50 ms low-pass, N (median / max over scenes), tip error low10**

| kp \ press | 0 mm | 3 mm | 6 mm | 10 mm |
|---|---|---|---|---|
| ×1 | 39.4 / 46.5 | 47.1 / 50.9 | 48.7 / 64.6 | 48.8 / 67.7 |
| ×1/2 | 36.6 / 44.2 | 45.9 / 47.9 | 47.8 / 60.0 | 48.1 / 64.4 |
| ×1/4 | 33.5 / 40.3 | 40.9 / 43.7 | 44.2 / 49.7 | 45.7 / 57.5 |
| ×1/8 | 30.9 / 36.6 | 34.9 / 39.1 | 39.3 / 42.2 | 41.6 / 47.6 |
| ×1/32 | 13.5 / 22.6 | 21.2 / 26.9 | 24.1 / 31.5 | 26.8 / 35.5 |
| ×1/64 | 7.3 / 13.3 | 10.3 / 17.4 | 14.3 / 19.1 | 15.9 / 22.3 |
| ×1/128 | 3.2 / 3.8 | 3.4 / 6.5 | 3.5 / 7.6 | 3.5 / 10.4 |

Joint loads, thin (median over scenes and presses):

**peak |actuator force| / limit and peak |cmd − q| (rad) during insert+drag, median over scenes & presses, by kp × tip error**

- At ×1 to ×1/8 the three pitch joints sit at the torque limit (τ = 1.0) whenever the spoon presses. That limit is
  where the 50–60 N plateau comes from.
- From ×1/32 down the torques drop to 0.2–0.6 of the limit, but the tracking error grows. The wrist error is 0.05 rad
  at ×1/32 and 0.15 rad (9°) at ×1/128 even with no contact. That error comes from Kv lag (kv·q̇/kp) and gravity sag.
  It changes the spoon pitch and costs yield.

## 3. Thin-layer yield > 0 *and* force < ~5 N with +10 mm tip error?

**No.** No cell meets both conditions for the median scene.

| kp (3 pitch joints) | thin g, nominal / low10 / high10 (press 6 mm) | low10 median force | scenes with low10 force < 5 N |
|---|---|---|---|
| ×1/8 | 1.33 / 1.99 / 0.25 | 51 N | 0% |
| ×1/32 | 1.14 / 1.50 / 0.45 | 33 N | 12% |
| ×1/64 | 0.96 / 0.75 / 0.59 | 18 N | 31% |
| ×1/128 | 0.22 / 0.72 / 0.17 | 7.5 N | 50% |

- The closest trade-off is ×1/64 with a 3–6 mm press: about 1 g nominal, 5–7 N nominal force, and 14–18 N (max 21–25 N)
  when the tip is 10 mm low.
- With the tip 10 mm high, yield falls to about 0.5 g at every kp. Pressing 10 mm recovers only a little (0.4–0.6 g). The
  shallow-tip case is not rescued by the press either.

## 4. Keyframes

![thin 12, kp 1/32, press 6 mm, no error](out/key_thin12_kp1-32_press6_none.png)

- Thin scene 12 ('wall' layout), kp ×1/32, press 6 mm, no tip error: 4.4 g lifted, 15 N peak (side camera). Panels:
  insert end, mid-drag, lift, hold.
- The same scene with the tip 10 mm low (`out/key_thin12_kp1-32_press6_low10.png`): 5.3 g, but 47 N.
- This is the best thin scoop at ×1/32. It is not under 5 N.

## 5. Caveats

- **The sim servo is idealised.** It is a pure P + damping position actuator: no deadband, no backlash, no
  load-dependent noise, no internal current limit dynamics, and exactly linear down to ×1/128. A real STS3215 at P gain
  ×1/32–×1/128 may hunt, stall inside its deadband, or behave non-linearly. Low-gain behaviour (stiffness, sag, deadband)
  **must be bench-tested before any of this means anything.** The sim's kp ×1 is 998 N·m/rad, which is not a measured
  STS3215 value.
- **A torque limit was not modelled as a separate knob.** The only force bound in the stiff case is the 2.94 N·m
  forcerange. A lowered STS3215 torque limit on the pitch joints during the scrape may be a better "safe press" than low
  kp, because it caps force regardless of overtravel. That is the obvious next sim test.
- **Re-stiffening at the lift gives force spikes.** Lift-phase force reaches 20–60 N at ×1/32–×1/64, and is numerically
  explosive at ×1/128 (up to 2 kN in one world). The arm has lagged, and full gain snaps it back. On the real arm this
  needs a slow gain ramp *after* the arm has caught up, or the softness kept through the lift.
- **Gravity sag at low kp.** No gravity feedforward was used, which matches the stock servo. At ×1/128 shoulder lift and
  elbow sag tens of mrad, and that is part of the low-gain yield loss.
- **Force metric.** It is the summed spoon–bowl normal force with a 50 ms low-pass. Force on beans pinched between spoon
  and floor is not counted. Capsule contacts make raw peaks spiky, so the raw values are in `grid.jsonl` (`f_scrape`).
- **Entries are privileged.** The per-scene entry was chosen with the true pile, so the grams are a ceiling. A heuristic
  entry would come from the wrist camera.
- Sim grams are a ranking, not real yield. There was 1 entry per scene and no repeats or jitter, so per-cell noise is
  about ±0.3 g on thin.

## Files

- `soft.py`: the experiment. Subcommands are `probe`, `grid`, `gpu` and `render`. It imports `~/transic_sim/transic.py`
  and `overnight.py`, and no tracked file was modified.
- `report.py`: builds the tables.
- `render_rec.py`: renders the keyframes. The `soft.py render` EGL path failed inside the warp process, so this runs
  separately.
- `out/grid.jsonl`: one line per world.
- `out/tables.md`: all tables, including the simclaw side check.
- `out/mini_softJ23.jsonl` and `out/mini_softJ123.jsonl`: the joint-set comparison.
- Remote copies are in `~/soft_scrape/` on Macchiato.
