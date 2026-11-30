# Scrape + TRANSIC-style correction + touch-off on thin layers (sim only), 2026-11-18

**Everything here is MuJoCo Warp sim with capsule beans, idealised position servos and an exact torque clamp, not the
robot.** The oracle is privileged: it scores edits by actually running them. Read grams as a ranking, not as a
prediction of real yield.

Setup:
- **Spoon:** the printed spoon (sideways, drop 10 mm, bend 20°, neck 31 mm). Bowl at 0.30 m.
- **Base primitive:** the floor-following scrape (`soft.py` `PressPlanner`, spoon margin −press, real claw/camera margins
  20/25 mm, press 3 mm), with the **20% torque cap** on shoulder lift, elbow and wrist flex (`thin.py`). The cap runs from
  the insert to 0.4 s into the lift and ramps out over 0.6 s.
- **Scenes:** 100 one-bean-deep thin scenes: transic thin 0–35 plus 64 new scenes from the same generator (seeds 1036–1099,
  97 beans per bowl on average). **Held out:** scene % 4 = 3, i.e. 25 test scenes.
- **Four episode types per scene:**
  - E1: no error;
  - E1T: no error, with touch-off;
  - E2: injected error;
  - E2T: the same error, with touch-off.
- **Injected error (E2-style):** tip ±4 mm radial, ±10 mm vertical; floor-height belief ±5 mm (for a floor scrape the
  "surface" is the floor); bowl ±1 cm in xy. One draw per scene, shared by E2 and E2T.
- **Touch-off in the main runs is MODELLED:** a measurement of the true vertical offset (floor belief + tip dz) with
  N(0, 3 mm) noise, bias calibrated away. The believed floor is then shifted by the measured value. A separate rendered
  check (section 5) shows the camera touch-off would actually do better than this on a thin layer.

Scripts are in this folder (`st.py`, `train_st.py`, `report.py`, `run.sh`, `run2.sh`). Raw data is in `out/`, and the
full tables are in `out/tables.md`. Remote copy: `~/scrape_transic/` on Macchiato.

## Verdict

- **The learned correction helps, but almost all of the gain is a fixed correction, not the observation.**
  - On held-out thin scenes the residual (150 training episodes) gets **1.64 g with no error / 1.35 g with error**.
  - Against the base: 1.06 / 0.94 g. Paired over 50 test episodes that is **+0.50 ± 0.10 g (about +50%)**.
  - The oracle gets 1.89 / 1.77 g, so the residual closes about 60% of the base-to-oracle gap.
  - **The "mean correction, no observation" baseline gets 1.52 / 1.25 g.** The heightmap adds only **+0.11 ± 0.08 g**
    over it, which is not significant (it wins 21/50 episodes).
  - The correction is mostly "steeper α": +0.34 normalised, i.e. about +3.4°. A slightly longer, later pitch helps a
    little.
- **Against the depth-rule heuristic, the learned correction is clearly better: +1.16 ± 0.17 g.** That is because the
  depth rule is harmful on this primitive: 0.36 / 0.32 g against 1.06 / 0.94 g for the base.
  - The rule shifts the entry 20–30 mm toward the densest beans, which are often near the wall.
  - The floor scrape yields far less off-centre, where the floor curves up.
  - Aiming at beans is the wrong objective for this motion.
- **Touch-off doesn't rescue the injected-error cases, because the capped scrape is barely hurt by them.**
  - Over all 100 scenes, base with error 1.02 g vs no error 1.06 g; with touch-off 1.04 g. Paired E2T − E2: +0.02 ± 0.07 g.
  - The error matters only by direction:
    - spoon high by > 3 mm (n 31): touch-off rescues it, 0.78 → 1.12 g;
    - spoon low (n 38): touch-off costs, 1.24 → 1.00 g, because there the cap had turned overtravel into extra press.
  - Its real benefit is force: the base under error peaks at **18.1 N max**, against **11.1 N** with touch-off. The median
    is ~10 N either way, set by the cap.
  - Touch-off doesn't help the residual either: residual + touch-off is 1.48 / 1.09 g, against 1.64 / 1.35 g without.
- **The gate hurts:** −0.16 ± 0.06 g. Gate test accuracy is 0.34–0.64, i.e. chance, and the gate only ever switches off
  good corrections.
- **Noisy labels break it.** With Gaussian noise at 30% of each parameter's range plus 20% random feasible edits, the
  residual falls from 1.64 / 1.35 g to **0.81 / 0.81 g**: −0.68 ± 0.16 g vs clean, and below the base. With touch-off it
  falls to 0.58 / 0.48 g.
  - At that noise level the labels carry less signal than the base.
  - [inference] Real human corrections would need to be much better than this noise level, or averaged over many
    episodes, to beat the plain base.
- **Emptying (16 held-out scenes, 10 scoops, error on):**
  - base: 82% of beans left;
  - base + touch-off: 85%;
  - residual + touch-off: 84%;
  - oracle (best of base + 12 random edits per scoop, run in sim): **75%**.

  The learned correction gives no measurable emptying gain over the base (−0.8 ± 0.8 g per scene over 10 scoops). Even
  the privileged per-scoop oracle removes only about 1.3× as many beans.
- **Bottom line:** on the torque-capped floor scrape, a TRANSIC-style residual is worth about +0.5 g per scoop on single
  scoops, and ~80% of that comes from a constant "tilt ~3° steeper" edit. Neither it nor the touch-off changes how fast a
  thin layer empties. That stays at about 1–2 beans per scoop per bowl.

## 1. Main table (thin, 25 held-out test scenes)

Grams are the mean ± s.e. over episodes. Each episode is the mean of 2 runs: exact, plus ±1.5 mm entry jitter. For the
oracle, each episode is the best edit plus 2 confirmation re-runs. Force is the peak spoon–bowl force, 50 ms filtered,
median / max over runs.

| condition | no error | with injected error |
|---|---|---|
| 1. Base (default entry) | 1.06 ± 0.22 · 10.3 / 10.4 N | 0.94 ± 0.19 · 9.6 / 18.1 N |
| 2. Base + depth-rule aiming | 0.36 ± 0.10 · 9.6 / 14.8 N | 0.32 ± 0.09 · 7.1 / 13.4 N |
| 3. Base + touch-off (modelled) | 0.91 ± 0.19 · 10.2 / 10.4 N | 0.92 ± 0.19 · 9.5 / 11.1 N |
| 3b. Depth rule + touch-off | 0.46 ± 0.09 · 9.6 / 15.2 N | 0.27 ± 0.08 · 5.1 / 12.3 N |
| 4a. Oracle (privileged search) | 1.89 ± 0.25 · 10.4 / 14.6 N | 1.77 ± 0.25 · 9.1 / 20.1 N |
| 4b. Oracle + touch-off | 1.71 ± 0.23 · 9.9 / 16.3 N | 1.59 ± 0.26 · 9.4 / 15.4 N |
| 5a. Residual (150 train episodes) | **1.64 ± 0.30** · 10.2 / 13.6 N | **1.35 ± 0.25** · 10.1 / 15.3 N |
| 5a. Residual + gate | 1.46 ± 0.28 · 10.3 / 13.6 N | 1.22 ± 0.24 · 10.2 / 15.3 N |
| 5a. Mean correction, no observation | 1.52 ± 0.24 · 10.2 / 10.4 N | 1.25 ± 0.24 · 10.0 / 18.1 N |
| 5b. Residual + touch-off | 1.48 ± 0.23 · 10.2 / 12.2 N | 1.09 ± 0.20 · 9.5 / 12.3 N |
| 5b. Residual + gate + touch-off | 1.32 ± 0.21 · 10.3 / 12.2 N | 0.99 ± 0.18 · 9.5 / 12.3 N |
| 5b. Mean correction + touch-off | 1.31 ± 0.21 · 10.2 / 10.4 N | 1.05 ± 0.20 · 9.8 / 10.2 N |
| 6a. Noisy-label residual | 0.81 ± 0.20 · 10.0 / 13.1 N | 0.81 ± 0.20 · 7.4 / 18.1 N |
| 6b. Noisy-label residual + touch-off | 0.58 ± 0.15 · 9.4 / 12.9 N | 0.48 ± 0.13 · 7.3 / 14.4 N |

Paired differences on the test set (E1 + E2, n = 50 episodes):

| comparison | Δ grams | wins |
|---|---|---|
| residual − base | **+0.50 ± 0.10** | 28 / 50 |
| residual − depth rule | **+1.16 ± 0.17** | 36 / 50 |
| residual − mean correction | +0.11 ± 0.08 | 21 / 50 |
| mean correction − base | +0.39 ± 0.08 | 31 / 50 |
| oracle − base | +0.83 ± 0.10 | 46 / 50 |
| residual + gate − residual | −0.16 ± 0.06 | 2 / 50 |
| noisy residual − clean residual | −0.68 ± 0.16 | 8 / 50 |
| with touch-off (E1T + E2T): residual − base | +0.37 ± 0.10 | 31 / 50 |

All 100 scenes (search conditions only; n = 100 per cell):

| condition | no error | with error |
|---|---|---|
| Base | 1.06 · 10.3 / 10.4 N | 1.02 · 8.9 / 18.1 N |
| Depth rule | 0.57 | 0.55 |
| Base + touch-off | 1.03 · 10.2 / 11.6 N | 1.04 · 9.8 / 11.2 N |
| Oracle | 1.93 · 10.2 / 19.9 N | 1.91 · 9.4 / 20.1 N |
| Oracle + touch-off | 1.99 · 9.8 / 16.3 N | 1.95 · 9.4 / 18.9 N |

Injected-error episodes split by the effective vertical error, e = floor belief + tip dz (> 0 means the real spoon is
higher than planned). All scenes; grams.

| split | n | base | base + touch-off | oracle | oracle + touch-off |
|---|---|---|---|---|---|
| spoon higher (e > +3 mm) | 31 | 0.78 | **1.12** | 1.43 | 1.89 |
| \|e\| ≤ 3 mm | 31 | 1.00 | 1.00 | 1.74 | 1.99 |
| spoon lower (e < −3 mm) | 38 | **1.24** | 1.00 | 2.44 | 1.96 |

Oracle best edits (normalised ±1; mean over the ~75% of episodes where the confirmed best beats the base by ≥ 0.3 g):

| type | dx | dy | dir | sweep | press | **α** | extra pitch | timing |
|---|---|---|---|---|---|---|---|---|
| E1 | +0.08 | +0.10 | −0.12 | −0.06 | +0.00 | **+0.49** | −0.00 | +0.25 |
| E2 | +0.07 | +0.04 | −0.14 | +0.12 | +0.09 | **+0.40** | −0.01 | +0.02 |
| E2T | +0.04 | +0.13 | −0.15 | +0.22 | +0.10 | **+0.45** | −0.03 | −0.05 |

The only consistent edit is a steeper entry: +4–5°. Entry position, press and pitch average out. The good edits are
scene-specific in sign, which is what the image would have to predict, and it mostly doesn't.

## 2. Data efficiency (test scenes; grams no error / with error)

| family | train eps | residual | residual + gate | gate test acc |
|---|---|---|---|---|
| no touch-off | 20 | 1.39 / 0.98 | 1.23 / 0.96 | 0.58 |
| no touch-off | 50 | 1.51 / 1.21 | 1.34 / 1.15 | 0.58 |
| no touch-off | 100 | 1.56 / 1.29 | 1.17 / 1.04 | 0.34 |
| no touch-off | 150 | 1.64 / 1.35 | 1.46 / 1.22 | 0.46 |
| no touch-off | mean, no obs | 1.52 / 1.25 | | |
| touch-off | 20 | 1.64 / 1.22 | 1.58 / 1.21 | 0.64 |
| touch-off | 50 | 1.84 / 1.01 | 1.57 / 0.87 | 0.52 |
| touch-off | 100 | 1.36 / 1.13 | 1.23 / 1.06 | 0.52 |
| touch-off | 150 | 1.48 / 1.09 | 1.32 / 0.99 | 0.54 |
| touch-off | mean, no obs | 1.31 / 1.05 | | |

- 20 episodes already get most of the gain, since it is mostly a constant. The curve after that is flat to noisy:
  ±0.2 g between sizes is within s.e. That matches E3 on medium piles (about 50 episodes enough).
- Labels: a non-zero oracle edit in 73–75% of training episodes. Gate positives: 65–70%.

## 3. Noisy-label residual (test scenes; grams no error / with error)

| family | clean residual (150) | noisy (150) | noisy (50) |
|---|---|---|---|
| no touch-off | 1.64 / 1.35 | 0.81 / 0.81 | 1.06 / 0.69 |
| touch-off | 1.48 / 1.09 | 0.58 / 0.48 | 0.54 / 0.56 |

- Corruption: N(0, 0.6 normalised), i.e. 30% of the ±1 range, on every label (including the zero "no correction"
  labels), clipped; then 20% of labels replaced by a random feasible edit from that episode's search.
- The noisy residual learns large spurious edits and ends **below the base** (−0.19 ± 0.13 g). The clean-label gain
  (+0.5 g) is smaller than the damage from this noise level.

## 4. Emptying sequences (16 held-out thin scenes, 1349 beans, 10 scoops)

- Each scoop: plan from the current state; lifted, spilled and out-of-bowl beans are removed.
- Error: one fixed E2 draw per scene, the same arm/bowl error every scoop, except base_none.
- Touch-off is re-measured with fresh noise each scoop.
- The residual uses the touch-off model on a fresh wrist render of the current state.
- The oracle runs base + 12 random feasible edits per scoop in sim, keeps the best, and continues from that state.

| condition | g / scoop, rounds 1–10 (mean over scenes) | total | beans left | force median / max |
|---|---|---|---|---|
| base, no error | 1.16, 0.79, 0.92, 0.84, 0.82, 0.64, 0.69, 0.49, 0.45, 0.54 | 7.3 g/scene | 1120 / 1349 (83%) | 10.3 / 10.3 N |
| base | 1.03, 0.91, 0.91, 0.57, 0.92, 0.77, 0.72, 0.62, 0.59, 0.68 | 7.7 g/scene | 1110 / 1349 (82%) | 10.3 / 18.6 N |
| base + touch-off | 1.21, 0.69, 0.56, 0.81, 0.57, 0.68, 0.55, 0.54, 0.43, 0.53 | 6.6 g/scene | 1146 / 1349 (85%) | 8.4 / 12.4 N |
| residual + touch-off | 0.95, 0.99, 0.90, 0.63, 0.85, 0.60, 0.45, 0.38, 0.59, 0.53 | 6.9 g/scene | 1130 / 1349 (84%) | 10.1 / 15.9 N |
| oracle + touch-off | 1.61, 1.21, 1.38, 1.21, 1.03, 1.26, 1.07, 0.77, 0.93, 0.66 | **11.1 g/scene** | **1008 / 1349 (75%)** | 8.8 / 17.0 N |

Paired per-scene totals against base with error:

| condition | Δ total |
|---|---|
| touch-off | −1.1 ± 0.7 g |
| residual + touch-off | −0.8 ± 0.8 g |
| oracle | **+3.4 ± 0.8 g** |

The single-scoop residual gain doesn't survive into the sequence. [inference] One likely reason: the constant "steeper α"
edit pays off on the first scoops of an untouched layer. Once the beans have been pushed around, the trained-on
distribution no longer matches. The residual was trained only on fresh scenes.

## 5. Is the wrist-camera touch-off usable on a one-bean layer? (rendered, `out/tchk*.jsonl`)

Method:
- `wd.py` footprint and tip-band visibility (RGB threshold), frames every 50 ms.
- 16 thin scenes × tip error none / 10 mm low / 10 mm high.
- Default scrape with the 20% cap.

Results:
- **(a) Planned path, press 3 mm:** the camera never fires while the spoon only touches the bean tops. With the tip
  10 mm high the dish never reaches the floor, touches beans in 16/16 episodes, but fires in only 5/16 (min visibility
  median 0.99).
- **(b) Probe, commanded 15 mm past the floor (whole descent, capped arm stalls on the floor):** at threshold 0.95 it
  fires in **46/48** episodes, at the frame of first spoon–floor contact.
  - Median 25–50 ms before contact; range −350 to +200 ms.
  - The tip height at firing is within 0.1–0.3 mm of the tip height at floor contact (sd 0.5–1.4 mm).
  - At 0.9 it misses 2–4 per 16, or fires > 1 s late in the drag.
- **Interpretation:**
  - On a thin layer the camera touch-off is a **floor detector**: it fires when the dish meets the floor and shoves
    beans over its rim into view. It is not a bean-layer detector.
  - That is the right reference for a floor scrape. In sim it is *tighter* than the 3 mm modelled noise used above.
  - It needs beans just ahead of the dish. Over bare floor nothing enters the view and nothing fires.
  - Rendering is idealised: perfect colour contrast, no blur. Treat it as an upper bound.
  - Since the modelled touch-off with 3 mm noise gave no yield gain, a tighter one would not change the verdict. It
    would only trim the force tail further.

## 6. Medium piles (secondary, 8 scenes, 1 run each)

| type | base: g · N median / max | depth rule: g · N |
|---|---|---|
| no error | 5.86 · 3.4 / 3.6 | 4.29 · 3.2 / 7.0 |
| error | 5.97 · 3.5 / 4.0 | 4.51 · 1.2 / 10.1 |
| no error + touch-off | 6.37 · 3.4 / 3.6 | 4.19 · 2.7 / 3.3 |
| error + touch-off | 4.86 · 3.0 / 3.7 | 3.61 · 2.5 / 10.4 |

- The scrape still works on medium piles (≈ 6 g, low force: the beans cushion the floor). The depth rule hurts there
  too.
- Touch-off is mixed (single runs, n = 8: noise). No oracle or residual was run on medium.

## Caveats

- **Sim only.** MuJoCo Warp, capsule beans of one size, idealised position servos.
- **The torque cap is an exact clamp** on actuator output: no STS3215 current-loop dynamics, deadband or backlash.
- **Force metric:** summed spoon–bowl contact normal force, 50 ms low-pass. Pinched beans are not counted. Median ~10 N
  everywhere is the cap, not a design choice.
- **Oracle:** privileged (it runs each edit in sim). About 38 trials per episode (16,000 in total), then 2 confirmation re-runs; single
  thin-layer runs are noisy (±0.3 g).
- **Touch-off in the learning experiments is modelled** (true vertical offset + N(0, 3 mm)), not rendered. The rendered
  check (section 5) runs on the planned descent path, not a separately designed slow probe. It also does not perturb
  the pile before the scoop.
- **Edit box:** the scrape direction was limited to ±3°, because drags more than ~6° off radial have no IK solution for
  this 5-DoF arm. So "scrape direction" was effectively not explored.
- **Planner change:** where the soft.py insert-length check failed (it samples only 6 lengths and is spotty near the
  claw limit), `plan_scrape` retries with a shorter straight insertion to the same insert end point. This only changes
  insertion length/speed.
- **Default entry:** the feasible entry with the drag's dish midpoint closest to the believed bowl centre,
  (+7.5, 0) mm. No bean knowledge.
- **Training:** no left/right flip augmentation, unlike E3, because the sideways spoon mount is asymmetric.
- **Test set:** 25 scenes, 2 runs per cell. Differences under ~0.2 g are noise; use the paired table.

## Files

- `st.py`: all sim stages. Subcommands: `base`, `scenes`, `tchk`, `search`, `eval`, `seq`, `medium`.
  - Imports `~/thin_layer_fixes/thin.py` (GPU kernel with the cap), `soft.py` (PressPlanner), `transic.py` (scenes,
    heightmaps, look pose) and `wd.py` (footprint/visibility), all unchanged.
- `train_st.py`: residual + gate (torch), data-efficiency subsets, noisy labels, `predict`.
- `report.py`: writes `out/tables.md`.
- `run.sh`, `run2.sh`: the queue as run.
- `out/`:
  - `trials.jsonl`: 16,000 oracle-search trials;
  - `eval.jsonl`: learned policies on the test set;
  - `seq.jsonl`;
  - `medium.jsonl`;
  - `tchk.jsonl`, `tchk_probe.jsonl`;
  - `episodes.json`, `preds.json`, `train.json`.
- Large files stay on Macchiato in `~/scrape_transic/out`: `obs.npz`, extra scenes, models `res_t.pt`/`res_nt.pt`,
  render recordings.
- No tracked file was modified; nothing committed.
