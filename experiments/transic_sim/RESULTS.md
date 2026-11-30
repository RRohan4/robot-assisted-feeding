# TRANSIC-style correction pilot (sim only) — auto-written 2026-11-17 10:34

**Everything here is MuJoCo Warp sim (capsule beans), not the robot.** Chosen sideways spoon (drop 10 mm, bend 20°, neck 31 mm), bowl 0.30 m, base plan = existing classical planner at real margins 15/20 mm. Edits: entry dx/dy ±20 mm, insert ±12 mm (down to 10 mm *above* the believed surface), sweep ±20 mm, α ±10°, extra pitch ±8°, timing ±0.4, margin level real→sim (4/6 mm). Oracle = privileged search in sim: base ×2, wrist-heuristic entry ×2, ~20 random feasible edits, ~16 CEM edits, best edit re-run twice with ±1 mm entry jitter ("confirmed" = mean of the 3 runs; "best" alone is a max over ~40 noisy trials and reads high). Grams = beans >2 cm above the rim after the hold; contact aborts → 0 g. The wrist-heuristic entry (pilot: 60×40 mm footprint with the most bean height, here limited to ±20 mm from the base) is shrunk ×0.66/×0.33 towards the base if infeasible and falls back to the base plan if still infeasible (same rule as the learned residual).

## E1 — correction ceiling (no injected error)

| fill | episodes (finished) | base plannable | base g | wrist-heuristic entry g (feasible eps) | median random edit g | best edit g | best confirmed g | episodes where confirmed ≥ base+1 g | feasible edits / tried | max single scoop g | aborts / sims |
|---|---|---|---|---|---|---|---|---|---|---|---|
| thin | 36 (36) | 0/36 | 0.0 | 0.0 (0) | 0.0 | 0.0 | 0.0 | 0/36 | 1082/12564 | 1.7 | 0/1084 |
| medium | 36 (36) | 36/36 | 1.5 | 1.5 (2) | 0.1 | 6.9 | 6.6 | 36/36 | 1295/2656 | 10.7 | 1/1438 |
| full | 16 (16) | 16/16 | 13.6 | 13.6 (0) | 9.3 | 18.9 | 17.8 | 15/16 | 448/952 | 23.9 | 0/507 |

**Thin layer verdict:** best confirmed edit 0.0 g (max single scoop 1.7 g) — **no edit within this motion family rescues a single layer; the motion family is the bottleneck** (E3/E4 conclusions should be read on medium/full).

Mean best edit per fill (normalised units, ±1 = full range; margin 0 = real, 1 = sim):

| fill | dx | dy | insert | sweep | alpha | extra_pitch | timing | margin |
|---|---|---|---|---|---|---|---|---|
| thin | +0.02 | +0.01 | +0.01 | +0.02 | +0.02 | -0.01 | -0.02 | +0.02 |
| medium | -0.04 | +0.06 | +0.55 | +0.08 | +0.34 | +0.24 | -0.31 | +0.80 |
| full | +0.10 | -0.10 | +0.41 | -0.10 | +0.25 | -0.13 | -0.13 | +0.74 |

## E2 — injected real-world error (unknown to the planner)

Per episode: tip offset radial U(±4) mm and vertical U(±10) mm (IK model error), believed surface U(±5) mm, bowl position U(±10) mm in x and y. Same scenes as E1. Recovery = (best confirmed under error − base under error) / (E1 base − base under error), when the base lost ≥ 0.5 g.

| fill | episodes | E1 base g | base under error g | heuristic entry g | best confirmed under error g | E1 best confirmed g | base loss g | recovered by search g | recovery of the loss |
|---|---|---|---|---|---|---|---|---|---|
| thin | 72 | 0.0 | 0.0 | 0.0 | 0.2 | 0.0 | 0.0 | 0.2 | (no loss) |
| medium | 72 | 1.5 | 1.2 | 1.3 | 3.9 | 6.6 | 0.2 | 2.6 | (no loss) |
| full | 16 | 13.6 | 10.8 | 10.8 | 17.0 | 17.8 | 2.8 | 6.3 | 223% |

Base under error, split by the vertical tip error (sag = tip lower than the model):

| fill | tip lower (sag) | tip higher | surface seen high | surface seen low |
|---|---|---|---|---|
| thin | 0.0 | 0.0 | 0.0 | 0.0 |
| medium | 2.4 | 0.1 | 2.3 | 0.4 |
| full | 12.7 | 7.5 | 12.8 | 8.7 |

## E3 — TRANSIC-style residual + gate (held-out scenes)

Training episodes (scenes with index % 4 ≠ 3, E1 + E2): 186; held-out test episodes: 62. Observation: wrist depth heightmap from the look pose (32×32, 5 mm cells around the *believed* bowl centre, 1.5 mm depth noise) + believed surface, base insert, base entry, base-plannable flag. Residual: 3-layer CNN, tanh outputs, zero-initialised last layer; target = oracle best edit if it beat the base by ≥ 1 g, else 0. Gate: same CNN, predicts "base < 75% of reachable and ≥ 1 g under it". Every learned plan is run twice (±1 mm jitter). An infeasible predicted edit is shrunk towards the base (×0.66, ×0.33, 0).

| test set | n | base plan | base + wrist-heuristic entry | base + mean correction (no obs) | residual (no gate) | residual + gate | oracle (confirmed) |
|---|---|---|---|---|---|---|---|
| thin | 27 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 |
| medium | 27 | 1.4 | 1.4 | 2.3 | 3.6 | 3.5 | 4.5 |
| full | 8 | 13.3 | 13.3 | 16.8 | 15.0 | 15.3 | 17.2 |
| all, nominal (E1) | 22 | 3.0 | 3.0 | 4.4 | 6.4 | 6.1 | 5.1 |
| all, with error (E2) | 40 | 2.0 | 2.0 | 2.5 | 1.9 | 2.0 | 3.7 |
| medium + full | 35 | 4.2 | 4.2 | 5.6 | 6.2 | 6.2 | 7.4 |
| all | 62 | 2.3 | 2.3 | 3.2 | 3.5 | 3.5 | 4.2 |

Data efficiency (mean g on all test episodes / medium + full only):

| corrected training episodes | residual | residual + gate | gate test accuracy |
|---|---|---|---|
| 20 | 2.8 / 5.0 | 2.4 / 4.3 | 0.76 |
| 50 | 3.4 / 6.0 | 3.6 / 6.4 | 0.84 |
| 100 | 3.7 / 6.5 | 3.5 / 6.1 | 0.81 |
| 186 | 3.5 / 6.2 | 3.5 / 6.2 | 0.84 |

Base/oracle on the same test episodes: 2.3 / 4.2 g. Gate positive rate: train 0.43, test 0.40. Mean oracle correction (normalised): {'dx': 0.072, 'dy': -0.015, 'insert': 0.21, 'sweep': -0.011, 'alpha': 0.179, 'extra_pitch': -0.018, 'timing': -0.148, 'margin': 0.354}.

## E4 — few-shot adaptation by BO (Zhu et al. RSS 2023 style)

Deep-kernel GP (MLP features → RBF, exact GP) pretrained on the nominal E1 rollouts (heightmap 8×8 + scalars + edit → grams). Held-out shifts it never saw: bean friction 0.3; a fixed tip offset 8 mm low. Each sequence = 10 scoops on different scenes (fresh piles); per scoop every condition picks from the same ~34 feasible candidates (base, heuristic, 32 random edits) by UCB (β = 1). bo_scratch = GP on the 8 edit parameters only, starting at the base plan. Shifted oracle = mean over 6 scenes of the best of 26 candidates in that domain. Pretrain fit: 3029 rollouts, held-out RMSE 0.7 g, corr 0.99.

**friction 0.3, medium fill** (shifted oracle 6.2 g)

| condition | s1 | s2 | s3 | s4 | s5 | s6 | s7 | s8 | s9 | s10 | mean | mean s1–3 | mean s8–10 | first scoop ≥ 80% oracle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 1.1 | 1.3 | 1.4 | 1.5 | 1.6 | 1.4 | 1.1 | 1.6 | 1.6 | 1.2 | 1.4 | 1.3 | 1.5 | not reached |
| bo_scratch | 1.1 | 1.1 | 1.4 | 2.7 | 2.7 | 3.6 | 2.1 | 5.4 | 4.6 | 3.0 | 2.8 | 1.2 | 4.3 | 8 |
| pre_noadapt | 5.9 | 6.8 | 5.9 | 5.9 | 7.6 | 6.1 | 5.3 | 7.4 | 7.8 | 5.6 | 6.4 | 6.2 | 6.9 | 1 |
| pre_adapt | 6.0 | 6.6 | 5.6 | 5.3 | 5.8 | 6.0 | 4.3 | 7.0 | 7.4 | 5.5 | 5.9 | 6.1 | 6.6 | 1 |

**tip 8 mm low (sag), medium fill** (shifted oracle 9.2 g)

| condition | s1 | s2 | s3 | s4 | s5 | s6 | s7 | s8 | s9 | s10 | mean | mean s1–3 | mean s8–10 | first scoop ≥ 80% oracle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 8.1 | 7.3 | 7.7 | 8.3 | 8.1 | 7.6 | 7.9 | 7.4 | 7.9 | 8.2 | 7.8 | 7.7 | 7.8 | 1 |
| bo_scratch | 8.2 | 2.4 | 4.1 | 5.1 | 4.8 | 5.6 | 5.9 | 6.3 | 2.7 | 2.4 | 4.8 | 4.9 | 3.8 | 1 |
| pre_noadapt | 0.0 | 1.9 | 1.9 | 5.2 | 0.0 | 2.0 | 1.4 | 0.0 | 0.0 | 0.0 | 1.2 | 1.3 | 0.0 | not reached |
| pre_adapt | 0.0 | 0.5 | 0.0 | 0.1 | 0.3 | 0.2 | 1.2 | 1.3 | 0.4 | 1.3 | 0.5 | 0.2 | 1.0 | not reached |


## Caveats
- Sim only; capsule beans give rankings, not real grams. Selection bias: "best edit" is a max over noisy trials; use "confirmed".
- Thin scenes reuse the molmo_thin_layer pilot generator and seeds (scenes 0–19 = its 20 layouts, plus 20–35 more), re-settled at 0.30 m for the chosen spoon.
- Medium = 450-bean piles (~2 cm deep); full = the 1050-bean overnight piles. Bean sizes are identical in every world (GPU model).
- The wrist look pose is fixed; the heightmap uses the robot's *believed* bowl centre, so a bowl offset shows up as a shifted image.
- Data: out/*_trials.jsonl (every scoop), *_episodes.json, *_obs.npz, e3_preds.json, E4_state.json.
