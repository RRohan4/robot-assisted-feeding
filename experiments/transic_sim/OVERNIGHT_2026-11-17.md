# Overnight sim results, 2026-11-17

**Everything here is MuJoCo sim (capsule beans), not the robot.** Read the grams as a ranking, not as a
prediction of real yield. Setup: chosen sideways spoon (drop 10 mm, bend 20°, neck 31 mm), bowl at 0.30 m. The
base plan is the existing classical planner at real margins (15/20 mm).

Sources: the auto-written tables in [RESULTS.md](RESULTS.md), the Molmo pilot in
[../molmo_thin_layer/RESULTS.md](../molmo_thin_layer/RESULTS.md), and the per-scoop data in `data/` and `logs/`.

## Bottom line

1. **Thin layers (one bean deep) can't be scooped with this motion, whatever the parameters.** An oracle tried
   12,500 candidate edits and none worked (0 g). That needs a different motion, such as a wall push or a tilted
   bowl, not a learned correction.
2. **On medium and full piles, the base plan is too conservative.** The best edit is nearly the same everywhere:
   tighter margins, a deeper insert and a steeper α. A fixed correction alone takes medium plus full from 4.2 g
   to 5.6 g.
3. **A TRANSIC-style residual on the wrist depth image works, but adds only a little over that fixed
   correction.** It gets 6.2 g against 7.4 g for the oracle, and about 50 corrected episodes are enough. The gate
   adds nothing.
4. **Arm and perception error costs yield mostly when the tip ends up shallower than planned.** The residual
   can't see or fix that error; the oracle can. That needs a measurement of where the tip is (Plan A touch-off),
   not more learning.
5. **For aiming, the wrist camera beats the external one, and a simple depth rule beats Molmo.**
6. **A sim-pretrained outcome model (Zhu-style) handles a material shift from the very first scoop.** Under
   bean friction 0.3 it got 6.4 g against 1.4 g for the base. But it fails badly under unmeasured tip sag (about
   1 g against 7.8 g for the base). This is the same lesson as point 4: measure the tip.

Suggested order: apply the fixed "deeper, tighter" correction → add a touch-off depth measurement → add a small
residual (about 50 episodes) for the per-scene gains on medium piles → design a new motion for thin layers.

## Molmo pointing pilot (thin layers, 20 scenes)

Each method was scored by the beans under a 60×40 mm spoon footprint at the chosen point, against the best
footprint in that scene.

| Method | Beans vs best spot | Distance to best spot |
|---|---|---|
| Depth rule, wrist camera (no VLM) | 89% | 4 mm |
| Molmo, wrist camera | 80% | 9–13 mm |
| Depth rule, external camera | 80% | 13 mm |
| Bowl centre | 58% | 31 mm |
| Molmo, external camera | 50–65% | 34–48 mm |
| Random point in the bowl | 44% | 47 mm |

- **External camera:** sees only 36% of the beans, because the bowl's near wall blocks the view.
- **Wrist camera:** from a look pose above the bowl it sees about 90%.
- **Actual scoops** at every entry got 0 g on thin layers. That was the first sign that the motion is the
  bottleneck.

## E1: correction ceiling (no injected error)

An oracle search with privileged sim information tried, per episode:
- the base plan and the wrist-camera depth-rule entry;
- about 20 random edits and about 16 CEM edits;
- then the best edit re-run 3 times. The mean of those 3 runs is reported as "confirmed".

| Fill | Episodes | Base | Best edit, confirmed | Episodes improved ≥ 1 g |
|---|---|---|---|---|
| Thin (single layer) | 36 | 0.0 g (base unplannable) | 0.0 g (max single scoop 1.7 g) | 0/36 |
| Medium (~2 cm, 450 beans) | 36 | 1.5 g | 6.6 g | 36/36 |
| Full (~4 cm, 1050 beans) | 16 | 13.6 g | 17.8 g | 15/16 |

Mean best edit, in normalised units (±1 is the full range; for margin, 0 is real and 1 is sim):

| Fill | dx | dy | insert | sweep | α | extra pitch | timing | margin |
|---|---|---|---|---|---|---|---|---|
| Medium | −0.04 | +0.06 | **+0.55** | +0.08 | **+0.34** | +0.24 | −0.31 | **+0.80** |
| Full | +0.10 | −0.10 | **+0.41** | −0.10 | **+0.25** | −0.13 | −0.13 | **+0.74** |

The entry point barely moves. The gain comes from depth, angle and margins.

## E2: injected real-world error (unknown to the planner)

Per episode, the run drew a tip offset (±4 mm radial, ±10 mm vertical), a surface-estimate error (±5 mm) and a
bowl position error (±10 mm).

| Fill | Base, no error | Base with error | Best edit with error (confirmed) |
|---|---|---|---|
| Thin | 0.0 g | 0.0 g | 0.2 g |
| Medium | 1.5 g | 1.2 g | 3.9 g |
| Full | 13.6 g | 10.8 g | 17.0 g |

Base with error, split by the direction of the error:

| Fill | Tip lower (sag) | Tip higher | Surface seen high | Surface seen low |
|---|---|---|---|---|
| Medium | 2.4 g | 0.1 g | 2.3 g | 0.4 g |
| Full | 12.7 g | 7.5 g | 12.8 g | 8.7 g |

Ending up deeper than planned is harmless or even helpful, and ending up shallower is what costs yield.
[inference] On the real robot, over-inserting (16–24 mm against 5–12 mm planned) is the safe direction for
yield. If you fix it, aim slightly deep rather than exactly at the planned depth.

## E3: TRANSIC-style residual and gate (held-out scenes)

- **Training data:** 186 episodes from E1 plus E2. The test set is 62 episodes from held-out scenes.
- **Observation:** a 32×32 wrist depth heightmap from the look pose, plus the believed surface, the base insert
  and the base entry.
- **Residual:** a small CNN with bounded outputs and a zero-initialised last layer, predicting edits to the plan
  parameters.
- **Gate:** the same CNN, predicting "the base will underperform."

| Test set | n | Base | Base + depth-rule entry | Fixed correction (no observation) | Residual | Residual + gate | Oracle |
|---|---|---|---|---|---|---|---|
| Medium | 27 | 1.4 | 1.4 | 2.3 | **3.6** | 3.5 | 4.5 |
| Full | 8 | 13.3 | 13.3 | **16.8** | 15.0 | 15.3 | 17.2 |
| Medium + full | 35 | 4.2 | 4.2 | 5.6 | **6.2** | 6.2 | 7.4 |
| No injected error | 22 | 3.0 | 3.0 | 4.4 | **6.4** | 6.1 | 5.1 |
| With injected error | 40 | 2.0 | 2.0 | **2.5** | 1.9 | 2.0 | 3.7 |
| Thin | 27 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 |

Data efficiency (grams on medium + full):

| Corrected episodes | Residual | Residual + gate | Gate accuracy |
|---|---|---|---|
| 20 | 5.0 | 4.3 | 0.76 |
| 50 | 6.0 | 6.4 | 0.84 |
| 100 | 6.5 | 6.1 | 0.81 |
| 186 | 6.2 | 6.2 | 0.84 |

- **What the residual achieves:** it closes about 60% of the gap between the base and the oracle on medium plus
  full. About 50 episodes are enough, in line with TRANSIC's 17–100.
- **Fixed correction against the residual:** the fixed correction gets about 70% of the residual's gain.
  Looking at the image helps only on medium piles; on full piles the fixed correction does better.
- **Injected error:** the residual doesn't fix it (1.9 g against 3.7 g for the oracle). The heightmap doesn't
  show where the tip really is.
- **No-error row:** the residual beat the oracle there (6.4 against 5.1 g). The oracle is itself a noisy search
  over about 40 trials, and n is small, so read that row loosely.
- **Aborts:** contact aborts rose under the learned edits (8–14 per 80–136 scoops on medium and full).
- **Gate:** it adds no yield.

## E4: sim-pretrained adaptation (Zhu et al.-style deep-kernel GP)

**Medium piles only.** The run was restarted at 09:44 without full piles so it would finish before noon.

- **Setup:**
  - a deep-kernel GP pretrained on 3,029 nominal E1 rollouts;
  - held-out RMSE 0.66 g, correlation 0.99. [inference] That fit is probably optimistic, because the held-out
    rollouts come from the same scenes.
  - tested on two shifts it never saw: bean friction 0.3, and a tip 8 mm low.
- **Comparison:** 6 sequences of 10 scoops each, on fresh piles. Each condition picks from the same feasible
  candidates by UCB.

| Shift (oracle) | Base | BO from scratch | Pretrained, no adaptation | Pretrained + adaptation |
|---|---|---|---|---|
| Friction 0.3 (6.2 g) | 1.4 g, never reaches 80% of oracle | 2.8 g (last 3 scoops 4.3 g); reaches 80% at scoop 8 | **6.4 g; reaches 80% at scoop 1** | 5.9 g; reaches 80% at scoop 1 |
| Tip 8 mm low (9.2 g) | **7.8 g; reaches 80% at scoop 1** | 4.8 g, getting worse | 1.2 g | 0.5 g (last 3 scoops 1.0 g) |

- **Friction shift: the sim prior transfers.** The pretrained model is at the oracle level from the first scoop,
  4.5× the base. BO from scratch needs about 8 scoops to get close. Adapting adds nothing, because the prior is
  already right.
- **Tip-sag shift: the prior is confidently wrong.** The model learned "deeper is better." When the tip is
  already 8 mm low, its edits go too deep and fail, giving 0–1 g. Ten scoops of adaptation don't recover it. The
  untouched base, which the sag happens to deepen, does best.
- **Takeaway** [inference]:
  - Sim pretraining is a strong prior for material changes, the kind of shift the camera's heightmap and the
    scoop outcome reflect.
  - It is dangerous for unmeasured geometry error. Tip error has to be measured (Plan A touch-off) and fed in as
    an input, not left for the model to absorb. This is the same lesson as E3.
  - [inference] UCB with β = 1 under a confident prior barely explores. A larger β, or a trust region around the
    base, would limit the damage.

## Caveats
- **Sim only.** Capsule beans, identical bean sizes, and no sim-to-real check yet.
- **"Best" against "confirmed".** A plain "best" is a maximum over noisy trials, so use the "confirmed" column.
- **Look pose.** The wrist look pose was re-searched for the sideways spoon: the old pose saw only 49% of the
  bowl, the new one sees 86–88%. Clearance was checked only in sim.
- **Thin-layer edits.** To get any feasible plans on thin layers at all, edits were allowed to insert up to 10 mm
  *above* the believed surface.
- **Machine load.** Macchiato was overloaded by another user's jobs from about 04:00 to 05:00, which is why the
  run finished late. No results were lost.
- **E4 scope.** E4 ran on medium piles only; the full-pile half was dropped for time. Its sequences are 6 × 10
  scoops, so single-scoop numbers are noisy.
