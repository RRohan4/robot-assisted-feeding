# Literature review: closed-loop depth control and learned corrections for robotic scooping

Date: 2026-11-14. Scope: SO-101 arm, spoon, dry kidney beans, wrist RGB camera plus external D435.

**How to read this.** Numbers in square brackets point to the annotated reference list at the end, which carries
the per-paper summaries and relevance notes. Every source listed was opened in this session. Pages were read
through a fetch tool that returns a digest of the page rather than raw text, so quote a number in print only after
checking it against the PDF; I re-opened and confirmed the key figures for [13], [41], [57], [24] and [32].
"(A)" marks a source where only the abstract or record page was read. "[inference]" marks my reading, not a
statement in a source. Leads that could not be opened are listed at the very end and are not cited.

---

## 1. One-page summary

| Plan | Verdict | Most relevant papers | What to change |
|---|---|---|---|
| **A. Wrist-camera immersion measurement** | **Partly supported.** The measurement (fixed tool mask, covered area = known area minus visible area, stop at a threshold) is published and works for *fill*. Nobody has used it for *tip depth*, and it failed on a heaped surface. | Colombo 2025 [13]; Candeias 2018 [14]; wheel-sinkage work [29, 31] | Use it as a threshold trigger, not a continuous millimetre estimate. Add a visual touch-off (first occlusion of the spoon tip zeroes height at the bean surface, then insert a relative distance). Print the spoon in a colour that contrasts with the beans, with graduation stripes. Calibrate coverage against depth on flat and heaped beans before trusting it. |
| **B. TRANSIC-style residual on the classical scoop** | **Partly supported.** Gated residuals from 17-100 corrected trajectories work on a *learned* base; residuals on a *classical* base work with RL or self-supervision. The combination (human-correction residual on a scripted controller) was not found. | TRANSIC [41]; CR-DAgger [48]; TossingBot [45] and Johannink [42] | Remove the 10 mm depth bias in the base first; residuals only fix small local errors. Collect small additive nudges, recorded in commanded space. Bound and zero-initialise the offsets; train the gate as a second stage. Consider labelling the height offset from the measured outcome instead of from a human. |
| **C. Very small VLM** | **(1) Between-scoop judge: supported as a step, contradicted for a small zero-shot VLM. (2) Gate: contradicted. (3) Frozen encoder: partly supported, vision tower only.** | FailBench [57]; HIL-SERL classifier [51]; Sentinel [56]; Candeias [14] | Judge fill with pixel coverage on a spoon crop, then a ResNet-10 or DINOv2 probe on a few hundred labelled crops. Keep the gate as a small classifier on the hand-made features. Adjust the depth target between scoops with a simple outcome model (GP/BO as in [11]), not a VLM. |

Three findings shape the rest of the plan:

1. **Depth is open-loop almost everywhere.** Feeding and granular-scooping systems command a depth or replay a
   trajectory and adapt between scoops. In-scoop depth feedback from a camera on a compliant hobby arm is new
   ground, which means little prior art to copy and no published failure rates to plan around.
2. **Load-based depth sensing is marginal.** Granular drag grows roughly with depth squared, so the over-deep
   scoop is probably detectable from servo load, but the planned shallow scoop sits near the roughly 0.5 N noise
   floor reported for the SO-101 [24] [inference]. Treat servo load as an over-depth alarm, not a depth gauge.
3. **A rigid-bead simulation is trusted for trends, not for yield.** Groups that use one calibrate it against
   real piles or mix in about 50 real samples.

---

## 2. Q1: How existing systems control scoop depth and fill

**Assistive feeding.** Depth is a commanded number or part of a fixed motion. Park et al. [1] is the closest
analogue of the current pipeline (depth scan, pick the highest region, open-loop primitive) and reports the same
symptoms: over-scooping linked to spills, near-empty scoops, and yield falling as the bowl empties. FLAIR [3]
scoops between two keypoints for a pre-defined, empirically chosen distance. Kiri-Spoon [8] uses a pre-programmed
motion and puts the robustness into the utensil. Obi [9] follows a fixed bowl-shaped path and asks the carer to
fill to a marked line. None of these reports scooped mass. The fork-skewering line [2] does stop on a force
threshold, but with a 6-axis F/T sensor in the fork.

**Learned spoon policies.** SCONE [5], LAVA [6] and AVIL [7] are closed-loop on images at the trajectory level
but never measure immersion. SCONE's failure analysis attributes under-filled scoops to insufficient insertion
depth, on a stiff Franka. LAVA picks one of three depth classes from a wrist image before the scoop (85.7%
correct, Sec. V-D1). CARBS [4] is the precedent for an in-motion visual stop: a 20 Hz image classifier ends a push
phase early, and the authors found F/T readings too noisy for that job (App. H).

**Granular target-amount work.** Schenck et al. [10] learn from about 15,000 real bean scoops and re-plan between
scoops. Takahashi et al. [12] fix pick depth at 2 cm below the sensed surface and choose only where to grasp;
with 50 samples, 82% of grasps fall within 10% of a 17 g target (Table I). Zhu et al. [11] treat depth as an
action parameter and adapt it between scoops with a deep-kernel GP inside Bayesian optimisation, reaching the
volume threshold in 3.1 attempts on average (Table V). Lab automation over-collects and then dispenses against a
balance [15].

**The one direct precedent for Plan A** is Colombo et al. [13]: wrist D435, a static mask over a rigid skimmer,
occluded tool pixels as the signal, stop when the area reaches a target, at about 60 Hz. Mass variability is
8.13-9.42% across 10-30 mm/s. It controls fill, not depth, and needed the tool painted black.

[inference] Every system above used a stiff arm, where commanded depth is roughly achieved depth. None discusses
sag or the spoon being levered in the grip.

## 3. Q2: Force versus depth and angle; servo load as a signal

**The scaling law.** For slow intrusion in dry grains, stress on a tool surface is roughly proportional to depth,
independent of speed, and strongly dependent on attack angle and direction of motion [16, 18, 19]. A fixed
submerged plate therefore sees force linear in depth [19]; a partially immersed tool, whose wetted area also
grows, sees force quadratic in depth [17].

[inference] For the spoon, drag and the resulting moment on the grip should scale about with depth squared, so a
20 mm insertion loads the arm roughly 4-6 times more than an 8-10 mm one. That is consistent with the observed
levering. Slowing down will not reduce the load. A rough magnitude from the Brzinski formula [18], with an assumed
bean bulk density of 800 kg/m^3, is about 0.4 N at 10 mm and 1.8 N at 20 mm; treat this as an order of magnitude
only.

**Caveats that apply directly to beans.**
- All of this work used 0.3-3 mm grains. Li et al. [16] state the model breaks down when grain size approaches the
  intruder's length scale; beans at 8 x 15 mm against a 40 mm dish are in that regime.
- Drag in coarse grains is stick-slip, not smooth [20], so expect a spiky load trace that needs filtering
  [inference].
- Load depends on packing [21] and on whether the tool re-enters disturbed material [22], and it changes near a
  solid bottom [23].

**Servo load or current.** I found no paper that uses hobby-servo load, current or lag to sense depth or contact
in granular media. The nearest sources estimate general external force: NeuralActuator [24] on the SO-101 itself,
from the STS3215 signed load registers, reports force MAE of 0.47-0.73 N (Table X) with payloads near 0.5 N at the
noise floor, and the labels are payload gravity forces rather than contact forces. Minimalist Compliance Control
[25] gets 0.69 ± 0.73 N from PWM and current on Dynamixel servos, with stiction and backlash unmodelled.
NeuralActuator also reports 33-59% false-positive contact rates for classical thresholds during free motion
(Sec. IV-D).

## 4. Q3: Visual estimation of immersion or fill

Direct literature is thin. No paper measures the depth of a spoon in granular material from the tool/material
boundary in a wrist image.

**Support for the measurement.** Colombo [13] shows the fixed-mask, covered-area computation is fast and
repeatable as a stop trigger. Candeias et al. [14] put a small RGB camera on the spoon, compare a hue histogram
with the empty spoon, and get 95.8-98.6% empty/non-empty accuracy but only r² = 0.75 against weight; used between
scoops, it raised bite mass (rice 4.8 g vs 3.2 g). Rover wheel sinkage is the best evidence that a boundary on a
known rigid body gives a metric depth: within 4% relative error on an 80 mm wheel [29]. Needle insertion gets
±3 mm from visible graduations [30](A).

**Counter-evidence and failure modes.**
- **Heaps.** In Colombo's test on a roughly 7 cm heap, a setting expected to give about 60 g collected 150 g,
  because covered area ignores how material is distributed in height. Beans avalanching into the dish would
  cover it without the tip being deeper [inference].
- **Resolution.** Beans are 8-15 mm against a 5-12 mm depth window, so the boundary is quantised at about one
  bean [inference]. The ±3 mm of the needle work is already a large share of that window.
- **Contrast and lighting.** The sinkage literature names lighting, shading and low tool/terrain contrast as the
  limits [29]; Colombo painted the tool.
- **Generic segmentation.** Grounding DINO plus SAM on food-on-spoon gave a food-mask MIoU of 0.09 and 21.9% MAPE
  at best [27]. A fixed mask plus a colour test is the safer route.
- **Viewpoint.** The analogues view the tool side-on against a flat interface; a wrist camera looks along the
  spoon [inference].

**Alternatives.** Printed patterns on the tool turn the measurement into "last visible mark" [31](A). Excavator
bucket-fill [28] and audio [26] methods measure after the tool leaves the material; they suit a post-lift fill
check. The D435 missing the thin spoon is a known resolution and contrast limit [33].

**Our design for Plan A** [inference; not tested]. The wrist camera is rigid with the spoon, so with the spoon
CAD model the spoon's image footprint is fixed: arm sag and backlash do not enter the measurement. Plan A is
therefore not a failed idea; it is unpublished for depth. The one documented failure (Colombo's heap) came
from using *covered area* for *fill*. Occlusion is not depth, so the design avoids area:
1. **Boundary, not area.** Measure the furthest point along the spoon neck/back that is still visible
   (projected from the CAD model), not the fraction covered. Beans that roll into the dish or pile up in front
   of it hide pixels without the tip going deeper; a boundary on the neck/back is not fooled by that.
2. **Graduation stripes.** Print stripes on the neck/back so the reading is "last visible stripe" [31], and
   print the spoon in a colour that contrasts with kidney beans.
3. **Visual touch-off.** Descend slowly; the first frame where the tip disappears sets the bean-surface height.
   Then insert a fixed relative distance. This removes the absolute-height error behind the 16-24 mm
   overshoot without a force sensor.
4. **Use as a trigger.** Use the stripe reading as a stop trigger and sanity check, not a continuous
   millimetre servo: bean size (8-15 mm) quantises the boundary to a few mm.
5. **Known caveats.** The reading is depth below the *local* surface, including the pile pushed up ahead of
   the spoon, so it reads shallower than depth below the undisturbed surface the sim plans against. The tip is
   the farthest point from a camera looking along the spoon, so check visibility for the actual mount.
   Calibrate stripe reading against measured depth on flat and heaped beans before trusting it.

## 5. Q4: Compensating low-cost arm error without force sensing

The literature mostly does not correct hobby-arm kinematic error; it accepts it and closes the loop through
vision. ALOHA quotes 5-8 mm arm accuracy (Sec. III) and relies on closed-loop visual feedback in a learned policy
[35]. The best match for this arm is Fiducial Exoskeletons [34], a preprint on the SO-100: it attributes error to
backlash that the encoders do not register and that accumulates down the chain, and replaces encoder forward
kinematics with camera-measured link poses (Table I: translation state error 0.18 to 0.06, units not given; grasp
9/10 vs 4/10). CRAVES [36](A) and Hofer et al. [37](A) are earlier precedents for letting the camera be the source
of truth.

I found no published accuracy, repeatability, backlash or sag characterisation of the SO-100/SO-101, and no
gravity-deflection model for it or for Koch/ALOHA arms; the LeRobot documentation gives none [40]. FACTR [38]
shows model-based gravity and friction compensation on Dynamixel servos, but on a torque-mode leader arm, and it
takes external torque from the Franka follower. No source reports a guarded-move or touch-off routine on hobby
servos, and an older motor-current observer on a low-cost arm puts the usable range at 20-80 N [39].

[inference] This supports Plan A's premise: measure the tool relative to the material in the image rather than
model error sources nobody has characterised. A load-based touch-off is at best a coarse cross-check, done slowly
or at rest.

## 6. Q5: TRANSIC and relatives

**TRANSIC [41], as the paper states it.**
- *Base policy:* a PPO teacher trained in simulation on privileged state, distilled into a student that takes
  point clouds and proprioception and outputs joint positions.
- *Robot and tasks:* Franka arm; four furniture-assembly skills (Stabilize, Reach and Grasp, Insert, Screw).
- *Intervention:* the operator signals by keyboard and takes over with a SpaceMouse. Logged per step: robot
  state before and after the correction, an intervention flag, and the observation (App. B.3, Alg. 1).
- *Residual:* target is post-state minus pre-state. Inputs are the base policy's observations plus the base
  policy's output. Output is 8-D: seven joint offsets and one gripper-negate bit, through a GMM head (App. B.4).
- *Gate:* a two-way classifier head on the residual's encoder, trained in a second stage with the rest frozen;
  joint training degraded the residual (App. B.4). Deployed action is base plus gate times residual.
- *Data:* 20 / 100 / 90 / 17 corrected trajectories containing 62 / 434 / 489 / 58 corrections (Sec. 3.1). Human
  time is not stated.
- *Results (Table A.XI):* TRANSIC 100 / 95 / 45 / 85%; direct transfer 10 / 35 / 0 / 0%; BC fine-tune
  55 / 35 / 15 / 50%; HG-DAgger 65 / 30 / 35 / 40%; IWR 65 / 40 / 40 / 40%.
- *Ablations:* with the gate 85% vs residual alone 55% on Screw (App. D.3). Success still rising at 100% of the
  data: Screw 35 / 50 / 65 / 75 / 85% at 0 / 25 / 50 / 75 / 100% (Table A.XII).
- *Limitations (Sec. 5):* single-arm tabletop; the human still decides when to intervene during collection; it
  needs a reasonable base policy.

**Has anyone put a learned residual on a classical scripted controller?**

- **Yes, with RL or self-supervision.** Johannink et al. [42]: hand-engineered controller plus RL residual on
  low-dimensional state, about 8,000 real samples (roughly three hours). Schoettler et al. [44]: residual on a
  P-controller; image and state inputs gave similar results but image learning was algorithm-sensitive. Davchev
  et al. [46]: residual on a DMP, 500 episodes (about 2 h). TossingBot [45]: an analytic ballistic model plus a
  one-scalar residual labelled from where the object landed, 84.7% vs 61.3% physics-only. Silver et al. [43] is
  simulation only.
- **With supervised learning from human corrections: not found.** The nearest is Celemin et al. [53](A), where
  human advice edits movement-primitive parameters. Plan B is a new combination [inference].
- **On a learned base:** CR-DAgger [48] used 50-100 correction episodes and beat both fine-tuning and retraining;
  ResFiT [50] needed 134-343 real episodes; Res-HIL [52](A) reports gains after ten minutes online.

**Design evidence.** A one-DoF residual is backed by TossingBot; bounded magnitude by Policy Decorator [49];
low-dimensional state is the norm on classical bases [42, 43, 47]. No paper compares hand-made features with
images for a correction residual.

**Reported risks.**
- Residuals fix local errors only and saturate under larger ones [49, 50]; HIL-SERL's residual-RL baseline scored
  0% on two of three tasks [51].
- Always-on residuals drift [47]; hence the gate.
- Take-over corrections are noisier than nudges applied while the base keeps running, and when tracking error
  exceeds the nudge the recorded correction can point the wrong way [48]. That is a live risk on a sagging arm.
- One large batch of corrections beat repeated small ones, and a third batch slightly hurt [48].
- Steps just before an intervention are poor examples of "no correction needed" [54].
- No paper quantifies gate false positives.

## 7. Q6: Small VLMs and VLAs

**What exists.** SmolVLM-256M needs 0.8 GB of GPU RAM (Table 1) [61]; Moondream 0.5B states under 1 GiB runtime
memory [63]; Florence-2-base is 0.23B parameters [64]. No source gives x86 CPU latency for any of them. SmolVLA
[62] keeps its small VLM frozen and trains a roughly 100M action expert from 50 demonstrations per task, on
SO-100/SO-101.

**As success or failure judges.** I found no paper using a sub-1B VLM for robot success detection. The work uses
large or API models [55](A), [56] or fine-tuned 3B+ models [58]. FailBench [57], a 2026 preprint, tests 13
detectors on 2,197 attempts: the best reaches 0.77 balanced accuracy, 2-3B models score 0.50-0.54, failure-tuned
models fall below their own base models, and nothing exceeds 0.60 on contact-intensive assembly. Cropping to the
outcome region helps (+2.4 points).

**Fine-grained judgement.** Frontier VLMs average 58% on trivial geometry questions while linear probes on their
vision encoders recover the answer [59]. Food-portion work finds geometry plus a small DINOv2 head beats asking a
VLM [60](A).

**The cheap alternative is documented.** HIL-SERL trains an image classifier from about 200 positives and 1,000
negatives, about five minutes of collection, to over 95% accuracy (Sec. 3.5) [51]. LeRobot ships it as a
ResNet-10 with multi-class support.

**Verdicts.**
- **C(1):** the between-scoop step is right (Candeias [14], Zhu [11]) but a small VLM is the wrong tool. Use
  coverage, then a small classifier on a spoon crop.
- **C(2):** published gates are small classifiers or risk estimates [41, 54, 56]. Sentinel reports a 14.0 s mean
  GPT-4o response and uses the VLM only for slow failures.
- **C(3):** frozen pretrained vision features with small heads work at 20-50 demonstrations [62, 65](A), but a
  shallow ConvNet from scratch is competitive [66](A). The language half adds nothing to a height/pitch residual
  [inference].

## 8. Q7: Sim-to-real for granular scooping

Nobody in the papers opened trusts an uncalibrated rigid-particle simulation for scooped amount.

- **Closest match to the current approach.** Wang et al. [69] tune a 5-parameter scoop in MuJoCo with an
  evolutionary optimiser and run it untuned: 10 of 10 balls in simulation, 7.9 on average (range 5-10) on the
  real robot.
- **Rigid spheres plus real data.** Hong et al. [68] call the gap "notable" and say the simulation-only model
  "consistently overestimat[es] manipulation effects". About 50 real samples on top of 2,500 simulated ones closed
  it. They found predicting lifted particles too hard and grid-searched scoop angles on the real robot.
- **Calibration helps.** Matl et al. [67] infer friction and restitution from depth images of poured piles, and
  the calibrated simulation reproduces unseen piles; non-spherical grains raised error. FLIP [72](A) reports the
  same for angle-of-repose calibration against blind randomisation.
- **Depth error is the named gap.** GOATS [71] attributes its larger real error to the real scoop diving deeper.
- **Zero-shot transfer** works for capturing a few discrete objects on abstracted state [70], which says little
  about fill mass in a dense bed.

[inference] The simulated BO result is sound for trajectory shape and rough parameters. The absolute
depth-to-yield map, and anything that depends on arm compliance, has to be measured or closed-loop on the real
robot. A pile-shape calibration of bean friction from the D435 is the cheap improvement.

---

## 9. The ten most relevant papers

| # | Paper | Sensing | Depth / fill control | Learning | Data volume | Hardware |
|---|---|---|---|---|---|---|
| [13] | Colombo 2025 | Wrist D435, fixed tool mask, HSV | Open-loop path, closed-loop stop on covered area | None | Empirical area-to-mass map | Doosan M1013, skimmer, rice |
| [14] | Candeias 2018 | Wrist RGB on spoon, hue histogram | Between scoops (re-scoop if too little) | Regression / SVM | Not recorded here | Arm with spoon; rice, peanuts |
| [6] | LAVA 2024 | Wrist D435i | Depth class chosen before scoop, then open-loop | Classifier + imitation | 1,000 images; 25 demos per category | UR5e, spoon |
| [11] | Zhu 2023 | Overhead L515 | Depth as action parameter, adapted between scoops | Deep-kernel GP + BO | 6,700 real scoops offline; 3.1 online attempts | UR5e, scoop |
| [12] | Takahashi 2021 | Stereo point cloud, scales | Fixed 2 cm below surface; choose location | Self-supervised | 50 samples for 82% within 10% | Sawyer, Dynamixel gripper |
| [41] | TRANSIC 2024 | Point clouds, proprioception | n/a (assembly) | Gated residual from human corrections | 17-100 corrected trajectories per task | Franka, SpaceMouse |
| [48] | CR-DAgger 2025 | Images, F/T | n/a (contact-rich) | Residual from delta corrections | 50-100 correction episodes | Arm with compliant handle |
| [42] | Johannink 2018 | Low-dim state, z-force | n/a (insertion) | RL residual on classical controller | About 8,000 samples, about 3 h | Real arm |
| [68] | Hong 2026 | RGB-D | Scoop angles fixed by real grid search | GNN dynamics, sim-and-real | 2,500 sim + 50 real samples | Arm with spoon, nuts |
| [24] | NeuralActuator 2026 | STS3215 load registers | n/a (force estimation) | Transformer | Released dataset | SO-101, OpenManipulator-X, Franka |

## 10. What nobody seems to have done

Within what could be found and opened:

- Estimate or servo spoon tip depth in granular food from the tool/food boundary in a wrist image. Published
  wrist-camera work estimates mass or a coarse class.
- Use first visual occlusion of the tool tip as a surface touch-off on an arm without force sensing.
- Put graduation marks or a pattern on a spoon, as wheel and needle work does on its tools.
- Control scoop depth on a compliant, position-controlled hobby arm, or publish accuracy, backlash or sag figures
  for the SO-100/SO-101.
- Use hobby-servo load, current or lag as a depth or contact signal in granular media.
- Learn a supervised residual from human corrections on a purely scripted controller, or restrict a
  human-correction residual to one or two task DoF.
- Compare hand-made features with images for a correction residual.
- Use a sub-1B VLM as a robot success judge with reported accuracy, or benchmark any VLM on spoon fill.
- Compare simulated and real scooped mass for non-spherical grains in a rigid-body simulator.
- Measure drag on a tool only 3-5 grain diameters wide in the scooping geometry.

---

## Annotated references

### Q1: scooping and food acquisition

1. Park, Hoshi, Mahajan, Kim, Erickson, Rogers, Kemp. "Active Robot-Assisted Feeding with a General-Purpose Mobile Manipulator: Design, Evaluation, and Lessons Learned." Robotics and Autonomous Systems 124, 2020. https://arxiv.org/abs/1904.03568. PR2 with a head-mounted Kinect picks the highest of five bowl regions and runs an open-loop primitive. Whole-pipeline feeding 99/100 (Sec. 6.2); over- and under-scooping reported (Sec. 7.1). *Relevance: same pipeline shape and the same uncontrolled-amount problem.*
2. Feng, Kim, Lee, Gordon, Schmittle, Kumar, Bhattacharjee, Srinivasa. "Robot-Assisted Feeding: Generalizing Skewering Strategies across Food Items on a Plate" (SPANet). arXiv:1906.02350, 2019. https://arxiv.org/abs/1906.02350. Fork skewering on a JACO arm with a 6-axis F/T fork; six discrete actions, each run until a force threshold or trajectory end. *Relevance: depth by force threshold needs a sensor this arm lacks.*
3. Jenamani, Sundaresan, Sakr, Bhattacharjee, Sadigh. "FLAIR: Feeding via Long-horizon AcquIsition of Realistic dishes." RSS 2024. https://arxiv.org/abs/2407.07561. Scoop runs between two mask keypoints for a pre-defined, empirically selected distance (Sec. III-B1, App. C); no scoop success rate. *Relevance: the current feeding state of the art still scoops open-loop.*
4. Grannen, Wu, Belkhale, Sadigh. "Learning Bimanual Scooping Policies for Food Acquisition" (CARBS). CoRL 2022. https://arxiv.org/abs/2211.14652. Spoon plus pusher on two Franka arms; a 20 Hz image classifier stops the push before breakage; 87.0% on rigid foods (abstract); F/T too noisy (App. H). *Relevance: precedent for a cheap visual gate that ends a phase early.*
5. Tai, Chiu, Chao, Chen. "SCONE: A Food Scooping Robot Learning Framework with Active Perception." CoRL 2023, PMLR 229. https://proceedings.mlr.press/v229/tai23a.html. Behaviour cloning from 60 kinesthetic demos; success is food covering at least a third of the spoon; 71% over six unseen foods (abstract, Table 1). Under-fill attributed to shallow insertion (appendix). *Relevance: depth error is the named fill failure even on a stiff arm.*
6. Bhaskar, Liu, Sharma, Shi, Tokekar. "LAVA: Long-horizon Visual Action based Food Acquisition." arXiv:2403.12876, 2024. https://arxiv.org/abs/2403.12876. UR5e with wrist RealSense; a network classifies food level into three depths before the scoop; 89 ± 4% over 46 bowls (abstract), depth class correct 85.7% of 175 (Sec. V-D1). *Relevance: wrist-image depth is set coarsely before the scoop, not servoed during it.*
7. Liu, Bhaskar, Tokekar. "Adaptive Visual Imitation Learning for Robotic Assisted Feeding Across Varied Bowl Configurations and Food Types." arXiv:2403.12891, 2024. https://arxiv.org/abs/2403.12891. End-to-end imitation from a static camera; results only as multiples of a baseline. *Relevance: offers no handle on depth.*
8. Keely, Franco, Grothoff, Jenamani, Bhattacharjee, Losey, Nemlekar (author order not re-checked). "Kiri-Spoon: A Kirigami Utensil for Robot-Assisted Feeding." arXiv:2501.01323, 2025. https://arxiv.org/abs/2501.01323. Shape-changing spoon; scooping is a pre-programmed fixed motion (Sec. 5.1). *Relevance: a hardware route to tolerance of scoop error.*
9. Obi, manufacturer FAQ (product page, not a paper). https://meetobi.com/faq/. Fixed path parallel to the bowl shape, a marked fill line, food repositioned after six scoops; no food sensing described. *Relevance: the commercial answer constrains the environment instead of sensing depth.*
10. Schenck, Tompson, Fox, Levine (author order not re-checked). "Learning Robotic Manipulation of Granular Media." CoRL 2017. https://arxiv.org/abs/1709.02833. Pinto beans, depth-camera height maps, a network trained on about 15,000 real scoops predicts height-map change; arm moved out of view before each image (Sec. 5.4). *Relevance: closed-loop only between scoops, at a data cost far above this project's.*
11. Zhu, Thangeda, Ornik, Hauser. "Few-shot Adaptation for Manipulating Granular Materials Under Domain Shift." RSS 2023. https://arxiv.org/abs/2303.02893. Action includes depth (0.03-0.08 m); a deep-kernel GP predicts scooped volume and adapts by Bayesian optimisation; 3.1 attempts on average (Table V); 6,700 real scoops offline. *Relevance: the published version of "adjust the depth target between scoops", without a VLM.*
12. Takahashi, Ko, Ummadisingu, Maeda. "Uncertainty-Aware Self-Supervised Target-Mass Grasping of Granular Foods." ICRA 2021. https://arxiv.org/abs/2105.12946. Pick height always 2 cm below the food surface (Sec. V-B); 82% within 10% of 17 g from 50 samples (Table I). *Relevance: surface-relative depth plus a small outcome model predicts mass from little data.*
13. Colombo, Busetto, Innocenti, Corno, Zanchettin, Savaresi. "Vision based robotic portion control for granular food." IFAC-PapersOnLine 59(18):253-258, 2025. https://doi.org/10.1016/j.ifacol.2025.10.229 (open copy: https://re.public.polimi.it/retrieve/ad491fd3-b815-420e-8450-da2f60f44dd0/1-s2.0-S2405896325016283-main.pdf). Wrist D435, static tool mask, HSV threshold, food area = full tool area minus visible area, stop at target area. Variability 8.13 / 8.40 / 9.42% at 10 / 15 / 30 mm/s (2D), 6.67 / 9.30 / 14.17% (3D) (Sec. 5); on a 7 cm heap, 150 g (2D) and 75 g (3D) against about 60 g expected. *Relevance: Plan A's measurement in all essentials, for fill rather than depth, with the heap failure documented.*
14. Candeias, Rhodes, Marques, Costeira, Veloso. "Vision Augmented Robot Feeding." ECCV 2018 Workshops. https://openaccess.thecvf.com/content_ECCVW_2018/papers/11134/Candeias_Vision_Augmented_Robot_Feeding_ECCVW_2018_paper.pdf. Wrist RGB on the spoon; hue-histogram correlation with the empty spoon; r² 0.75 to weight, empty/non-empty 95.8-98.6% (Sec. 4.4); feedback raised bite mass (Sec. 4.5). *Relevance: a fixed spoon mask gives a reliable class and a coarse quantity.*
15. Takahashi, Nakajima, Beltran-Hernandez, Kuroda, Ono, Tanaka, Hamaya, Ushiku. "SCU-Hand with Integrated Single-Sheet Valve." arXiv:2512.07091, 2025. https://arxiv.org/abs/2512.07091. Over-collect, then dispense under balance feedback; 80% within ±2 mg (abstract). *Relevance: coarse scoop plus a fine correction afterwards is an alternative pattern.*

### Q2: granular forces and servo sensing

16. Li, Zhang, Goldman. "A Terradynamics of Legged Locomotion on Granular Media." Science 339:1408-1411, 2013. https://arxiv.org/abs/1303.7065. Stress modelled as proportional to depth with an angle-dependent coefficient (Eq. 1); stated to break down when particle size approaches the intruder's length scale. *Relevance: source of the scaling law and of the warning about bean-sized grains.*
17. Albert, Pfeifer, Barabási, Schiffer. "Slow Drag in a Granular Medium." Phys. Rev. Lett. 82:205, 1999. (A) https://pure.psu.edu/en/publications/slow-drag-in-a-granular-medium/. Drag on a vertical cylinder is linear in diameter, quadratic in depth, independent of velocity. *Relevance: depth-squared load for a partially immersed tool.*
18. Brzinski, Mayor, Durian. "Depth-Dependent Resistance of Granular Media to Vertical Penetration." Phys. Rev. Lett. 111:168002, 2013. https://arxiv.org/abs/1307.4638. Force follows alpha·mu·rho·g·z on projected area (Eq. 2), alpha = 35 ± 5. *Relevance: a closed form to evaluate on the spoon CAD.*
19. Agarwal, Karsai, Goldman, Kamrin. "Surprising simplicity in the modeling of dynamic granular intrusion." Science Advances, 2021. https://pmc.ncbi.nlm.nih.gov/articles/PMC8064642. Static depth-proportional term plus a velocity-squared term; slow plate drag linear in depth. *Relevance: at scooping speeds only the depth term matters [inference].*
20. Albert et al. "Jamming and Fluctuations in Granular Drag," PRL 84:5122, 2000 (A), https://arxiv.org/abs/cond-mat/9912336; and "Stick-Slip Fluctuations in Granular Drag," PRE 64:031307, 2001 (A), https://arxiv.org/abs/cond-mat/0102523. Drag fluctuates as jammed states form and collapse. *Relevance: expect a spiky load signal with few beans across the spoon.*
21. Gravish, Umbanhowar, Goldman. "Force and Flow Transition in Plowed Granular Media." PRL 105:128301, 2010. (A) https://arxiv.org/abs/1008.4118. Plate drag depends on packing fraction. *Relevance: load is not a function of depth alone.*
22. Guillard, Forterre, Pouliquen. "Depth-Independent Drag Force Induced by Stirring in Granular Media." PRL 110:138303, 2013. (A) https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.110.138303. Drag becomes depth-independent once the tool re-enters its wake. *Relevance: repeated scoops on one track do not follow the fresh-bed law.*
23. Stone et al. "Getting to the bottom and top of a granular medium." Powders and Grains 2005. (A) https://collaborate.princeton.edu/en/publications/getting-to-the-bottom-and-top-of-a-granular-medium/. Penetration resistance changes near a solid bottom. *Relevance: load is a poor depth proxy near the bowl bottom.*
24. Dou et al. "NeuralActuator: Neural Actuation Modeling for Robot Dynamics and External Force Perception." RSS 2026, arXiv:2607.11734. https://arxiv.org/abs/2607.11734. Learned force estimation from servo telemetry on OpenManipulator-X, SO-101 and Franka; SO-101 force MAE 0.47-0.73 N (Table X), about 0.5 N noise floor; classical contact thresholds false-trigger 33-59% in free motion (Sec. IV-D). *Relevance: the only quantified force sensing from STS3215 telemetry on this arm.*
25. Shi, Hu, Hou, Wang, Liu, Song. "Minimalist Compliance Control." RSS 2026, arXiv:2603.00913. https://arxiv.org/abs/2603.00913. Model-based wrench from current or PWM; 0.69 ± 0.73 N on Dynamixel ToddlerBot (Fig. 3); stiction and backlash unmodelled; Feetech untested. *Relevance: realistic resolution for sensorless contact on hobby servos.*

### Q3: visual immersion and fill

26. Clarke, Rhodes, Atkeson, Kroemer. "Learning Audio Feedback for Estimating Amount and Flow of Granular Material." CoRL 2018, PMLR 87. https://proceedings.mlr.press/v87/clarke18a.html. Contact microphone on the scoop; mean RMSE 2.8 g for pouring (abstract); estimation during scooping left as future work. *Relevance: a non-visual post-scoop fill check.*
27. Sharma, Czarnecki, Chen, Xi, Xu, Wong. "How Much You Ate? Food Portion Estimation on Spoons." CVPR Workshops 2024. https://arxiv.org/abs/2405.08717. Grounding DINO plus SAM masks with known spoon size; best 21.9% MAPE (Table 1); food-mask MIoU 0.0896 (Table 2). *Relevance: generic segmentation is unreliable for the food/spoon boundary.*
28. Stråhle, Wingård Olsson. "Optical Load Detection: Load Weighing for Construction Machines using Stereo Vision and Convolutional Neural Networks." MSc thesis, Chalmers, 2022. https://odr.chalmers.se/server/api/core/bitstreams/693d90df-3e9e-4082-a46b-06cdebddd1dd/content. Bucket fill factor from D435i depth; fill MAE 0.03-0.05, weight MAPE 5.1-8.9% (Table 4.1); offline. *Relevance: fill is measured after the bucket leaves the pile.*
29. Liu, Wang, Feng (surnames not confirmed). "A Real-Time Sinkage Detection Method for the Planetary Robotic Wheel-on-Limb System via a Monocular Camera." Applied Sciences 14(6):2319, 2024. https://www.mdpi.com/2076-3417/14/6/2319. Wheel/terrain boundary by edge and line fitting; relative sinkage error within 4% (Table 4), 80 mm wheel. *Relevance: best numeric analogue of boundary-on-known-shape depth, side-on over fine soil.*
30. Vaughan, Dubey, Wee, Isaacs. "Real-time length measurement of epidural Tuohy needle during insertion." IET Sci. Meas. Technol. 7(4):215-222, 2013. (A) https://manuscript.isc.ac/Inventory/49/59813.htm. Tip depth from visible graduations; maximum error ±3 mm at 10 fps. *Relevance: markings make "known minus visible" work to a few millimetres.*
31. Reina, Milella, Panella. "Vision-based wheel sinkage estimation for rough-terrain mobile robots." M2VIP 2008. (A) https://search.isc.ac/inventory/49/2362178.htm. A printed concentric-circle pattern on the wheel gives sinkage by edge detection. *Relevance: precedent for a printed pattern on the tool.*
32. Brooks, Iagnemma, Dubowsky. "Visual wheel sinkage measurement for planetary rover mobility characterization." Autonomous Robots 21:55-64, 2006. (A) https://www.sciweavers.org/node/252843. Sinkage from the intensity difference between rim and terrain. *Relevance: foundational boundary-based immersion source; no numbers verified.*
33. RealSense support thread, librealsense issue #5477 (not a paper). https://github.com/IntelRealSense/librealsense/issues/5477. Thin-object depth on the D435 is limited by resolution and contrast. *Relevance: explains the missing spoon in depth.*

### Q4: low-cost arm error

34. Smith, Van Hoorick, Guizilini, Wang. "Fiducial Exoskeletons: Image-Centric Robot State Estimation." arXiv:2601.08034, 2026 (preprint). https://arxiv.org/abs/2601.08034. Markers on each SO-100 link give link poses from one image; Table I translation state error 0.18 vs 0.06 (units not given); grasp 9/10 vs 4/10. *Relevance: on this arm family, encoder kinematics is the weak link.*
35. Zhao, Kumar, Levine, Finn. "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware." RSS 2023. https://arxiv.org/abs/2304.13705. States arm accuracy of 5-8 mm (Sec. III); precision comes from closed-loop visual feedback. *Relevance: the reference for expected error and for closing the loop visually.*
36. Zuo, Qiu, Xie, Zhong, Wang, Yuille. "CRAVES: Controlling Robotic Arm with a Vision-based Economic System." CVPR 2019. (A) https://arxiv.org/abs/1812.00725. Controls a sensorless low-cost arm from camera pose estimation. *Relevance: camera as the source of truth.*
37. Hofer, Tanaka, Tamukoh, Nassiraei, Morie. "Depth-Based Visual Servoing Using Low-Accurate Arm." SCIS & ISIS 2016. (A) https://arxiv.org/abs/1612.03784. RGB-D servoing corrects a low-accuracy arm; over 95% grasp success (abstract). *Relevance: a non-learned precedent.*
38. Liu, Li, Shaw, Tao, Salakhutdinov, Pathak. "FACTR: Force-Attending Curriculum Training for Contact-Rich Policy Learning." arXiv:2502.17432, 2025. https://arxiv.org/abs/2502.17432. Gravity and friction compensation on a Dynamixel leader arm; external torque from the Franka follower. *Relevance: not evidence for current-based contact sensing on a hobby follower.*
39. Yen, Tang, Lin, Lin. "Development of a Virtual Force Sensor for a Low-Cost Collaborative Robot and Applications to Safety Control." Sensors 19(11):2603, 2019. https://pmc.ncbi.nlm.nih.gov/articles/PMC6612363/. Motor-current observer; friction hides small torques, usable range 20-80 N (Sec. 4.6). *Relevance: friction sets a detection floor above scooping forces.*
40. LeRobot SO-101 documentation (not peer reviewed). https://huggingface.co/docs/lerobot/so101. Six STS3215 motors, 1/345 gearing; no accuracy, backlash or payload figures.

### Q5: TRANSIC and relatives

41. Jiang, Wang, Zhang, Wu, Fei-Fei. "TRANSIC: Sim-to-Real Policy Transfer by Learning from Online Correction." arXiv:2405.10315, 2024. https://arxiv.org/html/2405.10315. Summarised in Section 6. *Relevance: the template for Plan B, on a learned base with point clouds.*
42. Johannink, Bahl, Nair, Luo, Kumar, Loskyll, Aparicio Ojea, Solowjow, Levine. "Residual Reinforcement Learning for Robot Control." arXiv:1812.03201, 2018. https://ar5iv.labs.arxiv.org/html/1812.03201. Hand-engineered controller plus RL residual on low-dimensional state; about 8,000 real samples, roughly three hours (Sec. VI-B); 15/20 vs 2/20 on misaligned blocks (Fig. 3a). *Relevance: closest precedent for a classical base with hand-made features.*
43. Silver, Allen, Tenenbaum, Kaelbling. "Residual Policy Learning." arXiv:1812.06298, 2018. https://ar5iv.labs.arxiv.org/html/1812.06298. RL residual on hand-designed policies in simulation; zero-initialised output layer. *Relevance: source of the zero-initialisation practice.*
44. Schoettler, Nair, Luo, Bahl, Aparicio Ojea, Solowjow, Levine. "Deep Reinforcement Learning for Industrial Insertion Tasks with Visual Inputs and Natural Rewards." arXiv:1906.05841, 2019. https://ar5iv.labs.arxiv.org/html/1906.05841. Residual on a P-controller; 84% (state) and 80% (images) vs 60% for the controller alone (Fig. 6). *Relevance: mild support for hand-made features over images.*
45. Zeng, Song, Lee, Rodriguez, Funkhouser. "TossingBot: Learning to Throw Arbitrary Objects with Residual Physics." RSS 2019. https://ar5iv.labs.arxiv.org/html/1903.11239. Analytic ballistics plus a one-scalar residual labelled from the landing point; 84.7% vs 61.3% physics-only. *Relevance: analytic base, one-DoF residual, outcome-labelled.*
46. Davchev, Luck, Burke, Meier, Schaal, Ramamoorthy. "Residual Learning from Demonstration: Adapting DMPs for Contact-rich Manipulation." arXiv:2008.07682. https://ar5iv.labs.arxiv.org/html/2008.07682. RL residual on a DMP; 86.9% vs 31.4% (Table IV); 500 episodes, about 2 h. *Relevance: fixed nominal trajectory plus residual, hundreds of episodes.*
47. Carvalho, Koert, Daniv, Peters. "Residual Robot Learning for Object-Centric Probabilistic Movement Primitives." arXiv:2203.03918, 2022. https://ar5iv.labs.arxiv.org/html/2203.03918. Residual switched on only in a low-variance phase; an always-on residual drifted (Sec. IV-B). *Relevance: phase-dependent gating matters.*
48. Xu, Hou, Liu, Song. "Compliant Residual DAgger: Improving Real-World Contact-Rich Manipulation with Human Corrections." NeurIPS 2025, arXiv:2506.16685. https://arxiv.org/html/2506.16685v5. Delta corrections applied while the base runs; 50-100 episodes; residual beat fine-tuning and retraining; sign-flip risk under tracking error (Sec. 3.1). *Relevance: best practical guide to collecting nudges; its gains leaned on force input.*
49. Ankile, Simeonov, Shenfeld, Torne, Agrawal. "From Imitation to Refinement: Residual RL for Precise Assembly." arXiv:2407.16677, 2024, https://arxiv.org/html/2407.16677; and Yuan, Mu, Tao, Fang, Zhang, Su. "Policy Decorator." arXiv:2412.13630, 2024, https://arxiv.org/html/2412.13630. Residuals on frozen policies; local corrections that saturate under larger errors; bounded residual found essential (Policy Decorator Sec. 5.4.1). *Relevance: clamp the offsets and remove large bias in the base.*
50. Ankile, Jiang, Duan, Shi, Abbeel, Nagabandi. "Residual Off-Policy RL for Finetuning Behavior Cloning Policies." arXiv:2509.19301, 2025. https://arxiv.org/html/2509.19301v2. 14% to 64% after 134 real rollouts (Sec. V-B). *Relevance: residual data budgets in the low hundreds of episodes.*
51. Luo, Xu, Wu, Levine. "Precise and Dexterous Robotic Manipulation via Human-in-the-Loop Reinforcement Learning." arXiv:2410.21845, 2024. https://arxiv.org/html/2410.21845; LeRobot docs (not peer reviewed): https://huggingface.co/docs/lerobot/hilserl. Image RL with interventions, 1-2.5 h per task; reward classifier from about 200 positives and 1,000 negatives, over 95% (Sec. 3.5); residual-RL baseline 0 / 0 / 97% (Table 1b). *Relevance: a heavier alternative, and the source of the cheap classifier.*
52. Iavorskaia, Dietz, Albrecht, Khadiv. "Res-HIL: Human-Guided Residual Reinforcement Learning for Sample-Efficient Dexterous Manipulation." arXiv:2609.30023, 2026. (A) https://arxiv.org/abs/2609.30023. Interventions directly supervise a zero-initialised residual; gains after ten minutes online. *Relevance: interventions should supervise a residual, not the whole policy.*
53. Celemin, Maeda, Ruiz-del-Solar, Peters, Kober. "Reinforcement learning of motor skills using Policy Search and human corrective advice." IJRR 38(14), 2019. (A) https://research.tudelft.nl/en/publications/a340c617-3df7-4860-9f0a-5acdcc70d1c6. Human advice on movement-primitive parameters; 4 to 40 times faster than RL alone. *Relevance: nearest to human nudges on a parametric trajectory.*
54. Human-in-the-loop baselines: Kelly et al., "HG-DAgger," arXiv:1810.02890, https://ar5iv.labs.arxiv.org/html/1810.02890; Mandlekar et al., "Human-in-the-Loop Imitation Learning using Remote Teleoperation," arXiv:2012.06733, https://ar5iv.labs.arxiv.org/html/2012.06733; Liu et al., "Robot Learning on the Job" (Sirius), RSS 2023, https://arxiv.org/html/2211.08416; Hoque et al., "ThriftyDAgger," CoRL 2021 (A), https://arxiv.org/abs/2109.08273; Spencer et al., "Learning from Interventions," RSS 2020 (A), https://www.roboticsproceedings.org/rss16/p055.html. All retrain the whole policy from interventions; Sirius zero-weights the 15 steps before an intervention; ThriftyDAgger gates on novelty and risk. *Relevance: TRANSIC's baselines and the source of gate designs.*

### Q6: small VLMs

55. Du, Konyushkova, Denil, et al. "Vision-Language Models as Success Detectors." arXiv:2303.07280, 2023. (A) https://arxiv.org/abs/2303.07280. Success detection as VQA with a fine-tuned large VLM. *Relevance: the founding case for C(1), with a large model.*
56. Agia, Sinha, Yang, et al. "Unpacking Failure Modes of Generative Policies: Runtime Monitoring of Consistency and Progress." CoRL 2024. https://arxiv.org/abs/2410.04640. Fast failures by an action-consistency statistic, slow ones by VLM video QA; GPT-4o mean response 14.0 s (Sec. 4.2). *Relevance: VLMs for slow judgements, cheap statistics for fast ones.*
57. Navasardyan, Danielyan, Davtyan. "FailBench: How Reliable are VLMs at Judging Robot Task Success?" arXiv:2609.03611, 2026 (preprint). https://arxiv.org/abs/2609.03611. 2,197 attempts, 13 detectors; best 0.77 balanced accuracy; 2-3B models 0.50-0.54 (Tables 1, 7); fine-tuned detectors below their base models. *Relevance: strongest counter-evidence to a small VLM judge or gate.*
58. Grislain, Rahimi, Sigaud, Chetouani. "I-FailSense." arXiv:2509.16072, 2025, https://arxiv.org/html/2509.16072v3; Duan et al., "AHA," arXiv:2410.00371, 2024 (A), https://arxiv.org/abs/2410.00371. Failure-tuned VLMs of 3B and above; I-FailSense's gain over zero-shot disappears on real data (Table II). *Relevance: failure VLMs need task-shaped data and are server-sized.*
59. Rahmanzadehgervi, Bolton, Taesiri, Nguyen. "Vision language models are blind." arXiv:2407.06581, 2024, https://arxiv.org/abs/2407.06581; Fu et al., "BLINK," ECCV 2024 (A), https://arxiv.org/abs/2404.12390; Chow et al., "PhysBench," ICLR 2025 (A), https://arxiv.org/abs/2501.16411. Frontier VLMs average 58.07% on trivial geometry; linear probes on the encoders recover it. *Relevance: "do beans reach the rim" is this kind of question.*
60. Liao, Li. "Geometry-Enhanced Portion Estimation for Multimodal LLMs." arXiv:2607.16514, 2026. (A) https://arxiv.org/abs/2607.16514; Zhang et al., "Why are Visually-Grounded Language Models Bad at Image Classification?" NeurIPS 2024 (A), https://arxiv.org/abs/2405.18415. A small head on frozen DINOv2 cuts portion error 33-41% against asking the model. *Relevance: favours geometry plus a small probe for "how much food".*
61. Marafioti, Zohar, Farré, et al. "SmolVLM." arXiv:2504.05299, 2025. https://arxiv.org/abs/2504.05299. 256M / 500M / 2.2B; 0.8 / 1.2 / 4.9 GB GPU RAM (Table 1). *Relevance: smallest candidates; no CPU latency stated.*
62. Shukor, Aubakirova, Capuano, et al. "SmolVLA." arXiv:2506.01844, 2025. https://arxiv.org/abs/2506.01844. Frozen small VLM plus about 100M action expert; 50 demos per task; SO-100 average 78.3% vs ACT 48.3% (Table 3). *Relevance: same arm family; frozen backbone with a small trained head.*
63. Moondream model card and blog (not peer reviewed). https://huggingface.co/vikhyatk/moondream2, https://moondream.ai/blog/introducing-moondream-0-5b. 0.5B model, 996 MiB runtime at 8-bit; no latency figure.
64. Xiao, Wu, Xu, et al. "Florence-2." arXiv:2311.06242, 2023. (A) https://arxiv.org/abs/2311.06242; model card https://huggingface.co/microsoft/Florence-2-base. 0.23B / 0.77B. *Relevance: a small detector for masks rather than a fill judge [inference].*
65. Nair, Rajeswaran, Kumar, Finn, Gupta. "R3M." CoRL 2022. (A) https://arxiv.org/abs/2203.12601. Frozen pretrained encoder; real tasks from 20 demonstrations. *Relevance: support for C(3).*
66. Hansen, Yuan, Ze, et al. "On Pre-Training for Visuo-Motor Control: Revisiting a Learning-from-Scratch Baseline." arXiv:2212.05749. (A) https://arxiv.org/abs/2212.05749; Burns et al., "What Makes Pre-Trained Visual Representations Successful for Robust Manipulation?" arXiv:2312.12444 (A), https://arxiv.org/abs/2312.12444. A shallow ConvNet from scratch is competitive; frozen features are fragile under lighting shift. *Relevance: counter-evidence to C(3).*

### Q7: sim-to-real

67. Matl, Narang, Bajcsy, Ramos, Fox. "Inferring the Material Properties of Granular Media for Robotic Tasks." ICRA 2020. https://arxiv.org/abs/2003.08032. Friction and restitution of rigid-sphere grains inferred from depth images of piles; shape mismatch raised error (Sec. VI-A). *Relevance: the recipe for calibrating a bead simulation; beans are far from spherical.*
68. Hong, Chen, Xu, Wang, Wang, Zhang, Liu, Zhu, Li, Driggs-Campbell. "Gotta Scoop 'Em All: Sim-and-Real Co-Training of Graph-based Neural Dynamics for Long-Horizon Scooping." Author PDF labelled ICRA 2026. https://jerrywrx.github.io/data/ICRA26_4643_FI.pdf. Rigid spheres in Isaac Gym; 2,500 simulated plus 50 real samples (Sec. V-A); the simulation-only model overestimates effects; scoop angles grid-searched on the real robot (Sec. IV-C). *Relevance: the most direct evidence on trusting a rigid-sphere simulation.*
69. Wang, Beltran-Hernandez, Takahashi, Hamaya. "Simulation-Driven Evolutionary Motion Parameterization for Contact-Rich Granular Scooping with a Soft Conical Robotic Hand." arXiv:2604.05531, 2026. https://arxiv.org/abs/2604.05531. Five-parameter scoop tuned in MuJoCo with CMA-ES, run untuned; 10/10/9 balls in simulation (Table I), 7.9 of 10 real on average (Table II). *Relevance: the same workflow, with a 20% yield loss on transfer.*
70. Wang, Gu, Fu, Shangguan, He, Xue, Fu, Seita. "SCOOP'D: Learning Mixed-Liquid-Solid Scooping via Sim2Real Generative Policy." arXiv:2510.11566, 2025. https://arxiv.org/abs/2510.11566. Zero-shot from simulation on object-pose state; 82.5% real vs 91.7% simulated. *Relevance: transfer of discrete-object capture, not fill mass.*
71. Niu, Jin, Zhang, Zhu, Zhao, Zhang. "GOATS: Goal Sampling Adaptation for Scooping with Curriculum Reinforcement Learning." IROS 2023. https://arxiv.org/abs/2303.05193. Water scooping to a target amount; real error 11-14% vs 5-10% simulated, attributed to the real scoop diving deeper (Sec. V-E). *Relevance: depth error named as the transfer gap.*
72. Radulov, Wright, Little, Cooper, Pizzuto. "FLIP: Flowability-Informed Powder Weighing." arXiv:2506.03896, 2025. (A) https://arxiv.org/abs/2506.03896; Wei et al., "A Physics-informed Demonstration-guided Learning Framework for Granular Material Manipulation," arXiv:2406.09178, https://arxiv.org/abs/2406.09178. Angle-of-repose calibration: 2.12 ± 1.53 mg vs 6.11 ± 3.92 mg for blind randomisation; the MPM work reports only qualitative transfer. *Relevance: second result that a one-off calibration beats randomisation.*

---

## Leads that could not be opened (not cited; worth checking by hand)

- Paume, Aussillous, Pouliquen, "Finite size effects during the penetration of objects in a granular medium," Soft Matter 2024 (DOI 10.1039/D3SM01242E): publisher returned 403. The most relevant lead for the bean-size caveat.
- Radulov, Little, Cooper, Pizzuto, "Vision-guided adaptive scooping for powder weighing in autonomous chemistry laboratories," Digital Discovery 2026: 403.
- "Elastostatic-Kinematic Calibration of the Lunar Rover Mini 6 DOF Robotic Arm" (DOI 10.1007/978-3-031-89471-8_25): PDF text unreadable. Would be the closest sag-compensation paper for an RC-servo arm.
- Egli and Hutter RL excavation papers; Luengo, Singh, Cannon soil-tool model; Reece / McKyes earthmoving equation: repository errors.
- A CASE 2024 paper on tactile prediction of scooped weight with a spoon (DOI 10.1109/CASE59546.2024.10711679).
- CORSMAL container fill-level benchmark (arXiv:2107.12719).
- REFLECT, DoReMi, Code-as-Monitor, KnowNo, SpatialVLM, EnsembleDAgger, LazyDAgger, ConRFT, GranularGym: not opened.
- Publication venues for [41], [42], [44] and [46] were not shown on the pages opened, so they are cited by arXiv number only. STS3215 load-register semantics were seen only in blog snippets.
