# Wrist-camera immersion pilot (sim only), 2026-11-17

**Everything here is MuJoCo sim with capsule beans, rendered by MuJoCo's OpenGL renderer: perfect colour
contrast, no real lighting, no motion blur, no real camera noise.** Setup: chosen sideways spoon (drop 10 mm,
bend 20°, neck 31 mm), bowl at 0.30 m, base plan = the classical planner at real margins (as in
`../transic_sim/`). Scripts: `wd.py` (pipeline), `report.py` (tables), `run.sh`; remote copy and data in
`~/wrist_depth/` on Macchiato (`out/frames.jsonl`, `out/closed.json`).

## Verdict

PART2_VERDICT

## Method

- **Scenes.** 10 medium (450 beans, ~2 cm) + 6 full (1050 beans, ~4 cm) piles from `~/transic_sim/out/`, each
  under 5 conditions: no error, tip 10 mm high, tip 10 mm low, surface seen 5 mm high, surface seen 5 mm low
  (E2-style injection: tip error goes into `SpoonIK.correction`, i.e. the robot's belief is wrong, the sim tip is
  the truth). 80 episodes.
- **Probe descent (part 1).** Same entry and angle as the base plan, insertion extended by up to 20 mm (sim
  margins if needed to stay plannable), cut after the insert phase. GPU physics, joint states recorded every
  50 ms (~0.3–1 mm of tip travel per frame), then each frame re-rendered on the CPU from the wrist camera
  (640×480).
- **Spoon footprint.** One render with the beans removed gives the spoon's pixels and their 3-D points (fixed
  in the image, since the camera is rigid with the spoon). Each footprint pixel gets a height above the dish
  tip from the camera pose.
- **Visibility per frame.** A pixel of the footprint is "visible" if it still shows spoon: (a) flat-colour
  segmentation pass (optimistic), (b) plain RGB threshold (red bean vs grey spoon).
- **Estimates.**
  - *Stripe boundary:* 2 mm virtual graduation bands by height above the tip; scan from the top down, immersion
    = top of the first band that is < 50% visible.
  - *Covered area* (the Colombo-style baseline): covered fraction mapped through the footprint's height CDF.
  - *Touch-off:* first frame where the tip band (lowest 3 mm of the footprint) is < 90% visible.
- **Truth.** Immersion = undisturbed local bean surface at the tip's xy (p90 of bean tops within 10 mm in the
  settled pile) minus the true tip height. "First contact" = first frame with a spoon-bean contact.

## Part 1: what the wrist camera sees

![wrist frames](wrist_frames.png)

*Full pile, no error. White: spoon footprint (no beans). Red tint: footprint pixels covered by beans. Yellow: the
true waterline (footprint pixels at the true immersion height). Cyan: the stripe estimate. Magenta: dish tip.
At 8.5 mm and 12.7 mm true depth the dish face is still fully visible; at 23 mm beans have spilled over the front
rim and the estimate reads 6 mm.*

**Which parts of the spoon are visible with this mount.** The camera looks down the neck into the dish: it sees
the dish's *inside* face (concave side) and the top of the neck, about 24,600 px, spanning 0–86 mm of height
above the tip. It does **not** see the dish's back/underside, which is the part that actually goes under the
beans. Beans beside the dish are next to it in the image, not in front of it, so a submerged rim does not hide
any footprint pixel. Pixels only disappear once beans spill over the front rim into the dish.

PART1_TABLES

## Part 2: closed loop (touch-off, then the normal plan relative to it)

PART2_TABLES

## Caveats

- Sim rendering, perfect colour contrast, capsule beans of one size, no real lighting, shadows or blur; the
  segmentation rows are an upper bound and RGB thresholding here is nearly as good only because of that.
- Truth "surface" is the p90 of settled bean tops near the tip; with 8–15 mm beans the surface itself is only
  defined to a few mm.
- The touch-off bias is calibrated on the no-error episodes of the same scenes and reused on the error episodes
  (optimistic; a real calibration would use separate piles and real beans).
- The camera-stopped scoop is run on a fresh copy of the pile: the probe dip (which goes ~11 mm into the beans
  before it fires) is not simulated as disturbing the pile.
- The probe follows the planner's own depth limit; when the base plan was unplannable under the wrong belief the
  probe uses the nominal entry (privileged).
- Orientation of the camera is taken from the sim (true); a real one comes from FK and carries sag.
