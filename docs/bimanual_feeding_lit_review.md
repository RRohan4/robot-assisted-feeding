# Bimanual feeding: literature review and gaps (Nov 20, 2026)

This review asks what remains unsolved in robot-assisted feeding, and which of those problems two 5-DOF SO-101 arms could take on. Arm 1 holds the printed spoon. Arm 2 is the weak leader arm with a hook or paddle and no gripper.

Each paper is marked by how much of it I read: **[read]** means its limitations, discussion or future-work sections were read; **[abs]** means only the abstract or a snippet was seen. Anything unverified is marked **[?]**.

---

## 1. What the field says is still broken

| # | Open problem | Evidence |
|---|---|---|
| 1 | **Open-loop skills.** Slips, deformation and failed piercing go uncorrected. | Gordon 2019, VAPORS, FLAIR, SAVOR, Nanavati HRI'25, FEAST |
| 2 | **The long tail of foods.** Thin or flat, noodles, sticky, fragile, rolling, tough and mixed-texture foods. | HapticVisualNet, CARBS, VAPORS, FLAIR, SAVOR, LAVA |
| 3 | **Bite-size control.** Bites come out too small or messy, and their size drifts as food consistency changes during a meal. The Obi can't portion. | VAPORS, FLAIR, FEAST |
| 4 | **Liquids.** Food spills during scooping and transport; small bowls are the worst. | LAVA/AVIL, Kiri-Spoon, Shaikewitz ICRA'23 |
| 5 | **Last bites and plate clearing.** Few strands left, items stuck at the edge, scattered peas, residue. **No paper measures residue directly.** | CARBS, VAPORS, LAVA |
| 6 | **Cutting to bite size.** Tough items are left uncut. | FLAIR, REPeat |
| 7 | **Detecting and recovering from failures.** Every meal had off-nominal events (up to 22). A failed transfer went undetected. | Nanavati HRI'25, FEAST |
| 8 | **Perception.** Open-set food recognition, lighting, the mouth hidden behind the utensil. | VAPORS, FLAIR, SAVOR, Feel the Bite, FEAST |
| 9 | **Comfort during transfer.** Whether the spoon goes inside or outside the mouth, spoon size ("too big"), and users pulling back early from distrust. | Belkhale, Shaikewitz, Feel the Bite |
| 10 | **Speed.** A robot takes 1–2.5 min per bite; a human feeds in 18–30 s. Caregivers give up: "Let me just feed you." | Nanavati HRI'25 |
| 11 | **Autonomy, interface, bite timing and cognitive load**, especially at social meals. | Bhattacharjee HRI'20, Ondras CoRL'22, Nanavati HRI'23, WAFFLE, CHI'26 white-glove |
| 12 | **Deployment.** About $50k per system, setup burden, and few long-term in-home studies with target users. | Nanavati HRI'25, FEAST, Feel the Bite |

Caregivers in Nanavati HRI'25 said they "choose foods that [the care recipient] likes **and the robot can pick up**." Ramen was called out as hard. In other words, the food the robot can handle limits the menu today.

## 2. Bimanual and container-handling work

- **CARBS**, Grannen, Wu, Belkhale, Sadigh, CoRL 2022 [read]. https://arxiv.org/abs/2211.14652
  - **Setup:** two 7-DOF Frankas. One arm holds a spoon; the other holds a printed concave pusher with a force/torque sensor. The action space is cut down to the pusher travel α and the food's (x, y).
  - **Results:** 87% success on rigid foods, +25.8% over a single arm.
  - **Limits:** sticky food (cheesecake), items rolling off (blueberries), several items at once. Scattered or cluttered plates are listed as future work.
  - **The plate stays flat. The second arm only pushes and pins food; it never moves the container.**
- **VAPORS**, Sundaresan, Wu, Sadigh, CoRL 2023 [read; venue ?]. https://arxiv.org/abs/2309.05197
  - **Method:** a high-level policy, trained in sim, chooses between group, twirl, and push-and-scoop. Bimanual scooping of jelly beans.
  - **Limits:** a small set of primitives that run open-loop.
  - **Failures:** twirling breaks down "when few strands remained" or at the plate edge, and "plate clearance alone" is too weak a metric.
- **REPeat**, Ha, …, Bhattacharjee, 2024 [abs]. https://arxiv.org/abs/2410.10017. Plans push, cut and flip before acquiring, using a real-to-sim-to-real MPM model. Pushes food **against the plate wall**; the plate is non-slip and fixed. +27%.
- **Robot stir-fry**, Liu et al., RA-L 2022 [read]. https://arxiv.org/abs/2205.05960. **One arm moves the wok while the other works the spatula.** This is the clearest robot example of one arm moving the container, but the goal is stirring, not clearing residue.
- **Tsuchiya et al., 2019** [abs]. Two-arm pouring from deformable containers: one hand supports from below while the other lifts.
- **Bhattacharjee et al., "Role of Haptics in Fork-based Food Manipulation"**, RA-L 2019 [read]. https://arxiv.org/abs/1804.08768
  - **Human study:** people "used one hand to **tilt or hold the container**, while the other hand scraped the food … often using the **container wall as a support**."
  - **The robot never did this.** Noodles and potato salad were left out because scooping and twirling weren't implemented.
- **Cutting:**
  - Sharma 2019 (two Frankas, the holding arm is a static fixture).
  - RoboNinja (RSS'23; whether it is bimanual is unverified [?]).
  - Sashimi-Bot (2025, three arms).
  - SliceIt! (ICRA'24, single arm, not about feeding).
  - In all of them the holding arm is passive.
- **Scooping from containers, all single-arm with the container fixed:**
  - SCOOP'D (2025, low-cost 6-DOF arm, 82.5% success).
  - SCU-Hand (ICRA'25).
  - LAVA and AVIL (UMD 2024; spillage, one bowl only, no residue analysis).
  - **None of them tests a low fill level.**
- **Low-cost bimanual:**
  - ALOHA, and Mobile ALOHA ("Cook Shrimp" 40% successful over 5 trials).
  - BiGym (CoRL'24): 40 tasks, **none involving acquiring food or granular material**.
  - **No peer-reviewed SO-100/SO-101 work on food or feeding was found.** There are only hackathon and student repos (for example, a single-SO-101 assistive-feeding-arm repo, Oct 2026).
- **Positioners** (industrial welding, 1980s–2000s; Pashkevich 2003; ABB MultiMove). A second axis orients the workpiece so the tool arm stays away from its joint limits and singularities. **No learning-era paper applies this to food or to cheap low-DOF arms.**

## 3. Gaps that fit this setup

1. **Tilting the container to clear residue during feeding.** No robot paper was found. The only precedent is human behavior (Bhattacharjee 2019: tilt with one hand, scrape against the wall with the other). Bimanual feeding work (CARBS, VAPORS, REPeat) keeps the plate fixed. The tilt work in `experiments/bimanual_tilt` (sim) is the first of its kind, if it holds up on hardware.
2. **The second arm as a positioner for a 5-DOF tool arm.** Tilting the bowl supplies the spoon orientation the arm can't reach. The framing comes from industrial positioners and hasn't been used for food or cheap arms.
3. **A weak second arm that doesn't grasp.** All prior bimanual food work uses two strong 7-DOF arms. Tilting through contact with a hook or paddle on a torque-limited leader arm hasn't been studied.
4. **Nearly empty containers and a metric for clearing them.** No benchmark reports what fraction of a bowl gets cleared. CARBS and VAPORS name residue and "few strands left" as failure modes. A cheap, reproducible "clear the bowl" task would fill a gap that BiGym and the ALOHA tasks leave.
5. **Comparing tilting, pushing and single-arm scraping on the same food.** Nobody has done this. CARBS compared pushing against a single arm only.
6. **The first peer-reviewed SO-10x feeding work.** The cost argument is strong: about $50k per system is a stated adoption barrier (Nanavati HRI'25).

## 4. Problems this hardware probably can't take on

- Cutting tough food: not enough torque.
- Opening packaging: no gripper on arm 2.
- Comfort inside the mouth: needs force sensing and a user study.
- Speed and social-dining HRI: worth doing later, but not a manipulation contribution.

Liquids (problem 4) and noodles (problem 2) could be follow-ups that use the same tilting arm. Soup residue in a tilted bowl extends gap 1 directly. Twirling with a held spoon is the human method and fits gap 3. Neither can be simulated cheaply in the current setup.

## 5. Suggested paper framing

> *A low-cost second arm as a container positioner: clearing the last bites with two 5-DOF arms.*

- **Contribution:** the second arm tilts and presents the bowl instead of pushing food. This supplies the DOF the spoon arm is missing.
- **Metric:** fraction of the bowl cleared over N scoops.
- **Baselines:** single-arm scraping; a CARBS-style paddle push; a fixed wedge; the tilt schedule; the oracle (sim result: 28% → 61–65% → 72%).
- **Extension:** deep or narrow containers (yogurt or pudding cups) and soup.
- **Needed first:** the real-robot wedge test, then the leader arm with a clamp or hook.

## Unverified / to read in full
- The venues for SPANet, Gordon 2019, Belkhale (ICRA'22?) and VAPORS (CoRL'23?).
- Whether RoboNinja is bimanual.
- The full text of Tsuchiya 2019.
- The Krebs & Asfour bimanual taxonomy.
- The full text of Nanavati HRI'23 and of CHI'26.
- The Obi's limitations, which are second-hand only.
- **Read CARBS and Bhattacharjee 2019 in full before writing related work.** They are the closest prior work.
