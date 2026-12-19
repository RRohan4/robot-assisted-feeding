# Demo: ReKep feeding on the SO-101

The full demo: the arm finds a breadstick on the table, picks it up near one end, lifts it, waits for your
face, lines up in front of your mouth, brings the free end in to just in front of your lips, holds 5 s, drops
it and folds back to rest. Picking up a block (section 4) is the shorter warm-up.

Run everything from `~/feeding` in Ubuntu (WSL). Every command below starts with `.venv/bin/python`. How the
feeding is formulated, and why: [src/feeding/rekep/CONTROL_NOTES.md](src/feeding/rekep/CONTROL_NOTES.md).

## 1. Before the demo

1. **Arm:** power on and plug in USB (it shows as `/dev/ttyACM0`).
2. **Camera:** plug the RealSense into the port that worked (no hub). Then, in **Windows PowerShell (admin)**, keep this running:
   ```powershell
   usbipd list                                  # find the RealSense busid
   usbipd attach --wsl --busid <busid> --auto-attach
   ```
   Check in Ubuntu: `lsusb | grep RealSense`
3. **Molmo and SAM (run on the GPU server):** load the SSH key into the agent once per session:
   ```bash
   export SSH_AUTH_SOCK=~/.ssh/agent.sock
   ssh-add -l >/dev/null 2>&1; [ $? = 2 ] && rm -f ~/.ssh/agent.sock && eval $(ssh-agent -a ~/.ssh/agent.sock)  # start the agent if it is not running
   ssh-add -l || ssh-add                        # enter the passphrase if asked
   ssh user@gpu-server echo ok     # should print ok
   ```
4. **Check the calibration.** Start with the arm folded at rest and unpowered (run `--reset` first if it is
   holding a pose; the check refuses to run on a powered arm and never changes torque). Then move the arm
   by hand and click the real claw tip:
   ```bash
   .venv/bin/python scripts/rekep_pickup.py --reset   # only if the arm is not already folded at rest
   .venv/bin/python experiments/check_calibration.py
   ```
   The red dot should sit on the claw tip; the clicked error should be under ~5 mm.
   If it is off (camera was bumped), recalibrate (step 5).
5. **Recalibrate (only if needed, ~3 min):** fold the arm to rest, then
   ```bash
   .venv/bin/python experiments/realsense_ik_auto.py            # dry run: shows the planned poses
   .venv/bin/python experiments/realsense_ik_auto.py --execute  # moves through ~15 poses
   ```
   Click the claw tip in each frame (Enter accept, s skip, z back). Aim for a median under ~2 px. It ends
   with a `[depth check]` line: put that number in `depth_scale_correction` in
   `src/feeding/rekep/configs/config.yaml` (it has ranged 0.973–1.006 between calibrations).
6. **Check the face tracking** (no arm motion): sit where you will for the demo (section 2) and run
   ```bash
   .venv/bin/python experiments/check_face_tracking.py
   ```
   The red dot should sit on your lips and the white line come straight out of your face; it prints the
   mouth position and your eye spacing (should read ~85–95 mm). q quits.

## 2. Set up

- **Breadstick:** on the bare table, 25–30 cm in front of the robot base, lying roughly **left–right**
  (across the line from the base), nothing else within ~12 cm. The arm grasps it 1.5 cm in from the end
  nearer the base, so the rest sticks out.
- **You:** sit **to the side of the arm, facing across it**, mouth about 40 cm out and 20 cm to the side of
  the base and ~25 cm above the table, in view of the external camera. Head-on in front of the robot is
  harder: with 5 joints, level food held across the jaws points sideways from the arm.
- You don't need to be in view until the food is lifted; it waits for your face as long as it takes.

## 3. Run the feeding demo

```bash
# Optional: the whole thing in simulation (scripted moving face, no hardware):
.venv/bin/python scripts/rekep_pickup.py --task feed --sim

# Plan with the real camera, nothing moves (checks camera + Molmo + SAM + robot):
.venv/bin/python scripts/rekep_pickup.py --task feed

# The real run:
.venv/bin/python scripts/rekep_pickup.py --task feed --execute
```

What it does:

| Stage | What happens |
|---|---|
| perception | Molmo points at the breadstick, SAM 2 segments it, depth gives its ends and keypoints |
| 1 grasp | descends onto the grip point near one end and closes |
| 2 lift | lifts it 6 cm |
| wait | holds the food up until it sees your face ("waiting for a face") |
| 3 line up | brings the free end 12 cm out in front of your mouth, level (within 25°) and pointing at it (within 30°) |
| 4 approach | straight in to 5.5 cm in front of your lips; no part of the food within 4.5 cm of your face |
| hold | locks there for 5 s; re-aligns only if you move enough to put it out of line |
| finish | opens the claw (drops the food) and folds to rest |

The **Feeding** window shows the live camera: red dot = your mouth, green = the feed point, blue = the food
tip. The terminal prints once a second how far the tip is from the feed point and the food from your face,
and how many re-plans per second the solver is doing. If your face is lost it holds still (close to the mouth
it keeps going for up to 2 s, since the arm itself can hide your face).

Stop at any time: **q / Esc** in the window, or **Ctrl+C**. The arm stops and holds.

**Continue a run** with the food still in the claw (skips perception and the grasp; uses the current
program and settings):
```bash
.venv/bin/python scripts/rekep_pickup.py --resume outputs/rekep/<time> --execute
```

**Afterwards, or if a run stops partway:** lift clear, rise to halfway, open, fold to rest (does nothing if
already folded):
```bash
.venv/bin/python scripts/rekep_pickup.py --reset
```

## 4. Warm-up: pick up a block

Block 25–30 cm in front of the base, any orientation:
```bash
.venv/bin/python scripts/rekep_pickup.py              # plan only
.venv/bin/python scripts/rekep_pickup.py --execute    # pick up, lift, release, fold
.venv/bin/python scripts/rekep_pickup.py --task end_pickup --object breadstick --execute  # grasp near one end
```
A different object: `--object "red cup"` (the Molmo prompt becomes "Point to the center of the red cup.").

## 5. What to show

Each run saves a folder `outputs/rekep/<time>/`:

| File | ReKep stage | Shows |
|---|---|---|
| `query_img.png` | 1 keypoint proposal | numbered keypoints: 0 centre, 1/2 ends, 3 table point, 4/5 grip points |
| `molmo.json`, `sam.json` / `sam.npz` | 1 | Molmo's point; SAM's masks and scores |
| `output_raw.txt` | 2 constraint generation | the constraint program (feeding: 4 stages; 3 and 4 tracked) |
| `stage*_constraints.txt`, `metadata.json` | 2 | the program split per stage |
| `grasp.json` | grasp | where the food sits in the claw (used by `--resume`) |
| `debug_log.json` | 3, 4 solvers | every cost term of every solve, including each tracked re-plan |

For the formulation (requirements → constraints → optimizer → closed loop → face model) and what went wrong
on the way, use [CONTROL_NOTES.md](src/feeding/rekep/CONTROL_NOTES.md).

## 6. If something goes wrong

| Symptom | Fix |
|---|---|
| `No device connected` / `Frame didn't arrive` | Camera dropped: replug, rerun the `usbipd attach` line |
| Hangs or fails at Molmo / SAM / `ssh` | Rerun the SSH agent lines in step 1.3 |
| `Missing motor IDs` | Arm power is off |
| `long axis is ambiguous` | Molmo picked something round, or the object is hidden; reposition it |
| `stage 1 subgoal FAIL` with a large `grasp_axis_error` | the claw can't turn across it there: rotate the breadstick to lie left–right |
| `Grasp check failed` | it closed on nothing: rerun the calibration check (step 1.4) |
| `... tracking error ... <joint> N deg` | that joint fell behind (P-only servos); `--reset`, then rerun (or `--resume`) |
| `No collision-free feed pose: move closer to the robot` | sit closer / more to the side (section 2) |
| Stuck "waiting for a face" | sit in view of the external camera, ~40 cm away; check with step 1.6 |
| Stops short of the mouth and doesn't lock | Ctrl+C, then `--resume` the run |
| Grasp off-centre or missing | Run the calibration check (step 1.4) |
