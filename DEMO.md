# Demo: ReKep-style pickup on the SO-101

Run everything from `~/feeding` in Ubuntu (WSL). Every command below starts with `.venv/bin/python`.

## 1. Before the demo

1. **Arm:** power on and plug in USB (it shows as `/dev/ttyACM0`).
2. **Camera:** plug the RealSense into the port that worked (no hub). Then, in **Windows PowerShell (admin)**, keep this running:
   ```powershell
   usbipd list                                  # find the RealSense busid
   usbipd attach --wsl --busid <busid> --auto-attach
   ```
   Check in Ubuntu: `lsusb | grep RealSense`
3. **Molmo (runs on macchiato):** load the SSH key into the agent once per session:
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
   Then click the claw tip in each frame (Enter accept, s skip, z back). Aim for a median under ~2 px.

## 2. Place the block

- 25–30 cm in front of the robot base, on the bare table, nothing else within ~12 cm.
- Any orientation works.

## 3. Run

```bash
# Plan every stage without moving (also confirms camera + Molmo + robot all work):
.venv/bin/python scripts/rekep_pickup.py

# The real run: unfold, pick up, lift, release, fold back to rest:
.venv/bin/python scripts/rekep_pickup.py --execute

# If a run stops partway (arm holding, even resting on the table): lift clear, rise to halfway,
# open the gripper there, then fold to rest:
.venv/bin/python scripts/rekep_pickup.py --reset
```

Stop at any time: **q / Esc** in the "Physical pickup" window, or **Ctrl+C**. The arm stops and holds.

A different object: `--object "red cup"` (the Molmo prompt becomes "Point to the center of the red cup.").

## 4. What to show

Each run saves a folder `outputs/rekep/<time>/`:

| File | ReKep stage | Shows |
|---|---|---|
| `query_img.png` | 1 keypoint proposal | numbered keypoints: 0 top centre, 1/2 ends, 3 table point |
| `molmo.json` | 1 | Molmo's raw answer |
| `output_raw.txt` | 2 constraint generation | the constraint program |
| `stage*_constraints.txt`, `metadata.json` | 2 | the program split per stage |
| `debug_log.json` | 3, 4 solvers | every cost term of every solve |

The terminal prints one line per solve with all of ReKep's cost terms.

## 5. If something goes wrong

| Symptom | Fix |
|---|---|
| `No device connected` / `Frame didn't arrive` | Camera dropped: replug, rerun the `usbipd attach` line |
| Hangs or fails at Molmo / `ssh` | Rerun the SSH agent lines in step 1.3 |
| `Missing motor IDs` | Arm power is off |
| `long axis is ambiguous` | Molmo picked something round, or the block is hidden; reposition it |
| `... failed` from a solver | Block likely out of reach: move it closer (25–30 cm) |
| Grasp off-centre or missing | Run the calibration check (step 1.4) |
