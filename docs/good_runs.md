# Good real-robot runs

Runs Rohan called good, kept as references (demo material, regression targets, data to mine). Run dirs live on Macchiato
under `~/feeding/outputs/few_beans/real/<date>/<time>` (outputs are not committed). Copy one to the laptop with
`rsync -a --exclude burst user@gpu-server:feeding/outputs/few_beans/real/<date>/<time>/ outputs/few_beans/real/<date>/<time>/`.

Tools for any run dir:
- `PYTHONPATH=src python experiments/few_beans/run_traj.py <run>`: the spoon tip trajectory from the logged joints
  -> `traj.json`, `traj.png` (top view, side view along the drag, height/pitch/roll vs time, phases).
- `python scripts/scratch_wheel/demo_video.py <run> [speed]`: wrist + RealSense demo video with phase captions and a tip
  path inset -> `demo_<speed>x.mp4`.
- `python scripts/scratch_wheel/burst_sheet.py <run> [before after step]`: `end_sheet.jpg`, `aim_sheet.jpg`.

## 2026-11-29 222840: full strip run (side grip, pool 45 -> 12, wrist aim, straight drag)
- Command: `popup_strip_full.sh` -> `run_strip_full.sh 12` (code = commit after f61c058 on `diagonal-drag`).
- Bowl: grip OK (jaw 11.6 %); tilt to 45 cmd reached 20 deg by the joints, 29.8 deg by camera; lowered to 11.9.
  Two-camera pose at the scoop: tilt 7.8 deg used (server 13.0), low side 27 deg (bowl-arm frame).
- Wrist aim: 3 steps, 71.7 -> 18.9 -> 2.0 px. Bean line +49.5 deg off the spoon axis but elongation 1.4 (< 1.8), so
  **the diagonal turn did not engage**: this was a straight drag (beta 0).
- Trace: contact, reached the rim, drag 62.7 mm (tip path 76 mm, heading -9.7 deg in the spoon-arm frame), pitch
  50 -> 30 deg during the drag, roll 1-5 deg, wrist up + lift. Spoon shoulder 40-41 C throughout (no overheat).
- Data: 3179 RealSense + 3235 wrist burst frames (every frame, hover -> lift, with cmd/meas joints in
  `burst/index.json`), 854 joint samples (`trace_log.json`), 7 keyframes + aim frames with SAM pile masks.
- Seen: the drag is stop-and-go. The control loop ran at ~6 Hz in the drag (0.16 s per step, designed 0.02) with
  35 stalls of 0.3-0.7 s (15 of 58 s). Bowl-arm base yaw visibly gave under the tilted bowl (Rohan).
- Beans scooped: _fill in_.

## 2026-11-30 172958: full 3-bean run with the ReKep bowl place (repeat of 172430, Rohan: "worked extremely well")
- Command: `run_strip_full.sh 12` with `PLACE=1` (code = commit 3fd0991 on `three-bean`; launched directly, no popup).
- Bowl: wheel facing 76 deg (target 60); grip OK (jaw 10.5 -> 8.4 %); 45 cmd reached 17.5 deg by the joints; lowered to
  8.8 deg by the joints.
- Place (ReKep `wheel_place`, two cameras): (390, -31) -> (394, -28) mm in the spoon frame, 6 -> 2 mm off the good
  141234 spot in one move; camera tilt 13.4 -> 9.8 deg; no slip.
- Scoop: pile found on the beans with AprilTags 443/476 excluded; wrist check bowl/bowl (21 vs 47); aim backed off
  30 mm to clear the pile; contact, traced to the rim, drag 78 mm, no stall; landing 19 mm off the model
  (`contact_z_err_mm`, same 19-24 mm every run: see the 6.3 deg bowl-arm -> spoon-arm frame issue).
- Tilt estimates at the scoop: two-camera 10.9 deg vs the table, 5.1 deg as used (vs spoon-arm z), spoon-side rim fit
  27.7 deg.
- Data: 1296 RealSense + 1340 wrist burst frames, `traj.png`, `end_sheet.jpg`, `aim_sheet.jpg`, `demo_1x.mp4`.
- Beans scooped: about 6 on the spoon after the tuck (wrist frame `keyframes/6_tucked_wrist.jpg`). 172430 before it: 4.

## 2026-11-30 222500: demo run, 10 deg clockwise turn at the place + wrist-aim fallback (Rohan: good)
- Command: `popup_demo.sh -10` -> `MODEL_UP=10 PLACE=1 PLACEOPT="--place-az -10" run_strip_full.sh 12` (strip-following
  off: the 212103 setup; code = the commit after this run on `three-bean`).
- Bowl: wheel facing 66 deg (target 60); jaw 31.7 % after clamping: **the claw took the bowl wall + the wheel, not both
  sides of the wheel** (Rohan) -> next run aims the grasp 5 mm higher. 45 cmd reached 27.7 deg by the joints; lowered to
  21.5 deg by the joints; no slip.
- Place (ReKep `wheel_place`, low side turned 10 deg clockwise from above): (398, -16) -> (393, -22) mm, 4 mm off target;
  camera tilt 11.3 -> 10.2 deg.
- Scoop: RealSense pile found (SAM 991 px, strip elongation 2.4); the model pocket was 42 mm from the pile. Probe
  Jacobian unusable again ([[3200, 0], [45000, -30200]] px/m) -> **new fallback**: servo with the median of 17 measured
  Jacobians ([[2600, 200], [0, 2800]]); moved 17 mm across, 8 mm along onto the pile's near end. Contact, drag 59 mm,
  no stall, landing 18 mm off the model.
- Data: 1555 burst frames, `traj.png`, `end_sheet.jpg`, `aim_sheet.jpg`, `demo_1x.mp4`.
- Beans scooped: about 6 on the spoon from a pile of ~25 (wrist frame `keyframes/6_tucked_wrist.jpg`).

## 2026-11-30 231438: demo run 14, ride up the wall at the end (Rohan: "the best by far")
- Command: `popup_demo2.sh` -> `run_demo.sh` -> `RIDE=1 ... run_strip_full.sh 8` (taught grasp roll from
  `config/taught_grasp.json`, -90.1 deg; grasp 20 mm above the located wheel centre; plain 30 deg pan to 82.9 deg).
- Bowl: grasp plan 20 mm above the centre, clearance 18 mm; jaw 9.5 -> 6.8 % (both sides of the wheel), held to the end.
  45 cmd reached 19.8 deg by the joints; lowered to 9.0 deg (target 8).
- Place: plain pan +7.6 deg (75.3 -> 82.9; NOT ReKep), no camera re-place rounds; camera bowl centre (332, 75) mm in
  the spoon frame, camera tilt 13.1 deg.
- Scoop: SAM pile 810 px; pocket aim at 11.7 deg; no room to back off the pile (moved 4 mm across, -40 mm along);
  landing 22 mm off the model (`contact_z_err_mm`). Drag 113 mm to the rim (runs 12/13: 24-31 mm), then **ride**
  (`trace.py` ride mode, first time on the robot): kept pressing into the wall, rose lip-up, out over the rim; arm
  caught twice (dish back to 19, then 14 deg lip-up); ended with the lip 61 mm over the rim. No back-off exit.
- Data: `traj.png`, `end_sheet.jpg`, `aim_sheet.jpg`, `demo_1x.mp4` (burst 4.2-63.4 s). Jaw 56 C at the end.
- Beans scooped: _fill in_.

## 2026-11-30 232111: demo run 15, repeat of 231438 recorded at the rig (Rohan: both demo videos good)
- Command: same as 231438 (`popup_demo2.sh` -> `run_demo.sh`, `RIDE=1`, code = commit c17eded).
- Bowl: grasp 20 mm above the centre, clearance 11 mm; jaw 9.5 -> 6.8 %, held to the end. 45 cmd reached 19.1 deg by the
  joints; lowered to 9.5 deg. Plain pan +3.3 deg (79.6 -> 82.9); camera tilt 11.6 deg.
- Scoop: pocket aim at 12.3 deg; this time the dish was clear of the pile without backing off (moved -22 mm along).
  Landing 25 mm off the model. Drag 95 mm, 0 blocked ticks, then ride: arm caught 4 times (dish back to 12, 17, 22,
  27 deg nose-down, the limit); ended with the lip 44 mm over the rim.
- Data: `traj.png`, `end_sheet.jpg`, `aim_sheet.jpg`, `demo_1x.mp4` (burst 4.2-50.2 s). Jaw 57 C at the end.
  Both demo videos are also on the laptop Desktop, `feeding_demos_nov30/`.
- Beans scooped: _fill in_.
