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
