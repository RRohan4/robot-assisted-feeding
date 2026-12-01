#!/bin/bash
# Full bimanual scoop with the SIDE grip (Rohan, Nov 28). Run on Macchiato from ~/feeding:
#   bash scripts/scratch_wheel/run_side_full.sh [N_SCOOPS] [HIGH_DEG=45] [SCOOP_DEG=15]
# 1. spoon arm -> reset; bowl arm released if it holds something
# 2. perception server (both cameras) -> locate the wheel + bowl
# 3. ReKep wheel_side plan: hover -> from above onto the wheel (jaws on the wheel faces) -> grip
# 4. closed-loop rise in place to HIGH_DEG (beans pool, no shake), back to SCOOP_DEG
# 5. bowl state from the two cameras (/tmp/bowl_cam.json) -> near-edge parameterized scoop x N -> lower, release
# NOT ReKep: the route to the hover (one joint-space move), the servo sag compensation in stilt, the release/raise
# (IK straight line), spoon-arm transit (scripted), and the scoop itself (parameterized, by design).
# MODEL_UP (mm): the arm model reads this much higher than the cameras at the wheel (measured on camera, Nov 28).
set -o pipefail
cd ${FEEDING_ROOT:-~/feeding}
N=${1:-1}; HIGH=${2:-45}; LOW=${3:-30}; MODEL_UP=${MODEL_UP:-26}; LOOSE=${LOOSE:-80}
# wrist roll during the tilt: torque OFF (the bowl turns it; Rohan, Nov 28). ROLLOPT="--loose-roll 80" for the old low-torque roll
ROLLOPT=${ROLLOPT:---slack-roll}
# bowl raise: peak joint speed (rad/s) and tilt per re-solve (deg). Rohan, Nov 28: "as fast as we can go"
LIFT=${LIFT:-0.8}; STEP=${STEP:-25}
# release: open, then ONE 12 cm rise (was release 6 cm + a separate raise 60), empty claw so faster (Nov 30)
RELOPT=${RELOPT:---up-mm 120 --up-speed 0.25}
export DISPLAY=:1 XAUTHORITY=/run/user/$(id -u)/gdm/Xauthority MUJOCO_GL=egl
ARMPI=${ARMPI---arm-pi 16 0}   # orange arm at stock gains except while it holds against the scoop (SCOOPPI, Rohan Nov 30)
SCOOPPI=${SCOOPPI:-32 3}        # P I during the scoop only
PY=.venv/bin/python; G="timeout 300 $PY scripts/scratch_wheel/grip_arm.py"; PLAN=/tmp/side_live.json
T0=$(date +%s); say() { echo "[$(( $(date +%s) - T0 ))s] $*"; }
run() { say "--- $*"; $G "$@" --jaw-max-temp 60 $ARMPI 2>&1 | grep --line-buffered -E "\[(rekep|stilt|place|grip|slip|abort|arm|hover|raise|release)\]|not moving|not tilting|GRIP LOST|Error" | cut -c1-330; rc=${PIPESTATUS[0]}; [ $rc -ne 0 ] && { say "=== stopped (rc $rc)"; bail; exit $rc; }; }
bail() { tmux kill-session -t hwatch 2>/dev/null; [ -f /tmp/grip_arm_state.json ] && { $G stilt 5 --yes --rekep-plan $PLAN --lift-speed $LIFT --ctilt-step $STEP --no-snap --droop-comp --no-cam-gate $ROLLOPT --jaw-max-temp 62 2>&1 | grep -E "\[stilt\] done"; $G release --yes --no-snap $RELOPT 2>&1 | grep -E "\[release\]" || { say "=== RELEASE FAILED: the bowl arm may still be clamped (bus/power?). State file kept"; return 1; }; rm -f /tmp/grip_arm_state.json; }; }
server_up() {   # one long-lived server (ZED + SAM always; the RealSense is released / re-taken with /rs, no restart)
  curl -s -m 20 "localhost:8765/rs?on=1" | grep -q '"realsense": true' && { say "perception server up (both cameras)"; return 0; }
  tmux kill-session -t percep 2>/dev/null; sleep 2
  tmux new -d -s percep "cd ${FEEDING_ROOT:-~/feeding} && $PY scripts/scratch_wheel/perception_server.py > /tmp/percep.log 2>&1"
  for i in $(seq 60); do curl -s -m 2 localhost:8765/ping >/dev/null && { say "perception server started (both cameras)"; return 0; }; sleep 2; done
  say "=== perception server did not start"; exit 5
}
rs() { curl -s -m 20 "localhost:8765/rs?on=$1" | grep -q "\"realsense\": $([ "$1" = 1 ] && echo true || echo false)" || say "WARNING: RealSense switch to $1 failed"; }
snap() { curl -s "localhost:8765/snap?tag=$1" >/dev/null; }

say "1. spoon arm to its reset pose (away side)"
timeout 120 $PY - <<'PYEOF' 2>&1 | grep -v -i warn | tail -1
import sys, yaml, numpy as np; sys.path.insert(0, "src")
from feeding.rekep.environment import ReKepSO101Env
env = ReKepSO101Env(yaml.safe_load(open("src/feeding/rekep/configs/config.yaml"))["env"], execute=True, hardware=True)
env.reset(); print("spoon arm at", np.round(np.degrees(env.robot.joint_positions()[:5]), 1).tolist())
PYEOF
[ -f /tmp/grip_arm_state.json ] && bail
# warm scoop program (Rohan Nov 30: cut its ~16 s start-up): start it now; it connects the spoon arm, clamps the spoon,
# then waits (no motion) for $GO, which carries --bowl-xy once the bowl is placed. Any exit before then writes 'abort'.
GO=/tmp/trace_go; rm -f $GO $GO.tmp; TPID=
MODE=--execute; [ -n "$DRY" ] && MODE=--dry-run; [ -n "$TRACE_DRY" ] && MODE=--dry-run
TRACE_ARGS="$MODE --yes --keepout ${TRACE_KEEPOUT:-0.02} --cam-bowl /tmp/bowl_cam.json $TRACEOPT"
go() { echo "$1" > $GO.tmp && mv $GO.tmp $GO; }
trap '[ -n "$TPID" ] && [ ! -f $GO ] && go abort' EXIT
if [ "$SCOOP" = trace ] && [ -z "$NOSCOOP" ] && [ -z "$COLD" ]; then
  timeout 900 $PY experiments/few_beans/real_trace.py $TRACE_ARGS --go $GO </dev/null > /tmp/full_exec.log 2>&1 &
  TPID=$!; say "scoop program started warm (pid $TPID), waiting for the bowl"
fi

say "2. locate"
server_up
LOC=$($PY scripts/scratch_wheel/place_guide.py ${NEAR:+--near $NEAR} 2>&1 | grep -E "^wheel at|^bowl centre|BAD")
echo "$LOC"
echo "$LOC" | grep -q "^wheel at" || { say "=== locate failed (retry with NEAR=x,y,z in the bowl-arm frame)"; exit 6; }
BLOC=$(echo "$LOC" | sed -nE 's/.*bowl centre \(([-0-9.]+), \+?([-0-9.]+)\).*/\1,\2/p' | head -1)   # cameras, before the grab

say "3. ReKep side plan + grip"
run settle --yes --no-snap      # range nudge BEFORE planning: a folded elbow rests past its max (recovery move, not ReKep)
$PY scripts/scratch_wheel/side_plan.py --model-up-mm $MODEL_UP --sign 1 --grasp-roll ${GRASP_ROLL:--87.5} --theta $HIGH $PLANOPT --out $PLAN 2>&1 | grep -E "^\[side\] (grasp sign|OK|NOT|grasp q|roll)|^\[route\]" | cut -c1-260
$PY -c "import json,sys; sys.exit(0 if json.load(open('$PLAN'))['ok'] else 1)" || { say "=== side plan not OK"; exit 7; }
run grip --yes --rekep-plan $PLAN --speed .3 --down-speed ${DOWN_SPEED:-0.15} ${GRIPOPT:---hold-protect 35 --hold-delta 30} --no-snap
$PY -c "import json,sys; s=json.load(open('/tmp/grip_arm_state.json')); sys.exit(0 if s.get('jaw_pct',0) > 5 else 1)" || { say "=== nothing gripped"; bail; exit 4; }
if [ -n "$GRIPONLY" ]; then   # grip timing test: let go and raise right after the grab (no tilt, no scoop)
  say "GRIPONLY: release + raise"; $G release --yes --no-snap $RELOPT 2>&1 | grep -E "\[release\]"; rm -f /tmp/grip_arm_state.json
  say "=== done (GRIPONLY)"; exit 0; fi
tmux kill-session -t hwatch 2>/dev/null
tmux new -d -s hwatch "cd ${FEEDING_ROOT:-~/feeding} && $PY scripts/scratch_wheel/hold_watch.py --max 60 --every 3 > /tmp/hold_watch.log 2>&1"

say "4. rise in place to $HIGH deg, back to $LOW deg"
run stilt $HIGH --then $LOW --yes --rekep-plan $PLAN --lift-speed $LIFT --ctilt-step $STEP --no-snap --droop-comp $ROLLOPT   # one process (Nov 30); camera gate on the rise only
snap side_full_low
# PLACE=x,y (spoon-arm frame, m; PLACE=1 = the good run 141234, 0.394,-0.026): ReKep wheel_place moves the held bowl
# there, closed-loop on the two-camera rim centre (Nov 30). PLACEOPT for --place-tilt / --place-az / --place-max.
if [ -n "$PLACE" ]; then
  [ "$PLACE" = 1 ] && PLACE=0.394,-0.026
  say "4b. ReKep place: bowl to ${PLACE} (spoon frame), camera closed-loop"
  run place --yes --rekep-plan $PLAN --lift-speed ${PLACE_SPEED:-0.3} --place-xy ${PLACE/,/ } --no-snap $ROLLOPT $PLACEOPT
  snap side_full_placed
fi

if [ -n "$NOSCOOP" ]; then say "5. skipped (NOSCOOP: bowl arm only)"; else
say "5. bowl state (two cameras) + near-edge parameterized scoop x$N: ONE program (observe, pile aim, candidates, scoop)"
if [ "$SCOOP" != trace ]; then   # legacy scoop_real path only: bowl state from the bowl-arm JOINTS (banned for the trace; Rohan Nov 29)
ARGS=$($PY scripts/scratch_wheel/tilt_state_side.py --plan $PLAN 2>/tmp/tilt_state.err) || { cat /tmp/tilt_state.err; bail; exit 8; }
cat /tmp/tilt_state.err
fi
TILT=$(echo "$ARGS" | sed -E "s/.*--bowl-tilt-deg ([-0-9.]+).*/\\1/"); BXY0=$(echo "$ARGS" | sed -E "s/.*--bowl-xy ([-0-9.,]+).*/\\1/")
# THE bowl pose (Rohan Nov 29: one way to get it): the two-camera estimator (RealSense + ZED vs the table plane), same as the stilt camera gate
curl -s "localhost:8765/bowl?reset=1" > /dev/null; curl -s "localhost:8765/bowl?track=1&overlay=side_full_bowl" > /tmp/bowl_cam.json
$PY -c "import json; r=json.load(open('/tmp/bowl_cam.json')); print(f\"[bowl] two-camera: tilt {r['tilt_deg']} deg, low side {r['low_side_az_arm_deg']} deg (bowl-arm frame), cost {r['cost']}\")" || { say "=== no two-camera bowl pose"; cat /tmp/bowl_cam.json; bail; exit 9; }
$PY scripts/scratch_wheel/arm_gains.py $SCOOPPI
rs 0          # the scoop program opens the RealSense itself; the server keeps the ZED and SAM (pile mask: /segment)
# bowl centre + low side from the spoon camera's own rim fit (required), tilt size from the claw; in over the bowl HIGH,
# straight down the last cm; candidates in one run: pile aim, bowl-model pool, short scoop (40 deg, 7 cm) at both
if [ "$SCOOP" = trace ]; then   # bowl-arm keep-out 20 mm for the trace (Rohan, Nov 29; links modelled as 6 cm tubes). the few-bean sim controller (experiments/few_beans/real_trace.py): land by contact, trace, ladle, tuck, lift
  # bowl pose from the CAMERAS only (Rohan: never the bowl-arm joints): search near the located centre, tilt from the spoon camera's rim fit
  if [ -n "$TPID" ] && kill -0 $TPID 2>/dev/null; then
    go "--bowl-xy ${BLOC:?no camera bowl centre}"; say "scoop program (warm): go"
    wait $TPID; rc=$?
  else
    [ -n "$TPID" ] && { say "warm scoop program gone (log below); starting it cold"; grep -E "warm|Error|Traceback" /tmp/full_exec.log | tail -5; }
    timeout 600 $PY experiments/few_beans/real_trace.py $TRACE_ARGS --bowl-xy ${BLOC:?no camera bowl centre} </dev/null > /tmp/full_exec.log 2>&1
    rc=$?
  fi
  grep -E "^\[(warm|tilt|trace|transit|done|key)\]|Error|Traceback|Not moving|no pose" /tmp/full_exec.log | cut -c1-300
else
MODE=--execute; [ -n "$DRY" ] && MODE=--dry-run
timeout 600 $PY scripts/scoop_real.py $MODE --preset side_base --params 48,0.025,0.09,0.3,50 --lift-in-place --lift-rise 0.02 --scoops $N --yes --no-dump \
  --enter-above ${ABOVE:-0.03} --enter-high --bowl-xy $BXY0 --bowl-tilt-deg $TILT --tilt-az-measured --require-rim-fit \
  --near-edge=-0.055,-0.035,-0.02 --auto-candidates </dev/null > /tmp/full_exec.log 2>&1
rc=$?
grep -E "^\[(candidates|pile)\]|3-D rim fit|OVERRIDE|near-edge drag|entering from HIGH|closest approach|Not moving|NOT PLANNABLE|No valid|\[done\]|abort|stall|Error" /tmp/full_exec.log | cut -c1-260
fi
say "scoop program: rc $rc"
$PY scripts/scratch_wheel/arm_gains.py 16 0
rs 1
fi

say "6. lower + release"
bail
say "=== done; jaw $(tail -1 /tmp/hold_watch.log | awk '{print $3}') C at the last watch"
