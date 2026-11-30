#!/bin/bash
# Full bimanual scoop from scratch (Rohan, Nov 28; for the video). Run on Macchiato from ~/feeding:
#   bash scripts/scratch_wheel/run_full.sh [N_SCOOPS]
# 1. spoon arm -> its away-side reset pose; bowl arm clear of the cameras
# 2. perception server (both cameras) -> locate the wheel + bowl
# 3. ReKep wheel_tilt program: hover -> grasp (jaws along the axle, high on the tyre) -> tilt 30 -> shake -> tilt 15
# 4. tilt state from the bowl arm's joints; perception server -> ZED only (the RealSense goes to the spoon arm)
# 5. parameterized scoop from the near edge (dry-run plan, then execute that plan), N times; release the bowl
# NOT ReKep: the route to the hover pose (one joint-space move), the shake (open loop), spoon-arm transit (scripted),
# and the scoop itself (the parameterized scoop, by design).
set -o pipefail
cd ~/feeding
N=${1:-1}
export DISPLAY=:1 XAUTHORITY=/run/user/$(id -u)/gdm/Xauthority MUJOCO_GL=egl
PY=.venv/bin/python; G="timeout 300 $PY scripts/scratch_wheel/grip_arm.py"
T0=$(date +%s); say() { echo "[$(( $(date +%s) - T0 ))s] $*"; }
run() { say "--- $*"; $G "$@" --jaw-max-temp 60 2>&1 | grep -E "\[(rekep|rtilt|ctilt|grip|shake|slip|abort|arm|hover|raise|release)\]|not moving|GRIP LOST|Error"; rc=${PIPESTATUS[0]}; [ $rc -ne 0 ] && { say "=== stopped (rc $rc)"; exit $rc; }; }
server() {   # $1 = "" (both cameras) or "--zed-only"
  tmux kill-session -t percep 2>/dev/null; sleep 2
  tmux new -d -s percep "cd ~/feeding && $PY scripts/scratch_wheel/perception_server.py $1 > /tmp/percep.log 2>&1"
  for i in $(seq 60); do curl -s -m 2 localhost:8765/ping >/dev/null && { say "perception server up ${1:-(both cameras)}"; return 0; }; sleep 2; done
  say "=== perception server did not start"; exit 5
}
snap() { curl -s "localhost:8765/snap?tag=$1" >/dev/null; }

say "1. spoon arm to its reset pose (away side)"
timeout 120 $PY - <<'EOF' 2>&1 | grep -v -i warn | tail -1
import sys, yaml, numpy as np; sys.path.insert(0, "src")
from feeding.rekep.environment import ReKepSO101Env
env = ReKepSO101Env(yaml.safe_load(open("src/feeding/rekep/configs/config.yaml"))["env"], execute=True, hardware=True)
env.reset(); print("spoon arm at", np.round(np.degrees(env.robot.joint_positions()[:5]), 1).tolist())
EOF
[ -f /tmp/grip_arm_state.json ] && { run release --yes --no-snap; run raise 80 --yes --no-snap; }

say "2. locate"
server ""
$PY scripts/scratch_wheel/place_guide.py 2>&1 | grep -E "^bowl centre|^MOVE|BAD" || { say "=== locate failed"; exit 6; }

say "3. ReKep plan + grasp + tilt"
# the grasp's closing sign is picked by grasp cost, which depends on the start pose; from some starts that sign cannot
# tilt: take the first sign whose WHOLE plan (grasp + tilt 30 + tilt 15) is OK
OKP=""
for SG in "" "--sign -1" "--sign 1"; do
  $PY scripts/scratch_wheel/rekep_tilt_plan.py $SG --out /tmp/rekep_live.json 2>&1 | grep -E "^\[rekep\] (OK|NOT|tilt[12] )|^\[route\]" | cut -c1-200
  $PY -c "import json,sys; sys.exit(0 if json.load(open('/tmp/rekep_live.json'))['ok'] else 1)" && { OKP=1; say "ReKep plan OK (${SG:-default sign})"; break; }
done
[ -z "$OKP" ] && { say "=== ReKep plan not OK"; exit 7; }
run hover --yes --rekep-plan /tmp/rekep_live.json
run grip --yes --rekep-plan /tmp/rekep_live.json --hold-protect 35 --hold-delta 30
$PY -c "import json,sys; s=json.load(open('/tmp/grip_arm_state.json')); sys.exit(0 if s.get('jaw_pct',0) > 5 else 1)" || { say "=== nothing gripped"; exit 4; }
run ctilt 30 --yes --rekep-plan /tmp/rekep_live.json --lift-speed .1
snap full_tilt30
run shake 1.5 --yes --shake-hz 4 --shake-s 3
run ctilt 15 --yes --rekep-plan /tmp/rekep_live.json --lift-speed .1
snap full_tilt15
tmux kill-session -t hwatch 2>/dev/null
tmux new -d -s hwatch "cd ~/feeding && $PY scripts/scratch_wheel/hold_watch.py --max 60 --every 3 > /tmp/hold_watch.log 2>&1"

say "4. tilt state (bowl-arm joints)"
ARGS=$($PY scripts/scratch_wheel/tilt_state.py 2>/tmp/tilt_state.err) || { cat /tmp/tilt_state.err; exit 8; }
cat /tmp/tilt_state.err; echo "    $ARGS"
server "--zed-only"

say "5. near-edge parameterized scoop x$N"
C="--preset side_base --params 48,0.025,0.09,0.3,50 $ARGS --lift-in-place --lift-rise 0.02 --near-edge=-0.055,-0.035,-0.02 --scoops 1 --yes --no-dump"
for k in $(seq $N); do
  TEMP=$(tail -1 /tmp/hold_watch.log | awk '{print $3}')
  [ -n "$TEMP" ] && [ "$TEMP" -ge 57 ] && { say "jaw $TEMP C: stopping scoops"; break; }
  timeout 300 $PY scripts/scoop_real.py --dry-run $C </dev/null > /tmp/full_dry.log 2>&1
  D=$(ls -td outputs/scoop_real/$(date +%F)/*/ | head -1)
  grep -E "near-edge drag|closest approach" /tmp/full_dry.log | cut -c1-200
  grep -qE "Not moving|NOT PLANNABLE" /tmp/full_dry.log && { say "=== scoop $k did not plan"; break; }
  timeout 600 $PY scripts/scoop_real.py --execute $C --replay ${D}trial.json </dev/null > /tmp/full_exec.log 2>&1
  say "scoop $k: rc $? $(grep -E 'done|abort|stall' /tmp/full_exec.log | tail -1 | cut -c1-120)"
done

say "6. release"
tmux kill-session -t hwatch 2>/dev/null
$G release --yes --no-snap --jaw-max-temp 60 2>&1 | grep -E "\[(release|abort|arm)\]"
# the tilt can leave the elbow just past its calibrated limit, which blocks the release's lift: bring it inside, lift
$PY - <<'PYEOF' 2>&1 | grep -v -i warn
import sys, time; sys.path.insert(0, "src"); from feeding import bowl_arm as BA
jm = BA.JointMap(); io = BA.BowlArmIO(jm, write=True).open()
try:
    raw = io.raw()
    for j in range(5):
        if raw[j] > jm.hi[j] - 2 or raw[j] < jm.lo[j] + 2:
            g = int(jm.hi[j] - 40 if raw[j] > jm.hi[j] - 2 else jm.lo[j] + 40)
            io._write(BA.GOAL, jm.ids[j], g); time.sleep(1.5)
            print(f"[arm] {BA.JOINT_NAMES[j]} {raw[j]:.0f} -> goal {g}, now {io._read(56, int(jm.ids[j]))}")
finally:
    io.close()
PYEOF
rm -f /tmp/grip_arm_state.json
run raise 60 --yes --no-snap
say "=== done; jaw $(tail -1 /tmp/hold_watch.log | awk '{print $3}') C at the last watch"
