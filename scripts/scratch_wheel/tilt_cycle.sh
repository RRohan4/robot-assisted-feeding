#!/bin/bash
# Bowl side of the corner-scrape run (Rohan, Nov 28): locate -> hover -> grip (strong hold) -> tilt ~30 deg -> shake ->
# lower ~2 cm toward 15 deg. Stops at the first failure (slip = exit 3). The wheel estimate has run ~1.5 cm along the
# rim and ~1 cm along the axle off today; SHIFT / SHIFT_CLOSING carry that correction.
cd ~/feeding; G="timeout 300 .venv/bin/python scripts/scratch_wheel/grip_arm.py"
SHIFT=${SHIFT:-"0.0035 -0.0146 0.001"}; SHIFT_CLOSING=${SHIFT_CLOSING:--0.010}; HOLD=${HOLD:-35}; HOLD_DELTA=${HOLD_DELTA:-30}
run() { echo "--- $*"; $G "$@" --jaw-max-temp ${JAWMAX:-60} 2>&1 | grep -E "\[(locate|hover|grip|lift|raise|shake|slip|abort|arm)\]|not moving|GRIP LOST"; rc=${PIPESTATUS[0]}; [ $rc -ne 0 ] && { echo "=== stopped (rc $rc)"; exit $rc; }; }
run hover --yes --locate --no-snap --shift $SHIFT --shift-closing $SHIFT_CLOSING
run grip --yes --shift $SHIFT --shift-closing $SHIFT_CLOSING --hold-protect $HOLD --hold-delta $HOLD_DELTA
python3 -c "import json,sys; s=json.load(open('/tmp/grip_arm_state.json')); sys.exit(0 if s.get('jaw_pct',0) > 5 else 1)" || { echo "=== nothing gripped"; exit 4; }
run lift 15 --yes --lift-speed .1 --arc-rot-weight .3 --arc-max-rot 20 --no-snap
run raise 10 --yes --no-snap
run raise 10 --yes --no-snap
run shake 1.5 --yes --shake-hz 4 --shake-s 3
run raise -20 --yes
echo "=== tilted, shaken, lowered"
