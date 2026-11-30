#!/bin/bash
# Grip + tilt + pool, retrying from a fresh locate/grip whenever the jaw slip check fires (exit 3). Up to 3 tries.
#   bash scripts/scratch_wheel/grip_cycle.sh [raises (1 cm each, default 2)]
cd ~/feeding; G=".venv/bin/python scripts/scratch_wheel/grip_arm.py"; RAISES=${1:-2}
step() { echo "--- $*"; timeout 300 $G "$@" --yes 2>&1 | grep -E "\[(locate|hover|grip|lift|raise|shake|slip|abort|arm)\]|not moving|GRIP LOST"; return ${PIPESTATUS[0]}; }
for try in 1 2 3; do
  echo "=== try $try"
  if [ $try -gt 1 ]; then step release --no-snap; fi
  step hover --locate --no-snap || { [ $? -eq 3 ] && continue; exit 1; }
  step grip --no-snap || exit 1
  step lift 15 --lift-speed .1 --arc-rot-weight .3 --arc-max-rot 20 --no-snap; rc=$?; [ $rc -eq 3 ] && continue; [ $rc -ne 0 ] && exit 1
  ok=1
  for k in $(seq 1 $RAISES); do step raise 10 --no-snap; rc=$?; [ $rc -eq 3 ] && { ok=0; break; }; [ $rc -ne 0 ] && exit 1; done
  [ $ok -eq 0 ] && continue
  step shake 1.5 --shake-hz 4 --shake-s 3; rc=$?; [ $rc -eq 3 ] && continue; [ $rc -ne 0 ] && exit 1
  echo "=== gripped, tilted and shaken on try $try"; exit 0
done
echo "=== gave up after 3 tries"; exit 2
