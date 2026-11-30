#!/bin/bash
# All saved wheel geometries x joint margins; one JSON row per run in $OUT/rows.jsonl. Planning only.
cd ~/feeding
OUT=${OUT:-/tmp/margin_study}; mkdir -p $OUT
MARGINS=${MARGINS:-"-15 0 3 5"}; EXTRA=${EXTRA:-}
ls /tmp/wheel_arm.json /tmp/rekep_wheel_*.json /tmp/jsweep/wheel_*.json > $OUT/wheels.txt
for m in $MARGINS; do while read w; do echo "$w $m"; done < $OUT/wheels.txt; done |
  MUJOCO_GL=egl xargs -P ${P:-10} -L1 sh -c "timeout 600 .venv/bin/python experiments/joint_margin/margin_study.py \$0 \$1 $EXTRA 2>>$OUT/err.log >> $OUT/rows${TAG}.jsonl || echo FAIL \$0 \$1 >> $OUT/err.log"
echo DONE > $OUT/done${TAG}
