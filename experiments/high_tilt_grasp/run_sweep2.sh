#!/bin/bash
# bash run_sweep2.sh TAG [workers]  -> outputs/high_tilt_grasp/TAG.jsonl  (facings x bowl shifts)
cd ~/feeding; export MUJOCO_GL=egl
TAG=$1; P=${2:-8}
mkdir -p outputs/high_tilt_grasp; OUT=outputs/high_tilt_grasp/$TAG.jsonl; : > $OUT; rm -f outputs/high_tilt_grasp/$TAG.done
for AZ in $(seq -180 30 150); do for POS in "0 0" "0.04 0" "-0.04 0" "0 0.04" "0 -0.04"; do echo "$AZ $POS"; done; done |
  xargs -P $P -L 1 sh -c 'timeout 1800 .venv/bin/python experiments/high_tilt_grasp/sweep2.py $0 $1 $2 2>/dev/null >> '$OUT
echo DONE > outputs/high_tilt_grasp/$TAG.done
