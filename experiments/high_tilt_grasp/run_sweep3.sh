#!/bin/bash
# bash run_sweep3.sh TAG [workers] [extra sweep3 args]  -> outputs/high_tilt_grasp/TAG.jsonl (24 facings x 3x3 shifts)
cd ~/feeding; export MUJOCO_GL=egl
TAG=$1; P=${2:-8}; EXTRA=$3
mkdir -p outputs/high_tilt_grasp; OUT=outputs/high_tilt_grasp/$TAG.jsonl; : > $OUT; rm -f outputs/high_tilt_grasp/$TAG.done
for AZ in $(seq -180 15 165); do for DX in 0 0.04 -0.04; do for DY in 0 0.04 -0.04; do echo "$AZ $DX $DY"; done; done; done |
  xargs -P $P -L 1 sh -c 'timeout 1800 .venv/bin/python experiments/high_tilt_grasp/sweep3.py $0 $1 $2 '"$EXTRA"' 2>/dev/null >> '$OUT
echo DONE > outputs/high_tilt_grasp/$TAG.done
