#!/bin/bash
# usage: bash run_sweep.sh TAG "DX DY" [workers]   -> outputs/high_tilt_grasp/TAG.jsonl
cd ~/feeding; export MUJOCO_GL=egl
TAG=$1; POS=${2:-"0 0"}; P=${3:-6}
mkdir -p outputs/high_tilt_grasp; OUT=outputs/high_tilt_grasp/$TAG.jsonl; : > $OUT
for AZ in $(seq -180 15 165); do for PHI in -90 -60 -30 0 30 60 90; do for S in 1 -1; do echo "$AZ $POS $PHI $S"; done; done; done |
  xargs -P $P -L 1 sh -c 'timeout 900 .venv/bin/python experiments/high_tilt_grasp/sweep.py $0 $1 $2 $3 $4 2>/dev/null >> '$OUT
echo DONE >> outputs/high_tilt_grasp/$TAG.done
