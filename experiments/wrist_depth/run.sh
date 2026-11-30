#!/bin/bash
# full pilot chain on Macchiato: bash run.sh > run.log 2>&1
cd ~/wrist_depth
export MUJOCO_GL=egl OUTDIR=$HOME/wrist_depth/out NPROC=6
export SAVE_IMG=medium_00_none,medium_03_tip_low,full_01_none,full_02_tip_high,medium_05_surf_high
P=~/scoop_sim/.venv-gpu2/bin/python
for s in prep record render; do
  echo "== $s $(date +%T)"; $P -u wd.py $s 2>&1 | grep -v -e Warning -e "fx = " -e warn_overflow -e "iterations limit"
done
echo "== done $(date +%T)"
