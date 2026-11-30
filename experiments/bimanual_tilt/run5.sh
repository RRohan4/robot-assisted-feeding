#!/bin/bash
# Exp 5 queue (tmux bt5): bash run5.sh > run5.log 2>&1
cd ~/bimanual_tilt
P=~/scoop_sim/.venv-gpu2/bin/python
F='Warn|fx = |wrapped|warn_overflow|iterations limit|^Module |load on device|g = append|CUDA|Devices|"cpu"|cuda:0|Kernel cache|cache/warp|Warp 1'
step() { echo "== $1 $(date +%T)"; shift; "$@" 2>&1 | grep --line-buffered -v -E "$F"; echo "== rc ${PIPESTATUS[0]} $(date +%T)"; }
export BT_SET=exp4 NPROC=${NPROC:-7} N_A=${N_A:-40} N_B=${N_B:-28}
for d in out5 out5d25; do mkdir -p $d; for f in settled.npz fine.npz scenes_ne.npz; do cp -n out4/$f $d/; done; done
# printed spoon (drop 10): all states
BT_OUT=out5 step search10 $P -u tilt5.py search flat toward10 toward15 toward20 sidem15 sidem20 sidep15 sidep20
# top 3 tilted states (confirmed grams) + flat -> 10-scoop emptying
TOP=$($P -c "import json; b=json.load(open('out5/best.json')); s=sorted([k for k in b if k!='flat'], key=lambda k:-b[k]['grams'])[:3]; print(' '.join(['flat']+s))")
echo "TOP: $TOP"
BT_OUT=out5 step seq10 $P -u tilt5.py seq $TOP
# drop-25 spoon variant: flat + the same top 3
DESIGN='[0.025, 20.0, 0.031, -90.0, -0.0215]' BT_OUT=out5d25 step search25 $P -u tilt5.py search flat toward10 toward15 sidem15 sidep15 $TOP
echo ALL_DONE $(date +%T)
