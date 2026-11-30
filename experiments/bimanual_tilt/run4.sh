#!/bin/bash
# Exp 4 queue (tmux bt4): bash run4.sh > run4.log 2>&1
cd ~/bimanual_tilt
export BT_SET=exp4 BT_OUT=out4 NPROC=${NPROC:-7}
P=~/scoop_sim/.venv-gpu2/bin/python
F='Warn|fx = |wrapped|warn_overflow|iterations limit|^Module |load on device|g = append|CUDA|Devices|"cpu"|cuda:0|Kernel cache|cache/warp|Warp 1'
step() { echo "== $1 $(date +%T)"; shift; "$@" 2>&1 | grep --line-buffered -v -E "$F"; echo "== rc ${PIPESTATUS[0]} $(date +%T)"; }
ST="toward20 toward15 toward25 sidem20 sidep20 flat toward10 sidem15 sidep15 sidem25 sidep25"
step search $P -u tilt4.py search $ST
step jig $P -u tilt4.py jig
step seq $P -u tilt4.py seq flat toward10 toward15 toward20 toward25 sidem15 sidem20 sidem25 sidep15 sidep20 sidep25 towardJ15 towardJ20 towardJ25 sidemJ20 sidepJ20
echo ALL_DONE $(date +%T)
