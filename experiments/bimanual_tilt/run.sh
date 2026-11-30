#!/bin/bash
# Exp 1 chain on Macchiato (tmux): bash run.sh > run.log 2>&1   (BT_SMOKE=1 for the smoke chain)
cd ~/bimanual_tilt
P=~/scoop_sim/.venv-gpu2/bin/python
F='Warn|fx = |wrapped|warn_overflow|iterations limit|^Module |load on device|g = append'
step() { echo "== $1 $(date +%T)"; shift; "$@" 2>&1 | grep -v -E "$F"; echo "== rc ${PIPESTATUS[0]} $(date +%T)"; }
step scenes $P -u bt.py scenes
step settle $P -u bt.py settle
step render $P -u bt.py render
step lib $P -u bt.py lib
step single $P -u bt.py single
step seq $P -u bt.py seq
echo ALL_DONE $(date +%T)
