#!/bin/bash
# Follow-up set (steeper 'away' tilts, tilt + jiggle settles) in out_x: bash run_x.sh > run_x.log 2>&1
cd ~/bimanual_tilt
export BT_EXTRA=1 BT_OUT=out_x NPROC=${NPROC:-4} NREND=${NREND:-3}
mkdir -p out_x; cp -n out/scenes_ne.npz out_x/
P=~/scoop_sim/.venv-gpu2/bin/python
F='Warn|fx = |wrapped|warn_overflow|iterations limit|^Module |load on device|g = append'
step() { echo "== $1 $(date +%T)"; shift; "$@" 2>&1 | grep --line-buffered -v -E "$F"; echo "== rc ${PIPESTATUS[0]} $(date +%T)"; }
step settle $P -u bt.py settle
step render $P -u bt.py render
step lib $P -u bt.py lib
step single $P -u bt.py single
step seq $P -u bt.py seq
echo ALL_DONE $(date +%T)
