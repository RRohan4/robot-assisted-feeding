#!/bin/bash
# Self-contained driver (Macchiato, detached tmux): bash run.sh > run.log 2>&1
cd ~/high_tilt_pool
P=~/scoop_sim/.venv-gpu2/bin/python
F='Warn|fx = |wrapped|warn_overflow|iterations limit|^Module |load on device'
step() { echo "== $* $(date +%T)"; "$P" -u hp.py "$@" 2>&1 | grep --line-buffered -v -E "$F"; echo "== rc ${PIPESTATUS[0]} $(date +%T)"; }
step geom
for fill in ${FILLS:-n20 n150 n450 n1050}; do
  for s in fast slow fast_lower slow_lower; do step run $fill $s; done
done
step report
# one process per keyframe (a second EGL scene in the same process renders garbage)
for k in '["n20","slow_lower",55,0]' '["n150","slow_lower",55,0]' '["n450","slow_lower",55,0]' '["n150","slow",30,0]' '["n1050","slow",55,0]'; do
  HP_KEYS="[$k]" MUJOCO_GL=egl step render
done
echo ALL_DONE $(date +%T)
