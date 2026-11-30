#!/bin/bash
# E4 restarted with medium piles only (2026-11-17 ~09:45) so it finishes before noon; full-pile E4 dropped.
cd ~/transic_sim
export MUJOCO_GL=egl LEVELS=medium
PY=~/scoop_sim/.venv-gpu2/bin/python
F='^Module |^Warp|CUDA Toolkit|Devices:|"cuda:0"|"cpu"|Kernel cache|/.cache/warp|slsqp|fx = |iterations limit|warn_overflow'
echo "[$(date '+%F %T')] start E4medium" >> logs/queue.log
$PY -u transic.py e4 2>&1 | grep --line-buffered -Ev "$F" >> logs/E4.log
echo "[$(date '+%F %T')] end E4medium rc=${PIPESTATUS[0]}" >> logs/queue.log
$PY report.py out > /dev/null 2>> logs/report.err
echo "[$(date '+%F %T')] QUEUE_DONE" >> logs/queue.log
