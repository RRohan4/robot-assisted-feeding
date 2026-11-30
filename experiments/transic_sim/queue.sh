#!/bin/bash
# Overnight TRANSIC-style pilot queue (Macchiato). Start: tmux new -d -s transic 'bash ~/transic_sim/queue.sh'
# Progress: tail ~/transic_sim/logs/queue.log; RESULTS.md is rewritten after every stage.
cd ~/transic_sim
mkdir -p logs
export MUJOCO_GL=egl
PY=~/scoop_sim/.venv-gpu2/bin/python
TPY=~/molmo_exp/.venv/bin/python
F='^Module |^Warp|CUDA Toolkit|Devices:|"cuda:0"|"cpu"|Kernel cache|/.cache/warp|slsqp|fx = |iterations limit|warn_overflow'
run() {
  name=$1; shift
  echo "[$(date '+%F %T')] start $name" >> logs/queue.log
  "$@" 2>&1 | grep --line-buffered -Ev "$F" >> logs/$name.log
  echo "[$(date '+%F %T')] end $name rc=${PIPESTATUS[0]}" >> logs/queue.log
  $PY report.py out > /dev/null 2>> logs/report.err
}
run scenes  $PY -u transic.py scenes
run E1      $PY -u transic.py search E1
run E2      $PY -u transic.py search E2
run E3train $TPY -u train_e3.py out
run E3eval  $PY -u transic.py e3eval
run E4      $PY -u transic.py e4
echo "[$(date '+%F %T')] QUEUE_DONE" >> logs/queue.log
