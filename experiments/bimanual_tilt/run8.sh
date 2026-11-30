#!/bin/bash
# Exp 5c driver (detached): setsid nohup bash run8.sh > run8_driver.err 2>&1 < /dev/null &
cd ~/bimanual_tilt
P=~/scoop_sim/.venv-gpu2/bin/python
LOG=run8.log
F='Warn|fx = |wrapped|warn_overflow|iterations limit|^Module |load on device|g = append|CUDA|Devices|"cpu"|cuda:0|Kernel cache|cache/warp|Warp 1|To disable'
status() { echo "$(date '+%m-%d %T') $*" >> $LOG; { echo "updated $(date '+%m-%d %T'): $*"; echo; grep -E "^[0-9]{2}-[0-9]{2} |^\[|DIAG|on dish|RANK|CEM|seq7" $LOG | tail -40; } > STATUS8.txt; }
run() { local name=$1 done=$2; shift 2
  if [ -e "$done" ]; then status "skip $name ($done exists)"; return 0; fi
  status "start $name"
  "$@" 2>&1 | grep --line-buffered -v -E "$F" >> $LOG; local rc=${PIPESTATUS[0]}
  if [ $rc -eq 0 ]; then touch "$done"; status "done $name"; else status "FAILED $name rc=$rc (continuing)"; fi; }
export POOL_RULE=geo BT_SET=exp7 BT_OUT=out8 NPROC=7 IK_NORMAL_TOL=12 DESIGN='[0.025, 20.0, 0.031, -90.0, -0.0215]'
mkdir -p out8
for f in settled.npz fine.npz scenes_ne.npz states.json; do cp -n out7/$f out8/; done
status "driver start"
run diag out8/diag.done $P -u tilt8.py diag
run rank out8/rank.done $P -u tilt8.py rank
run cem out8/cem.done $P -u tilt7.py cem
run seq out8/seq.done $P -u tilt7.py seq
run key out8/key.done $P -u tilt8.py key
run report out8/report.done $P -u report8.py
status "ALL_DONE"
