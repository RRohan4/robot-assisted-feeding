#!/bin/bash
# Overnight driver (detached): setsid nohup bash run9.sh > run9_driver.err 2>&1 < /dev/null &
# Resumable (done-files), deadline-guarded (no new step after 06:55, steps killed at 07:12), report always runs.
cd ~/bimanual_tilt
P=~/scoop_sim/.venv-gpu2/bin/python
LOG=run9.log
F='Warn|fx = |wrapped|warn_overflow|iterations limit|^Module |load on device|g = append|CUDA|Devices|"cpu"|cuda:0|Kernel cache|cache/warp|Warp 1|To disable'
END=$(date -d "today 07:12" +%s); [ $END -lt $(date +%s) ] && END=$(date -d "tomorrow 07:12" +%s)
LAST=$((END - 17*60))
status() { echo "$(date '+%m-%d %T') $*" >> $LOG; { echo "updated $(date '+%m-%d %T'): $*"; echo; grep -E "^[0-9]{2}-[0-9]{2} " $LOG | tail -40; echo; echo '--- last log lines'; tail -6 $LOG; } > STATUS9.txt; }
run() { local name=$1 done=$2; shift 2
  if [ -e "$done" ]; then status "skip $name (done)"; return 0; fi
  local now=$(date +%s); if [ $now -gt $LAST ]; then status "SKIP $name (deadline)"; return 1; fi
  status "start $name"
  timeout $((END - now)) "$@" 2>&1 | grep --line-buffered -v -E "$F" >> $LOG; local rc=${PIPESTATUS[0]}
  if [ $rc -eq 0 ]; then touch "$done"; status "done $name"; else status "FAILED/TIMEOUT $name rc=$rc (continuing)"; fi; }
export BT_SET=exp7 NPROC=7 IK_NORMAL_TOL=12 POOL_RULE=geo
D10='[0.01, 20.0, 0.031, -90.0, -0.0215]'; D25='[0.025, 20.0, 0.031, -90.0, -0.0215]'; D40='[0.04, 20.0, 0.031, -90.0, -0.0215]'
prep() { mkdir -p $1; cp -n out8/scenes_ne.npz $1/; echo "$2" > $1/states.json.new; [ -e $1/states.json ] || mv $1/states.json.new $1/states.json; rm -f $1/states.json.new; }
chain() { local d=$1 design=$2; shift 2   # settle -> render -> rank(V10) -> cem -> seq, with extra env "$@"
  run "$d settle" $d/settle.done env BT_OUT=$d DESIGN="$design" "$@" $P -u bt.py settle
  run "$d render" $d/render.done env BT_OUT=$d DESIGN="$design" "$@" $P -u bt.py render
  run "$d rank" $d/rank.done env BT_OUT=$d DESIGN="$design" VARS8=V10 "$@" $P -u tilt8.py rank
  run "$d cem" $d/cem.done env BT_OUT=$d DESIGN="$design" "$@" $P -u tilt7.py cem
  run "$d seq" $d/seq.done env BT_OUT=$d DESIGN="$design" "$@" $P -u tilt7.py seq; }
status "driver start (deadline $(date -d @$END +%T))"
# 1. fair flat baseline: flat V10 CEM-tuned, drop-25
prep out9_1 '[]'
chain out9_1 "$D25" V10_MARGINS=0.003,0.004,0.006 CEM_TOP=0
# 2. printed drop-10 spoon on diagonal tilts 5/10/15
prep out9_2 '[["azp45t5", 5, 45], ["azm45t5", 5, -45], ["azp45t10", 10, 45], ["azm45t10", 10, -45], ["azp45t15", 15, 45], ["azm45t15", 15, -45]]'
chain out9_2 "$D10" V10_MARGINS=0.003,0.005,0.008 CEM_TOP=2 CEM_N=10 CEM_ROUNDS=1
# 3. tilt map for emptying, drop-25
S3=$($P -c "import json; print(json.dumps([[f'az{\"p\" if a>0 else \"m\"}{abs(a):.0f}t{t}', t, a] for a in (22.5, -22.5, 45., -45., 67.5, -67.5) for t in (5, 10, 15)]))")
prep out9_3 "$S3"
chain out9_3 "$D25" V10_SMALL=6 V10_MARGINS=0.004,0.006 CEM_TOP=4 CEM_N=8 CEM_ROUNDS=1
# 4. progressive tilt vs fixed (15 scoops), best recipe from item 3
mkdir -p out9_4; for f in settled.npz fine.npz scenes_ne.npz; do cp -n out8/$f out9_4/; done; echo '[]' > out9_4/states.json
env BT_OUT=out9_4 DESIGN="$D25" $P -u tilt9.py best 2>/dev/null | tail -1 > out9_4/best_recipe.json
status "best recipe: $(cat out9_4/best_recipe.json)"
run "prog" out9_4/prog.done env BT_OUT=out9_4 DESIGN="$D25" $P -u tilt9.py prog
# 5. drop-40 at the best state
BS=$($P -c "import json; b=json.load(open('out9_4/best_recipe.json')); print(json.dumps([['best', b['theta'], b['phi']]]))" 2>/dev/null || echo '[["best", 10, 45]]')
prep out9_5 "$BS"
chain out9_5 "$D40" V10_MARGINS=0.004,0.006 CEM_TOP=1 CEM_N=10 CEM_ROUNDS=1
# 6. robustness (tilt +-2, bowl +-1 cm; friction 0.3 / 0.7)
mkdir -p out9_6; for f in settled.npz fine.npz scenes_ne.npz; do cp -n out8/$f out9_6/; done; echo '[]' > out9_6/states.json; cp out9_4/best_recipe.json out9_6/ 2>/dev/null
run "robust" out9_6/robust.done env BT_OUT=out9_6 DESIGN="$D25" $P -u tilt9.py robust
run "robust mu0.3" out9_6/robust03.done env BT_OUT=out9_6 DESIGN="$D25" BEAN_FRICTION=0.3 $P -u tilt9.py robust
run "robust mu0.7" out9_6/robust07.done env BT_OUT=out9_6 DESIGN="$D25" BEAN_FRICTION=0.7 $P -u tilt9.py robust
# 7. roll-scoop finisher after scoop 6
mkdir -p out9_7; for f in settled.npz fine.npz scenes_ne.npz; do cp -n out8/$f out9_7/; done; echo '[]' > out9_7/states.json
run "finisher" out9_7/finisher.done env BT_OUT=out9_7 DESIGN="$D25" $P -u tilt9.py finisher
# keyframes (side camera, scoops 1/5/10 of the best fixed recipe) + report (always)
END=$((END + 15*60)); LAST=$END
run "keyframes" out9_4/key.done env BT_OUT=out9_4 DESIGN="$D25" MUJOCO_GL=egl $P -u tilt9.py keyimg
$P -u report9.py >> $LOG 2>&1 && status "report -> RESULTS_overnight.md" || status "REPORT FAILED"
status "ALL_DONE"
