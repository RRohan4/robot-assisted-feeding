#!/bin/bash
# Exp 5b single driver (Macchiato, no input needed): setsid nohup bash run6_all.sh > /dev/null 2>&1 &   (or tmux bt6)
# Every step is skipped if its done-file exists; a failing step is logged and the queue continues.
cd ~/bimanual_tilt
P=~/scoop_sim/.venv-gpu2/bin/python
LOG=run6_all.log
F='Warn|fx = |wrapped|warn_overflow|iterations limit|^Module |load on device|g = append|CUDA|Devices|"cpu"|cuda:0|Kernel cache|cache/warp|Warp 1|To disable'
status() { echo "$(date '+%m-%d %T') $*" >> $LOG; { echo "updated $(date '+%m-%d %T'): $*"; echo; grep -E "^[0-9]{2}-[0-9]{2} " $LOG | tail -25; echo; echo '--- last log lines'; tail -8 $LOG; } > STATUS.txt; }
run() { local name=$1 done=$2; shift 2
  if [ -e "$done" ]; then status "skip $name ($done exists)"; return 0; fi
  status "start $name"
  "$@" 2>&1 | grep --line-buffered -v -E "$F" >> $LOG; local rc=${PIPESTATUS[0]}
  if [ $rc -eq 0 ]; then touch "$done"; status "done $name"; else status "FAILED $name rc=$rc (continuing)"; fi; }
export BT_SET=exp7 NPROC=7 IK_NORMAL_TOL=12
D10='[0.01, 20.0, 0.031, -90.0, -0.0215]'; D25='[0.025, 20.0, 0.031, -90.0, -0.0215]'; D40='[0.04, 20.0, 0.031, -90.0, -0.0215]'
mkdir -p out7 out7d10 out7map out5
for f in scenes_ne.npz; do cp -n out4/$f out7/; cp -n out4/$f out7d10/; done
status "driver start"
# 0. smoke
run selftest out7map/selftest.done env BT_OUT=out7map DESIGN="$D25" $P -u tilt7.py selftest
# 1. feasibility maps: spoon x bowl position (map only; GPU stages use the bowl at 0.30, 0)
run map_d25_default out7/map.done env BT_OUT=out7 DESIGN="$D25" WRITE_STATES=1 $P -u tilt7.py map
if [ ! -s out7/states.json ]; then echo '[["azm90t20", 20.0, -90.0], ["azp90t20", 20.0, 90.0]]' > out7/states.json; status "fallback states (map gave none)"; fi
run map_d10 out7map/d10.done env BT_OUT=out7map MAPTAG=_d10_030_000 DESIGN="$D10" WRITE_STATES=0 $P -u tilt7.py map
run map_d40 out7map/d40.done env BT_OUT=out7map MAPTAG=_d40_030_000 DESIGN="$D40" WRITE_STATES=0 $P -u tilt7.py map
for pos in "0.26 0.0" "0.34 0.0" "0.30 0.05" "0.30 -0.05"; do set -- $pos
  tag=_d25_$(echo $1 | tr -d .)_$(echo $2 | tr -d .-)$([ "${2:0:1}" = "-" ] && echo m)
  run map_d25_pos$tag out7map/pos$tag.done env BT_OUT=out7map MAPTAG=$tag BOWL_XY="[$1, $2]" DESIGN="$D25" WRITE_STATES=0 $P -u tilt7.py map
done
# 2. settle + render the ranking states (spoon-independent piles)
run settle out7/settle.done env BT_OUT=out7 DESIGN="$D25" $P -u bt.py settle
run render out7/render.done env BT_OUT=out7 DESIGN="$D25" $P -u bt.py render
for f in settled.npz fine.npz; do cp -n out7/$f out7d10/; done
$P -c "import json; s=json.load(open('out7/states.json')); json.dump([x for x in s if x[0] in ('azm90t20','azp90t20')], open('out7d10/states.json','w'))"
# 3. keyframes of the hand rule (V1, V2, V6, V7) on sidem20, drop-25 spoon -> out5/keyframes.png
run keyframes out7/key.done env BT_OUT=out7 DESIGN="$D25" KEYSTATE=azm90t20 KEYSCENE=thin12 $P -u tilt7.py key
$P -c "
from PIL import Image; import numpy as np, glob
ims=[np.asarray(Image.open(f)) for f in sorted(glob.glob('out7/keyframes_V*.png'))]
w=max(i.shape[1] for i in ims) if ims else 0
ims=[np.pad(i,((0,0),(0,w-i.shape[1]),(0,0))) for i in ims]
ims and Image.fromarray(np.concatenate(ims,0)).save('out5/keyframes.png')" >> $LOG 2>&1 && status "keyframes -> out5/keyframes.png"
# 4. variant ranking: drop-25 (all states, all variants), drop-10 printed spoon (sidem20/sidep20/flat; V1, V2, V3, V10)
run rank_d25 out7/rank.done env BT_OUT=out7 DESIGN="$D25" $P -u tilt7.py rank
run rank_d10 out7d10/rank.done env BT_OUT=out7d10 DESIGN="$D10" VARS=V1,V2,V3,V10 $P -u tilt7.py rank
# 5. CEM on the top-2 tilted pairs + best flat (drop-25)
run cem out7/cem.done env BT_OUT=out7 DESIGN="$D25" $P -u tilt7.py cem
# 6. 10-scoop emptying
run seq out7/seq.done env BT_OUT=out7 DESIGN="$D25" $P -u tilt7.py seq
# 7. report
run report out7/report.done $P -u report7.py
status "ALL_DONE"
