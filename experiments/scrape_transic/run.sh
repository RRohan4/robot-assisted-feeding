#!/bin/bash
# Full chain on Macchiato (tmux): bash run.sh > run.log 2>&1      (ST_SMOKE=1 for the smoke chain)
cd ~/scrape_transic
P=~/scoop_sim/.venv-gpu2/bin/python
TP=~/molmo_exp/.venv/bin/python
O=$([ "$ST_SMOKE" = 1 ] && echo out_smoke || echo out)
F='Warn|fx = |wrapped|warn_overflow|iterations limit|^Module |load on device|g = append'
step() { echo "== $1 $(date +%T)"; shift; "$@" 2>&1 | grep -v -E "$F"; echo "== rc ${PIPESTATUS[0]} $(date +%T)"; }
[ -f $O/base_order.json ] || step base $P -u st.py base
[ -f $O/scenes_thin_extra.npz ] || step scenes $P -u st.py scenes
[ -f $O/tchk.jsonl ] || step tchk $P -u st.py tchk
step search $P -u st.py search
step train $TP -u train_st.py train $O
step eval $P -u st.py eval
step seq $P -u st.py seq
step medium $P -u st.py medium
echo ALL_DONE $(date +%T)
