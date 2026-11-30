#!/bin/bash
# After run.sh: rendered touch-off probe (whole descent, commanded press 15 mm past the floor, 20% cap)
cd ~/scrape_transic
while ! grep -q ALL_DONE run.log; do sleep 30; done
P=~/scoop_sim/.venv-gpu2/bin/python
echo "== tchk probe $(date +%T)"
TCHK_TAG=_probe TCHK_PRESS=0.015 $P -u st.py tchk 2>&1 | grep -v -E 'Warn|fx = |wrapped|warn_overflow|iterations limit|^Module |load on device|g = append'
echo PROBE_DONE $(date +%T)
