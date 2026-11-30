#!/bin/bash
cd ~/feeding_tilt
L=experiments/tilt_port/run2.log
echo "$(date +%T) start" > $L
PYTHONPATH=src timeout 2400 ~/feeding/.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_scoop_tilt.py tests/test_scoop_real.py tests/test_scoop_sim.py tests/test_scoop_scrape.py > experiments/tilt_port/tests2.log 2>&1
echo "$(date +%T) tests rc $?" >> $L
PYTHONPATH=src timeout 2400 ~/feeding/.venv/bin/python -u experiments/tilt_port/feasibility.py > experiments/tilt_port/feasibility2.log 2>&1
echo "$(date +%T) feasibility rc $?" >> $L
export BT_SET=exp7 IK_NORMAL_TOL=12 NPROC=6 DESIGN="[0.01, 20.0, 0.031, -90.0, -0.0215]" BT_OUT=$HOME/feeding_tilt/experiments/tilt_port/out
MODES=hover SEQ_NAME=seq_hover.jsonl TILTS='[[0,0],[15,-45],[25,-45],[15,180],[25,180],[15,90],[15,-90]]' timeout 3000 ~/scoop_sim/.venv-gpu2/bin/python -u experiments/tilt_port/tilt_sim.py seq > experiments/tilt_port/seq_hover.log 2>&1
echo "$(date +%T) ALL_DONE rc $?" >> $L
