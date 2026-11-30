#!/bin/bash
# Self-contained driver (tmux on Macchiato, ~/feeding_tilt): tests, feasibility map, port check, GPU sim.
cd ~/feeding_tilt
L=experiments/tilt_port/run.log
mkdir -p experiments/tilt_port/out
ln -sf ~/bimanual_tilt/out11/settled.npz experiments/tilt_port/out/settled.npz
echo "$(date +%T) start" > $L
PYTHONPATH=src timeout 2400 ~/feeding/.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_scoop_tilt.py tests/test_scoop_real.py tests/test_scoop_sim.py tests/test_scoop_scrape.py > experiments/tilt_port/tests.log 2>&1
echo "$(date +%T) tests rc $?" >> $L
PYTHONPATH=src timeout 2400 ~/feeding/.venv/bin/python -u experiments/tilt_port/feasibility.py > experiments/tilt_port/feasibility.log 2>&1
echo "$(date +%T) feasibility rc $?" >> $L
export BT_SET=exp7 IK_NORMAL_TOL=12 NPROC=6 DESIGN="[0.01, 20.0, 0.031, -90.0, -0.0215]" BT_OUT=$HOME/feeding_tilt/experiments/tilt_port/out
timeout 1200 ~/scoop_sim/.venv-gpu2/bin/python -u experiments/tilt_port/tilt_sim.py port > experiments/tilt_port/port.log 2>&1
echo "$(date +%T) port rc $?" >> $L
timeout 3600 ~/scoop_sim/.venv-gpu2/bin/python -u experiments/tilt_port/tilt_sim.py seq > experiments/tilt_port/seq.log 2>&1
echo "$(date +%T) ALL_DONE seq rc $?" >> $L
