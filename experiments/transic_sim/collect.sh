#!/bin/bash
# Pull the overnight TRANSIC pilot results from Macchiato into this folder (light: text + small json only).
export SSH_AUTH_SOCK=~/.ssh/agent.sock
H=user@gpu-server
D=$(dirname "$0")
ssh $H 'cd ~/transic_sim && ~/scoop_sim/.venv-gpu2/bin/python report.py out > /dev/null'
scp -q $H:transic_sim/RESULTS.md "$D/RESULTS.md"
mkdir -p "$D/data" "$D/logs"
scp -q "$H:transic_sim/out/*.jsonl" "$H:transic_sim/out/*.json" "$D/data/" 2>/dev/null
scp -q "$H:transic_sim/logs/*.log" "$D/logs/" 2>/dev/null
echo "wrote $D/RESULTS.md"; head -5 "$D/RESULTS.md"
