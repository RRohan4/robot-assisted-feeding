#!/bin/bash
# Stop a robot run on Macchiato NOW (used by estop.sh and by ENTER in the run popups). Both arms then HOLD where they
# are: their motors keep the last goal; nothing is released, nothing else moves.
# The robot programs run under `timeout`, which puts them in their own process group, so killing the run's tmux
# session alone does NOT reach them (Nov 29: the scoop kept going after an e-stop). Kill them by name, SIGINT first
# (their own stop/hold handlers run), then SIGKILL anything left.
P='real_trace[.]py|grip_arm[.]py|scoop_real[.]py|side_plan[.]py|place_guide[.]py|rekep_tilt_plan[.]py|run_side_full|run_strip_full'
k=$(pkill -INT -u "$(id -un)" -c -f "$P")
tmux kill-session -t sidefull 2>/dev/null
sleep 1
pkill -KILL -u "$(id -un)" -f "$P" 2>/dev/null
left=$(pgrep -u "$(id -un)" -fc "$P")
echo "STOPPED $(date +%T): ${k:-0} robot process(es) killed${left:+, $left STILL RUNNING}; arms hold where they are (bowl still clamped if it was)"
