#!/bin/bash
# Full process for the radial bean strip (Rohan, Nov 29 eve), on Macchiato from ~/feeding:
#   side grip -> pool high (45 cmd, ~30 real; low side comes out sideways) -> lower to LOW -> few-bean trace with the
#   wrist-camera strip aim (real_trace.py, wrist_aim on by default): servo the near end of the bean-richest strip along
#   the spoon onto the dish, back off, drag out along it -> lower, release.
#   bash scripts/scratch_wheel/run_strip_full.sh [LOW=12]
cd ${FEEDING_ROOT:-~/feeding}
OPTS='{"back_slide":true,"slide_back":false,"reland":0,"press":0.005,"flatten":0.04,"alpha":20,"wrist_up":35,"up_rate":0.004,"stall_s":2.0,"pumps":0,"pump_extra":0.01,"pump_speed":0.03,"phi_mode":"fixed","turn":0,"hold_s":0,"line_cap":0,"rim_stop":0.006}'
GRIPOPT="${GRIPOPT:---hold-protect 50 --hold-delta 50}" SCOOP=trace ROLLOPT="--loose-roll 35" PLANOPT="--approach-tol 25 --close-tol 25" TRACEOPT="--opts $OPTS" \
  bash scripts/scratch_wheel/run_side_full.sh 1 45 ${1:-12}
