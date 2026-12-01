#!/bin/bash
# Full process for the radial bean strip (Rohan, Nov 29 eve), on Macchiato from ~/feeding:
#   side grip -> pool high (45 cmd, ~30 real; low side comes out sideways) -> lower to LOW -> few-bean trace with the
#   wrist-camera strip aim (real_trace.py, wrist_aim on by default): servo the near end of the bean-richest strip along
#   the spoon onto the dish, back off, drag out along it -> lower, release.
#   bash scripts/scratch_wheel/run_strip_full.sh [LOW=12]
# Nov 30 (Rohan): tilt up / lift twice as fast (wrist pitch: the beans fall to the dish centre): wrist_up_rate 60 deg/s,
# the lift covers the same 4.6 cm in 1 s (lift_s 1, lift1/lift2 doubled)
# Nov 30 (Rohan): line the drag up with the bean STRIP: the place step slides the bowl so the strip lies on the radial
# drag line (--place-strip, server /strip), the trace turns the drag onto the RealSense strip (<= 30 deg), wrist line_cap 30 as fallback.
# Opt-in with STRIP=1; default = the 212103 run (radial drag, line_cap 0) for the demo runs.
cd ${FEEDING_ROOT:-~/feeding}
LC=0 SR='--strip-min-ratio 1e9' PO=; [ -n "$STRIP" ] && { LC=30 SR= PO=--place-strip; }
OPTS='{"back_slide":true,"slide_back":false,"reland":0,"press":0.005,"flatten":0.04,"alpha":20,"wrist_up":35,"wrist_up_rate":60,"lift_s":1.0,"lift1":0.024,"lift2":0.06,"up_rate":0.004,"stall_s":2.0,"pumps":0,"pump_extra":0.01,"pump_speed":0.03,"phi_mode":"fixed","turn":0,"hold_s":0,"line_cap":'$LC',"rim_stop":0.006}'
[ -n "$RIDE" ] && OPTS="${OPTS%\}},\"ride\":true}"   # Rohan Nov 30: at the end keep pushing forward, ride up the wall lip-up and out (no back-off)
PLACEOPT="${PLACEOPT-$PO}" GRIPOPT="${GRIPOPT:---hold-protect 50 --hold-delta 50}" SCOOP=trace ROLLOPT="--loose-roll 35" PLANOPT="--approach-tol 25 --close-tol 25 --raise-mm ${RAISE_MM:-5}" TRACEOPT="--opts $OPTS $SR" \
  bash scripts/scratch_wheel/run_side_full.sh 1 45 ${1:-12}
