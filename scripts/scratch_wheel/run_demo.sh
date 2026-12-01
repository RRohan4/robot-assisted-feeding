#!/bin/bash
# Demo run, Nov 30 late (Rohan): grasp 5 mm higher (the claw took bowl wall + wheel), pan allowed 30 deg past the
# calibrated range CLOCKWISE (motor max register + JointMap), low side turned AZ (default -30 = clockwise), the bowl
# placed 3 cm farther from the bowl arm (0.374,-0.045 vs 0.394,-0.026), place path tolerance 5 mm.
cd ${FEEDING_ROOT:-~/feeding_3bean}
export BOWL_PAN_CW_DEG=${BOWL_PAN_CW_DEG:-30}
.venv/bin/python scripts/scratch_wheel/pan_limit.py $BOWL_PAN_CW_DEG || exit 1
# grasp roll back to -87.5 (Rohan: undo the -92.5 roll); pinch 20 mm above the located wheel centre (was 10, run 7/8)
# the wrist roll Rohan set by hand (scripts/scratch_wheel/teach_grasp.py -> config/taught_grasp.json, Nov 30 22:53);
# its claw pitch (-5 deg) already matches the planner's, and its pinch sat ~18 mm above the located wheel centre
TROLL=$(.venv/bin/python -c "import json; print(json.load(open('config/taught_grasp.json'))['q_model_deg'][4])" 2>/dev/null)
echo "[demo] grasp roll ${GRASP_ROLL:-${TROLL:--87.5}} deg (taught: ${TROLL:-none})"
RIDE=${RIDE-1} GRASP_ROLL=${GRASP_ROLL:-${TROLL:--87.5}} MODEL_UP=10 PLACE=${PLACE:-0.374,-0.045} PLACEOPT="--place-pan ${PAN:-30} --place-rounds ${PLACE_ROUNDS:-0} --place-path-tol ${PATH_TOL:-0.005}" RAISE_MM=${RAISE_MM:-20} \
  bash scripts/scratch_wheel/run_strip_full.sh ${LOW:-8}   # lower to 8 deg (was 12): pile off the wall (Rohan, after run 12)
