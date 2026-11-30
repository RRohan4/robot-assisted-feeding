"""Exp 4 follow-up to exp 2: second-arm clearance against the scooper's ACTUAL exp-4 best motions (toward: pull/sweep at
the near wall; sideways) instead of the exp-1 library scrapes.  BT_SET=exp4 BT_OUT=out4 python -u recheck2.py"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bt, reach as RC, tilt4 as T4
OUT = bt.OUT
best = json.loads((OUT/'best.json').read_text())
P, base, F = T4.scenes()
plans = {}
for k in best:
    if 'J' in k or k == 'flat':
        continue
    ps = bt.pmap(T4.plan4, [dict(state=k, pool=T4.pool_xy(F[(k, nm)], k).tolist(), p=best[k]['p']) for nm in base])
    plans[k] = {i: dict(Q=pl['Q']) for i, pl in enumerate(ps) if pl is not None}
places = [p for p in RC.placements() if p[0] in ('across0.25', 'across0.30', 'side+0.25', 'side+0.30', 'side-0.25', 'side-0.30',
                                                 'sbs+0.20', 'sbs-0.20', 'sbs+0.25', 'sbs-0.25')]
out = OUT/'recheck2.jsonl'
for pname, bxy, yaw in places:
    A = RC.build(bxy, yaw)
    for k in plans:
        d = bt.dir_of(k); th = float(k[len(d):])
        RC.STEP = 2.5
        for mech in ('hookL', 'press'):
            r = RC.run_case(A, pname, bxy, yaw, mech, d, bt.DIRS[d], [th], {k: plans[k]})[0]
            r.pop('motion_resid', None)
            with out.open('a') as fh:
                fh.write(json.dumps(r) + '\n')
            print(pname, mech, k, r['reached'], r.get('margin_ceramic'), r.get('clear_scoop_mm_min'), r.get('clear_scoop_frac_ok'), flush=True)
print('RECHECK_DONE', flush=True)
