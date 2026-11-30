"""Summarize sweep rows: python summarize.py outputs/high_tilt_grasp/base.jsonl [N_TOP]"""
import json, sys
from collections import defaultdict
rows = []
for l in open(sys.argv[1]):
    try:
        rows.append(json.loads(l))
    except Exception:
        pass
n_top = int(sys.argv[2]) if len(sys.argv) > 2 else 15
print(f'{len(rows)} rows, grasp ok {sum(r["grasp_ok"] for r in rows)}')
# reach per (facing, phi): best over the two signs
best = defaultdict(float)
for r in rows:
    k = (round(r['facing']), r['phi'])
    best[k] = max(best[k], r['reach'])
fac = sorted({k[0] for k in best}); phis = sorted({k[1] for k in best})
print('max contiguous tilt (deg), rows = wheel facing (deg from the arm-base direction), cols = approach phi')
print('facing ' + ''.join(f'{p:>6.0f}' for p in phis))
for f in fac:
    print(f'{f:>6} ' + ''.join(f'{best.get((f, p), float("nan")):>6.1f}' for p in phis))
print('\ntop rows:')
for r in sorted(rows, key=lambda r: -r['reach'])[:n_top]:
    g = r['grasp']
    last = [x for x in r['rungs'] if x['th'] <= r['reach']]
    lm = min((x['min_margin'] for x in last), default=None)
    jt = last[-1]['jaw_turn'] if last else None
    print(f'facing {r["facing"]:6.1f} az {r["az"]:5.0f} phi {r["phi"]:4.0f} sign {r["sign"]:+d}: reach {r["reach"]:5.1f}  '
          f'approach got {g["phi_got"]:6.1f}  axle err {g["axle_err_deg"]:4.1f}  grasp q {g["q"]}  min margin {lm}  jaw turn {jt}')
