"""Tables from pool_line.py results: corridor share per (az, pool, tilt), split by bean count.
    python experiments/radial_line/analyze_pool.py outputs/radial_line/p1.jsonl [--reach r50]"""
import json, sys
from collections import defaultdict
import numpy as np

path = sys.argv[1]; key = sys.argv[3] if len(sys.argv) > 3 else 'r50'
R = [json.loads(l) for l in open(path)]
beans = sorted({r['beans'] for r in R}); tilts = sorted({r['tilt'] for r in R})
agg = defaultdict(list)
for r in R:
    agg[(r['az'], r['pool'], r['tilt'], r['beans'])].append(r)
print(f'corridor share % ({key}); columns: beans {beans} at each scoop tilt; then offset mm / pool length mm at the best tilt')
for az in sorted({r['az'] for r in R}, key=lambda a: (abs(a), a)):
    for p in sorted({r['pool'] for r in R}):
        cells, best = [], (-1, None)
        for t in tilts:
            v = [np.mean([x[key]['share'] for x in agg[(az, p, t, b)]]) for b in beans]
            cells.append('/'.join(f'{100*x:.0f}' for x in v))
            if not np.isnan(np.mean(v)) and np.mean(v) > best[0]:
                rs = [x for b in beans for x in agg[(az, p, t, b)]]
                best = (np.mean(v), t, np.mean([x[key]['off_mm'] for x in rs]), np.mean([x[key]['len_mm'] for x in rs]),
                        np.mean([x['cen_rad_mm'] for x in rs]), np.mean([x['cen_lat_mm'] for x in rs]))
        print(f'az {az:>+5.0f} pool {p:>3.0f}: ' + '  '.join(f't{t:.0f} {c:<12}' for t, c in zip(tilts, cells)) +
              (f'| best t{best[1]:.0f} {100*best[0]:.0f}%  off {best[2]:+.0f}  len {best[3]:.0f}  pool centre rad {best[4]:+.0f} lat {best[5]:+.0f}' if best[1] is not None else ''))
