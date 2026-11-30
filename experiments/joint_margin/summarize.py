"""Summarize margin_study rows: per margin, how many plans are OK, worst joint margins per stage, achieved tilts,
solve times; and per wheel, before (0) vs after.   python summarize.py rows.jsonl [rows2.jsonl ...]"""
import json, sys
from collections import defaultdict
import numpy as np

rows = [json.loads(l) for f in sys.argv[1:] for l in open(f) if l.strip()]
by = defaultdict(dict)
for r in rows:
    by[r['wheel']][(r['margin_req'], r['auto_tilt'], r.get('chain') or 0)] = r
keys = sorted({k for v in by.values() for k in v})
J = ['pan', 'lift', 'elbow', 'wflex', 'wroll']
print(f'{len(by)} wheels')
for k in keys:
    R = [v[k] for v in by.values() if k in v]
    ok = [r for r in R if r['ok']]
    print(f'\n== margin {k[0]:+.0f} deg{" auto-tilt" if k[1] else ""}{f" chain {k[2]:g}" if k[2] else ""}: {len(ok)}/{len(R)} plans OK')
    for n in ('grasp', 'hover', 'tilt1', 'tilt2'):
        S = [r[n] for r in R]
        mm = np.array([s['min_margin'] for s in S])
        okm = np.array([r[n]['min_margin'] for r in ok]) if ok else np.zeros(1)
        lim_j = np.bincount([int(np.argmin(s['margin_deg'])) for s in S], minlength=5)
        extra = ''
        if n.startswith('tilt'):
            th = np.array([s['theta_achieved'] for s in S])
            st = np.array([s['solve_time'] + s['path_time'] for s in S])
            extra = (f', chained {sum(s.get("chained", False) for s in S)}, sub-goal ok {sum(s["subgoal_ok"] for s in S)}, path ok {sum(s["path_ok"] for s in S)}; tilt '
                     f'achieved med {np.median(th):.1f}; solve s med {np.median(st):.2f} max {st.max():.1f}'
                     + (f'; OK plans: jaw turn path max med {np.median([r[n].get("jaw_turn_path_max", np.nan) for r in ok]):.0f} '
                        f'deg, joint travel med {np.median([r[n].get("joint_travel_deg", np.nan) for r in ok]):.0f} deg' if ok else ''))
        print(f'  {n:6s} success {sum(s["success"] for s in S):2d}/{len(S)}; min margin (all) med {np.median(mm):5.1f} '
              f'min {mm.min():5.1f}; (OK plans) med {np.median(okm):5.1f} min {okm.min():5.1f}; tightest joint '
              f'{dict(zip(J, lim_j.tolist()))}{extra}')
    t = np.array([r['seconds'] for r in R])
    print(f'  whole solve s: med {np.median(t):.1f} max {t.max():.1f}; max_tilt med {np.median([r["max_tilt"] for r in R]):.1f}')

print('\nper wheel: OK / worst tilt-stage margin (deg) / max_tilt for each margin', [f'{k[0]:+.0f}{"a" if k[1] else ""}{"c" if k[2] else ""}' for k in keys])
for w, v in sorted(by.items()):
    cells = []
    for k in keys:
        r = v.get(k)
        if r is None:
            cells.append('   --        ')
            continue
        m = min(r['tilt1']['min_margin'], r['tilt2']['min_margin'], r['grasp']['min_margin'])
        cells.append(f'{"OK " if r["ok"] else "-- "}{m:5.1f} {r["max_tilt"]:4.1f}')
    print(f'{w:32s}', ' | '.join(cells))
