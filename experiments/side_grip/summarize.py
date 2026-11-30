"""python summarize.py outputs/side_grip/sweep_level.jsonl ...: placements where the whole side-grip plan works."""
import json, sys
import numpy as np
for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path)]
    ok = [r for r in rows if r.get('ok')]
    print(f'== {path}: {len(rows)} placements, whole plan OK: {len(ok)}; errors {sum("error" in r for r in rows)}')
    azs, drs = sorted({r['az'] for r in rows}), sorted({r['dr'] for r in rows})
    for dl in sorted({r['dl'] for r in rows}):
        print(f'  dl {dl*100:+.0f} cm   (rows: dr cm away from the bowl arm; columns: facing az; cell = tilt reached, * = whole plan OK, g = grasp OK)')
        print('        ' + ' '.join(f'{z:5.0f}' for z in azs))
        for dr in drs:
            cells = []
            for z in azs:
                r = next((r for r in rows if r['az'] == z and r['dr'] == dr and r['dl'] == dl), None)
                cells.append('    .' if r is None else f'{r.get("reached", 0):3.0f}{"*" if r.get("ok") else ("g" if r.get("grasp_ok") else " ")} ')
            print(f'   {dr*100:+4.0f} ' + ' '.join(cells))
    for r in sorted(ok, key=lambda r: -r['margin'])[:12]:
        print('  az %3.0f dr %+3.0f dl %+3.0f | facing %5.1f wheel %.3f m from base | %s jaw inside | pitch %+.1f approach off %.1f axle %.1f | clear grasp %.1f approach %.1f mm | margin %.1f roll %.1f swing %.1f | qg %s' % (
            r['az'], r['dr']*100, r['dl']*100, r['facing'], r['dist'], r['inner'], r['pitch'], r['approach_off'], r['axle_err'],
            r['grasp_clear_mm'], r['approach_clear_mm'], r['margin'], r['roll'], r['swing'], r['q_grasp']))
