#!/usr/bin/env python3
"""Confirm the best scoop for a setup: candidates x trials, split across machines by --trial-range.

Synthetic (MuJoCo capsule beans). Bean piles rotate over --scene-seeds settled seeds; trials also differ in
depth-camera noise. Writes one JSON line per trial; merge the machines' files and run --report.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from feeding.scoop.batch import evaluate, presettle  # noqa: E402

CANDS = {
    'handset':   [45., .017, .05, .3, 60.],
    'bo_top1':   [48.662, .0219, .0566, .6909, 60.314],
    'bo_top2':   [50.162, .027, .054, .693, 64.311],
    'bo_top3':   [47.308, .029, .058, .68, 53.232],
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--bowl-x', type=float, default=.40)
    p.add_argument('--platform', type=float, default=0.)
    p.add_argument('--n-beans', type=int, default=1050)
    p.add_argument('--radius', type=float, default=.04)
    p.add_argument('--scene-seeds', type=int, default=6)
    p.add_argument('--trial-range', default='0,24')
    p.add_argument('--workers', type=int, default=None)
    p.add_argument('--out', default=None)
    p.add_argument('--report', nargs='*', default=None, help='jsonl files to merge and summarise')
    a = p.parse_args()
    if a.report is not None:
        return report(a.report)
    override = {'bowl_center_xy': [a.bowl_x, 0.], 'bowl_platform': a.platform}
    lo, hi = map(int, a.trial_range.split(','))
    seeds = sorted({k % a.scene_seeds for k in range(lo, hi)})
    presettle([(s, a.n_beans, override) for s in seeds], workers=len(seeds))
    jobs = [dict(x=x, scene_seed=k % a.scene_seeds, seed=90000+k, n_beans=a.n_beans, override=override,
                 active_radius=a.radius, cand=name) for k in range(lo, hi) for name, x in CANDS.items()]
    rows = evaluate(jobs, a.workers)
    with open(a.out, 'w') as f:
        for r in rows:
            f.write(json.dumps(r, default=float) + '\n')
    report([a.out])


def report(files):
    rows = [json.loads(l) for f in files for l in open(f)]
    print(f'{len(rows)} trials from {len(files)} file(s)')
    print('cand      | n  | grams mean ± sd | SE   | >=5 g | spill | aborts')
    res = {}
    for name in CANDS:
        rs = [r for r in rows if r['job']['cand'] == name]
        g = np.array([r['grams'] for r in rs])
        ab = sum(r['aborted'] for r in rs)
        res[name] = dict(x=CANDS[name], n=len(rs), grams_mean=float(g.mean()), grams_sd=float(g.std()),
                         se=float(g.std()/np.sqrt(len(g))), success_5g=int((g >= 5).sum()),
                         spill=float(np.mean([r['spill_g'] for r in rs])), aborts=ab)
        print(f"{name:9s} | {len(rs):2d} | {g.mean():5.2f} ± {g.std():4.2f}   | {g.std()/np.sqrt(len(g)):.2f} | "
              f"{(g >= 5).sum():5d} | {res[name]['spill']:5.2f} | {ab}")
    best = max(res, key=lambda k: res[k]['grams_mean'])
    print('best:', best, CANDS[best])
    Path(files[0]).with_name('confirm_summary.json').write_text(json.dumps(dict(best=best, **res), indent=1))


if __name__ == '__main__':
    main()
