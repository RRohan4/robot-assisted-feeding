#!/usr/bin/env python3
"""Does freezing far-away beans change the answer? Same scoops, same bean seeds, full vs reduced physics.

Runs the hand-set and the BO-best scoop on scene seeds 0..n-1 with active_radius 0 (all 500 beans free) and
with each radius in --radii, and prints grams, aborts, free-bean count and wall time per trial.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from feeding.scoop.batch import evaluate  # noqa: E402

SCOOPS = {'handset': [45, .017, .05, .3, 60],
          'bo_best': [48.96, .01724, .06165, .0454, 48.76]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seeds', type=int, default=6)
    p.add_argument('--radii', default='0.025,0.015')
    p.add_argument('--workers', type=int, default=None)
    p.add_argument('--out', default=str(ROOT/'outputs/scoop_sim/reduced_check.json'))
    a = p.parse_args()
    radii = [0.] + [float(r) for r in a.radii.split(',')]
    jobs = [dict(x=x, scene_seed=s, seed=s, active_radius=r, scoop=name)
            for name, x in SCOOPS.items() for r in radii for s in range(a.seeds)]
    t = time.time()
    res = evaluate(jobs, a.workers)
    print(f'{len(jobs)} trials in {time.time()-t:.0f} s')
    Path(a.out).write_text(json.dumps(res, indent=1))
    print('scoop    radius | grams per seed                        | mean  | aborts | free beans | s/trial')
    for name in SCOOPS:
        for r in radii:
            rs = [o for o in res if o['job']['scoop'] == name and o['job']['active_radius'] == r]
            g = [o['grams'] for o in rs]
            nf = [o.get('n_free_beans', 500) for o in rs]
            print(f"{name:8s} {r:.3f}  | {' '.join(f'{v:5.2f}' for v in g)} | {np.mean(g):5.2f} | "
                  f"{sum(o['aborted'] for o in rs):6d} | {np.mean(nf):10.0f} | {np.mean([o['wall_s'] for o in rs]):6.1f}")


if __name__ == '__main__':
    main()
