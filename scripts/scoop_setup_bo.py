#!/usr/bin/env python3
"""BO of the scoop for one physical setup (bowl distance, platform height, bean fill), then validation.

Synthetic: capsule beans in MuJoCo. Results rank parameters and setups; they do not predict real grams.

Faster than scoop_experiments.py bo:
  asynchronous: a new candidate goes out as soon as a worker frees up (pending points are told to the GP
    as a constant liar), instead of waiting for the slowest trial of a batch
  one seed per evaluation (scene seeds rotate; the GP noise term averages)
  infeasible candidates (no entry / IK) abort in ~1 s before any physics
  optional bean freezing (--radius; see ScoopScene.reduced and run_trial)
Then validates the posterior-best point, the previous best (bowl 0.37 m, 500 beans) and the hand-set scoop.
"""
import argparse
import json
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from feeding.scoop.batch import _presettle_one, _run  # noqa: E402

NAMES = ['alpha_deg', 'insert_depth', 'sweep_len', 'pitch_timing', 'final_pitch_deg']
BOUNDS = [(15., 60.), (.008, .03), (.02, .07), (0., 1.), (20., 100.)]
HAND_SET = [45., .017, .05, .3, 60.]
PRIOR_BEST = [48.96, .01724, .06165, .0454, 48.76]      # BO best at bowl 0.37 m, 500 beans (2026-11-10)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--bowl-x', type=float, default=.40)
    p.add_argument('--platform', type=float, default=0.)
    p.add_argument('--n-beans', type=int, default=900)
    p.add_argument('--radius', type=float, default=0., help='bean freezing radius (0 = all beans free)')
    p.add_argument('--evals', type=int, default=30, help='feasible evaluations (ran physics) to collect')
    p.add_argument('--max-evals', type=int, default=80, help='cap on all evaluations incl. infeasible (~1 s each)')
    p.add_argument('--n-initial', type=int, default=10)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--scene-seeds', type=int, default=3)
    p.add_argument('--validate', type=int, default=12, help='trials per candidate in validation')
    p.add_argument('--out', required=True)
    p.add_argument('--resume', default=None, help='bo_trials.jsonl of an earlier run of this setup: tell its '
                   'evaluations to the GP and continue from there')
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    override = {'bowl_center_xy': [a.bowl_x, 0.], 'bowl_platform': a.platform}
    setup = dict(bowl_x=a.bowl_x, platform=a.platform, n_beans=a.n_beans, radius=a.radius)
    (out/'setup.json').write_text(json.dumps(setup, indent=1))
    t0 = time.time()

    def job(x, k, **extra):
        return dict(x=list(map(float, x)), scene_seed=k % a.scene_seeds, seed=k, n_beans=a.n_beans,
                    override=override, active_radius=a.radius, **extra)

    from skopt import Optimizer
    opt = Optimizer(BOUNDS, base_estimator='GP', acq_func='EI', n_initial_points=a.n_initial, random_state=0)
    evals, futs = [], {}
    INFEASIBLE = ('no_valid_entry', 'ik_failed')

    def n_feasible():
        return sum(not e['reason'].startswith(INFEASIBLE) for e in evals)

    def want_more():
        return n_feasible() + len(futs) < a.evals and len(evals) + len(futs) < a.max_evals
    seeds = iter(range(10**6))
    with ProcessPoolExecutor(a.workers) as ex:
        list(ex.map(_presettle_one, [(s, a.n_beans, override) for s in range(a.scene_seeds)]))
        print(f'[setup] {setup} beans settled in {time.time()-t0:.0f}s', flush=True)
        queue = [HAND_SET, PRIOR_BEST]
        if a.resume:
            for line in open(a.resume):
                r = json.loads(line)
                x = list(map(float, r['job']['x']))
                evals.append(dict(eval=len(evals), x=x, reward=r['reward'], grams=r['grams'], reason=r['reason'],
                                  free_beans=r.get('n_free_beans'), wall_s=r.get('wall_s'), resumed=True))
                opt.tell(x, -r['reward'])
                with open(out/'bo_trials.jsonl', 'a') as f:
                    f.write(line if line.endswith('\n') else line + '\n')
            queue = []
            seeds = iter(range(10000, 10**6))
            print(f'[bo] resumed {len(evals)} evals ({n_feasible()} feasible) from {a.resume}', flush=True)

        def submit():
            if queue:
                x = queue.pop(0)
            elif futs:
                lie = opt.copy(random_state=len(evals))
                ys = [-e['reward'] for e in evals]
                lie.tell([f[0] for f in futs.values()], [min(ys) if ys else 0.]*len(futs))
                x = lie.ask()
            else:
                x = opt.ask()
            n = len(evals) + len(futs)
            futs[ex.submit(_run, job(x, next(seeds), bo_eval=n))] = (list(map(float, x)), n)

        while want_more() and len(futs) < a.workers:
            submit()
        with open(out/'bo_trials.jsonl', 'a') as log:
            while futs:
                done, _ = wait(futs, return_when=FIRST_COMPLETED)
                for f in done:
                    x, n = futs.pop(f)
                    r = f.result()
                    log.write(json.dumps(r, default=float) + '\n')
                    log.flush()
                    evals.append(dict(eval=n, x=x, reward=r['reward'], grams=r['grams'], reason=r['reason'],
                                      free_beans=r.get('n_free_beans'), wall_s=r.get('wall_s')))
                    opt.tell(x, -r['reward'])
                    best = max(evals, key=lambda e: e['reward'])
                    print(f'[bo] {len(evals)} evals ({n_feasible()}/{a.evals} feasible) {time.time()-t0:.0f}s  x={np.round(x, 3).tolist()} '
                          f'-> {r["reward"]:.2f} {r["reason"]}   best {best["reward"]:.2f}', flush=True)
                while want_more() and len(futs) < a.workers:
                    submit()

        # posterior-best evaluated point (robust to one lucky seed)
        model = opt.models[-1]
        X = np.array([e['x'] for e in evals])
        mu = model.predict(opt.space.transform(X.tolist()))
        for e, m_ in zip(evals, mu):
            e['posterior_mean_reward'] = float(-m_)
        ranked = sorted(evals, key=lambda e: -e['posterior_mean_reward'])
        (out/'bo_evals.json').write_text(json.dumps(evals, indent=1))
        top = ranked[0]['x']
        print(f'[bo] done in {time.time()-t0:.0f}s; posterior best {np.round(top, 3).tolist()}', flush=True)

        cands = [('bo_best', top), ('prior_best', PRIOR_BEST), ('handset', HAND_SET)]
        jobs = [job(x, 70000+k, cand=name) for name, x in cands for k in range(a.validate)]
        rows = list(ex.map(_run, jobs))
    with open(out/'validate_trials.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r, default=float) + '\n')
    res = dict(setup=setup, wall_s=round(time.time()-t0), n_evals=len(evals),
               infeasible_share=float(np.mean([e['reason'].startswith(INFEASIBLE) for e in evals])),
               n_feasible=n_feasible())
    for name, x in cands:
        rs = [r for r in rows if r['job']['cand'] == name]
        g = np.array([r['grams'] for r in rs])
        reasons = {}
        for r in rs:
            if r['aborted']:
                reasons[r['reason']] = reasons.get(r['reason'], 0) + 1
        res[name] = dict(x=dict(zip(NAMES, np.round(x, 4).tolist())), n=len(rs), grams_mean=round(float(g.mean()), 2),
                         grams_std=round(float(g.std()), 2), success_5g=int((g >= 5).sum()),
                         spill_mean=round(float(np.mean([r['spill_g'] for r in rs])), 2), aborts=reasons)
    (out/'summary.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1), flush=True)
    _plot(evals, out, setup)


def _plot(evals, out, setup):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    evals = sorted(evals, key=lambda e: e['eval'])
    r = np.array([e['reward'] for e in evals])
    X = np.array([e['x'] for e in evals])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(r, 'o', ms=4, color='#4c78a8', label='evaluation (1 seed)')
    ax[0].plot(np.maximum.accumulate(r), '-', color='#f58518', label='best so far')
    ax[0].set_xlabel('BO evaluation')
    ax[0].set_ylabel('reward (g lifted - 2 x g spilled)')
    ax[0].legend()
    for i, (j, k, lx, ly) in enumerate(((1, 2, 'insert depth (cm)', 'sweep length (cm)'),
                                         (0, 4, 'alpha (deg)', 'final pitch (deg)'))):
        sx = 100 if j in (1, 2) else 1
        sy = 100 if k in (1, 2) else 1
        sc = ax[i+1].scatter(X[:, j]*sx, X[:, k]*sy, c=r, cmap='viridis', s=30)
        ax[i+1].set_xlabel(lx)
        ax[i+1].set_ylabel(ly)
        fig.colorbar(sc, ax=ax[i+1], label='reward')
    fig.suptitle(f"bowl {setup['bowl_x']:.2f} m, platform {setup['platform']*100:.0f} cm, {setup['n_beans']} beans")
    fig.tight_layout()
    fig.savefig(out/'bo_landscape.png', dpi=110)


if __name__ == '__main__':
    main()
