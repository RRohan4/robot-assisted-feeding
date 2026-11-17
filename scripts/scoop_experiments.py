#!/usr/bin/env python3
"""Simulated scooping experiments (all results are synthetic: capsule beans in MuJoCo, not real beans).

  gordon       the 11 Gordon et al. medoids mapped to our parameters (literal and levelled), x seeds
  bo           Bayesian optimisation (skopt gp_minimize-style ask/tell: GP, EI, noise, random_state=0)
  validate     re-run the best BO candidates and the hand-set scoop on many seeds
  sensitivity  entry offsets 0/5/10/15/20 mm x 10 trials, full and low fill, at given params
  video        one trial with a side-camera mp4

Each writes JSON lines + a summary into --out (default outputs/scoop_sim/<date>).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from feeding.scoop.batch import evaluate, presettle  # noqa: E402

BOUNDS = [(15., 60.), (.008, .025), (.02, .07), (0., 1.), (20., 100.)]
NAMES = ['alpha_deg', 'insert_depth', 'sweep_len', 'pitch_timing', 'final_pitch_deg']
HAND_SET = [45., .017, .05, .3, 60.]          # Gordon action 6 depth/tilt/timing; sweep cut to 5 cm (see summary)
FITTED_DEPTH_SWEEP = (.012, .04)              # gordon --fitted: medoid angles with a depth/sweep that fit the bowl


def write_jsonl(path, rows):
    with open(path, 'a') as f:
        for r in rows:
            f.write(json.dumps(r, default=float) + '\n')


def stats(rows):
    g = np.array([r['grams'] for r in rows])
    rew = np.array([r['reward'] for r in rows])
    ab = np.array([r['aborted'] for r in rows])
    reasons = {}
    for r in rows:
        if r['aborted']:
            reasons[r['reason']] = reasons.get(r['reason'], 0)+1
    return dict(n=len(rows), grams_mean=float(g.mean()), grams_std=float(g.std()), reward_mean=float(rew.mean()),
                success_5g=int((g >= 5).sum()), aborts=int(ab.sum()), abort_reasons=reasons,
                spill_mean=float(np.mean([r['spill_g'] for r in rows])))


def cmd_gordon(a, out):
    from feeding.scoop.gordon import load_medoids, to_params
    meds = load_medoids()
    variants = ('fitted',) if a.fitted else (False, True)
    jobs = []
    for m in meds:
        for level in variants:
            if level == 'fitted':     # keep the medoid's angles, use a depth/sweep that fits this bowl and fill
                x = to_params(m, BOUNDS, True)
                x[1], x[2] = FITTED_DEPTH_SWEEP
            else:
                x = to_params(m, BOUNDS, level)
            for s in range(a.seeds):
                jobs.append(dict(x=x, scene_seed=s, seed=s, medoid=m['id'], level=level))
    rows = evaluate(jobs, a.workers)
    tag = '_fitted' if a.fitted else ''
    write_jsonl(out/f'gordon11{tag}_trials.jsonl', rows)
    table = []
    for m in meds:
        for level in variants:
            rs = [r for r in rows if r['job']['medoid'] == m['id'] and r['job']['level'] == level]
            table.append(dict(medoid=m['id'], variant=level if level == 'fitted' else ('levelled' if level else 'literal'),
                              flags=m['flags'],
                              raw={k: round(m[k], 4) for k in ('alpha_deg', 'insert_depth', 'sweep_len',
                                                               'pitch_timing', 'final_pitch_deg', 'roll_deg',
                                                               'lateral_frac')},
                              x=rs[0]['job']['x'], **stats(rs)))
    (out/f'gordon11{tag}.json').write_text(json.dumps(table, indent=1))
    with open(out/f'gordon11{tag}.csv', 'w') as f:
        f.write('medoid,variant,flags,alpha_deg,insert_cm,sweep_cm,pitch_timing,final_pitch_deg,grams_mean,'
                'grams_std,success_5g,n,aborts,abort_reasons\n')
        for t in table:
            x = t['x']
            f.write(f"{t['medoid']},{t['variant']},{'|'.join(t['flags'])},{x[0]:.1f},{x[1]*100:.2f},{x[2]*100:.2f},"
                    f"{x[3]:.2f},{x[4]:.1f},{t['grams_mean']:.2f},{t['grams_std']:.2f},{t['success_5g']},{t['n']},"
                    f"{t['aborts']},\"{t['abort_reasons']}\"\n")
    print((out/f'gordon11{tag}.csv').read_text())


def cmd_bo(a, out):
    from skopt import Optimizer
    opt = Optimizer(BOUNDS, base_estimator='GP', acq_func='EI', n_initial_points=a.n_initial, random_state=0)
    log = out/'bo_trials.jsonl'
    evals, n = [], 0
    pending = [HAND_SET]
    t0 = time.time()
    while n < a.evals:
        k = min(a.batch, a.evals-n)
        xs = pending[:k] + (opt.ask(n_points=k-len(pending[:k]), strategy='cl_min') if k > len(pending[:k]) else [])
        pending = pending[k:]
        jobs = [dict(x=list(map(float, x)), scene_seed=s, seed=1000*n+i*10+s, bo_eval=n+i)
                for i, x in enumerate(xs) for s in range(a.seeds)]
        rows = evaluate(jobs, a.workers)
        write_jsonl(log, rows)
        ys = []
        for i, x in enumerate(xs):
            rs = [r for r in rows if r['job']['bo_eval'] == n+i]
            y = float(np.mean([r['reward'] for r in rs]))
            ys.append(-y)
            evals.append(dict(eval=n+i, x=list(map(float, x)), reward=y, grams=float(np.mean([r['grams'] for r in rs])),
                              reasons=[r['reason'] for r in rs]))
        opt.tell([list(map(float, x)) for x in xs], ys)
        n += k
        best = max(evals, key=lambda e: e['reward'])
        print(f'[bo] {n}/{a.evals} evals, {time.time()-t0:.0f}s, batch rewards {np.round(-np.array(ys), 2).tolist()}, '
              f'best so far {best["reward"]:.2f} at {np.round(best["x"], 3).tolist()}', flush=True)
    # posterior mean over evaluated points
    model = opt.models[-1]
    X = np.array([e['x'] for e in evals])
    mu, sd = model.predict(opt.space.transform(X.tolist()), return_std=True)
    for e, m_, s_ in zip(evals, mu, sd):
        e['posterior_mean_reward'], e['posterior_std'] = float(-m_), float(s_)
    ranked = sorted(evals, key=lambda e: -e['posterior_mean_reward'])
    (out/'bo_evals.json').write_text(json.dumps(evals, indent=1))
    (out/'bo_top.json').write_text(json.dumps(ranked[:3], indent=1))
    print('[bo] top by posterior mean:', json.dumps(ranked[:3], indent=1))
    _plot_bo(evals, out)


def _plot_bo(evals, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    r = np.array([e['reward'] for e in evals])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(r, 'o', ms=4, color='#4c78a8', label='evaluation (mean of seeds)')
    ax[0].plot(np.maximum.accumulate(r), '-', color='#f58518', label='best so far')
    ax[0].set_xlabel('BO evaluation')
    ax[0].set_ylabel('reward (g lifted - 2 x g spilled)')
    ax[0].legend()
    X = np.array([e['x'] for e in evals])
    ax[1].scatter(X[:, 1]*100, X[:, 2]*100, c=r, cmap='viridis', s=30)
    ax[1].set_xlabel('insert depth (cm)')
    ax[1].set_ylabel('sweep length (cm)')
    ax[1].set_title('reward by depth / sweep')
    fig.tight_layout()
    fig.savefig(out/'bo_convergence.png', dpi=120)


def cmd_validate(a, out):
    top = json.loads((out/'bo_top.json').read_text())
    cands = [('handset', HAND_SET)] + [(f'bo_top{i+1}', t['x']) for i, t in enumerate(top)]
    jobs = []
    for name, x in cands:
        n = a.n_handset if name in ('handset', 'bo_top1') else a.n_other
        for k in range(n):
            jobs.append(dict(x=x, scene_seed=k % a.scene_seeds, seed=50000+k, cand=name))
    rows = evaluate(jobs, a.workers)
    write_jsonl(out/'validate_trials.jsonl', rows)
    res = {name: dict(x=x, **stats([r for r in rows if r['job']['cand'] == name])) for name, x in cands}
    (out/'validate.json').write_text(json.dumps(res, indent=1))
    # entry score vs grams
    ok = [r for r in rows if not r['aborted'] and r.get('entry_score') is not None]
    if len(ok) > 3:
        res['entry_score_vs_grams_pearson'] = float(np.corrcoef([r['entry_score'] for r in ok],
                                                                 [r['grams'] for r in ok])[0, 1])
        (out/'validate.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def cmd_sensitivity(a, out):
    x = json.loads((out/'bo_top.json').read_text())[0]['x'] if a.params is None else list(map(float, a.params.split(',')))
    jobs = []
    for fill_name, n_beans in (('full', None), ('low', a.low_fill)):
        for off_mm in (0, 5, 10, 15, 20):
            for k in range(a.trials):
                phi = 2*np.pi*k/a.trials                 # offset direction spread around the circle
                off = off_mm/1000*np.array([np.cos(phi), np.sin(phi)])
                jobs.append(dict(x=x, scene_seed=k % a.scene_seeds, seed=70000+k, n_beans=n_beans,
                                 entry_offset=off.tolist(), fill=fill_name, offset_mm=off_mm))
    rows = evaluate(jobs, a.workers)
    write_jsonl(out/'sensitivity_trials.jsonl', rows)
    with open(out/'sensitivity.csv', 'w') as f:
        f.write('fill,offset_mm,n,grams_mean,grams_std,success_5g,aborts,abort_reasons\n')
        for fill_name in ('full', 'low'):
            for off_mm in (0, 5, 10, 15, 20):
                st = stats([r for r in rows if r['job']['fill'] == fill_name and r['job']['offset_mm'] == off_mm])
                f.write(f"{fill_name},{off_mm},{st['n']},{st['grams_mean']:.2f},{st['grams_std']:.2f},{st['success_5g']},"
                        f"{st['aborts']},\"{st['abort_reasons']}\"\n")
    print((out/'sensitivity.csv').read_text())


def cmd_video(a, out):
    import mujoco
    from feeding.scoop.controller import ScoopParams, run_trial
    from feeding.scoop.scene import ScoopScene
    x = list(map(float, a.params.split(','))) if a.params else HAND_SET
    scene = ScoopScene(seed=a.scene_seed)
    r = mujoco.Renderer(scene.model, 480, 640)
    res = run_trial(scene, ScoopParams.from_vector(x), seed=a.scene_seed, renderer=r, video=out/f'{a.name}.mp4')
    log = res.pop('log', None)
    (out/f'{a.name}.json').write_text(json.dumps(res, indent=1, default=float))
    if log:
        (out/f'{a.name}_log.json').write_text(json.dumps(log, default=float))
    print(json.dumps(res, indent=1, default=float))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['gordon', 'bo', 'validate', 'sensitivity', 'video', 'presettle'])
    p.add_argument('--out', default=str(ROOT/'outputs/scoop_sim'/time.strftime('%Y-%m-%d')))
    p.add_argument('--workers', type=int, default=None)
    p.add_argument('--seeds', type=int, default=2)
    p.add_argument('--evals', type=int, default=60)
    p.add_argument('--batch', type=int, default=6)
    p.add_argument('--n-initial', type=int, default=10)
    p.add_argument('--n-handset', type=int, default=20)
    p.add_argument('--n-other', type=int, default=5)
    p.add_argument('--scene-seeds', type=int, default=5)
    p.add_argument('--trials', type=int, default=10)
    p.add_argument('--low-fill', type=int, default=300)
    p.add_argument('--params', default=None, help='comma-separated: alpha_deg,insert_m,sweep_m,pitch_timing,final_pitch_deg')
    p.add_argument('--scene-seed', type=int, default=0)
    p.add_argument('--name', default='scoop')
    p.add_argument('--fitted', action='store_true', help='gordon: medoid angles with FITTED_DEPTH_SWEEP')
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == 'presettle':
        presettle([(s, None) for s in range(a.scene_seeds)] + [(s, a.low_fill) for s in range(a.scene_seeds)], a.workers)
        return
    globals()[f'cmd_{a.cmd}'](a, out)


if __name__ == '__main__':
    main()
