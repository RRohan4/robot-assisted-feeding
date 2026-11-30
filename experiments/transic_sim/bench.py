"""Throughput check: plan time per edit, GPU batch time vs worlds per level.  python bench.py"""
import sys, time, json
import numpy as np
import transic as T

T.OUT.mkdir(exist_ok=True)
for lev, sizes in (('thin', [64, 320]), ('medium', [160]), ('full', [80, 128])):
    S = T.load_scenes(lev)
    tz = T.geo()['G'].cfg['table_top_z']
    v, ok = T.base_job(dict(bowl=T.BOWL.tolist(), surf=float(S['surf'][0]), tip=[0, 0]))
    job = dict(bowl=T.BOWL.tolist(), surf=float(S['surf'][0]), tip=[0, 0])
    rng = np.random.default_rng(0)
    t = time.time(); plans = []
    for k in range(12):
        d = rng.uniform(-1, 1, 8); d[7] = rng.uniform(0, 1)
        plans.append(T.plan_abs(dict(job, v=T.apply_edit(v, d).tolist())))
    feas = [p for p in plans if p is not None]
    print(f'{lev}: base planned {ok}; 12 random edits planned in {(time.time()-t)/12:.2f} s each, feasible {len(feas)}', flush=True)
    if not feas:
        continue
    for nw in sizes:
        t = time.time()
        r = T.run_gpu(lev, [feas[k % len(feas)] for k in range(nw)], [S['piles'][k % len(S['piles'])] for k in range(nw)], tag='bench')
        dt = time.time() - t
        print(f'{lev}: {nw} worlds in {dt:.0f} s -> {nw/dt*3600:.0f} trials/h; grams mean {np.mean(r["grams"]) if r else None}', flush=True)
