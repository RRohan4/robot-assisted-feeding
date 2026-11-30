"""Planning-only feasibility map of the REAL harness on a tilted bowl (real spoon / claw / camera geometry from
config/scoop_real.json, real bowl profile, bowl at the current spot): which tilt angle x low-side direction plans, for
the plain stiff scoop (side_base, margins 5/15/20 mm, a synthetic 15 mm pooled layer) and the V10 scrape (claw margin
10 mm as in the sim recipe, and 15 mm). Sim/planning only; run on Macchiato from ~/feeding_tilt:
  PYTHONPATH=src ~/feeding/.venv/bin/python -u experiments/tilt_port/feasibility.py
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from feeding.scoop import tilt  # noqa: E402
from feeding.scoop.controller import ScoopParams  # noqa: E402
from feeding.scoop.scene import ScoopScene, load_config  # noqa: E402
from feeding.scoop.solver import SpoonIK  # noqa: E402

RC = json.loads((ROOT/'config/scoop_real.json').read_text())
XY, TZ = np.array([.32, -.085]), -.012
THETAS = [15., 25., 35., 45.]
RELS = [0., 45., 90., 135., 180., -135., -90., -45.]
MODES = {'plain': ({}, ScoopParams.from_vector(RC['presets']['side_base'])),
         'v10_m10': (RC['presets']['tilt_v10'], None),
         'v10_m15': (dict(RC['presets']['tilt_v10'], tilt=dict(RC['presets']['tilt_v10']['tilt'], margin=.015)), None)}
_G = {}


def geo():
    if 'g' not in _G:
        cfg = load_config()
        cfg['bowl_profile'] = RC['bowl_profile']
        cfg['spoon'].update(RC['spoon'])
        cfg['scoop'].update(RC['scoop_overrides'])
        cfg['bowl_center_xy'], cfg['table_top_z'] = XY.tolist(), TZ
        cfg['beans']['settle_seconds'] = .01
        _G['g'] = ScoopScene(cfg, seed=0, n_beans=1, cache_dir=ROOT/'experiments/tilt_port/cache')
        _G['outer'] = tilt.load_outer(json.loads((ROOT/RC['bowl_profile']).read_text()))
    return _G['g'], _G['outer']


def job(a):
    mode, th, rel = a
    g, outer = geo()
    tb = tilt.TiltedBowl.resting(g.bowl, outer, th, tilt.abs_azimuth(rel, XY), XY, TZ)
    pre, P = MODES[mode]
    P = P or ScoopParams.from_vector(pre['params'])
    dmap = tilt.synthetic_pool_map(tb, .015) if mode == 'plain' else None
    entry, Pu, plan, pl, lines = tilt.plan_tilted(tb, g, SpoonIK(g.spoon, 0.), P, pre, g.cfg, dmap,
                                                  [.025, .022, .019, .016, .013, .01, .007, .005], diagnose=False)
    r = dict(mode=mode, theta=th, rel=rel, ok=plan is not None, lines=lines,
             low_rim_mm=(tb.rim_min - TZ)*1e3, high_rim_mm=(tb.rim_max - TZ)*1e3)
    if plan is not None:
        i = plan[3]
        r.update(frac_press=i.get('frac_press'), pull=i.get('pull'), lift_out=i.get('lift_out'),
                 insert=Pu.insert_depth, sweep=Pu.sweep_len)
    return r


if __name__ == '__main__':
    jobs = [(m, th, rel) for m in MODES for th in THETAS for rel in RELS]
    with Pool(6) as p:
        rows = p.map(job, jobs, chunksize=1)
    out = ROOT/'experiments/tilt_port/feasibility.json'
    out.write_text(json.dumps(rows, indent=1, default=float))
    for m in MODES:
        print(f'\n{m}: rows = tilt, columns = low side rel az (0 far, 180 toward the spoon arm, +90 left); '
              'P = plannable (press % for V10, insert/sweep mm for plain), . = not')
        print('      ' + ''.join(f'{r:>9.0f}' for r in RELS))
        for th in THETAS:
            cells = []
            for rel in RELS:
                r = next(x for x in rows if (x['mode'], x['theta'], x['rel']) == (m, th, rel))
                if not r['ok']:
                    cells.append('.')
                elif m == 'plain':
                    cells.append(f"P{r['insert']*1e3:.0f}/{r['sweep']*1e3:.0f}")
                else:
                    cells.append(f"P{r['frac_press']*100:.0f}{'u' if r['pull'] else 's'}")
            print(f'{th:5.0f} ' + ''.join(f'{c:>9s}' for c in cells))
    for r in rows:
        if not r['ok']:
            print(r['mode'], r['theta'], r['rel'], '|', r['lines'][0][-150:])
