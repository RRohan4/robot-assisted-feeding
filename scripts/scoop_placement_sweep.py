#!/usr/bin/env python3
"""Where to put the bowl, and which spoon neck to print: a geometry + torque sweep (no bean physics).

For each setup (bowl distance from the base, platform height under the bowl, spoon neck bend and length, bean
fill level) it plans the full scoop over a grid of scoop parameters on a flat bean surface at the fill height:
entry search along the radial line -> clearance (spoon and claw vs bowl) -> IK for every waypoint. Reports
  feasible   share of the parameter grid with a valid entry and a full IK solution
  torque     worst static gravity torque on shoulder_lift / elbow along the feasible paths, as a fraction of
             the STS3215 limit in the sim model (2.94 N m); above ~0.8 the arm sags noticeably
Synthetic: flat bean surface, no beans in the spoon (add ~15 g when full), no dynamics.
"""
import argparse
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from feeding.scoop.controller import Planner, ScoopParams, plan_and_solve  # noqa: E402
from feeding.scoop.perception import Entry  # noqa: E402
from feeding.scoop.scene import ScoopScene, load_config  # noqa: E402
from feeding.scoop.solver import SpoonIK  # noqa: E402

GRID = list(itertools.product((30, 40, 50, 60), (.01, .015, .02), (.03, .045, .06), (.05, .5), (45, 60, 75)))


def run(setup):
    bx, plat, bend, neck, layer = setup
    cfg = load_config()
    cfg['bowl_center_xy'] = [bx, 0.]
    cfg['bowl_platform'] = plat
    cfg['spoon']['mount_pitch_deg'] = bend
    cfg['spoon']['neck'] = neck
    cfg['beans']['settle_seconds'] = .01
    sc = ScoopScene(cfg, seed=0, n_beans=1, cache_dir=ROOT/'outputs/scoop_sim/placement_cache')
    pl, ik = Planner(sc), SpoonIK(sc.spoon)
    c, zb = sc.bowl.center, float(sc.bowl.z_inner(0))
    surf = zb + layer
    u = np.array([1., 0.])
    m, d = sc.model, sc.data
    limit = m.actuator_forcerange[sc.act[1], 1]
    ok, torques, reasons = 0, [], {}
    for al, ins, sw, pt, fp in GRID:
        P = ScoopParams(al, ins, sw, pt, fp)
        if layer - ins < .006:            # insert would reach the bottom
            reasons['too_deep'] = reasons.get('too_deep', 0)+1
            continue
        e = None
        for off in np.arange(-.06, .06, .005):
            cand = Entry(c[:2] + [off, 0], u, surf, 0, 0)
            if sc.bowl.wall_radius(surf-ins) - (off+sw) < .01:
                break
            if pl.insert_length(cand, P) is not None:
                e = cand
                break
        if e is None:
            reasons['no_entry'] = reasons.get('no_entry', 0)+1
            continue
        wps, phases, _, _, Q, good, _, _ = plan_and_solve(pl, ik, e, P)
        if not good:
            reasons[f'ik_{phases[len(Q)-1]}'] = reasons.get(f'ik_{phases[len(Q)-1]}', 0)+1
            continue
        ok += 1
        worst = 0.
        for q in Q[::3]:
            sc.set_arm(q)
            worst = max(worst, np.abs(d.qfrc_bias[sc.arm_dofadr[1:3]]).max()/limit)
        torques.append(worst)
    return dict(bowl_x=bx, platform=plat, bend=bend, neck=neck, layer=layer, feasible=ok/len(GRID), n=len(GRID),
                torque_median=float(np.median(torques)) if torques else None,
                torque_ok_share=float(np.mean(np.array(torques) < .8)) if torques else 0., reasons=reasons)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default=str(ROOT/'outputs/scoop_sim/2026-11-10/placement_sweep.json'))
    p.add_argument('--workers', type=int, default=None)
    p.add_argument('--layers', default='0.026,0.045', help='bean surface above the bowl bottom (m), per fill')
    a = p.parse_args()
    layers = [float(v) for v in a.layers.split(',')]
    setups = list(itertools.product((.28, .31, .34, .37, .40), (0., .05, .10), (20, 35), (.05,), layers))
    setups += list(itertools.product((.31, .34, .37), (0., .05, .10), (20, 35), (.03, .08), layers))
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(run, setups))
    Path(a.out).write_text(json.dumps(res, indent=1))
    res.sort(key=lambda r: -(r['feasible']*r['torque_ok_share']))
    print('bowl_x platform bend neck layer | feasible  torque_med  torque<0.8 | top failure reasons')
    for r in res[:25]:
        top = sorted(r['reasons'].items(), key=lambda kv: -kv[1])[:3]
        tm = f"{r['torque_median']:.2f}" if r['torque_median'] is not None else '  - '
        print(f"{r['bowl_x']:.2f}  {r['platform']:.2f}  {r['bend']:3d}  {r['neck']:.2f} {r['layer']:.3f} | "
              f"{r['feasible']:6.1%}    {tm}      {r['torque_ok_share']:5.0%}    | {top}")


if __name__ == '__main__':
    main()
