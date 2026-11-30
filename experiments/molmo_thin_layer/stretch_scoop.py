"""Stretch: real sim scoops on the thin-layer scenes at chosen entry points (run on Macchiato, MUJOCO_GL=egl).

run_trial already accepts entry_override (scoop_real.py --sim uses it), so no planner changes. For a target
xy the drag starts half a sweep before it, along the radial-from-base drag direction, so the dish sweeps
through the target. Also runs the unmodified planner (select_entry on the sim depth map).

  python stretch_scoop.py SCENES_DIR TARGETS.json OUT.json [WORKERS]
TARGETS.json: {"scene00": {"bowl centre": [x, y], "molmo P2": [x, y], ...}, ...}
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_scenes import make_cfg  # noqa: E402
from feeding.scoop.controller import Planner, ScoopParams, run_trial  # noqa: E402
from feeding.scoop.perception import Entry  # noqa: E402
from feeding.scoop.scene import ScoopScene  # noqa: E402

PARAMS = [50.162, 0.027, 0.054, 0.693, 64.311]     # scoop_real.json preset kidney_beans_sim


def job(args):
    root, name, method, xy = args
    s = np.load(Path(root)/name/'scene.npz')
    cfg = make_cfg()
    cfg['scoop']['active_radius'] = .04
    scene = ScoopScene(cfg, seed=int(s['seed']), n_beans=int(s['n']), cache_dir=Path(root)/'_cache')
    scene.data.qpos[:] = s['qpos']
    scene.initial_qpos = s['qpos'].copy()
    P = ScoopParams.from_vector(PARAMS)
    entry = None
    if xy is not None:
        q = np.asarray(xy, float)
        u = q/np.linalg.norm(q)
        p = q - P.sweep_len/2*u
        rho = np.hypot(*(p-scene.bowl.center[:2]))
        entry = Entry(p, u, float(scene.bowl.z_inner(min(rho, scene.bowl.rim_radius)) + .007), 0., 1)
        # thin layer: the preset's 27 mm insert is below the floor. Use the deepest insert whose straight
        # insertion clears the bowl (the planner's own check), as select_entry would.
        ok = Planner(scene).insertion_feasible
        for depth in (.006, .004, .002, 0., -.002, -.004, -.008):
            P.insert_depth = depth
            if ok(P)(entry):
                break
        else:
            return dict(scene=name, method=method, grams=0., aborted=True, reason='no_feasible_insertion', entry_p=p.tolist())
    try:
        o = run_trial(scene, P, seed=0, entry_override=entry)
    except Exception as e:
        o = dict(grams=0., aborted=True, reason=f'exception {e!r}')
    return dict(scene=name, method=method, grams=float(o['grams']), aborted=bool(o.get('aborted')),
                reason=o.get('reason', ''), entry_p=o.get('entry_p'),
                insert_depth=P.insert_depth)


def main():
    root, targets, out = sys.argv[1], json.loads(Path(sys.argv[2]).read_text()), sys.argv[3]
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    jobs = [(root, n, m, xy) for n, t in targets.items() for m, xy in t.items()]
    jobs += [(root, n, 'planner (select_entry)', None) for n in targets]
    with ProcessPoolExecutor(workers) as ex:
        res = []
        for r in ex.map(job, jobs):
            print(r, flush=True)
            res.append(r)
    Path(out).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
