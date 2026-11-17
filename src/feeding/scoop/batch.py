"""Parallel trial evaluation: one process per job, scenes cached per process (one per bean seed / fill)."""
import os
from concurrent.futures import ProcessPoolExecutor

_scenes, _ik = {}, None


def _scene(scene_seed, n_beans, override=None):
    """override: config changes for this setup, e.g. {"bowl_center_xy": [.4, 0], "bowl_platform": .05}
    (dict values are merged one level deep, e.g. {"scoop": {"hold": 1.0}})."""
    import json
    from .scene import ScoopScene, load_config
    key = (scene_seed, n_beans, json.dumps(override, sort_keys=True) if override else None)
    if key not in _scenes:
        cfg = load_config()
        for k, v in (override or {}).items():
            if isinstance(v, dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
        _scenes[key] = ScoopScene(cfg, seed=scene_seed, n_beans=n_beans)
    return _scenes[key]


def _run(job):
    import numpy as np
    from .controller import ScoopParams, run_trial
    from .solver import SpoonIK
    global _ik
    scene = _scene(job.get('scene_seed', 0), job.get('n_beans'), job.get('override'))
    if _ik is None:
        _ik = SpoonIK(scene.spoon, scene.cfg['closed_jaw'])
    if 'active_radius' in job:                   # per-job override (0 = simulate every bean)
        scene.cfg['scoop']['active_radius'] = job['active_radius']
    try:
        out = run_trial(scene, ScoopParams.from_vector(job['x']), seed=job.get('seed', 0), ik=_ik,
                        entry_offset=np.asarray(job.get('entry_offset', (0., 0.))))
    except Exception as e:                       # a crashed trial counts as an abort, with the reason kept
        out = dict(params=dict(zip(('alpha_deg', 'insert_depth', 'sweep_len', 'pitch_timing', 'final_pitch_deg'),
                                   job['x'])), aborted=True, reason=f'exception: {e!r}', reward=0., grams=0., spill_g=0.)
    out.pop('log', None)
    out['job'] = {k: v for k, v in job.items()}
    return out


def evaluate(jobs, workers=None):
    workers = workers or min(len(jobs), os.cpu_count())
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_run, jobs))


def presettle(keys, workers=None):
    """Settle and cache bean states for (scene_seed, n_beans) keys in parallel."""
    with ProcessPoolExecutor(workers or len(keys)) as ex:
        list(ex.map(_presettle_one, keys))


def _presettle_one(key):
    _scene(*key)
    return key[:2]
