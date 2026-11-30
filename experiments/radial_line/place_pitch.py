"""Where to put the bowl (and its wheel) so the bowl arm can tilt it with the WRIST FLEX, low side in a chosen
direction (src/feeding/rekep/wheel_pitch.py, a ReKep program solved with the unchanged solvers). Planning only, no
serial port: the arm model and the wheel geometry as located at 15:57 today (outputs/radial_line/wheel_arm_1557.json),
moved rigidly on the table to each candidate spot.

    python experiments/radial_line/place_pitch.py --name g1 --az 90 [--workers 10]

Grid: bowl centre (spoon-arm frame) x in --xs, y in --ys; wheel at the two rim points a quarter turn from the target
low side, plus --wheel-off deg either way. Each job: side grasp (wheel_side) + pitch tilt up to --pool, down to --scoop.
Results: outputs/radial_line/<name>.jsonl and .txt (ends with DONE)."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src')]
OUT = ROOT/'outputs/radial_line'


def job(j):
    from feeding import bowl_arm as BA
    from feeding.rekep import wheel_pitch as WP, wheel_side as WS
    from feeding.rekep.utils import get_config
    t0 = time.time()
    g0 = WP.load_g0(j['wheel_json'], j['model_up_mm'])
    g = WP.placed(g0, j['bowl'], j['wheel'])
    d = WP.target_dir(j['bowl'], j['az'])
    jm = BA.JointMap(offsets_deg=np.array(json.loads((BA.CALIBRATION_DIR/'realsense_bowlarm.json').read_text())['bowl_arm_joint_offsets_deg']))
    A = WS.make_arm(g, jm, .01, 60., 5., -.007, obstacles=False)
    cfg = get_config()
    cfg['subgoal_solver'] = dict(cfg['subgoal_solver'], grasp_axis_tolerance=max(cfg['subgoal_solver']['grasp_axis_tolerance'], float(np.sin(np.deg2rad(25.)))))
    log = []
    try:
        c = WP.plan(g, A, np.deg2rad(j['q0']), d, j['pool'], j['scoop'], 5., .005, .065, cfg,
                    side_opts=dict(approach_tol_deg=25., close_tol_deg=25.), signs=(1,), verbose=log.append)
        st = c['steps']
        r = dict(j, ok=c['ok_all'], grasp_ok=bool(c['ok']), tilt_ok=bool(c['tilt_ok']), reached=c['reached'],
                 wrist_share=round(c['wrist_share'], 2), dq=np.round(c['joint_change_deg'], 1).tolist(),
                 grasp_pitch=round(c['pitch_deg'], 1), grasp_margin=round(float(c['margin_deg'].min()), 1),
                 wheel_from_base_m=round(float(np.linalg.norm((g.cen - (g.cen @ g.up)*g.up)[:2])), 3),
                 top=None if not st else dict(st[-1]['state'] if not st[-1]['ok'] else max([s for s in st if s['ok']], key=lambda s: s['theta'])['state']),
                 min_margin=round(min(float(s['margin_deg'].min()) for s in st), 1) if st else None,
                 q_grasp=np.degrees(c['q_grasp']).round(1).tolist(),
                 q_top=np.degrees(max([s for s in st if s['ok']], key=lambda s: s['theta'])['q']).round(1).tolist() if any(s['ok'] for s in st) else None,
                 log=log[-4:])
    except Exception as e:
        r = dict(j, ok=False, why=f'{type(e).__name__}: {e}', log=log[-4:])
    r['t'] = round(time.time() - t0, 1)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--az', type=float, default=90., help='target low side, deg from the radial line (0 far, + left seen from the spoon arm)')
    ap.add_argument('--xs', default='0.34,0.38,0.42')
    ap.add_argument('--ys', default='-0.08,-0.04,0.0,0.04')
    ap.add_argument('--wheel-off', default='0,-30,30', help='wheel bearing offsets from the quarter-turn spots (deg)')
    ap.add_argument('--pool', type=float, default=45.)
    ap.add_argument('--scoop', type=float, default=15.)
    ap.add_argument('--model-up-mm', type=float, default=26.)
    ap.add_argument('--wheel-json', default=str(OUT/'wheel_arm_1557.json'))
    ap.add_argument('--q0', default='31.6,-20.0,14.8,-1.4,-20.4', help='start joints (model deg): the 13:56 run start')
    ap.add_argument('--workers', type=int, default=10)
    a = ap.parse_args()
    import multiprocessing as mp
    fl = lambda s: [float(v) for v in s.split(',')]
    jobs = [dict(bowl=[x, y], wheel=(a.az + side + off + 180) % 360 - 180, az=a.az, pool=a.pool, scoop=a.scoop,
                 model_up_mm=a.model_up_mm, wheel_json=a.wheel_json, q0=fl(a.q0))
            for x in fl(a.xs) for y in fl(a.ys) for side in (90., -90.) for off in fl(a.wheel_off)]
    OUT.mkdir(parents=True, exist_ok=True)
    t0, res = time.time(), []
    with open(OUT/f'{a.name}.jsonl', 'a') as log, mp.get_context('spawn').Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(job, jobs, chunksize=1)):
            log.write(json.dumps(r) + '\n'); log.flush(); res.append(r)
            (OUT/f'{a.name}.txt').write_text(f'{i + 1}/{len(jobs)} jobs, {time.time() - t0:.0f} s\n')
    lines = [f'target low side {a.az:+.0f} deg from radial; pool {a.pool:.0f} -> scoop {a.scoop:.0f}',
             f"{'bowl x,y':>14} {'wheel':>6}  grasp tilt reached  wrist-flex share  grasp pitch  min margin   dq (pan,lift,elbow,flex,roll)"]
    for r in sorted(res, key=lambda r: (not r['ok'], -r.get('reached', 0), -r.get('wrist_share', 0))):
        lines.append(f"{r['bowl'][0]:>6.2f},{r['bowl'][1]:>+6.2f} {r['wheel']:>+6.0f}   {'ok' if r.get('grasp_ok') else 'x ':>3}  {'ok' if r.get('tilt_ok') else 'x ':>3} {r.get('reached', 0):>5.0f}"
                     f"  {r.get('wrist_share', 0):>8.2f}  {r.get('grasp_pitch', float('nan')):>+9.1f}  {r.get('min_margin') if r.get('min_margin') is not None else float('nan'):>9}   {r.get('dq')} {r.get('why', '')}")
    (OUT/f'{a.name}.txt').write_text('\n'.join(lines) + f'\n{len(jobs)} jobs, {time.time() - t0:.0f} s\nDONE\n')
    print((OUT/f'{a.name}.txt').read_text())


if __name__ == '__main__':
    main()
