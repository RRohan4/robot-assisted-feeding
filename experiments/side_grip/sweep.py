"""Where must the bowl sit for the SIDE grip + rise in place (wheel_side)? Planning only, synthetic placements: the
live wheel JSON with the bowl moved (dr m away from the bowl-arm base, dl m sideways) and turned (az deg: the wheel's
direction from the bowl centre vs the direction bowl -> arm base, place_guide's facing). Per placement the real
planner: grasp (both closing signs) + hover + level approach + tilt chain to --theta in 5 deg steps.
  python sweep.py --out outputs/side_grip/sweep.jsonl [--workers 6]"""
import argparse, contextlib, io, itertools, json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
ROOT = Path.home()/'feeding'
sys.path[:0] = [str(ROOT/'src')]

ap = argparse.ArgumentParser()
ap.add_argument('--src', default='/tmp/wheel_arm.json'); ap.add_argument('--out', default=str(ROOT/'outputs/side_grip/sweep.jsonl'))
ap.add_argument('--theta', type=float, default=60.); ap.add_argument('--workers', type=int, default=6)
ap.add_argument('--az', type=float, nargs='*', default=list(range(55, 91, 5)))
ap.add_argument('--dr', type=float, nargs='*', default=[0., .02, .04, .06, .08, .10, .12, .14])
ap.add_argument('--dl', type=float, nargs='*', default=[-.04, 0., .04])
ap.add_argument('--raise-mm', type=float, default=5.); ap.add_argument('--margin', type=float, default=5.)
ap.add_argument('--tip-past-mm', type=float, default=10.); ap.add_argument('--level-tol', type=float, default=15.); ap.add_argument('--approach-tol', type=float, default=18.)
ap.add_argument('--q0', type=float, nargs=5, default=[31.6, -20.0, 14.8, -1.4, -20.4])
a = ap.parse_args()


def synth(W, az, dr, dl):
    n = np.array(W['table_normal']); hor = lambda v: v - (v @ n)*n
    b = np.array(W['bowl_tri']); c = np.array(W['centre_fit'])
    rad = hor(b); rad /= np.linalg.norm(rad)
    b2 = b + dr*rad + dl*np.cross(n, rad)
    u = hor(c - b); u /= np.linalg.norm(u)
    to_arm = hor(-b2); to_arm /= np.linalg.norm(to_arm)
    want = Rotation.from_rotvec(n*np.deg2rad(az)).as_matrix() @ to_arm
    R = Rotation.from_rotvec(n*np.arctan2(np.cross(u, want) @ n, u @ want)).as_matrix()
    W2 = dict(W, bowl_tri=b2.tolist())
    for k in ('centre_tri', 'centre_fit', 'top_tri', 'top'):
        W2[k] = (R @ (np.array(W[k]) - b) + b2).tolist()
    for k in ('axle_fit', 'axle'):
        W2[k] = (R @ np.array(W[k])).tolist()
    return W2


def run(job):
    az, dr, dl = job
    from feeding import bowl_arm as BA
    from feeding.rekep import wheel_side as WS, wheel_tilt as WT
    t0 = time.time()
    W = synth(json.loads(Path(a.src).read_text()), az, dr, dl)
    g = WT.wheel_geometry(W, (0, 0, 0))
    jm = BA.JointMap(offsets_deg=np.array(json.loads((BA.CALIBRATION_DIR/'realsense_bowlarm.json').read_text())['bowl_arm_joint_offsets_deg']))
    A = WS.make_arm(g, jm, a.tip_past_mm/1e3, joint_margin_deg=a.margin)
    q0 = np.deg2rad(a.q0)
    row = dict(az=az, dr=dr, dl=dl, facing=WT.facing_deg(g), dist=float(np.linalg.norm(g.cen[:2])), wheel=W)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            c = WS.plan(g, A, q0, a.theta, a.raise_mm/1e3, opts=dict(level_tol_deg=a.level_tol, approach_tol_deg=a.approach_tol))
        st = c.get('steps', [])
        row.update(ok=bool(c['ok']), grasp_ok=bool(c['grasp']['success']), sign=c['sign'], inner=c['inner_jaw'],
                   pos_err_mm=c['pos_err']*1e3, raise_mm=c['raise_']*1e3, approach_off=c['approach_off_deg'], pitch=c['pitch_deg'], axle_err=c['axle_err_deg'],
                   grasp_clear_mm=c['grasp']['min_clearance']*1e3, approach_clear_mm=c['approach_clearance']*1e3,
                   hover_ok=bool(c['hover']['success']), reached=c['reached'],
                   margin=float(min([c['margin_deg'].min(), c['margin_in_deg'].min()] + [s['margin_deg'].min() for s in st])),
                   roll=max([s['worst']['roll'] for s in st] or [0]), swing=max([s['worst']['swing'] for s in st] or [0]),
                   q_grasp=np.degrees(c['q_grasp']).round(1).tolist(), q_hover=np.degrees(c['q_hover']).round(1).tolist())
    except Exception as e:
        row.update(ok=False, error=repr(e))
    row['seconds'] = round(time.time() - t0, 1)
    return row


if __name__ == '__main__':
    jobs = list(itertools.product(a.az, a.dr, a.dl))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with Pool(a.workers) as pool, open(a.out, 'w') as f:
        for i, row in enumerate(pool.imap_unordered(run, jobs)):
            f.write(json.dumps(row) + '\n'); f.flush()
            print(f'{i + 1}/{len(jobs)} az {row["az"]:.0f} dr {row["dr"]*100:+.0f} dl {row["dl"]*100:+.0f}: '
                  f'{"OK" if row.get("ok") else "--"} reached {row.get("reached", 0):.0f} pos {row.get("pos_err_mm", -1):.1f} mm '
                  f'pitch {row.get("pitch", 0):+.1f} axle {row.get("axle_err", 0):.1f} margin {row.get("margin", 0):.1f} {row.get("error", "")}', flush=True)
    Path(a.out + '.done').write_text(time.strftime('%H:%M:%S'))
