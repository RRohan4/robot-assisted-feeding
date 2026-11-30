"""Where should the bowl go? For each bowl centre on a grid (spoon frame, m), wheel on the rim facing the bowl-arm base:
  1. bowl arm: grip_arm.py plan (axle grasp, hover, tilt arc) -> grasp OK? tilt-arc OK? joint margin
  2. spoon arm: scoop_real.py --sim with that tilt and the bowl arm's tilted pose -> does the scoop plan + keep-out pass?
  python search_spot.py [--xs .34,.38,.42] [--ys -.08,-.04,0,.04] [--tilt 10] [--wheel-h .06]
Writes outputs/spot_search/results.json and prints a table."""
import argparse, json, subprocess, sys, re
from pathlib import Path
import numpy as np
ROOT = Path(__import__('os').environ.get('FEEDING_ROOT', Path.home()/'feeding')); sys.path[:0] = [str(ROOT/'src')]
from feeding import bowl_arm as BA

ap = argparse.ArgumentParser()
ap.add_argument('--xs', default='.34,.38,.42'); ap.add_argument('--ys', default='-.08,-.04,0,.04')
ap.add_argument('--tilt', type=float, default=10.); ap.add_argument('--wheel-h', type=float, default=.06)
ap.add_argument('--bowl-r', type=float, default=.104); ap.add_argument('--no-scoop', action='store_true')
a = ap.parse_args()
OUT = ROOT/'outputs/spot_search'; OUT.mkdir(parents=True, exist_ok=True)
base = json.loads((BA.CALIBRATION_DIR/'bowl_arm_base.json').read_text()); T = np.array(base['T_spoonbase_bowlbase'])
tp = json.loads((BA.CALIBRATION_DIR/'table_plane.json').read_text()); n_s, d_s = np.array(tp['normal']), tp['offset']
R = T[:3, :3]
on_table = lambda xy: np.r_[xy, -(d_s + n_s[0]*xy[0] + n_s[1]*xy[1])/n_s[2]]
hor = lambda v: v - (v @ n_s)*n_s
rows = []
for x in map(float, a.xs.split(',')):
    for y in map(float, a.ys.split(',')):
        c = on_table([x, y])
        u = hor(T[:3, 3] - c); u /= np.linalg.norm(u)                  # bowl centre -> bowl-arm base: wheel side
        w = c + a.bowl_r*u + a.wheel_h*n_s
        to_arm = lambda P: BA.to_arm(T, np.atleast_2d(P))[0]
        n_a = R.T @ n_s; c_a, w_a = to_arm(c), to_arm(w)
        W = dict(frame='bowl arm base (synthetic, search_spot)', table_normal=n_a.tolist(), table_offset=float(-n_a @ to_arm(c)),
                 centre_tri=w_a.tolist(), centre_fit=w_a.tolist(), top_tri=(w_a + .024*n_a).tolist(), axle_fit=(R.T @ u).tolist(),
                 bowl_tri=(c_a + .06*n_a).tolist())
        wj = OUT/f'wheel_{x:+.2f}_{y:+.2f}.json'; wj.write_text(json.dumps(W))
        pj = OUT/f'plan_{x:+.2f}_{y:+.2f}.json'
        r = subprocess.run([str(ROOT/'.venv/bin/python'), str(ROOT/'scripts/scratch_wheel/grip_arm.py'), 'plan', '--wheel-json', str(wj),
                            '--rs-scale', '1', '--arc-rot-weight', '.3', '--arc-max-rot', '20', '--dump-plan', str(pj)],
                           capture_output=True, text=True, timeout=600)
        g = json.loads(pj.read_text()) if pj.exists() else dict(ok=False)
        row = dict(bowl_xy=[x, y], wheel_xy=np.round(w[:2], 3).tolist(), grip_ok=g.get('ok', False), arc_ok=g.get('arc_ok', False),
                   margin_deg=g.get('margin_deg'), arc_rot_err_deg=g.get('arc_rot_err_deg'))
        if not g.get('ok'):
            row['grip_log'] = [l for l in r.stdout.splitlines() if '[plan]' in l][-4:] or r.stderr[-400:]
        if not a.no_scoop and g.get('ok'):
            pose = OUT/f'pose_{x:+.2f}_{y:+.2f}.json'; pose.write_text(json.dumps(dict(T=T.tolist(), q=g['q_tilted'])))
            low = hor(c - w); low_abs = np.degrees(np.arctan2(low[1], low[0])); rad_abs = np.degrees(np.arctan2(c[1], c[0]))
            rel = (low_abs - rad_abs + 180) % 360 - 180
            cmd = [str(ROOT/'.venv/bin/python'), str(ROOT/'scripts/scoop_real.py'), '--sim', '--bowl-xy', f'{x},{y}', '--no-rim-fit',
                   '--bowl-tilt-deg', str(a.tilt), '--bowl-tilt-az', f'{rel:.1f}', '--bowl-arm-pose', str(pose),
                   '--params', '39.3,0.025,0.03,0.21,41.8', '--lift-backoff', '0.08', '--scoops', '1', '--yes', '--no-dump']
            import os
            r2 = subprocess.run(cmd, capture_output=True, text=True, timeout=900, cwd=str(ROOT), env=dict(os.environ, MUJOCO_GL='egl'))
            log = [l for l in (r2.stdout + r2.stderr).splitlines() if not l.startswith('WARNING')]
            (OUT/f'scoop_{x:+.2f}_{y:+.2f}.log').write_text('\n'.join(log))
            row.update(tilt_az_rel=round(rel, 1), scoop_rc=r2.returncode,
                       scoop_tail=[l for l in log if re.search(r'refus|REFUS|keep-out|keepout|yield|scooped|beans|fail|FAIL|plan', l)][-6:])
        rows.append(row)
        print(json.dumps(row), flush=True)
(OUT/'results.json').write_text(json.dumps(rows, indent=1))
