"""Spoon trajectory of a real few-bean run, from its logged joints (trace_log.json, ~30 Hz, cmd + measured).

FK is the same SpoonIK the run used (config/scoop_real.json spoon + tip correction). The spoon jaw angle is not logged,
so it is recovered by matching the logged keyframe tips (FK of measured joints at those moments); the residual is
printed so you can see the reconstruction is the run's own. Writes into <run>/:
    traj.json  t, tip_cmd, tip_meas, spoon axis/normal, pitch (deg below horizontal), roll, phase tags
    traj.png   top view + side view along the drag + tip height/pitch vs time, phases coloured, bowl rim drawn

    PYTHONPATH=src python experiments/few_beans/run_traj.py outputs/few_beans/real/<date>/<time>"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from feeding.scoop.scene import load_config  # noqa: E402
from feeding.scoop.solver import SpoonIK  # noqa: E402
from feeding.scoop.scene import Spoon  # noqa: E402

run = Path(sys.argv[1]).resolve()
r = json.loads((run/'run.json').read_text()); log = json.loads((run/'trace_log.json').read_text())
rc = json.loads((ROOT/'config/scoop_real.json').read_text())
cfg = load_config(); cfg['spoon'].update(rc['spoon'])
if rc.get('fingertip_to_dish_center'):
    cfg['spoon']['neck'] = rc['fingertip_to_dish_center'] - cfg['spoon']['length']/2
spoon = Spoon(cfg['spoon'])
ik = SpoonIK(spoon); tc = rc.get('tip_correction', {}); ik.correction = (tc.get('radial', 0.), tc.get('down', 0.))
lo, hi = ik.k.joint_limits_rad[-1]

T = np.array([e['t'] for e in log]); Qc = np.array([e['cmd'] for e in log]); Qm = np.array([e['meas'] for e in log])
kf = r['keyframes']
# keyframe t is relative to the trace's t0; trace_log t is too (same clock, sim.t0) -> nearest log sample
kq = [Qm[np.argmin(abs(T - k['t']))] for k in kf]; ktip = np.array([k['tip'] for k in kf])


def kf_err(jaw):
    ik.jaw = jaw
    return np.array([np.linalg.norm(ik.fk(q)[0] - p) for q, p in zip(kq, ktip)])


jaws = np.linspace(lo, hi, 121); errs = [np.median(kf_err(j)) for j in jaws]; jaw = float(jaws[int(np.argmin(errs))])
e = kf_err(jaw)
print(f'jaw {jaw:.3f} rad: keyframe tip error median {np.median(e)*1000:.1f} mm, max {e.max()*1000:.1f} mm '
      f'(keyframe t vs nearest log sample: max {max(abs(T[np.argmin(abs(T - k["t"]))] - k["t"]) for k in kf):.2f} s)')


def fk_all(Q):
    P, A, N = [], [], []
    for q in Q:
        p, R = ik.fk(q); P.append(p); A.append(R[:, 0]); N.append(R[:, 2])
    return np.array(P), np.array(A), np.array(N)


Pc, _, _ = fk_all(Qc); Pm, Am, Nm = fk_all(Qm)
pitch = np.degrees(np.arcsin(-Am[:, 2]))                       # + = spoon axis pointing down
lat = np.cross(Nm, Am); roll = np.degrees(np.arcsin(np.clip(lat[:, 2], -1, 1)))   # + = lateral edge up
tags = sorted(kf, key=lambda k: k['t'])
phase = np.array([([k['tag'] for k in tags if k['t'] <= t] or ['0_approach'])[-1] for t in T])

# drag frame: from drag start to drag end tip (horizontal)
ks = {k['tag']: np.array(k['tip']) for k in kf}
d0 = ks.get('4_drag_start'); d1 = ks.get('5_drag_end', ks.get('5a_stopped'))
u = (d1 - d0)[:2]; u /= np.linalg.norm(u)
along = (Pm[:, :2] - d0[:2]) @ u
cb = r.get('est', {})
summary = dict(jaw_rad=jaw, kf_err_mm=np.round(e*1000, 1).tolist(),
               drag_dir_deg=float(np.degrees(np.arctan2(u[1], u[0]))),
               drag_len_mm=float(np.linalg.norm((d1 - d0)[:2])*1000),
               cmd_vs_meas_mm=dict(median=float(np.median(np.linalg.norm(Pc - Pm, axis=1))*1000),
                                   max=float(np.max(np.linalg.norm(Pc - Pm, axis=1))*1000)))
for k0, k1 in zip(tags, tags[1:]):
    m = (T >= k0['t']) & (T < k1['t'])
    if m.any():
        summary[f'{k0["tag"]}->{k1["tag"]}'] = dict(
            s=round(k1['t'] - k0['t'], 2), path_mm=round(float(np.sum(np.linalg.norm(np.diff(Pm[m], axis=0), axis=1))*1000), 1),
            z_mm=[round(float(Pm[m, 2].min())*1000, 1), round(float(Pm[m, 2].max())*1000, 1)],
            pitch_deg=[round(float(pitch[m].min()), 1), round(float(pitch[m].max()), 1)],
            roll_deg=[round(float(roll[m].min()), 1), round(float(roll[m].max()), 1)])
print(json.dumps(summary, indent=1))
(run/'traj.json').write_text(json.dumps(dict(summary=summary, t=T.tolist(), tip_cmd=np.round(Pc, 5).tolist(),
                                             tip_meas=np.round(Pm, 5).tolist(), axis=np.round(Am, 4).tolist(),
                                             normal=np.round(Nm, 4).tolist(), pitch_deg=np.round(pitch, 2).tolist(),
                                             roll_deg=np.round(roll, 2).tolist(), cap=[x.get('cap') for x in log],
                                             phase=phase.tolist())))

import matplotlib; matplotlib.use('Agg')  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
names = [k['tag'] for k in tags]; cols = plt.cm.tab10(np.arange(len(names) + 1) % 10)
ci = np.array([names.index(p) + 1 if p in names else 0 for p in phase])
fig, ax = plt.subplots(2, 2, figsize=(13, 10))
a = ax[0, 0]
for i in np.unique(ci):
    m = ci == i; a.plot(Pm[m, 0]*1000, Pm[m, 1]*1000, '.', ms=2, color=cols[i], label=(['approach'] + names)[i])
a.plot(Pc[:, 0]*1000, Pc[:, 1]*1000, '-', lw=.5, color='grey', label='commanded')
for k in tags:
    a.annotate(k['tag'], (k['tip'][0]*1000, k['tip'][1]*1000), fontsize=7)
if 'center' in cb:
    c = np.array(cb['center'])[:2]*1000; th = np.linspace(0, 2*np.pi, 100)
    rr = json.loads((ROOT/cfg['bowl_profile']).read_text())['rim_inner_diameter_m']/2*1000
    a.plot(c[0] + rr*np.cos(th), c[1] + rr*np.sin(th), 'k--', lw=.8, label='bowl rim (run est.)')
a.set_aspect('equal'); a.set_xlabel('x mm (spoon-arm base)'); a.set_ylabel('y mm'); a.set_title('top view, spoon tip'); a.legend(fontsize=7)
a = ax[0, 1]
for i in np.unique(ci):
    mm = ci == i; a.plot(along[mm]*1000, Pm[mm, 2]*1000, '.', ms=2, color=cols[i])
a.set_xlabel('mm along the drag (from drag start)'); a.set_ylabel('tip z mm'); a.set_title('side view along the drag')
a = ax[1, 0]; a.plot(T, Pm[:, 2]*1000, label='tip z (meas)'); a.plot(T, Pc[:, 2]*1000, lw=.6, label='tip z (cmd)')
for k in tags:
    a.axvline(k['t'], color='k', lw=.4); a.text(k['t'], a.get_ylim()[1], k['tag'], rotation=90, fontsize=6, va='top')
a.set_xlabel('s'); a.set_ylabel('mm'); a.legend(fontsize=7)
a = ax[1, 1]; a.plot(T, pitch, label='pitch (axis below horizontal)'); a.plot(T, roll, label='roll (lateral edge up)')
a.plot(T, along*1000/5, lw=.6, label='along drag / 5 (mm)')
for k in tags:
    a.axvline(k['t'], color='k', lw=.4)
a.set_xlabel('s'); a.set_ylabel('deg'); a.legend(fontsize=7)
fig.suptitle(f'{run.parent.name}/{run.name}: spoon trajectory from logged joints (FK; keyframe check median {np.median(e)*1000:.1f} mm)')
fig.tight_layout(); fig.savefig(run/'traj.png', dpi=110)
print('->', run/'traj.json', run/'traj.png')
