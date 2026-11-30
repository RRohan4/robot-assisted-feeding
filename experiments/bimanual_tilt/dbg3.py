"""CPU debug of the exp-3 tilt phase (one world): bowl pose vs time, initial contacts."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bt, seq3 as S3
import mujoco
from scipy.spatial.transform import Rotation
bxy, yaw = tuple(json.loads(os.environ.get('PLACE', '[0.30, 0.25, -90]'))[:2]), json.loads(os.environ.get('PLACE', '[0.30, 0.25, -90]'))[2]
dname, theta = os.environ.get('DIR', 'toward'), float(os.environ.get('TH', 20))
phi = bt.DIRS[dname]
path = S3.ik_path(bxy, yaw, phi, theta)
sc, cfg, m, d = S3.build_model(bxy, yaw, phi, .5, .312)
I = S3.Idx(m, bt.NB)
for i, qa in enumerate(I.bean_q):
    d.qpos[qa:qa+7] = [2. + .03*(i % 40), .03*(i // 40), -3., 1, 0, 0, 0]
q2 = np.array([q for _, q in path])
qw = [1.2, -1.2, 0.6, 1.2, 0.]
d.qpos[I.q2[:5]] = q2[0]; d.qpos[I.q1[:5]] = qw
d.ctrl[I.a1[:5]] = qw; d.ctrl[I.a2[:5]] = q2[0]
mujoco.mj_forward(m, d)
for c in d.contact[:d.ncon]:
    b1, b2 = m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name
    if 'bean' not in b1 + b2:
        print('contact t0', m.geom(c.geom1).name, b1, '|', m.geom(c.geom2).name, b2, 'dist %.4f' % c.dist)
site = m.site('b_gripperframe').id
print('site', d.site_xpos[site], 'tab', d.geom_xpos[m.geom('bowl_tab').id], 'toe', d.geom_xpos[m.geom('b_hook_toe').id])
dt = m.opt.timestep
n0, nt = int(.5/dt), int(3./dt)
traj = np.vstack([np.repeat(q2[:1], n0, 0)] + [S3.lerp(q2[i], q2[i+1], nt//(len(q2)-1)) for i in range(len(q2)-1)] + [np.repeat(q2[-1:], int(2/dt), 0)])
for s in range(len(traj)):
    d.ctrl[I.a2[:5]] = traj[s]
    mujoco.mj_step(m, d)
    if s % int(.25/dt) == 0:
        qb = d.qpos[I.bq:I.bq+7]
        R = Rotation.from_quat([*qb[4:7], qb[3]]).as_matrix()
        hf = {}
        for k, c in enumerate(d.contact[:d.ncon]):
            g = {m.geom(c.geom1).name, m.geom(c.geom2).name}
            for hn in ('b_hook_toe', 'b_hook_shaft'):
                if hn in g:
                    f = np.zeros(6); mujoco.mj_contactForce(m, d, k, f)
                    o = (g - {hn}).pop()
                    hf[f'{hn[7:]}-{o}'] = round(hf.get(f'{hn[7:]}-{o}', 0) + f[0], 2)
        cen = R @ bt.T.geo()['bowl'].center + qb[:3]
        print(f't {s*dt:4.2f} cmd th {min(max((s-n0)/nt,0),1)*theta:4.1f} tilt {np.degrees(np.arccos(R[2,2])):5.1f} centre {np.round((cen-[.3,0,0])*1e3,1)} '
              f'hook {hf} site-target err {np.linalg.norm(d.site_xpos[site]-S3.RC.contact("hookL", np.array([np.cos(np.deg2rad(phi)), np.sin(np.deg2rad(phi))]), *bt.tilt_tf(min(max((s-n0)/nt,0),1)*theta, phi))[0])*1e3:.1f} mm '
              f'act {np.round(d.actuator_force[I.a2[:5]],2)}')
