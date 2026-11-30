"""Stick render of a verify.py plan: bowl arm links + jaws and the tilted bowl at a few tilts (two views).
  python render_chain.py PLAN_JSON OUT_PNG"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path.home()/'feeding'
sys.path[:0] = [str(ROOT/'src')]
from feeding import bowl_arm as BA
from feeding.rekep import wheel_tilt as WT

P = json.loads(Path(sys.argv[1]).read_text())
G = P['geom']
g = WT.wheel_geometry(P['wheel'], G['shift'], G['rs_scale'], G['foot_r'])
kin = BA.arm_kinematics(np.eye(4), [])
steps = {0.: np.array(P['q_grasp'])}
for s in P['steps']:
    if s['ok']:
        steps[s['th']] = np.deg2rad(s['q'])
show = [t for t in (0., 30., 60., max(steps)) if t in steps]
cols = plt.cm.viridis(np.linspace(0, .9, len(show)))


def bowl_rings(th, n=48):
    R = WT.tilt_R(g, th)
    a = np.linspace(0, 2*np.pi, n)
    e1 = g.u; e2 = g.tan
    out = []
    for r, h in ((G['foot_r'], 0.), (g.bowl_r - .012, .063)):
        ring = g.bowl_axis + r*(np.cos(a)[:, None]*e1 + np.sin(a)[:, None]*e2)
        ring = ring - ((ring @ g.up + g.d) - h)[:, None]*g.up
        out.append((ring - g.foot) @ R.T + g.foot)
    return out


fig = plt.figure(figsize=(13, 6))
for vi, (el, az) in enumerate(((89, -90), (5, -150))):
    ax = fig.add_subplot(1, 2, vi + 1, projection='3d')
    for c, th in zip(cols, show):
        q = np.r_[steps[th], P['jaw_hold']]
        pts = BA.bowl_arm_points(kin, q, np.eye(4))
        ax.plot(*pts[:-3].T, '-o', color=c, ms=3, lw=2, label=f'tilt {th:.0f} deg, wrist roll {np.degrees(q[4]):.0f}')
        ax.plot(*pts[-4:].T, '-', color=c, lw=3)
        k0 = np.array(P['keypoints'][0]); kt = g.foot + WT.tilt_R(g, th) @ (k0 - g.foot)
        ax.scatter(*kt, color=c, marker='*', s=120, edgecolor='k')
        ax.plot(*np.array([g.bowl_axis + 0*g.up, kt]).T if False else np.array([g.foot, kt]).T, ':', color=c, lw=1)
        for ring in bowl_rings(th):
            ax.plot(*ring.T, color=c, lw=1, alpha=.7)
    ax.scatter(*g.foot, color='r', s=30, label='hinge foot (stars: pinch point on the wheel)')
    ax.scatter(0, 0, 0, color='k', s=30, label='bowl-arm base')
    ax.view_init(el, az); ax.set_box_aspect((1, 1, .7))
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
    if vi == 0:
        ax.legend(fontsize=7, loc='upper left')
fig.suptitle(f'bowl arm, wheel facing {P["facing"]:.0f} deg (wheel_tilt convention), grasp approach '
             f'{P["grasp"]["approach_from_down"]:.0f} deg from straight down; planning sim, not hardware', fontsize=10)
plt.tight_layout(); plt.savefig(sys.argv[2], dpi=110)
print(sys.argv[2])
