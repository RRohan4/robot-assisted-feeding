"""Replay a run's wrist-camera aim offline: the saved aim_*.npz frames go through the same SAM pile/dish masks, probe
shifts, image Jacobian and strip target as on the robot, and each frame is drawn (RealTracer.draw) to
keyframes/aim_<tag>.jpg, plus a contact sheet aim_sheet.jpg. Needs the perception server (SAM) on 127.0.0.1:8765.
The robot-side limits (aim_max, landing room) are not known offline: 'wants' is what the camera asked for.

    python experiments/few_beans/aim_replay.py outputs/few_beans/real/<date>/<time> [--old] [--line CAP_DEG]"""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_trace as RT
import wrist_beans as WB

kdir = Path(sys.argv[1])/'keyframes'   # --old: the previous aim (dish onto the strip's near end)
order = ['0', 'probe0', 'probe1'] + [f'step{i}' for i in range(4)] + [f'back{i}' for i in range(7)]
tags = [t for t in order if (kdir/f'aim_{t}.npz').exists()]
me = SimpleNamespace(kdir=kdir)
prev, Ls = None, {}
for t in tags:
    pile, c, d, dm = WB.bean_mask(str(kdir/f'aim_{t}.npz'), prev=prev)
    if c is not None:
        prev = pile
    Ls[t] = None if c is None or d is None else dict(pile=pile, c=c, d=d, dm=dm, g=np.load(kdir/f'aim_{t}.npz')['rgb'].mean(2).astype(np.float32))
    print(t, 'no pile/dish' if Ls[t] is None else f'pile {int(pile.sum())} px, dish at {np.round(d).tolist()}')

J, L = [], Ls.get('0')
for i, sg in enumerate((1., -1.)):
    L1 = Ls.get(f'probe{i}')
    if L is None or L1 is None:
        break
    sh = RT.RealTracer.shift(L, L1)
    RT.RealTracer.draw(me, L1, f'probe{i}', note=f'probe {"1 cm across" if i == 0 else "1 cm back"}: beans shifted {None if sh is None else np.round(sh).tolist()} px')
    if sh is None:
        break
    J.append(sg*sh/.01); L = L1
J = np.column_stack(J) if len(J) == 2 else None
print('image Jacobian px/m (columns: across, along):', None if J is None else np.round(J).tolist())

cap = float(sys.argv[sys.argv.index('--line') + 1]) if '--line' in sys.argv else 0.
gi = WB.SPOON_AXIS/np.linalg.norm(WB.SPOON_AXIS)
if cap and J is not None and Ls.get('probe1') is not None:
    beta, raw, ratio, gi = RT.RealTracer.line_dir(Ls['probe1'], J, cap)
    print(f'bean line {raw:+.1f} deg off the spoon axis (+ = toward +across), elongation {ratio:.2f} -> drag {beta:+.1f} deg')
cur, t_s = '0' if J is None else 'probe1', None
for it in range(4):
    L = Ls.get(cur)
    if L is None:
        break
    c, t_s = RT.RealTracer.chord(L, gi, t_s)
    land = RT.RealTracer.land_px(L, c, gi) if '--old' not in sys.argv else c; e = L['d'] - land
    note = '' if J is None else 'wants {:+.0f} across {:+.0f} along mm'.format(*np.linalg.solve(J, e)*1e3)
    RT.RealTracer.draw(me, L, cur, c, note, land=None if '--old' in sys.argv else land, g=gi)
    print(f'{cur}: strip end {np.round(c).tolist()} land {np.round(land).tolist()} dish {np.round(L["d"]).tolist()} err {np.linalg.norm(e):.0f} px; {note}')
    nxt = f'step{it}'
    if nxt not in Ls or Ls[nxt] is None:
        break
    sh = RT.RealTracer.shift(L, Ls[nxt]); g_ = gi; h_ = np.array([-g_[1], g_[0]])
    t_s = None if sh is None else t_s + float((sh + L['d'] - Ls[nxt]['d']) @ h_)
    cur = nxt
L = Ls.get(cur)
for k in range(7):
    if L is None:
        break
    touch = int((cv2.dilate(L['pile'].astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)[L['dm']].sum())
    RT.RealTracer.draw(me, L, cur, note=f'back-off check: pile touches dish {touch} px', name=f'{cur}_backcheck')
    print(f'{cur}: pile touches the dish {touch} px')
    cur = f'back{k}'; L = Ls.get(cur)

ims = [cv2.imread(str(p)) for t in tags for p in [kdir/f'aim_{t}.jpg', kdir/f'aim_{t}_backcheck.jpg'] if p.exists()]
ims = [cv2.resize(i, (480, 360)) for i in ims if i is not None]
while len(ims) % 3:
    ims.append(np.zeros_like(ims[0]))
cv2.imwrite(str(kdir/'aim_sheet.jpg'), np.vstack([np.hstack(ims[i:i + 3]) for i in range(0, len(ims), 3)]))
print('wrote', kdir/'aim_sheet.jpg')
