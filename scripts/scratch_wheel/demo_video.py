"""Demo video of a real few-bean run from its burst frames (every frame both cameras saw, real_trace.py burst).

Wrist camera big on the left, RealSense on the right, a caption bar with the phase (from the run's keyframes) and the
run clock, and a small top-view inset of the spoon tip path (traj.json from experiments/few_beans/run_traj.py, if
present). Writes <run>/demo_<speed>x.mp4 (H.264).

    python scripts/scratch_wheel/demo_video.py outputs/few_beans/real/<date>/<time> [speed=1] [fps=30]"""
import json, subprocess, sys
from pathlib import Path
import numpy as np
import cv2

run = Path(sys.argv[1]); speed = float(sys.argv[2]) if len(sys.argv) > 2 else 1.; fps = int(sys.argv[3]) if len(sys.argv) > 3 else 30
r = json.loads((run/'run.json').read_text()); b = run/'burst'
rs = sorted((float(p.stem[3:]), p) for p in b.glob('rs_*.jpg')); wr = sorted((float(p.stem[3:]), p) for p in b.glob('wr_*.jpg'))
rt, wt = np.array([x[0] for x in rs]), np.array([x[0] for x in wr])
PH = {'1_hover': 'spoon over the bowl', '1b_aimed': 'wrist camera aims at the bean strip', '4_drag_start': 'land + drag along the strip',
      '5a_stopped': 'at the rim: wrist up, scoop', '5_drag_end': 'lift out', '6_tucked': 'beans in the spoon'}
kf = sorted(r.get('keyframes', []), key=lambda k: k['t'])
traj = json.loads((run/'traj.json').read_text()) if (run/'traj.json').exists() else None

W, H = 960, 720                     # wrist panel
w2, h2 = 640, 480                   # RealSense panel
CW, CH = W + w2, H + 60


def phase(t):
    p = [k['tag'] for k in kf if k['t'] <= t]
    return PH.get(p[-1], p[-1]) if p else 'moving to the bowl'


def inset(t, size=320):
    im = np.full((size, size, 3), 30, np.uint8)
    if traj is None:
        return im
    T = np.array(traj['t']); P = np.array(traj['tip_meas'])[:, :2]*1000
    lo, hi = P.min(0) - 10, P.max(0) + 10; s = (size - 20)/max(hi - lo)
    px = lambda p: (int(10 + (p[1] - lo[1])*s), int(size - 10 - (p[0] - lo[0])*s))   # x up (away from the base), y right
    for a, c in zip(P[:-1], P[1:]):
        cv2.line(im, px(a), px(c), (90, 90, 90), 1, cv2.LINE_AA)
    m = T <= t
    for a, c in zip(P[m][:-1], P[m][1:]):
        cv2.line(im, px(a), px(c), (0, 200, 255), 2, cv2.LINE_AA)
    if m.any():
        cv2.circle(im, px(P[m][-1]), 5, (0, 0, 255), -1, cv2.LINE_AA)
    cv2.putText(im, 'spoon tip, top view', (8, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (220, 220, 220), 1, cv2.LINE_AA)
    return im


out = run/f'demo_{speed:g}x.mp4'
ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{CW}x{CH}',
                       '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', str(out)],
                      stdin=subprocess.PIPE)
t0, t1 = max(rt[0], wt[0]), min(rt[-1], wt[-1]); n = 0
for t in np.arange(t0, t1, speed/fps):
    c = np.zeros((CH, CW, 3), np.uint8)
    c[:H, :W] = cv2.resize(cv2.imread(str(wr[int(np.argmin(abs(wt - t)))][1])), (W, H), interpolation=cv2.INTER_AREA)
    c[:h2, W:] = cv2.resize(cv2.imread(str(rs[int(np.argmin(abs(rt - t)))][1])), (w2, h2), interpolation=cv2.INTER_AREA)
    c[h2:h2 + 240, W + (w2 - 320)//2:W + (w2 + 320)//2][:240] = inset(t)[40:280]
    for s, (x, y) in (('wrist camera (on the spoon arm)', (12, 30)), ('RealSense (scene)', (W + 12, 30))):
        cv2.putText(c, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(c, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(c, phase(t), (16, H + 42), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
    lab = f't = {t:5.1f} s' + (f'   ({speed:g}x)' if speed != 1 else '')
    cv2.putText(c, lab, (CW - 330, H + 42), cv2.FONT_HERSHEY_SIMPLEX, .9, (200, 200, 200), 2, cv2.LINE_AA)
    ff.stdin.write(c.tobytes()); n += 1
ff.stdin.close(); ff.wait()
print(f'{n} frames, {t0:.1f}..{t1:.1f} s at {speed:g}x -> {out}')
