"""Contact sheet of a run's burst frames (RealSense + wrist, every frame saved by real_trace.py) around the end of
the drag: from `before` s before the '5_drag_end' keyframe to `after` s after '6_tucked' (the lift), one row every
`step` s, RealSense left, wrist right. Also aim_sheet.jpg of the wrist-aim drawings. Writes into <run>/.

    python scripts/scratch_wheel/burst_sheet.py outputs/few_beans/real/<date>/<time> [before=4] [after=1] [step=0.4]"""
import json, sys
from pathlib import Path
import numpy as np
import cv2

run = Path(sys.argv[1]); before, after, step = (list(map(float, sys.argv[2:5])) + [4., 1., .4][len(sys.argv[2:5]):])
r = json.loads((run/'run.json').read_text()); kt = {k['tag']: k['t'] for k in r.get('keyframes', [])}
t0 = kt.get('5_drag_end', kt.get('5a_stopped')) - before; t1 = kt.get('6_tucked', t0 + before) + after
b = run/'burst'
rs = sorted((float(p.stem[3:]), p) for p in b.glob('rs_*.jpg')); wr = sorted((float(p.stem[3:]), p) for p in b.glob('wr_*.jpg'))


def near(fs, t):
    return min(fs, key=lambda x: abs(x[0] - t))


def lab(im, s):
    cv2.putText(im, s, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 0), 4); cv2.putText(im, s, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
    return im


rows = []
for t in np.arange(t0, t1, step):
    tag = min(kt, key=lambda k: abs(kt[k] - t)); tag = tag if abs(kt[tag] - t) < step/2 else ''
    a = cv2.resize(cv2.imread(str(near(rs, t)[1])), (400, 300)); w = cv2.resize(cv2.imread(str(near(wr, t)[1])), (400, 300))
    rows.append(np.hstack([lab(a, f't {t:.1f} s {tag}'), w]))
cols = 2
rows += [np.zeros_like(rows[0])]*(-len(rows) % cols)
cv2.imwrite(str(run/'end_sheet.jpg'), np.vstack([np.hstack(rows[i:i + cols]) for i in range(0, len(rows), cols)]))
print('keyframes', kt); print(f'{len(rows)} rows {t0:.1f}..{t1:.1f} s ->', run/'end_sheet.jpg')
k = run/'keyframes'; ims = [cv2.resize(cv2.imread(str(p)), (480, 360)) for p in sorted(k.glob('aim_*.jpg'), key=lambda p: p.stat().st_mtime)]
if ims:
    ims += [np.zeros_like(ims[0])]*(-len(ims) % 3)
    cv2.imwrite(str(run/'aim_sheet.jpg'), np.vstack([np.hstack(ims[i:i + 3]) for i in range(0, len(ims), 3)]))
