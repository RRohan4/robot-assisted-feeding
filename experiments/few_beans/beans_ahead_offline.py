"""OFFLINE test (no robot): can a per-frame colour classifier, calibrated by SAM on the hover wrist frame, tell when
there are no beans left ahead of the spoon tip during the drag?  For each run:
  1. SAM (perception server /segment, via wrist_beans.bean_mask) on 1_hover_wrist.jpg -> bean pile mask + dish mask.
  2. Lab colour models (mean + covariance) of beans and of the bowl (frame minus pile/dish/whitish) from those masks.
  3. Every burst wrist frame: pixels in a fixed patch just ahead of the dish tip (the camera is rigid to the spoon)
     classified by Mahalanobis distance -> bean fraction. Timed.
  4. Burst clock aligned to the trace clock by matching logged joints; keyframe times marked.
Writes <out>/<run>_ahead.png (curve) and <run>_sheet.jpg (frames with the patch drawn) + summary json.
    python beans_ahead.py OUTDIR RUN_DIR...
"""
import json, sys, time
from pathlib import Path
import numpy as np, cv2

sys.path.insert(0, str(Path.home()/'feeding_3bean/experiments/few_beans'))
import wrist_beans as WB  # noqa: E402

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
AX = WB.SPOON_AXIS                      # neck -> dish (image up-ish): the drag direction for a straight drag
PERP = np.array([-AX[1], AX[0]])


def lab_of(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)


def model(x):
    mu = x.mean(0); C = np.cov(x.T) + np.eye(3)*4.
    return mu, np.linalg.inv(C)


def md2(x, m):
    d = x - m[0]
    return np.einsum('ij,jk,ik->i', d, m[1], d)


summary = {}
for run in map(Path, sys.argv[2:]):
    name = run.parent.name[-5:] + '_' + run.name
    kd = run/'keyframes'
    hov = cv2.cvtColor(cv2.imread(str(kd/'1_hover_wrist.jpg')), cv2.COLOR_BGR2RGB)
    npz = out/f'{name}_hover.npz'; np.savez(npz, rgb=hov)
    pile, pc, dish, dmask = WB.bean_mask(str(npz))
    if pc is None or dmask is None:
        print(name, 'SAM found no pile / dish at the hover; skipped'); continue
    H, W = pile.shape
    hsv = cv2.cvtColor(hov, cv2.COLOR_RGB2HSV)
    white = (hsv[..., 1] < 90) & (hsv[..., 2] > 170)
    grow = lambda m, k: cv2.dilate(m.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    bowl = ~grow(pile, 31) & ~grow(dmask, 41) & ~white
    bowl[int(.8*H):] = False                                      # the claw / handle at the bottom
    L = lab_of(hov)
    mb, mw, ms = model(L[cv2.erode(pile.astype(np.uint8), np.ones((5, 5), np.uint8).astype(np.uint8)).ravel() > 0]), model(L[bowl.ravel()]), model(L[dmask.ravel()])
    # the tip: the dish mask's furthest point along the spoon axis; the patch: 8..58 px beyond it, as wide as the dish
    v, u = np.nonzero(dmask); P = np.c_[u, v].astype(float)
    s = (P - dish) @ AX; tip = dish + s.max()*AX; half = float(np.percentile(np.abs((P - dish) @ PERP), 95))
    yy, xx = np.mgrid[0:H, 0:W]; Q = np.c_[xx.ravel(), yy.ravel()] - tip
    a, w = Q @ AX, Q @ PERP
    patch = ((a > 8) & (a < 58) & (np.abs(w) < half)).reshape(H, W)
    # burst clock -> trace clock (logged measured joints, while moving)
    ix = json.loads((run/'burst/index.json').read_text()); tl = json.loads((run/'trace_log.json').read_text())
    Tt = np.array([e['t'] for e in tl]); Qt = np.array([e['meas'] for e in tl])
    offs = []
    for e in ix[::10]:
        d = np.linalg.norm(Qt - np.array(e['meas']), axis=1); k = int(np.argmin(d))
        if d[k] < 1e-3 and 0 < k < len(Tt) - 1 and np.linalg.norm(Qt[k + 1] - Qt[k - 1]) > 2e-3:
            offs.append(e['t'] - Tt[k])
    off = float(np.median(offs)) if offs else 0.
    r = json.loads((run/'run.json').read_text()); K = {k['tag']: k['t'] + off for k in r['keyframes']}
    frames = sorted((run/'burst').glob('wr_*.jpg'))[::2]
    ts, fr, dt_ms = [], [], []
    keep = {}
    for f in frames:
        t = float(f.stem[3:]); img = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        x = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)[patch].astype(np.float32)
        d = np.c_[md2(x, mb), md2(x, mw), md2(x, ms)]
        frac = float((d.argmin(1) == 0).mean())
        dt_ms.append((time.perf_counter() - t0)*1e3); ts.append(t); fr.append(frac); keep[t] = f
    ts, fr = np.array(ts), np.array(fr)
    # plot
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, axp = plt.subplots(figsize=(9, 3.2))
    axp.plot(ts, fr*100, lw=1.2, color='#7a3b1d')
    for k, c in (('4_drag_start', 'g'), ('5a_stopped', 'r'), ('5_drag_end', 'm'), ('6_tucked', 'k')):
        if k in K:
            axp.axvline(K[k], color=c, ls='--', lw=1); axp.text(K[k], 100, k, rotation=90, va='top', fontsize=7, color=c)
    axp.set_ylim(0, 100); axp.set_xlabel('burst time (s)'); axp.set_ylabel('bean % in the patch ahead')
    axp.set_title(f'{name}: beans ahead of the tip (SAM-calibrated colour, {np.median(dt_ms):.1f} ms/frame)', fontsize=9)
    fig.tight_layout(); fig.savefig(out/f'{name}_ahead.png', dpi=110); plt.close(fig)
    # sheet: drag start .. tucked, 8 frames, patch outlined
    t_a, t_b = K.get('4_drag_start', ts[0]), K.get('6_tucked', ts[-1])
    pick = [ts[np.argmin(abs(ts - t_))] for t_ in np.linspace(t_a, t_b, 8)]
    cnt, _ = cv2.findContours(patch.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    tiles = []
    for t_ in pick:
        im = cv2.imread(str(keep[t_])); cv2.drawContours(im, cnt, -1, (0, 255, 0), 2)
        cv2.putText(im, f't {t_:.1f}  beans {fr[ts == t_][0]*100:.0f}%', (8, 28), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2)
        tiles.append(cv2.resize(im, (320, 240)))
    sheet = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])]); cv2.imwrite(str(out/f'{name}_sheet.jpg'), sheet)
    # when does it first read clear (< 3 %) after the drag start, vs the stop / drag end
    after = (ts > t_a)
    clear = ts[after & (fr < .03)]
    summary[name] = dict(offset_s=round(off, 2), ms_per_frame=round(float(np.median(dt_ms)), 2),
                         keys={k: round(v, 2) for k, v in K.items()},
                         first_clear_s=None if not len(clear) else round(float(clear[0]), 2),
                         at_stop_pct=round(float(fr[np.argmin(abs(ts - K['5a_stopped']))]*100), 1) if '5a_stopped' in K else None,
                         at_end_pct=round(float(fr[np.argmin(abs(ts - K['5_drag_end']))]*100), 1) if '5_drag_end' in K else None,
                         at_start_pct=round(float(fr[np.argmin(abs(ts - t_a))]*100), 1))
    print(name, json.dumps(summary[name]), flush=True)
(out/'summary.json').write_text(json.dumps(summary, indent=1))
