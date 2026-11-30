"""The strip drag from the WRIST camera at the hover (no external camera, no 3-D): the camera is rigid to the spoon and
the spoon points radially out from the arm base, so the radial drag line is a line PARALLEL to the spoon's own axis in
the wrist image (wrist_beans.SPOON_AXIS). Find the pile (wrist_beans.bean_mask, SAM), slide that line sideways to the
offset that covers the most bean pixels within half a dish width, and report the sideways move in mm (scaled by the
dish: 40 mm wide). Drawn on the saved hover frame for Rohan to check.

    python experiments/radial_line/wrist_strip.py RUN... [--day 2026-11-29]
Writes outputs/radial_line/wrist_strip/<run>.jpg, sheet.jpg, wrist_strips.json."""
import argparse, json, sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'experiments/few_beans')]
import wrist_beans as WB

ap = argparse.ArgumentParser()
ap.add_argument('runs', nargs='+'); ap.add_argument('--day', default='2026-11-29')
ap.add_argument('--dish-mm', type=float, default=40.)
a = ap.parse_args()
dst = ROOT/'outputs/radial_line/wrist_strip'; dst.mkdir(parents=True, exist_ok=True)
ax = WB.SPOON_AXIS; nx = np.array([-ax[1], ax[0]])            # along the spoon (outward) / across it, image px
rows, tiles = [], []
for run in a.runs:
    kd = ROOT/'outputs/few_beans/real'/a.day/run/'keyframes'
    npz = next((kd/f for f in ('hover_wrist_rgb.npz', 'aim_0.npz') if (kd/f).exists()), None)
    if npz is None:
        print(run, 'no saved wrist frame at the hover'); continue
    pile, c, d, dm = WB.bean_mask(str(npz))
    rgb = np.load(npz)['rgb']; img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if d is None or dm is None:
        print(run, 'no dish found in the wrist frame'); continue
    vv, uu = np.nonzero(dm); acr = (np.c_[uu, vv] - d) @ nx
    w_px = float(np.percentile(acr, 97) - np.percentile(acr, 3))      # dish width across its axis, px
    mm = a.dish_mm/w_px; half = w_px/2
    row = dict(run=run, frame=npz.name, dish_px=round(w_px), mm_per_px=round(mm, 3))
    img[dm] = (.6*img[dm] + .4*np.array([255, 0, 255])).astype(np.uint8)
    if c is None or pile.sum() < 300:
        row['why'] = 'no pile'
    else:
        vv, uu = np.nonzero(pile); P = np.c_[uu, vv].astype(float)
        lat, along = (P - d) @ nx, (P - d) @ ax
        offs = np.arange(lat.min(), lat.max() + 1, 2.)
        cnt = np.array([(np.abs(lat - o) < half).sum() for o in offs])
        o = float(offs[np.argmax(cnt)]); inn = np.abs(lat - o) < half
        o = float(np.median(lat[inn])); inn = np.abs(lat - o) < half
        row.update(share=round(float(inn.mean()), 3), side_mm=round(o*mm, 1),
                   pile_along_mm=round(float(np.ptp(along))*mm), pile_across_mm=round(float(np.ptp(lat))*mm),
                   strip_from_dish_mm=round(float(np.percentile(along[inn], 3))*mm), strip_to_dish_mm=round(float(np.percentile(along[inn], 97))*mm))
        img[pile] = (.5*img[pile] + .5*np.array([255, 255, 0])).astype(np.uint8)
        H = img.shape[0]
        def L(off, col, t):
            p0 = d + off*nx - 600*ax; p1 = d + off*nx + 600*ax
            cv2.line(img, tuple(map(int, p0)), tuple(map(int, p1)), col, t)
        L(0., (255, 0, 255), 1)                                     # where the spoon drags now (its own axis)
        L(o - half, (0, 200, 255), 1); L(o + half, (0, 200, 255), 1)
        a0 = d + o*nx + np.percentile(along[inn], 3)*ax; a1 = d + o*nx + np.percentile(along[inn], 97)*ax
        cv2.arrowedLine(img, tuple(map(int, a0)), tuple(map(int, a1)), (0, 255, 0), 3, tipLength=.12)
        cv2.arrowedLine(img, tuple(map(int, d)), tuple(map(int, d + o*nx)), (0, 0, 255), 2, tipLength=.3)
    rows.append(row); print(json.dumps(row), flush=True)
    txt = f'{run}  ' + (f'move {row["side_mm"]:+.0f} mm sideways, {100*row["share"]:.0f}% of beans in strip' if 'share' in row else row.get('why', ''))
    cv2.rectangle(img, (0, 0), (640, 28), (255, 255, 255), -1)
    cv2.putText(img, txt, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0), 1)
    cv2.imwrite(str(dst/f'{run}.jpg'), img); tiles.append(img)
(dst/'wrist_strips.json').write_text(json.dumps(rows, indent=1))
if tiles:
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i+3]) for i in range(0, len(tiles), 3)])
    cv2.imwrite(str(dst/'sheet.jpg'), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85]); print('sheet', sheet.shape)
