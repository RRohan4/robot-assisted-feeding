"""The strip drag suggested by REAL frames: for each saved real_trace run (RealSense obs.npz + the two-camera bowl pose),
find the beans with the same SAM pile step real_trace uses (perception server on :8765), fit the straight line THROUGH
THE SPOON-ARM BASE that covers the most bean points within +-`--half` of it, and draw the drag that line implies:
land `--clear` short of the first bean on it, drag outward to `--past` beyond the last bean.
Nothing moves; this is for Rohan to check against what he saw.

    python experiments/radial_line/real_strip.py 155301 172705 ... [--day 2026-11-29]
Writes outputs/radial_line/real_strip/<run>.jpg, a sheet.jpg of all of them, and strips.json."""
import argparse, json, sys
from pathlib import Path
from types import SimpleNamespace
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'experiments/few_beans'), str(ROOT/'src')]
import real_trace as RT
from feeding.scoop import tilt as tiltmod

ap = argparse.ArgumentParser()
ap.add_argument('runs', nargs='+'); ap.add_argument('--day', default='2026-11-29')
ap.add_argument('--half', type=float, default=.02, help='corridor half-width (m): about half the dish width')
ap.add_argument('--clear', type=float, default=.015); ap.add_argument('--past', type=float, default=.01)
a = ap.parse_args()
prof = json.loads((ROOT/json.loads((ROOT/'config/scoop_real.json').read_text())['bowl_profile']).read_text())
r_in = prof['rim_inner_diameter_m']/2
dst = ROOT/'outputs/radial_line/real_strip'; dst.mkdir(parents=True, exist_ok=True)


def fit_line(P, half):
    """Bearing (rad) of the line through the base covering the most points within +-half; then the mean bearing of those."""
    xy = P[:, :2]; r = np.linalg.norm(xy, axis=1)
    best = (-1, 0.)
    for ph in np.radians(np.arange(-60, 60, .25)):
        n = np.array([-np.sin(ph), np.cos(ph)])
        k = int((np.abs(xy @ n) < half).sum())
        if k > best[0]:
            best = (k, ph)
    ph = best[1]; n = np.array([-np.sin(ph), np.cos(ph)]); inn = np.abs(xy @ n) < half
    ph = float(np.arctan2(*(np.median(xy[inn]/r[inn, None], 0)[::-1])))
    n = np.array([-np.sin(ph), np.cos(ph)]); inn = np.abs(xy @ n) < half
    return ph, inn


rows, tiles = [], []
for run in a.runs:
    out = ROOT/'outputs/few_beans/real'/a.day/run
    rec = json.loads((out/'run.json').read_text())
    if 'est' not in rec:
        print(run, 'no bowl estimate, skipped'); continue
    obs = dict(np.load(out/'obs.npz', allow_pickle=True))
    c = np.asarray(rec['est']['center'], float); lp = np.asarray(rec['est']['low_point'], float)
    t = np.radians(rec.get('cam_bowl', {}).get('tilt_deg', rec['est']['tilt']))
    d = lp - c[:2]; d = d/np.linalg.norm(d) if np.linalg.norm(d) > 1e-6 else np.array([1., 0.])
    tb = SimpleNamespace(center=c, R=tiltmod.rotation_to(np.r_[np.sin(t)*d, np.cos(t)]), rim_radius=r_in)
    P, pc, mask = RT.pile(obs, out, tb)
    if P is None:
        print(run, 'no pile found'); continue
    ph, inn = fit_line(P, a.half)
    u = np.array([np.cos(ph), np.sin(ph)]); n = np.array([-u[1], u[0]])
    s = P[:, :2] @ u; lat = P[:, :2] @ n
    s0, s1 = np.percentile(s[inn], 3) - a.clear, np.percentile(s[inn], 97) + a.past
    # the real surface under the line: the RealSense depth cloud (bowl + beans), nearest point within 4 mm
    K_, T_ = np.asarray(obs['intrinsics'], float), np.asarray(obs['T_base_camera'], float)
    D_ = np.asarray(obs['depth'], float); vv, uu = np.nonzero(D_ > 0); dd = D_[vv, uu]
    Q = np.c_[(uu - K_[0, 2])/K_[0, 0]*dd, (vv - K_[1, 2])/K_[1, 1]*dd, dd] @ T_[:3, :3].T + T_[:3, 3]
    Q = Q[np.linalg.norm(Q[:, :2] - c[:2], axis=1) < r_in + .01]

    def surf(xy):
        e = np.linalg.norm(Q[:, :2] - xy, axis=1); k = e < .004
        return np.r_[xy, np.median(Q[k, 2]) if k.any() else np.nan]
    ss_ = np.arange(s0, s1 + 1e-9, .002)
    on = np.array([np.isfinite(surf(q*u)[2]) and np.linalg.norm(q*u - c[:2]) < r_in - .006 for q in ss_])
    if on.any():                                                     # keep the drag inside the rim
        s0, s1 = ss_[on].min(), ss_[on].max()
    z = float(np.median(P[inn, 2]))
    share = float(inn.mean())
    # the line PSTAR used: base -> pocket (bowl model low point)
    ph_p = float(np.arctan2(lp[1], lp[0]))
    row = dict(run=run, tilt=round(float(np.degrees(t)), 1), bearing_deg=round(float(np.degrees(ph)), 1),
               pocket_bearing_deg=round(float(np.degrees(ph_p)), 1), share=round(share, 3),
               start=np.round(np.r_[s0*u, z], 4).tolist(), end=np.round(np.r_[s1*u, z], 4).tolist(),
               length_mm=round((s1 - s0)*1e3), strip_spread_mm=round(float(np.ptp(lat[inn]))*1e3),
               pile_len_along_mm=round(float(np.ptp(s))*1e3), pile_len_across_mm=round(float(np.ptp(lat))*1e3))
    rows.append(row); print(json.dumps(row), flush=True)

    px, _, _ = RT._px(obs)
    img = cv2.cvtColor(np.asarray(obs['rgb']), cv2.COLOR_RGB2BGR).copy()
    img[mask] = (.5*img[mask] + .5*np.array([255, 255, 0])).astype(np.uint8)
    th = np.linspace(0, 2*np.pi, 60)
    ring = [px(tb.center + r_in*(np.cos(q)*tb.R[:, 0] + np.sin(q)*tb.R[:, 1])) for q in th]
    cv2.polylines(img, [np.array(ring)], True, (255, 255, 255), 1)
    def path(off):
        pts = [surf(q*u + off*n) for q in np.linspace(s0, s1, 40)]
        return np.array([px(p) for p in pts if np.isfinite(p[2])], np.int32)
    for off in (-a.half, a.half):                                       # the corridor, on the real surface
        cv2.polylines(img, [path(off)], False, (0, 200, 255), 1)
    L = path(0.); cv2.polylines(img, [L], False, (0, 255, 0), 2)
    cv2.arrowedLine(img, tuple(map(int, L[-4])), tuple(map(int, L[-1])), (0, 255, 0), 2, tipLength=1.)
    cv2.circle(img, tuple(map(int, L[0])), 5, (0, 255, 0), 2)
    cc = c[:2]; cv2.line(img, px(np.r_[cc - .06*cc/np.linalg.norm(cc), z]), px(np.r_[cc + .02*cc/np.linalg.norm(cc), z]), (255, 0, 255), 1)
    a_, b_ = px(np.r_[c[:2], c[2] - .03])
    crop = img[max(b_ - 110, 0):b_ + 110, max(a_ - 150, 0):a_ + 150]
    crop = cv2.resize(crop, (600, 440), interpolation=cv2.INTER_CUBIC)
    row['length_mm'] = round((s1 - s0)*1e3); row['start'] = np.round(surf(s0*u), 4).tolist(); row['end'] = np.round(surf(s1*u), 4).tolist()
    cv2.rectangle(crop, (0, 0), (600, 30), (255, 255, 255), -1)
    cv2.putText(crop, f'{run}  tilt {row["tilt"]:.0f}  {100*share:.0f}% of bean pts in strip  drag {row["length_mm"]} mm',
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 1)
    cv2.imwrite(str(dst/f'{run}.jpg'), crop); tiles.append(crop)

(dst/'strips.json').write_text(json.dumps(rows, indent=1))
if tiles:
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i+3]) for i in range(0, len(tiles), 3)])
    cv2.imwrite(str(dst/'sheet.jpg'), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print('sheet', dst/'sheet.jpg', sheet.shape)
