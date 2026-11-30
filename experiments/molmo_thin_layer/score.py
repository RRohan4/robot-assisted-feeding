"""Score Molmo's points (and baselines) against ground-truth bean positions. Light, runs locally.

  python score.py SCENES_DIR MOLMO_JSON [WRIST_MOLMO_JSON]
Writes SCENES_DIR/scores.json, prints summary tables (markdown), draws overlays into SCENES_DIR/overlays/.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from feeding.scoop import real  # noqa: E402
from feeding.scoop.bowl import Bowl  # noqa: E402

PROF = json.loads((ROOT/'config/bowl_profile_2026-11-10.json').read_text())
TABLE_Z = -.0024
DISH_L, DISH_W = .060, .040          # spoon dish footprint, long axis radial from the robot base (drag direction)
CAND_RHO = .060                      # candidate entries: footprint centre within 60 mm of the axis (floor + lower wall)
STEP = .002
CROP = (200, 120, 2.5)               # x0, y0, scale of crop.png in rgb.png


def make_bowl(center):
    rh = np.array(PROF['inner_rh'], float)
    rh = rh[np.argsort(rh[:, 0])]
    return Bowl(rh, float(PROF['wall_thickness_m']), float(PROF['height_m']), np.asarray(center, float))


def counts(beans_xy, centres):
    """Beans whose centre lies in the 60x40 mm footprint at each centre (long axis radial from the base)."""
    centres = np.atleast_2d(centres)
    u = centres/np.linalg.norm(centres, axis=1, keepdims=True)
    v = np.column_stack([-u[:, 1], u[:, 0]])
    rel = beans_xy[None] - centres[:, None]
    a, b = (rel*u[:, None]).sum(-1), (rel*v[:, None]).sum(-1)
    return ((np.abs(a) <= DISH_L/2) & (np.abs(b) <= DISH_W/2)).sum(1)


def ray_to_bowl(px, K, T, bowl):
    """Pixel -> first hit on the bowl's inner surface (or the table / outside of the bowl). Returns xyz, in_bowl."""
    d = T[:3, :3] @ np.array([(px[0]-K[0, 2])/K[0, 0], (px[1]-K[1, 2])/K[1, 1], 1.])
    d /= np.linalg.norm(d)
    c, R = bowl.center, bowl.rim_radius
    for t in np.arange(.02, 2., .0005):
        p = T[:3, 3] + t*d
        rho = np.hypot(p[0]-c[0], p[1]-c[1])
        if rho < R and p[2] <= bowl.z_inner(rho):
            return p, True
        if rho >= R and rho <= R+bowl.wall and p[2] <= c[2]:
            return p, False                                  # rim / outer wall
        if p[2] <= TABLE_Z:
            return p, False
    return p, False


def bean_visible(beans, depth, K, T):
    """A bean is visible if the depth render at its centre's pixel is not more than 1 cm in front of it."""
    pc = (beans - T[:3, 3]) @ T[:3, :3]
    uv = np.round(pc[:, :2]/pc[:, 2:]*[K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]).astype(int)
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < depth.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < depth.shape[0])
    vis = np.zeros(len(beans), bool)
    vis[ok] = depth[uv[ok, 1], uv[ok, 0]] > pc[ok, 2] - .01
    return vis


def project(P, K, T):
    pc = (np.atleast_2d(P) - T[:3, 3]) @ T[:3, :3]
    return pc[:, :2]/pc[:, 2:]*[K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]


def depth_heuristic(depth, K, T, bowl, cand, rng):
    """Geometry-only baseline (no VLM): the hardware bean height map (real.bean_depth_map) from this camera's
    depth (+1.5 mm noise, as scoop_real.py --sim), entry = footprint with the largest summed bean height."""
    dep = depth + rng.normal(0, .0015, depth.shape)*(depth > 0)
    P = real.backproject(dep, K, T)
    c = bowl.center
    rho = np.hypot(P[:, 0]-c[0], P[:, 1]-c[1])
    P = P[P[:, 2] < bowl.z_inner(np.minimum(rho, bowl.rim_radius)) + .025]   # drop the spoon/claw (wrist view)
    dmap, _ = real.bean_depth_map(P, bowl, T[:2, 3])
    sa, sb = np.meshgrid(np.linspace(-DISH_L/2, DISH_L/2, 7), np.linspace(-DISH_W/2, DISH_W/2, 5))
    score = []
    for q in cand:
        u = q/np.linalg.norm(q); v = np.array([-u[1], u[0]])
        pts = q + sa.reshape(-1, 1)*u + sb.reshape(-1, 1)*v
        h = dmap.lookup(pts)
        score.append(np.nansum(np.where(h > .004, h, 0)))
    return cand[int(np.argmax(score))]


def main():
    root, mj = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
    mj_wrist = json.loads(Path(sys.argv[3]).read_text()) if len(sys.argv) > 3 else {}
    prompts = list(next(iter(mj.values())).keys())
    rng = np.random.default_rng(0)
    rows = []
    (root/'overlays').mkdir(exist_ok=True)
    for sd in sorted(root.glob('scene[0-9]*')):
        s = np.load(sd/'scene.npz')
        bowl = make_bowl(s['bowl_center'])
        c = bowl.center
        beans = s['beans'][:, :2]
        g = np.arange(-CAND_RHO, CAND_RHO+1e-9, STEP)
        gx, gy = np.meshgrid(g, g)
        m = np.hypot(gx, gy) <= CAND_RHO
        cand = np.column_stack([gx[m], gy[m]]) + c[:2]
        cc = counts(beans, cand)
        best = cc.max()
        best_set = cand[cc == best]

        def score(xy, in_bowl=True):
            n = int(counts(beans, xy[None])[0])
            dist = float(np.min(np.linalg.norm(best_set - xy, axis=1)))
            return dict(count=n, frac_best=n/best, dist_mm=dist*1e3, in_bowl=bool(in_bowl), xy=np.asarray(xy, float).tolist())
        q_best = cand[np.argmax(cc)]
        row = dict(scene=sd.name, best_xy=q_best.tolist(), meta=json.loads((sd/'meta.json').read_text()), best=int(best),
                   median=float(np.median(cc)), methods={})
        row['methods']['bowl centre'] = score(c[:2])
        dist_all = np.min(np.linalg.norm(cand[:, None]-best_set[None], axis=2), axis=1)
        row['methods']['random in-bowl (expected)'] = dict(count=float(cc.mean()), frac_best=float(cc.mean()/best),
                                                          dist_mm=float(dist_all.mean()*1e3), in_bowl=True)
        views = [('ext', 'rgb', s['K'], s['T'], s['depth'], mj)]
        if mj_wrist:
            w = np.load(sd/'wrist.npz')
            views.append(('wrist', 'wrist', w['K'], w['T'], w['depth'], mj_wrist))
            row['visible'] = dict(wrist=float(w['visible_wrist']), external=float(w['visible_external']))
        overlay = {}
        u = q_best/np.linalg.norm(q_best); v = np.array([-u[1], u[0]])
        rel = beans - q_best
        fp = (np.abs(rel @ u) <= DISH_L/2) & (np.abs(rel @ v) <= DISH_W/2)
        for view, img, K, T, depth, res in views:
            vis = bean_visible(s['beans'], depth, K, T)
            row[f'beans_visible_{view}'] = float(vis.mean())
            row[f'best_visible_{view}'] = float(vis[fp].mean())
            row['methods'][f'depth heuristic ({view})'] = score(depth_heuristic(depth, K, T, bowl, cand, rng))
            for kind in (['full', 'crop'] if view == 'ext' else ['full']):
                fname = 'crop.png' if kind == 'crop' else f'{img}.png'
                key = next(k for k in res if k.endswith(f'{sd.name}/{fname}'))
                for i, p in enumerate(prompts):
                    pts = res[key][p]['points']
                    name = f'molmo P{i+1} ({view}{", crop" if kind == "crop" else ""})'
                    if not pts:
                        row['methods'][name] = dict(count=0, frac_best=0., dist_mm=float('nan'), in_bowl=False, no_point=True)
                        continue
                    px = np.array(pts[0], float)
                    if kind == 'crop':
                        px = px/CROP[2] + CROP[:2]
                    hit, inside = ray_to_bowl(px, K, T, bowl)
                    r = score(hit[:2], inside)
                    bxyz = np.r_[best_set[np.argmin(np.linalg.norm(best_set-hit[:2], axis=1))], 0]
                    bxyz[2] = bowl.z_inner(np.hypot(*(bxyz[:2]-c[:2])))
                    r['dist_px'] = float(np.linalg.norm(project(bxyz, K, T)[0]-px))
                    r['px'] = px.tolist()
                    r['n_points'] = len(pts)
                    row['methods'][name] = r
                    overlay[(view, kind, i)] = px
        rows.append(row)
        draw(sd, s, bowl, best_set, cand[np.argmax(cc)], overlay, root/'overlays', mj_wrist)
    (root/'scores.json').write_text(json.dumps(rows, indent=1))
    summary(rows)
    for view in ('ext', 'wrist'):
        if f'best_visible_{view}' in rows[0]:
            print(f"beans visible from {view}: {np.mean([r[f'beans_visible_{view}'] for r in rows])*100:.0f}% (mean); "
                  f"best footprint >=50% visible in {sum(r[f'best_visible_{view}'] >= .5 for r in rows)}/{len(rows)} scenes")
    sub = [r for r in rows if r['best_visible_ext'] >= .5]
    summary(sub, f'Scenes where the best footprint is >=50% visible from the external camera ({len(sub)})')


def footprint_poly(q, bowl, K, T):
    u = q/np.linalg.norm(q); v = np.array([-u[1], u[0]])
    corners = [q + a*u + b*v for a, b in ((-.03, -.02), (.03, -.02), (.03, .02), (-.03, .02))]
    P = [np.r_[p, bowl.z_inner(np.hypot(*(p-bowl.center[:2])))] for p in corners]
    return project(np.array(P), K, T).astype(np.int32)


COLORS = [(255, 255, 0), (0, 165, 255), (255, 0, 255)]     # BGR: P1 cyan, P2 orange, P3 magenta


def draw(sd, s, bowl, best_set, best_q, overlay, out, with_wrist):
    panels = []
    views = [('ext', 'rgb.png', s['K'], s['T'])]
    if with_wrist:
        w = np.load(sd/'wrist.npz')
        views.append(('wrist', 'wrist.png', w['K'], w['T']))
    for view, fname, K, T in views:
        img = cv2.imread(str(sd/fname))
        beans = s['beans']
        for p in project(beans, K, T).astype(int):
            cv2.circle(img, tuple(p), 1, (255, 255, 255), -1)
        cv2.polylines(img, [footprint_poly(best_q, bowl, K, T)], True, (0, 255, 0), 2)
        cc = project(np.r_[bowl.center[:2], bowl.z_inner(0.)], K, T)[0].astype(int)
        cv2.drawMarker(img, tuple(cc), (200, 200, 200), cv2.MARKER_CROSS, 14, 2)
        for (v, kind, i), px in overlay.items():
            if v != view:
                continue
            mk = cv2.MARKER_TILTED_CROSS if kind == 'crop' else cv2.MARKER_STAR
            cv2.drawMarker(img, tuple(np.round(px).astype(int)), COLORS[i], mk, 16, 2)
        if view == 'ext':
            img = cv2.resize(img[100:340, 180:500], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        else:
            img = cv2.resize(img, (img.shape[1]*480//img.shape[0], 480))
        panels.append(img)
    cv2.imwrite(str(out/f'{sd.name}.jpg'), np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 88])


def summary(rows, title='All scenes'):
    print(f'### {title}')
    names = list(rows[0]['methods'].keys())
    best = np.array([r['best'] for r in rows]); med = np.array([r['median'] for r in rows])
    print(f'{len(rows)} scenes; best footprint mean {best.mean():.1f} beans, median location mean {med.mean():.1f}\n')
    print('| Method | Beans under point (mean) | % of best | Beats median loc. | Dist. to best (mm, median) | Dist. (px, median) | In bowl | Within 20 mm of best |')
    print('|---|---|---|---|---|---|---|---|')
    for n in names:
        ms = [r['methods'][n] for r in rows]
        cnt = np.array([m['count'] for m in ms], float)
        frac = np.array([m['frac_best'] for m in ms])
        beat = np.mean([m['count'] > r['median'] for m, r in zip(ms, rows)])
        dist = np.array([m['dist_mm'] for m in ms])
        dpx = [m['dist_px'] for m in ms if 'dist_px' in m]
        inb = np.mean([m['in_bowl'] for m in ms])
        near = np.mean(np.nan_to_num(dist, nan=1e9) <= 20)
        nop = sum(m.get('no_point', False) for m in ms)
        beat_s = '–' if 'expected' in n else f'{beat*100:.0f}%'
        near_s = '–' if 'expected' in n else f'{near*100:.0f}%'
        print(f'| {n}{f" ({nop} no point)" if nop else ""} | {cnt.mean():.1f} | {frac.mean()*100:.0f}% | {beat_s} | '
              f'{np.nanmedian(dist):.0f} | {np.median(dpx):.0f} | {inb*100:.0f}% | {near_s} |' if dpx else
              f'| {n} | {cnt.mean():.1f} | {frac.mean()*100:.0f}% | {beat_s} | {np.nanmedian(dist):.0f} | – | {inb*100:.0f}% | {near_s} |')


if __name__ == '__main__':
    main()
