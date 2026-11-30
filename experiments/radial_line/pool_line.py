"""Which bowl tilt lines the beans up RADIALLY (along the line out from the spoon-arm base), so one outward drag of the
spoon runs along the whole pool (Rohan, Nov 29).

Beans only, no spoon: the few-bean simulator (experiments/few_beans/sim.py, real bowl profile, bowl resting on the
table on its foot) tilts the bowl with the low side at `az` deg from the radial line (0 = far side, 90 = left seen
from the spoon arm, 180 = toward the spoon arm), optionally pools first at a higher tilt, then the score is taken at
each scoop tilt on the way down (the bowl arm lowers in one go on the robot too).

Score (the drag corridor): the best straight drag line through the spoon-arm base (any bearing) whose corridor, one
dish wide (4 cm), holds the most beans; the line must stay `--reach` m from the bowl's axis so the dish fits inside
the wall. Reported: share of beans in that corridor, the corridor's offset from the bowl centre, and the pool's
length along the line.

    python experiments/radial_line/pool_line.py --name p1 [--workers 10] [--seeds 4]
Results: outputs/radial_line/<name>.jsonl, <name>.txt (ends with DONE)."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'experiments/few_beans')]
OUT = ROOT/'outputs/radial_line'
DISH_W = .040                                   # printed spoon dish width (config/scoop_real.json spoon.width)
_SIM = {}


def corridor(B, centre, reach, w=DISH_W):
    """Best drag line through the spoon base (origin) for bean xy B: (share inside, offset of the line from the bowl
    centre (m, + = left seen from the base), length of the pool along the line (m), bearing deg vs the bowl's radial)."""
    if len(B) == 0:
        return 0., 0., 0., 0.
    b0 = np.arctan2(centre[1], centre[0]); dist = np.linalg.norm(centre)
    best = (-1, 0., 0., 0.)
    for db in np.radians(np.arange(-12., 12.01, .25)):
        u = np.array([np.cos(b0 + db), np.sin(b0 + db)]); n = np.array([-u[1], u[0]])
        off = float(centre @ n)                 # signed distance of the line from the bowl centre (sign: left of the line... flip below)
        if abs(off) > reach:
            continue
        lat = B @ n
        inside = np.abs(lat) < w/2
        k = int(inside.sum())
        if k > best[0]:
            along = B[inside] @ u
            best = (k, -off, float(along.max() - along.min()) if k else 0., float(np.degrees(db)))
    return best[0]/len(B), best[1], best[2], best[3]


def job(j):
    from sim import FewBeanSim
    import trace as T
    key = (j['beans'], tuple(j['bowl']))
    if key not in _SIM:
        _SIM[key] = FewBeanSim(j['beans'], 0., 0., bowl_xy=j['bowl'], seed=0, render=False)
    sim = _SIM[key]
    t0 = time.time()
    sim.set_tilt(0., j['az']); sim.reset(j['seed'])
    centre = np.array(j['bowl'], float)
    out = []
    pool = j['pool']
    tilts = sorted(j['tilts'], reverse=bool(pool))
    if pool:
        T.ramp_tilt(sim, j['az'], pool); sim.step_for(.6)
    for th in tilts:
        T.ramp_tilt(sim, j['az'], th); sim.step_for(1.)
        bp = sim.sc.bean_positions()
        ok = np.isfinite(sim.tb.inner_z(bp[:, :2])) & (bp[:, 2] < sim.tb.center[2] + .01)
        B = bp[ok, :2]
        centre = np.array(sim.tb.center[:2], float)              # the tilted bowl's own axis (it rocks on its foot)
        rec = dict(az=j['az'], pool=pool, tilt=th, beans=j['beans'], seed=j['seed'], n=int(ok.sum()))
        for reach in j['reaches']:
            s, off, length, db = corridor(B, centre, reach)
            rec[f'r{int(reach*1e3)}'] = dict(share=round(s, 3), off_mm=round(off*1e3), len_mm=round(length*1e3), bearing=round(db, 1))
        # how far the pool's centroid sits from the bowl centre, in radial / lateral terms (mm)
        r_hat = centre/np.linalg.norm(centre); l_hat = np.array([-r_hat[1], r_hat[0]])
        c = B.mean(0) - centre if len(B) else np.zeros(2)
        rec.update(cen_rad_mm=round(float(c @ r_hat)*1e3), cen_lat_mm=round(float(c @ l_hat)*1e3))
        out.append(rec)
    for r in out:
        r['t'] = round(time.time() - t0, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--seeds', type=int, default=4)
    ap.add_argument('--az', default='0,15,30,45,60,75,90,105,120,135,150,165,180,-45,-90')
    ap.add_argument('--pools', default='0,30,45')
    ap.add_argument('--tilts', default='8,12,17,22')
    ap.add_argument('--beans', default='3,5,10,20')
    ap.add_argument('--bowl', default='0.39,-0.02', help="bowl centre, spoon-arm frame (today's runs)")
    ap.add_argument('--reaches', default='0.04,0.05')
    a = ap.parse_args()
    import multiprocessing as mp
    OUT.mkdir(parents=True, exist_ok=True)
    fl = lambda s: [float(v) for v in s.split(',')]
    jobs = [dict(az=az, pool=p, tilts=fl(a.tilts), beans=int(n), seed=1000*s + int(n), bowl=fl(a.bowl), reaches=fl(a.reaches))
            for n in fl(a.beans) for az in fl(a.az) for p in fl(a.pools) for s in range(a.seeds)]
    t0 = time.time(); res = []
    with open(OUT/f'{a.name}.jsonl', 'a') as log, mp.get_context('spawn').Pool(a.workers) as pool:
        for i, rs in enumerate(pool.imap_unordered(job, jobs, chunksize=1)):
            for r in rs:
                log.write(json.dumps(r) + '\n')
            log.flush(); res += rs
            if i % 20 == 0:
                (OUT/f'{a.name}.txt').write_text(f'{i + 1}/{len(jobs)} jobs, {time.time() - t0:.0f} s\n')
    (OUT/f'{a.name}.txt').write_text(summary(res) + f'\n{len(jobs)} jobs, {time.time() - t0:.0f} s\nDONE\n')
    print((OUT/f'{a.name}.txt').read_text())


def summary(res, key='r50'):
    lines = [f'share of beans in the best radial drag corridor (4 cm wide, line within {key[1:]} mm of the bowl axis); mean over beans 3/5/10/20 and seeds',
             f"{'az':>5} {'pool':>5} " + ''.join(f'{"tilt " + str(int(t)):>10}' for t in sorted({r['tilt'] for r in res})) + '   offset mm  len mm (best tilt)']
    for az in sorted({r['az'] for r in res}):
        for p in sorted({r['pool'] for r in res}):
            row = f'{az:>5.0f} {p:>5.0f} '
            best = None
            for t in sorted({r['tilt'] for r in res}):
                rs = [r for r in res if r['az'] == az and r['pool'] == p and r['tilt'] == t]
                s = np.mean([r[key]['share'] for r in rs]) if rs else np.nan
                row += f'{100*s:>9.0f}%'
                if rs and (best is None or s > best[0]):
                    best = (s, np.mean([r[key]['off_mm'] for r in rs]), np.mean([r[key]['len_mm'] for r in rs]))
            lines.append(row + (f'   {best[1]:>+8.0f}  {best[2]:>6.0f}' if best else ''))
    return '\n'.join(lines)


if __name__ == '__main__':
    main()
