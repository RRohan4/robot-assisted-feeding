"""Tables for thin_layer_fixes: python report.py out/  -> prints markdown."""
import json, sys
from pathlib import Path
import numpy as np

D = Path(sys.argv[1] if len(sys.argv) > 1 else 'out')
ERRS = ['none', 'low10', 'high10']


def load(name):
    p = D/name
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


def cname(k, c):
    ks = '×1' if k == 1 else f'×1/{round(1/k)}'
    cs = f'cap {abs(c)*100:.0f}%' + (' g-comp' if c < 0 else '')
    return f'kp {ks}, {cs}'


def ok(r):
    return r.get('planned') and not r.get('gpu_fail') and r.get('finite', True)


def cap_tables():
    R = [r for r in load('cap_grid.jsonl')]
    if not R:
        return
    cfgs = sorted({(r['kp'], r['cap']) for r in R}, key=lambda x: (-x[0], x[1] < 0, -abs(x[1])))
    for lev in ('thin', 'medium'):
        L = [r for r in R if r['lev'] == lev]
        ns = len({r['scene'] for r in L})
        npl = sum(ok(r) for r in L)
        print(f'\n### {lev} ({ns} scenes; {npl}/{len(L)} worlds planned+finite)\n')
        for pr in sorted({r['press'] for r in L}):
            print(f'\n**press {pr*1e3:.0f} mm**: grams mean; peak spoon–bowl force 50 ms filtered median / max (raw median);'
                  f' scenes with filtered peak < 5 N / < 8 N\n')
            print('| config | ' + ' | '.join(f'{e}: g' for e in ERRS) + ' | ' + ' | '.join(f'{e}: N filt med/max (raw)' for e in ERRS)
                  + ' | <5 N / <8 N (none, low10) |')
            print('|---' * (2*len(ERRS) + 2) + '|')
            for k, c in cfgs:
                cell = {e: [r for r in L if r['kp'] == k and r['cap'] == c and r['press'] == pr and r['err'] == e and ok(r)]
                        for e in ERRS}
                g = [f"{np.mean([r['grams'] for r in cell[e]]):.2f}" if cell[e] else '–' for e in ERRS]
                f = [f"{np.median([r['f_ema'] for r in cell[e]]):.1f} / {np.max([r['f_ema'] for r in cell[e]]):.1f} "
                     f"({np.median([r['f_scrape'] for r in cell[e]]):.0f})" if cell[e] else '–' for e in ERRS]
                fr = []
                for e in ('none', 'low10'):
                    x = np.array([r['f_ema'] for r in cell[e]])
                    fr.append(f"{np.mean(x < 5)*100:.0f}/{np.mean(x < 8)*100:.0f}%" if len(x) else '–')
                print(f'| {cname(k, c)} | ' + ' | '.join(g) + ' | ' + ' | '.join(f) + ' | ' + ', '.join(fr) + ' |')
        print(f'\n**{lev}: tip deflection (actual − FK(commanded)), median over scenes and presses, mm.** '
              'dz+ = held above command (by the floor), dz− = below command (sag / rotation), lift = lowest dz in the '
              'capped part of the lift (lag). Saturation = fraction of insert+drag steps at the cap (lift / elbow / wrist).\n')
        print('| config | err | dz+ | dz− | |dxy| | lift dz− | sat lift/elb/wr | τ peak lift/elb/wr |')
        print('|---|---|---|---|---|---|---|---|')
        for k, c in cfgs:
            for e in ERRS:
                x = [r for r in L if r['kp'] == k and r['cap'] == c and r['err'] == e and ok(r)]
                if not x:
                    continue
                md = lambda f: np.median([r[f] for r in x])*1e3
                sat = np.median([r['sat'][1:4] for r in x], 0)
                tq = np.median([r['tq_s'][1:4] for r in x], 0)
                print(f"| {cname(k, c)} | {e} | {md('dz_hi'):.1f} | {md('dz_lo'):.1f} | {md('dxy'):.1f} | {md('dz_lift'):.1f} | "
                      f"{'/'.join(f'{v:.2f}' for v in sat)} | {'/'.join(f'{v:.2f}' for v in tq)} |")
        print(f'\nlift-phase peak force (raw, median/max): ' + '; '.join(
            f"{cname(k, c)}: {np.median([r['f_lift'] for r in L if r['kp'] == k and r['cap'] == c and ok(r)]):.0f}/"
            f"{np.max([r['f_lift'] for r in L if r['kp'] == k and r['cap'] == c and ok(r)]):.0f} N" for k, c in cfgs))
        print(f"\nnon-finite worlds: {sum(1 for r in L if r.get('planned') and not r.get('finite', True))}; "
              f"GPU failures: {sum(1 for r in L if r.get('gpu_fail'))}")


def geo_tables():
    A, B = load('geo_thin.jsonl'), load('geo_full.jsonl')
    if not A:
        return
    F = json.loads((D/'feed.json').read_text()) if (D/'feed.json').exists() else {}
    des = []
    for r in A:
        if tuple(r['design']) not in des:
            des.append(tuple(r['design']))
    cfgs = sorted({(r['kp'], r['cap']) for r in A}, key=lambda x: (-x[0], -abs(x[1])))
    print('\n### Spoon geometry sweep (sideways mount, neck 31 mm)\n')
    print('Thin layer, floor-following at press %.0f mm, 16 scenes: grams mean (nominal / low10 / high10), peak filtered '
          'force median at low10, fraction of drag waypoints at full planned press, feasible entries of 35.\n'
          % (A[0]['press']*1e3))
    hdr = '| drop | bend | ' + ' | '.join(f'{cname(k, c)}: g none/low/high | N low10 med/max' for k, c in cfgs) + \
          ' | full press frac | entries feasible | full pile g (transic / win30 motion; planned) | feeding targets reachable: level / ±10° / ±20°; claw° at level |'
    print(hdr)
    print('|---' * (hdr.count('|') - 1) + '|')
    for d in des:
        X = [r for r in A if tuple(r['design']) == d]
        cells = []
        for k, c in cfgs:
            g = []
            for e in ERRS:
                y = [r['grams'] if ok(r) else 0. for r in X if r['kp'] == k and r['cap'] == c and r['err'] == e]
                g.append(f'{np.mean(y):.2f}' if y else '–')
            fl = [r['f_ema'] for r in X if r['kp'] == k and r['cap'] == c and r['err'] == 'low10' and ok(r)]
            cells.append('/'.join(g) + ' | ' + (f'{np.median(fl):.1f}/{np.max(fl):.1f}' if fl else '–'))
        P = [r for r in X if r.get('planned') and r['err'] == 'none' and r['kp'] == cfgs[0][0] and r['cap'] == cfgs[0][1]]
        fp = np.mean([r['frac_press'] for r in P]) if P else np.nan
        nf = np.mean([r['nfeas'] for r in X if r['err'] == 'none' and r['kp'] == cfgs[0][0] and r['cap'] == cfgs[0][1]])
        Y = [r for r in B if tuple(r['design']) == d]
        fu = []
        for mn in ('transic', 'win30'):
            z = [r for r in Y if r['motion'] == mn]
            fu.append(f"{np.mean([r['grams'] if ok(r) else 0. for r in z]):.1f} ({sum(ok(r) for r in z)}/{len(z)})" if z else '–')
        fd = next((v for k, v in F.items() if abs(json.loads(k)[0] - d[0]) < 1e-6 and abs(json.loads(k)[1] - d[1]) < 1e-6), None)
        fs = '–'
        if fd:
            lv = sum(any(a['elev'] == 0. for a in r['all']) for r in fd)
            an = sum(bool(r['all']) for r in fd)
            ca = [next(a['claw_deg'] for a in r['all'] if a['elev'] == 0.) for r in fd if any(a['elev'] == 0. for a in r['all'])]
            l10 = sum(any(abs(a['elev']) <= 10 for a in r['all']) for r in fd)
            fs = f"{lv}/9 / {l10}/9 / {an}/9 / " + (f"{np.median(ca):.0f}°" if ca else '–')
        print(f'| {d[0]*1e3:.0f} | {d[1]:.0f} | ' + ' | '.join(cells) + f' | {fp:.2f} | {nf:.0f} | {" / ".join(fu)} | {fs} |')


if __name__ == '__main__':
    cap_tables()
    geo_tables()
