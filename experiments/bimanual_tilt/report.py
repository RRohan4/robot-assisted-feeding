"""Tables for RESULTS.md from out/*.jsonl (run on Macchiato: needs bt for the tilt transforms).  python -u report.py"""
import json, sys, os
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bt                                                  # noqa: E402
OUT = bt.OUT
L = []


def p(s=''):
    L.append(s)


def load(f):
    f = OUT/f
    return [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []


def fmt(x, n=2):
    return '–' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{x:.{n}f}'


def pooling():
    """Per state: how far the beans moved downhill in the tilted settle, and how concentrated they end up."""
    P, base = bt.load_settled()
    z = np.load(OUT/'settled.npz')
    flat = dict(zip(z['base_names'], z['flat']))
    F = bt.load_fine()
    c0 = bt.T.geo()['bowl'].center
    rows = {}
    for (k, nm), pl in P.items():
        s = bt.STATES[bt.SKEY.index(k)]
        R, t = bt.tf_of(k)
        f0 = bt.tilt_pile(flat[nm], R, t)
        a = pl[:, 2] > -1
        d = np.r_[np.cos(np.deg2rad(s[2])), np.sin(np.deg2rad(s[2])), 0.]
        mv = (pl[a, :3] - f0[a, :3]) @ d                       # downhill (horizontal, toward the low side)
        loc = (pl[a, :3] + [c0[0], c0[1], 0] - t) @ R               # flat-bowl frame
        along = (loc[:, :2] - c0[:2]) @ d[:2]
        rho = np.hypot(*(loc[:, :2] - c0[:2]).T)
        wr = bt.T.geo()['bowl'].wall_radius(loc[:, 2])
        at_wall = (along > .5*rho) & (wr - rho < .02) if s[1] > 0 else (wr - rho < .02) & (along > .5*rho)
        h, X, Y = bt.bean_heights(F[(k, nm)], k)
        hh = h[np.isfinite(h)]
        rows.setdefault(k, []).append(dict(wall=float(np.mean(at_wall)), mv=np.median(mv)*1e3, mv20=float(np.mean(mv > .02)),
                                           low=float(np.mean(along > .035)), depth=float(np.percentile(hh, 99.5))*1e3 if len(hh) else 0.,
                                           n=int(a.sum())))
    return rows


def main():
    S1 = load('single.jsonl')
    pool = pooling() if (OUT/'settled.npz').exists() else {}
    keys = bt.SKEY
    p('## Exp 1a. Pooling in the fixed tilted bowl (settle 3 s; 25 scenes per state)')
    p()
    p('| state | median downhill move (mm) | beans moved > 20 mm | beans within 2 cm of the low wall | beans in the low outer band (> 35 mm from axis toward the low side) | pile depth p99.5 (mm) |')
    p('|---|---|---|---|---|---|')
    for k in keys:
        if k in pool:
            r = pool[k]
            p(f"| {k} | {np.mean([x['mv'] for x in r]):.1f} | {np.mean([x['mv20'] for x in r])*100:.0f}% | {np.mean([x['wall'] for x in r])*100:.0f}% | "
              f"{np.mean([x['low'] for x in r])*100:.0f}% | {np.mean([x['depth'] for x in r]):.1f} |")
    p()
    if S1:
        p('## Exp 1b. Single scoops (25 scenes: thin 0-15 + near-empty 40/80/150 x 3)')
        p()
        p('Scrape = floor-following press 3 mm, 20% cap, alpha +4 deg; normal = transic base motion at real margins, stiff. '
          'Grams mean over all 25 scenes (unplannable = 0 g); N = peak spoon-bowl force (50 ms filtered) median / max over '
          'simulated scenes; frac press = planned drag waypoints at full press (scrape).')
        p()
        p('| state | scrape default: g · N · planned | scrape pool: g · N · planned | scrape frac press (def / pool) | normal default: g · planned | normal pool: g · planned |')
        p('|---|---|---|---|---|---|')
        for k in keys:
            cells = []
            for kind, cond in (('scrape', 'default'), ('scrape', 'pool')):
                rr = [r for r in S1 if r['state'] == k and r['kind'] == kind and r['cond'] == cond]
                sim = [r for r in rr if r.get('planned') and r.get('f_ema') is not None]
                g = np.mean([r['grams'] for r in rr]) if rr else np.nan
                f = [r['f_ema'] for r in sim]
                cells.append(f"{fmt(g)} · {fmt(np.median(f) if f else None, 1)} / {fmt(max(f) if f else None, 1)} · {len(sim)}/{len(rr)}")
            fp = []
            for cond in ('default', 'pool'):
                rr = [r for r in S1 if r['state'] == k and r['kind'] == 'scrape' and r['cond'] == cond and r.get('frac_press') is not None]
                fp.append(fmt(np.mean([r['frac_press'] for r in rr]) if rr else None))
            cells.append(' / '.join(fp))
            for cond in ('default', 'pool'):
                rr = [r for r in S1 if r['state'] == k and r['kind'] == 'normal' and r['cond'] == cond]
                g = np.mean([r['grams'] for r in rr]) if rr else np.nan
                cells.append(f"{fmt(g)} · {sum(bool(r.get('planned')) for r in rr)}/{len(rr)}")
            p(f'| {k} | ' + ' | '.join(cells) + ' |')
        p()
        p('By fill (scrape, best entry rule per state; grams):')
        p()
        groups = [('thin', lambda n: n.startswith('thin')), ('ne40', lambda n: n.startswith('ne40')),
                  ('ne80', lambda n: n.startswith('ne80')), ('ne150', lambda n: n.startswith('ne150'))]
        p('| state | ' + ' | '.join(f'{g} def / pool' for g, _ in groups) + ' |')
        p('|---|' + '---|'*len(groups))
        for k in keys:
            cells = []
            for g, fn in groups:
                v = []
                for cond in ('default', 'pool'):
                    rr = [r for r in S1 if r['state'] == k and r['kind'] == 'scrape' and r['cond'] == cond and fn(r['scene'])]
                    v.append(fmt(np.mean([r['grams'] for r in rr]) if rr else None))
                cells.append(' / '.join(v))
            p(f'| {k} | ' + ' | '.join(cells) + ' |')
        p()
    SQ = load('seq.jsonl')
    if SQ:
        R = max(r['round'] for r in SQ) + 1
        p(f'## Exp 1c. Emptying sequences ({R} scoops, scrape with the 20% cap; lifted/spilled beans removed, re-settled in the tilted bowl by the hold between scoops)')
        p()
        p('| state | entry | g/scoop rounds 1..R (mean over scenes) | total g/scene | beans left / start (all 25 scenes) | thin only: left / start | force median / max |')
        p('|---|---|---|---|---|---|---|')
        best = []
        for k in keys:
            for c in ('default', 'pool'):
                rr = [r for r in SQ if r['state'] == k and r['cond'] == c]
                if not rr:
                    continue
                gs = [np.mean([r['grams'] for r in rr if r['round'] == i]) for i in range(R)]
                last = [r for r in rr if r['round'] == R - 1]
                n0 = sum(r['n0'] for r in last); nl = sum(r['n_after'] for r in last)
                th = [r for r in last if r['scene'].startswith('thin')]
                f = [r['f_ema'] for r in rr if r.get('f_ema') is not None]
                p(f"| {k} | {c} | {', '.join(f'{g:.2f}' for g in gs)} | {sum(gs):.1f} | {nl}/{n0} ({nl/max(n0,1)*100:.0f}%) | "
                  f"{sum(r['n_after'] for r in th)}/{sum(r['n0'] for r in th)} ({sum(r['n_after'] for r in th)/max(sum(r['n0'] for r in th),1)*100:.0f}%) | "
                  f"{fmt(np.median(f) if f else None, 1)} / {fmt(max(f) if f else None, 1)} |")
                best.append((nl/max(n0, 1), k, c))
        p()
        best.sort()
        p('Lowest fraction left: ' + ', '.join(f'{k}/{c} {x*100:.0f}%' for x, k, c in best[:6]))
        p()
    RE = load('reach.jsonl')
    if RE:
        p('## Exp 2. Second-arm reachability and statics')
        p()
        p('Margin = 1 − max over the tilt path of |tau|/limit (leader limits for hook/press, follower for grip), ceramic bowl '
          '0.312 kg + 75 g beans. Clearance = min distance between the second arm and the scooper over the scooper\'s planned '
          'scrapes in that tilt state (up to 25 feasible library entries; negative = interpenetration); ok = fraction of '
          'entries with > 10 mm.')
        p()
        for th in (15., 20., 25.):
            p(f'### theta = {th:.0f} deg')
            p()
            p('| placement | mech | away | toward | sidep | sidem |')
            p('|---|---|---|---|---|---|')
            pls = sorted({r['placement'] for r in RE}, key=lambda x: (x[:-4], x[-4:]))
            for pl in pls:
                for mech in ('hookL', 'hookH', 'press', 'grip'):
                    cells = []
                    for dn in bt.DIRS:
                        r = next((r for r in RE if r['placement'] == pl and r['mech'] == mech and r['dir'] == dn and r['theta'] == th), None)
                        if r is None:
                            cells.append('–'); continue
                        if not r['reached']:
                            cells.append(f"✗ (max {r['theta_max']:.0f}°)"); continue
                        cl = r.get('clear_scoop_mm_min')
                        cells.append(f"m {r['margin_ceramic']:.2f} · cl {fmt(cl, 0)} mm ({fmt(r.get('clear_scoop_frac_ok'))}) · bowl {r['arm_bowl_mm']:.0f}")
                    p(f'| {pl} | {mech} | ' + ' | '.join(cells) + ' |')
            p()
        p('Forces and worst joint (theta 20, hookL / press / grip, one placement each where reached):')
        p()
        p('| placement | mech | dir | F sim bowl / ceramic / 500 g (N) | |tau| ceramic per joint (N m) | frac of limit | bowl mass sim (kg) |')
        p('|---|---|---|---|---|---|---|')
        for r in RE:
            if r['theta'] == 20. and r['reached'] and r['placement'] in ('across0.30', 'side+0.30', 'side-0.30', 'sbs+0.20'):
                p(f"| {r['placement']} | {r['mech']} | {r['dir']} | {r['F_sim']} / {r['F_ceramic']} / {r['F_heavy']} | {r['tau_ceramic']} | "
                  f"{r['frac_ceramic']} | {r['m_bowl_sim']:.3f} |")
        p()
        p('Motion check (residual of the least-squares joint velocity for each bowl motion; 0 = producible, 1 = impossible):')
        p()
        seen = set()
        p('| placement | mech | dir | ' + ' | '.join(['drag x', 'drag y', 'lift z', 'spin', 'tilt away', 'tilt toward', 'tilt sidep', 'tilt sidem']) + ' |')
        p('|---|---|---|' + '---|'*8)
        for r in RE:
            mc = r.get('motion_resid')
            key = (r['placement'], r['mech'], r['dir'])
            if mc and key not in seen and r['placement'] in ('across0.30', 'side+0.30', 'sbs+0.20') and r['mech'] in ('hookL', 'grip'):
                seen.add(key)
                vals = [mc.get(n) for n in ('drag x', 'drag y', 'lift z', 'spin (yaw about bowl axis)', 'tilt away', 'tilt toward', 'tilt sidep', 'tilt sidem')]
                p(f"| {r['placement']} | {r['mech']} | {r['dir']} | " + ' | '.join(fmt(v) for v in vals) + ' |')
        p()
    for f in sorted(OUT.glob('seq3_*.jsonl')):
        S3 = load(f.name)
        if not S3:
            continue
        p(f'## Exp 3. Two-arm sequence ({f.stem})')
        p()
        p('| variant | entry | theta cmd -> held (empty, CPU) | tilt after ramp / min / max in hold (deg) | slip (mm) | centre err vs nominal (mm) | g/scoop (mean) | beans left / start | arm2 max |tau| (N m) | arm2 saturated frac | hook F median (N) | spoon F max (N) |')
        p('|---|---|---|---|---|---|---|---|---|---|---|---|')
        for var in sorted({json.dumps(r['var']) for r in S3}):
            for en in ('default', 'pool'):
                rr = [r for r in S3 if json.dumps(r['var']) == var and r['entry_cond'] == en]
                if not rr:
                    continue
                g = np.mean([r['grams'] for r in rr], 0)
                p(f"| {var} | {en} | {rr[0].get('theta_cmd')} -> {rr[0].get('theta_cal')} | "
                  f"{np.median([r['tilt_after_ramp'] for r in rr]):.1f} / {np.min([r['tilt_min_hold'] for r in rr]):.1f} / {np.max([r['tilt_max_hold'] for r in rr]):.1f} | "
                  f"{np.median([r['slip_mm'] for r in rr]):.1f} (max {np.max([r['slip_mm'] for r in rr]):.1f}) | "
                  f"{np.median([r['centre_err_mm'] for r in rr]):.1f} | {', '.join(f'{x:.2f}' for x in g)} | "
                  f"{sum(r['n_left'][-1] for r in rr)}/{sum(r['n_left'][0] for r in rr)} | "
                  f"{np.round(np.max([r['arm2_tau_max'] for r in rr], 0), 2).tolist()} | {np.round(np.max([r['arm2_sat_frac'] for r in rr], 0), 3).tolist()} | "
                  f"{np.median([r['hook_f_med'] for r in rr]):.2f} | {np.median([r['spoon_f_max'] for r in rr]):.1f} |")
        p()
    (OUT/'tables.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
