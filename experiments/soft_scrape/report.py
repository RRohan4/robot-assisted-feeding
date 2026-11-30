"""Tables from out/grid.jsonl (run anywhere: pure json/numpy)."""
import json, sys
from pathlib import Path
import numpy as np
f = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent/'out/grid.jsonl')
R = [json.loads(l) for l in f.read_text().splitlines()]
KPS = sorted({r['kp'] for r in R}, reverse=True)
PR = sorted({r['press'] for r in R})
ERR = ['none', 'low10', 'high10']
JN = ['pan', 'lift', 'elbow', 'w.flex', 'w.roll']


def sel(**k):
    return [r for r in R if all(r.get(a) == b for a, b in k.items())]


def g(rs):   # grams, unplanned = 0
    return np.mean([r.get('grams', 0.) if r['planned'] else 0. for r in rs]) if rs else np.nan


def kpn(k):
    return f'×1/{round(1/k)}' if k < 1 else '×1'


def table(title, fn, rows, cols, rlab, clab):
    L = [f'**{title}**', '', '| ' + rlab + ' | ' + ' | '.join(clab(c) for c in cols) + ' |', '|---' * (len(cols)+1) + '|']
    for r in rows:
        L.append(f'| {r[1]} | ' + ' | '.join(fn(r[0], c) for c in cols) + ' |')
    return L + ['']


out = []
for lev, var in (('thin', 'drag'), ('thin', 'simclaw'), ('medium', 'drag')):
    rs = sel(lev=lev, variant=var)
    if not rs:
        continue
    ns = len({r['scene'] for r in rs})
    pl = [r for r in rs if r['planned']]
    out.append(f'### {lev}, {var} ({ns} scenes; {len({(r["scene"], r["press"], r["err"]) for r in pl})}/'
               f'{len({(r["scene"], r["press"], r["err"]) for r in rs})} plans feasible)')
    out.append('')
    for e in ERR:
        out += table(f'grams, tip error {e}', lambda k, p: f"{g(sel(lev=lev, variant=var, kp=k, press=p, err=e)):.2f}",
                     [(k, kpn(k)) for k in KPS], PR, 'kp \\ press', lambda p: f'{p*1e3:.0f} mm')
    for e in ERR:
        def fc(k, p):
            x = [r['f_ema'] for r in sel(lev=lev, variant=var, kp=k, press=p, err=e) if r['planned'] and 'f_ema' in r]
            return f"{np.median(x):.1f} / {np.max(x):.1f}" if x else '–'
        out += table(f'peak spoon–bowl normal force during insert+drag, 50 ms low-pass, N (median / max over scenes), tip error {e}', fc,
                     [(k, kpn(k)) for k in KPS], PR, 'kp \\ press', lambda p: f'{p*1e3:.0f} mm')
    def nz(k, p):
        x = sel(lev=lev, variant=var, kp=k, press=p)
        return f"{np.mean([r.get('grams', 0) > .3 for r in x if r['err'] == 'none']):.2f}"
    out += table('fraction of scenes with > 0.3 g (no tip error)', nz, [(k, kpn(k)) for k in KPS], PR, 'kp \\ press',
                 lambda p: f'{p*1e3:.0f} mm')
    # joint stats
    L = ['**peak |actuator force| / limit and peak |cmd − q| (rad) during insert+drag, median over scenes & presses, by kp × tip error**', '',
         '| kp | tip err | ' + ' | '.join(f'τ {j}' for j in JN[1:4]) + ' | ' + ' | '.join(f'err {j}' for j in JN[1:4]) + ' | frac drag at full press |',
         '|---' * 9 + '|']
    for k in KPS:
        for e in ERR:
            x = [r for r in sel(lev=lev, variant=var, kp=k, err=e) if r['planned'] and 'tq_s' in r]
            if not x:
                continue
            tq = np.median([r['tq_s'] for r in x], 0); pe = np.median([r['pe_s'] for r in x], 0)
            L.append(f'| {kpn(k)} | {e} | ' + ' | '.join(f'{v:.2f}' for v in tq[1:4]) + ' | ' + ' | '.join(f'{v:.3f}' for v in pe[1:4])
                     + f" | {np.mean([r['frac_press'] for r in x]):.2f} |")
    out += L + ['']
    nf = [r for r in pl if 'finite' in r and not r['finite']]
    out.append(f'non-finite worlds: {len(nf)}; GPU failures: {len([r for r in rs if r.get("gpu_fail")])}')
    out.append('')
print('\n'.join(out))
