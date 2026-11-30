"""Tables for RESULTS.md from ~/scrape_transic/out (run anywhere with numpy): python report.py OUT_DIR > tables.md"""
import json, sys
from pathlib import Path
import numpy as np

OUT = Path(sys.argv[1])


def jl(name):
    f = OUT/name
    return [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []


eps = {e['id']: e for e in json.loads((OUT/'episodes.json').read_text())}
TR = {}
for r in jl('trials.jsonl') + jl('eval.jsonl'):
    TR.setdefault(r['ep'], []).append(r)
preds = json.loads((OUT/'preds.json').read_text()) if (OUT/'preds.json').exists() else dict(residual={}, gate={})
train = json.loads((OUT/'train.json').read_text()) if (OUT/'train.json').exists() else {}
NOT = {'E1': 'E1', 'E2': 'E2', 'E1T': 'E1T', 'E2T': 'E2T'}


def searched(e):
    return any(r['tag'] == 'conf' for r in TR.get(e, []))


def runs(eid, tags):
    return [r for r in TR.get(eid, []) if r['tag'] in tags]


def oracle_runs(eid):
    rs = TR.get(eid, [])
    sel = [r for r in rs if r['tag'] in ('base', 'heur', 'rand', 'cem')]
    if not sel:
        return []
    b = max(sel, key=lambda r: r['score'])
    return [b] + [r for r in rs if r['tag'] == 'conf']


def policy_runs(eid, pol):
    if pol == 'base':
        return runs(eid, ('base', 'base_j'))
    if pol == 'heur':
        return runs(eid, ('heur', 'heur_j'))
    if pol == 'oracle':
        return oracle_runs(eid)
    if pol.startswith('gate'):
        name = pol.split(':')[1]
        p = preds['gate'].get(eid, {}).get(name)
        if p is None:
            return []
        return runs(eid, (name, name + '_j')) if p > .5 else runs(eid, ('base', 'base_j'))
    return runs(eid, (pol, pol + '_j'))


def cell(ids, pol):
    g, f, n = [], [], 0
    for i in ids:
        rs = policy_runs(i, pol)
        if not rs:
            continue
        n += 1
        g.append(np.mean([r['grams'] for r in rs]))
        f += [r['f_ema'] for r in rs if r.get('f_ema') is not None]
    if not n:
        return None
    return dict(n=n, g=float(np.mean(g)), se=float(np.std(g)/np.sqrt(max(n, 1))),
                fmed=float(np.median(f)) if f else float('nan'), fmax=float(np.max(f)) if f else float('nan'))


def fmt(c):
    if c is None:
        return '–'
    return f"{c['g']:.2f} ± {c['se']:.2f} · {c['fmed']:.1f} / {c['fmax']:.1f} N"


def ids_of(typ, test=True):
    return [i for i, e in eps.items() if e['typ'] == typ and (e['test'] or not test) and searched(i)]


print('## Main table (thin, held-out test scenes)\n')
print('Grams mean ± s.e. over episodes (each episode = mean of 2 runs: exact + ±1.5 mm entry jitter; oracle = best edit '
      '+ 2 confirmation re-runs) · peak spoon–bowl force, 50 ms filtered, median / max over runs.\n')
print('| condition | n | no error | with injected error |')
print('|---|---|---|---|')
rows = [('1. Base (default entry)', 'base', ('E1', 'E2')),
        ('2. Base + depth-rule aiming', 'heur', ('E1', 'E2')),
        ('3. Base + touch-off (modelled)', 'base', ('E1T', 'E2T')),
        ('3b. Depth rule + touch-off', 'heur', ('E1T', 'E2T')),
        ('4a. Oracle (privileged search)', 'oracle', ('E1', 'E2')),
        ('4b. Oracle + touch-off', 'oracle', ('E1T', 'E2T')),
        ('5a. Residual (all train eps)', 'rall', ('E1', 'E2')),
        ('5a. Residual + gate', 'gate:rall', ('E1', 'E2')),
        ('5a. Mean correction, no observation', 'mean', ('E1', 'E2')),
        ('5b. Residual + touch-off', 'rall', ('E1T', 'E2T')),
        ('5b. Residual + gate + touch-off', 'gate:rall', ('E1T', 'E2T')),
        ('5b. Mean correction + touch-off', 'mean', ('E1T', 'E2T')),
        ('6a. Noisy-label residual', 'noisy_rall', ('E1', 'E2')),
        ('6b. Noisy-label residual + touch-off', 'noisy_rall', ('E1T', 'E2T'))]
for name, pol, (a, b) in rows:
    ca, cb = cell(ids_of(a), pol), cell(ids_of(b), pol)
    print(f"| {name} | {ca['n'] if ca else 0} | {fmt(ca)} | {fmt(cb)} |")

print('\n### All 4 search conditions on every scene (train + test; base / depth rule / oracle only)\n')
print('| condition | n | no error | with injected error |')
print('|---|---|---|---|')
for name, pol, (a, b) in rows[:6]:
    ca, cb = cell(ids_of(a, False), pol), cell(ids_of(b, False), pol)
    print(f"| {name} | {ca['n'] if ca else 0} | {fmt(ca)} | {fmt(cb)} |")

print('\n### Injected-error episodes split by the effective vertical error (floor belief + tip dz; > 0 = real spoon higher '
      'than planned), all scenes\n')
print('| split | n | base | base + touch-off | oracle | oracle + touch-off |')
print('|---|---|---|---|---|---|')
for lab, f in (('spoon higher (e > +3 mm)', lambda v: v > .003), ('|e| ≤ 3 mm', lambda v: abs(v) <= .003),
               ('spoon lower (e < −3 mm)', lambda v: v < -.003)):
    I2 = [i for i in ids_of('E2', False) if f(eps[i]['err']['floor'] + eps[i]['err']['tip'][1])]
    I2T = [i.replace('E2', 'E2T') for i in I2 if searched(i.replace('E2', 'E2T'))]
    c = [cell(I2, 'base'), cell(I2T, 'base'), cell(I2, 'oracle'), cell(I2T, 'oracle')]
    print(f"| {lab} | {len(I2)} | " + ' | '.join(f"{x['g']:.2f}" if x else '–' for x in c) + ' |')

print('\n## Data efficiency (test scenes, grams; residual alone and with gate)\n')
print('| family | train eps | residual: no err / err | + gate: no err / err | gate test acc |')
print('|---|---|---|---|---|')
for fam, (a, b) in (('nt', ('E1', 'E2')), ('t', ('E1T', 'E2T'))):
    fi = train.get('fams', {}).get(fam, {})
    for name, f in fi.get('fits', {}).items():
        if name.startswith('noisy'):
            continue
        r = [cell(ids_of(x), name) for x in (a, b)]
        gq = [cell(ids_of(x), f'gate:{name}') for x in (a, b)]
        print(f"| {'no touch-off' if fam == 'nt' else 'touch-off'} | {f['n']} | "
              f"{' / '.join(f'{x['g']:.2f}' if x else '–' for x in r)} | {' / '.join(f'{x['g']:.2f}' if x else '–' for x in gq)} | "
              f"{f['gate_test_acc'] if f['gate_test_acc'] is None else round(f['gate_test_acc'], 2)} |")
    m = [cell(ids_of(x), 'mean') for x in (a, b)]
    print(f"| {'no touch-off' if fam == 'nt' else 'touch-off'} | mean (no obs) | {' / '.join(f'{x['g']:.2f}' if x else '–' for x in m)} | | |")
for fam, fi in train.get('fams', {}).items():
    print(f"\n- {fam}: n_train {fi['n_train']}, labels non-zero {fi['label_nonzero']:.2f}, gate positives train "
          f"{fi['gate_pos_train']:.2f} / test {fi['gate_pos_test']}, mean correction {fi['mean_correction']}")

print('\n## Noisy labels (test scenes, grams no err / err)\n')
print('| family | clean residual (all) | noisy residual (all) | noisy residual (50) |')
print('|---|---|---|---|')
for fam, (a, b) in (('no touch-off', ('E1', 'E2')), ('touch-off', ('E1T', 'E2T'))):
    out = []
    for pol in ('rall', 'noisy_rall', 'noisy_r50'):
        c = [cell(ids_of(x), pol) for x in (a, b)]
        out.append(' / '.join(f"{x['g']:.2f}" if x else '–' for x in c))
    print(f'| {fam} | ' + ' | '.join(out) + ' |')

print('\n## Oracle best edits (normalised, mean over episodes whose confirmed best beats base by ≥ 0.3 g)\n')
NAMES = ['dx', 'dy', 'dir', 'sweep', 'press', 'alpha', 'extra', 'timing']
print('| type | n improved / n | ' + ' | '.join(NAMES) + ' |')
print('|---|---|' + '---|'*len(NAMES))
for typ in ('E1', 'E1T', 'E2', 'E2T'):
    D, n = [], 0
    for i in ids_of(typ, False):
        n += 1
        o = oracle_runs(i)
        if np.mean([r['grams'] for r in o]) >= np.mean([r['grams'] for r in policy_runs(i, 'base')] or [0]) + .3:
            D.append(o[0]['d'])
    if D:
        print(f'| {typ} | {len(D)} / {n} | ' + ' | '.join(f'{x:+.2f}' for x in np.mean(D, 0)) + ' |')

seq = jl('seq.jsonl')
if seq:
    print('\n## Emptying sequences (16 held-out thin scenes, one fixed E2 error draw per scene except base_none)\n')
    conds = list(dict.fromkeys(r['cond'] for r in seq))
    R = max(r['round'] for r in seq) + 1
    print('| condition | g / scoop by round (mean over scenes) | total g | beans left after ' + str(R) + ' | force median / max |')
    print('|---|---|---|---|---|')
    for c in conds:
        L = [r for r in seq if r['cond'] == c]
        g = [np.mean([r['grams'] for r in L if r['round'] == k]) for k in range(R)]
        last = [r for r in L if r['round'] == R - 1]
        n0 = sum(r['n0'] for r in last)
        left = sum(r['n_after'] for r in last)
        f = [r['f_ema'] for r in L if r.get('f_ema') is not None]
        print(f"| {c} | {', '.join(f'{x:.2f}' for x in g)} | {sum(r['grams'] for r in L)/len(last):.1f} g/scene | "
              f"{left} / {n0} ({100*left/max(n0, 1):.0f}%) | {np.median(f):.1f} / {np.max(f):.1f} N |")

med = jl('medium.jsonl')
if med:
    print('\n## Medium piles (secondary, 8 scenes, 1 run each)\n')
    print('| type | base: g · N med/max | depth rule: g · N |')
    print('|---|---|---|')
    for typ in ('E1', 'E2', 'E1T', 'E2T'):
        out = []
        for tag in ('base', 'heur'):
            L = [r for r in med if r['ep'].startswith(f'M{typ}_') and r['tag'] == tag]
            f = [r['f_ema'] for r in L if r.get('f_ema') is not None]
            out.append(f"{np.mean([r['grams'] for r in L]):.2f} · {np.median(f) if f else float('nan'):.1f}/{max(f) if f else float('nan'):.1f}"
                       if L else '–')
        print(f'| {typ} | ' + ' | '.join(out) + ' |')

tk = jl('tchk.jsonl')
if tk:
    print('\n## Rendered wrist touch-off check on thin layers (base scrape, frames every 50 ms over insert + drag)\n')
    print('| tip error | n | fired < 0.9 | fired < 0.95 | min tip-band visibility (median) | frames with spoon–bean contact | '
          'frames with spoon–floor contact |')
    print('|---|---|---|---|---|---|---|')
    for c in ('none', 'low10', 'high10'):
        L = [r for r in tk if r['cond'] == c]
        mv = [min([f['tipvis_rgb'] for f in r['frames'] if np.isfinite(f['tipvis_rgb'])] or [1.]) for r in L]
        f9 = sum(m < .9 for m in mv); f95 = sum(m < .95 for m in mv)
        cb = sum(any(f['c_bean'] for f in r['frames']) for r in L)
        cf = sum(any(f['c_floor'] for f in r['frames']) for r in L)
        print(f'| {c} | {len(L)} | {f9} | {f95} | {np.median(mv):.2f} | {cb} eps | {cf} eps |')
