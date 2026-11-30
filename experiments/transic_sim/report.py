"""Collect E1-E4 into RESULTS.md (numpy only; safe to run on a partial run).  python report.py [OUT_DIR]"""
import json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE/'out'
LEVELS = ['thin', 'medium', 'full']
NAMES = ['dx', 'dy', 'insert', 'sweep', 'alpha', 'extra_pitch', 'timing', 'margin']


def jl(f):
    return [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []


def by_ep(recs):
    d = {}
    for r in recs:
        d.setdefault(r['ep'], []).append(r)
    return d


def ep_stats(rs):
    g = lambda *t: [r['grams'] for r in rs if r['tag'] in t]
    sel = [r for r in rs if r['tag'] in ('base', 'heur', 'rand', 'cem')]
    if not sel:
        return None
    b = max(sel, key=lambda r: r['score'])
    conf = g('conf')
    hp = [r for r in rs if r['tag'] in ('heur', 'heur_j') and r['planned']]
    base = np.mean(g('base', 'base_j')) if g('base', 'base_j') else 0.
    return dict(base=base, heur=float(np.mean([r['grams'] for r in hp])) if hp else base, heur_feasible=bool(hp),
                med=float(np.median(g('rand'))) if g('rand') else 0., best=b['grams'], best_d=np.array(b['d']),
                conf=float(np.mean([b['grams']] + conf)) if conf else None, n=len(rs), max=max(r['grams'] for r in rs),
                n_rand=len(g('rand')), aborts=sum(r['abort'] >= 0 for r in rs if r['planned']),
                n_sim=sum(r['planned'] for r in rs))


def m(x):
    x = [v for v in x if v is not None]
    return f'{np.mean(x):.1f}' if x else '–'


def main():
    L = [f'# TRANSIC-style correction pilot (sim only) — auto-written {time.strftime("%Y-%m-%d %H:%M")}', '',
         '**Everything here is MuJoCo Warp sim (capsule beans), not the robot.** Chosen sideways spoon (drop 10 mm, '
         'bend 20°, neck 31 mm), bowl 0.30 m, base plan = existing classical planner at real margins 15/20 mm. '
         'Edits: entry dx/dy ±20 mm, insert ±12 mm (down to 10 mm *above* the believed surface), sweep ±20 mm, '
         'α ±10°, extra pitch ±8°, timing ±0.4, margin level real→sim (4/6 mm). Oracle = privileged search in sim: '
         'base ×2, wrist-heuristic entry ×2, ~20 random feasible edits, ~16 CEM edits, best edit re-run twice with ±1 mm '
         'entry jitter ("confirmed" = mean of the 3 runs; "best" alone is a max over ~40 noisy trials and reads high). '
         'Grams = beans >2 cm above the rim after the hold; contact aborts → 0 g. The wrist-heuristic entry (pilot: 60×40 mm footprint '
         'with the most bean height, here limited to ±20 mm from the base) is shrunk ×0.66/×0.33 towards the base if infeasible and falls '
         'back to the base plan if still infeasible (same rule as the learned residual).', '']
    E1eps = {e['id']: e for e in json.loads((OUT/'E1_episodes.json').read_text())} if (OUT/'E1_episodes.json').exists() else {}
    E2eps = {e['id']: e for e in json.loads((OUT/'E2_episodes.json').read_text())} if (OUT/'E2_episodes.json').exists() else {}
    T1, T2 = by_ep(jl(OUT/'E1_trials.jsonl')), by_ep(jl(OUT/'E2_trials.jsonl'))
    F = {}
    for x in ('E1', 'E2'):
        for r in jl(OUT/f'{x}_feasible.jsonl'):
            a = F.setdefault(r['ep'], [0, 0]); a[0] += r['tried']; a[1] += r['feasible']
    S1 = {k: ep_stats(v) for k, v in T1.items()}
    # ---------------- E1
    L += ['## E1 — correction ceiling (no injected error)', '',
          '| fill | episodes (finished) | base plannable | base g | wrist-heuristic entry g (feasible eps) | median random edit g | best edit g | best confirmed g | episodes where confirmed ≥ base+1 g | feasible edits / tried | max single scoop g | aborts / sims |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|']
    best_d = {}
    for lev in LEVELS:
        ids = [i for i, e in E1eps.items() if e['level'] == lev]
        st = [S1[i] for i in ids if S1.get(i)]
        fin = [s for s in st if s['conf'] is not None]
        if not st:
            continue
        fe = np.sum([F.get(i, [0, 0]) for i in ids], 0)
        L.append(f"| {lev} | {len(ids)} ({len(fin)}) | {sum(E1eps[i]['base_planned'] for i in ids)}/{len(ids)} | {m([s['base'] for s in st])} | "
                 f"{m([s['heur'] for s in st])} ({sum(s['heur_feasible'] for s in st)}) | {m([s['med'] for s in st])} | {m([s['best'] for s in st])} | {m([s['conf'] for s in fin])} | "
                 f"{sum(s['conf'] >= s['base'] + 1 for s in fin)}/{len(fin)} | {fe[1]}/{fe[0]} | {max(s['max'] for s in st):.1f} | "
                 f"{sum(s['aborts'] for s in st)}/{sum(s['n_sim'] for s in st)} |")
        best_d[lev] = np.array([s['best_d'] for s in fin]) if fin else None
    thin = [S1[i] for i, e in E1eps.items() if e['level'] == 'thin' and S1.get(i) and S1[i]['conf'] is not None]
    if thin:
        c = np.mean([s['conf'] for s in thin])
        L += ['', f"**Thin layer verdict:** best confirmed edit {c:.1f} g (max single scoop {max(s['max'] for s in thin):.1f} g) — "
              + ('**no edit within this motion family rescues a single layer; the motion family is the bottleneck** '
                 '(E3/E4 conclusions should be read on medium/full).' if c < 2 else 'some edits do pick up a thin layer; see the edit table below.')]
    if best_d:
        L += ['', 'Mean best edit per fill (normalised units, ±1 = full range; margin 0 = real, 1 = sim):', '',
              '| fill | ' + ' | '.join(NAMES) + ' |', '|---' * (len(NAMES) + 1) + '|']
        for lev, d in best_d.items():
            if d is not None and len(d):
                L.append(f'| {lev} | ' + ' | '.join(f'{v:+.2f}' for v in d.mean(0)) + ' |')
    # ---------------- E2
    S2 = {k: ep_stats(v) for k, v in T2.items()}
    if S2:
        L += ['', '## E2 — injected real-world error (unknown to the planner)', '',
              'Per episode: tip offset radial U(±4) mm and vertical U(±10) mm (IK model error), believed surface U(±5) mm, '
              'bowl position U(±10) mm in x and y. Same scenes as E1. Recovery = (best confirmed under error − base under error) '
              '/ (E1 base − base under error), when the base lost ≥ 0.5 g.', '',
              '| fill | episodes | E1 base g | base under error g | heuristic entry g | best confirmed under error g | E1 best confirmed g | base loss g | recovered by search g | recovery of the loss |',
              '|---|---|---|---|---|---|---|---|---|---|']
        for lev in LEVELS:
            ids = [i for i, e in E2eps.items() if e['level'] == lev and S2.get(i) and S2[i]['conf'] is not None]
            if not ids:
                continue
            nom = [S1.get(f"E1_{lev}_{E2eps[i]['scene']:02d}") for i in ids]
            b2 = np.mean([S2[i]['base'] for i in ids]); b1 = np.mean([n['base'] for n in nom if n])
            c2 = np.mean([S2[i]['conf'] for i in ids]); c1 = m([n['conf'] for n in nom if n])
            loss = b1 - b2
            L.append(f"| {lev} | {len(ids)} | {b1:.1f} | {b2:.1f} | {m([S2[i]['heur'] for i in ids])} | {c2:.1f} | {c1} | {loss:.1f} | "
                     f"{c2 - b2:.1f} | {(c2 - b2)/loss*100:.0f}% |" if loss >= .5 else
                     f"| {lev} | {len(ids)} | {b1:.1f} | {b2:.1f} | {m([S2[i]['heur'] for i in ids])} | {c2:.1f} | {c1} | {loss:.1f} | {c2 - b2:.1f} | (no loss) |")
        L += ['', 'Base under error, split by the vertical tip error (sag = tip lower than the model):', '',
              '| fill | tip lower (sag) | tip higher | surface seen high | surface seen low |', '|---|---|---|---|---|']
        for lev in LEVELS:
            ids = [i for i, e in E2eps.items() if e['level'] == lev and S2.get(i)]
            if not ids:
                continue
            sp = lambda f: m([S2[i]['base'] for i in ids if f(E2eps[i]['err'])])
            L.append(f"| {lev} | {sp(lambda e: e['tip'][1] < 0)} | {sp(lambda e: e['tip'][1] >= 0)} | "
                     f"{sp(lambda e: e['surf'] > 0)} | {sp(lambda e: e['surf'] <= 0)} |")
    # ---------------- E3
    P = json.loads((OUT/'e3_preds.json').read_text()) if (OUT/'e3_preds.json').exists() else None
    T3 = by_ep(jl(OUT/'E3_trials.jsonl'))
    if P and T3:
        info = json.loads((OUT/'e3_train.json').read_text())
        allS = {**S1, **S2}
        L += ['', '## E3 — TRANSIC-style residual + gate (held-out scenes)', '',
              f"Training episodes (scenes with index % 4 ≠ 3, E1 + E2): {info['n_train']}; held-out test episodes: {info['n_test']}. "
              'Observation: wrist depth heightmap from the look pose (32×32, 5 mm cells around the *believed* bowl centre, '
              '1.5 mm depth noise) + believed surface, base insert, base entry, base-plannable flag. Residual: 3-layer CNN, '
              'tanh outputs, zero-initialised last layer; target = oracle best edit if it beat the base by ≥ 1 g, else 0. '
              'Gate: same CNN, predicts "base < 75% of reachable and ≥ 1 g under it". Every learned plan is run twice (±1 mm jitter). '
              'An infeasible predicted edit is shrunk towards the base (×0.66, ×0.33, 0).', '']

        def gm(i, tag):
            v = [r['grams'] for r in T3.get(i, []) if r['tag'] in (tag, tag + '_j')]
            return np.mean(v) if v else None
        rows = []
        for i in P['residual']:
            s = allS.get(i)
            if not s or s['conf'] is None:
                continue
            e = E1eps.get(i) or E2eps.get(i)
            row = dict(level=e['level'], exp=e['exp'], base=s['base'], heur=s['heur'], oracle=s['conf'])
            for v in list(P['sizes']) + ['mean']:
                row[v] = gm(i, v)
            for v in P['sizes']:
                g = P['gate'][i][v] > .5
                row[f'{v}+gate'] = row[v] if g and row[v] is not None else s['base']
            rows.append(row)
        if rows:
            cols = [('base', 'base plan'), ('heur', 'base + wrist-heuristic entry'), ('mean', 'base + mean correction (no obs)'),
                    ('rall', 'residual (no gate)'), ('rall+gate', 'residual + gate'), ('oracle', 'oracle (confirmed)')]
            L += ['| test set | n | ' + ' | '.join(c[1] for c in cols) + ' |', '|---' * (len(cols) + 2) + '|']
            for name, f in [(lev, lambda r, l=lev: r['level'] == l) for lev in LEVELS] + \
                    [('all, nominal (E1)', lambda r: r['exp'] == 'E1'), ('all, with error (E2)', lambda r: r['exp'] == 'E2'),
                     ('medium + full', lambda r: r['level'] != 'thin'), ('all', lambda r: True)]:
                R = [r for r in rows if f(r)]
                if R:
                    L.append(f'| {name} | {len(R)} | ' + ' | '.join(m([r[c] for r in R]) for c, _ in cols) + ' |')
            L += ['', 'Data efficiency (mean g on all test episodes / medium + full only):', '',
                  '| corrected training episodes | residual | residual + gate | gate test accuracy |', '|---|---|---|---|']
            for v, n in P['sizes'].items():
                mf = [r for r in rows if r['level'] != 'thin']
                L.append(f"| {n} | {m([r[v] for r in rows])} / {m([r[v] for r in mf])} | {m([r[v + '+gate'] for r in rows])} / "
                         f"{m([r[v + '+gate'] for r in mf])} | {info['fits'][v]['gate_test_acc']:.2f} |")
            L += ['', f"Base/oracle on the same test episodes: {m([r['base'] for r in rows])} / {m([r['oracle'] for r in rows])} g. "
                  f"Gate positive rate: train {info['fits']['rall']['gate_pos_rate_train']:.2f}, test {info['gate_pos_rate_test']:.2f}. "
                  f"Mean oracle correction (normalised): {dict(zip(NAMES, info['mean_correction']))}."]
    # ---------------- E4
    st = OUT/'E4_state.json'
    T4 = jl(OUT/'E4_trials.jsonl')
    if st.exists() and T4:
        H = json.loads(st.read_text())['history']
        orc = {}
        for r in T4:
            if r['ep'].startswith('E4o|'):
                _, dom, lev, sc = r['ep'].split('|')
                orc.setdefault((dom, lev), {}).setdefault(sc, []).append(r['grams'])
        gpi = json.loads((OUT/'gp_e4_info.json').read_text()) if (OUT/'gp_e4_info.json').exists() else None
        L += ['', '## E4 — few-shot adaptation by BO (Zhu et al. RSS 2023 style)', '',
              'Deep-kernel GP (MLP features → RBF, exact GP) pretrained on the nominal E1 rollouts (heightmap 8×8 + scalars + edit → grams). '
              'Held-out shifts it never saw: bean friction 0.3; a fixed tip offset 8 mm low. Each sequence = 10 scoops on different '
              'scenes (fresh piles); per scoop every condition picks from the same ~34 feasible candidates (base, heuristic, 32 random edits) '
              'by UCB (β = 1). bo_scratch = GP on the 8 edit parameters only, starting at the base plan. '
              'Shifted oracle = mean over 6 scenes of the best of 26 candidates in that domain.' +
              (f" Pretrain fit: {gpi['n']} rollouts, held-out RMSE {gpi['rmse']:.1f} g, corr {gpi['corr']:.2f}." if gpi else ''), '']
        conds = ['base', 'bo_scratch', 'pre_noadapt', 'pre_adapt']
        for (dom, lev) in sorted({(h['domain'], h['level']) for h in H}):
            o = np.mean([max(v) for v in orc.get((dom, lev), {}).values()]) if orc.get((dom, lev)) else None
            steps = sorted({h['step'] for h in H})
            L += [f'**{dom}, {lev} fill** (shifted oracle {o:.1f} g)' if o is not None else f'**{dom}, {lev}**', '',
                  '| condition | ' + ' | '.join(f's{t+1}' for t in steps) + ' | mean | mean s1–3 | mean s8–10 | first scoop ≥ 80% oracle |', '|---' * (len(steps) + 5) + '|']
            for c in conds:
                g = [np.mean([h['grams'] for h in H if h['domain'] == dom and h['level'] == lev and h['cond'] == c and h['step'] == t]) for t in steps]
                cum = np.cumsum(g)/np.arange(1, len(g) + 1)
                hit = next((t + 1 for t, v in enumerate(g) if o and v >= .8*o), None)
                L.append(f'| {c} | ' + ' | '.join(f'{v:.1f}' for v in g) + f' | {np.mean(g):.1f} | {np.mean(g[:3]):.1f} | '
                         f'{np.mean(g[7:]) if len(g) > 7 else float("nan"):.1f} | {hit or "not reached"} |')
            L.append('')
    L += ['', '## Caveats', '- Sim only; capsule beans give rankings, not real grams. Selection bias: "best edit" is a max over noisy trials; use "confirmed".',
          '- Thin scenes reuse the molmo_thin_layer pilot generator and seeds (scenes 0–19 = its 20 layouts, plus 20–35 more), re-settled at 0.30 m for the chosen spoon.',
          '- Medium = 450-bean piles (~2 cm deep); full = the 1050-bean overnight piles. Bean sizes are identical in every world (GPU model).',
          '- The wrist look pose is fixed; the heightmap uses the robot\'s *believed* bowl centre, so a bowl offset shows up as a shifted image.',
          '- Data: out/*_trials.jsonl (every scoop), *_episodes.json, *_obs.npz, e3_preds.json, E4_state.json.']
    (HERE/'RESULTS.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
