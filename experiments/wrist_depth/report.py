"""Part 1 / part 2 tables from out/frames.jsonl, out/episodes.pkl, out/closed.json (run on Macchiato or locally on
copies).  python report.py OUTDIR"""
import json, pickle, sys
from pathlib import Path
import numpy as np

OUT = Path(sys.argv[1])
R = [json.loads(l) for l in (OUT/'frames.jsonl').read_text().splitlines()]
E = {e['id']: e for e in pickle.load(open(OUT/'episodes.pkl', 'rb'))}


def touch(fr, key, th):
    return next((f for f in fr if np.isfinite(f[key]) and f[key] < th), None)


print('## Part 1: per-frame immersion estimate vs true depth (frames with true depth 0-25 mm)\n')
print('| level | method | n frames | bias mm | sd mm | MAE mm | frames reading 0 while true > 5 mm |')
print('|---|---|---|---|---|---|---|')
for lev in ('medium', 'full', 'all'):
    F = [f for r in R if lev in ('all', E[r['id']]['level']) for f in r['frames'] if 0 <= f['depth_true'] <= 25]
    dt = np.array([f['depth_true'] for f in F])
    for key, name in (('est_seg', 'stripe boundary, segmentation'), ('est_rgb', 'stripe boundary, RGB threshold'),
                      ('area_seg', 'covered area, segmentation')):
        es = np.array([f[key] for f in F])
        err = es - dt
        z = (es <= .5) & (dt > 5)
        print(f'| {lev} | {name} | {len(F)} | {err.mean():+.1f} | {err.std():.1f} | {np.abs(err).mean():.1f} | {z.mean()*100:.0f}% |')

print('\n## Depth bins: mean estimate (seg stripe) and tip-band visible fraction by true depth\n')
print('| true depth mm | n | stripe est mm | area est mm | tip band visible | footprint covered |')
print('|---|---|---|---|---|---|')
F = [f for r in R for f in r['frames']]
for lo in range(-10, 30, 4):
    k = [f for f in F if lo <= f['depth_true'] < lo + 4]
    if k:
        print(f'| {lo}..{lo+4} | {len(k)} | {np.mean([f["est_seg"] for f in k]):.1f} | {np.mean([f["area_seg"] for f in k]):.1f} | '
              f'{np.nanmean([f["tipvis_seg"] for f in k]):.2f} | {np.mean([f["cov_frac"] for f in k])*100:.0f}% |')

print('\n## Touch-off (first frame the tip band is < th visible)\n')
print('| key | th | level | triggered | true depth at trigger: mean +- sd mm | tip travel past first contact (vertical mm) mean +- sd | within +-3 mm of contact | within +-3 mm after bias calibration (none-cond bias) |')
print('|---|---|---|---|---|---|---|---|')
for key in ('tipvis_seg', 'tipvis_rgb'):
    for th in (.5, .8, .9, .95):
        for lev in ('medium', 'full', 'all'):
            rows = []
            for r in R:
                e = E[r['id']]
                if lev not in ('all', e['level']) or not r['frames']:
                    continue
                t = touch(r['frames'], key, th)
                c = next((f for f in r['frames'] if f['contact']), None)
                rows.append((e['cond'], t, c))
            trig = [(cn, t, c) for cn, t, c in rows if t and c]
            if not trig:
                print(f'| {key} | {th} | {lev} | 0/{len(rows)} | | | | |'); continue
            d = np.array([t['depth_true'] for _, t, c in trig])
            trav = np.array([(c['tip_z'] - t['tip_z'])*1e3 for _, t, c in trig])
            cal = np.median([x for (cn, _, _), x in zip(trig, trav) if cn == 'none'])
            print(f'| {key} | {th} | {lev} | {len(trig)}/{len(rows)} | {d.mean():.1f} +- {d.std():.1f} | {trav.mean():.1f} +- {trav.std():.1f} | '
                  f'{(np.abs(trav) <= 3).mean()*100:.0f}% | {(np.abs(trav - cal) <= 3).mean()*100:.0f}% |')

print('\n## Visibility: footprint pixels, height span above the tip')
print(f"footprint px {np.mean([r['n_fp'] for r in R]):.0f}, visible height span above tip {np.mean([r['hmax'] for r in R]):.0f} mm, "
      f"tip pixel {R[0]['tip_px']}")
deep = [max(r['frames'], key=lambda f: f['depth_true']) for r in R if r['frames']]
print(f"deepest frame per episode: true depth {np.mean([f['depth_true'] for f in deep]):.1f} mm, footprint covered "
      f"{np.mean([f['cov_frac'] for f in deep])*100:.0f}%, stripe est {np.mean([f['est_seg'] for f in deep]):.1f} mm")

if (OUT/'closed.json').exists():
    C = json.load(open(OUT/'closed.json'))
    CT = json.load(open(OUT/'closed_tip.json')) if (OUT/'closed_tip.json').exists() else []
    for c in CT:
        c['mode'] = 'camera_tip'
    C = C + CT
    print('\n## Part 2: grams (mean over scenes) and max spoon-bowl force; open loop vs camera touch-off\n')
    print('camera/surf = touch-off reading replaces the surface belief; camera/tip = touch-off discrepancy updates the tip model.\n')
    print('| level | target | condition | open g | camera/surf g | camera/tip g | open N (aborts) | camera/surf N (aborts) | camera/tip N (aborts) | unplanned o/s/t | no touch-off |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for lev in ('medium', 'full'):
        for tgt in ('base', 'deep'):
            for cond in ('none', 'tip_high', 'tip_low', 'surf_high', 'surf_low'):
                L = {m: [c for c in C if c['level'] == lev and c['target'] == tgt and c['cond'] == cond and c['mode'] == m]
                     for m in ('open', 'camera', 'camera_tip')}
                g = lambda m: f"{np.mean([c['grams'] for c in L[m]]):.1f}" if L[m] else '-'
                n = lambda m: f"{max(c['spoon_bowl_N'] for c in L[m]):.0f} ({sum(c['abort'] >= 0 for c in L[m])})" if L[m] else '-'
                u = '/'.join(str(sum(not c['planned'] for c in L[m])) for m in L)
                nt = sum(bool(c['note']) for c in L['camera'])
                print(f'| {lev} | {tgt} | {cond} | {g("open")} | {g("camera")} | {g("camera_tip")} | {n("open")} | {n("camera")} | {n("camera_tip")} | {u} | {nt}/{len(L["camera"])} |')
    print('\n| level | target | open g (error conds) | camera/surf g | camera/tip g | aborts o/s/t |')
    print('|---|---|---|---|---|---|')
    for lev in ('medium', 'full'):
        for tgt in ('base', 'deep'):
            L = {m: [c for c in C if c['level'] == lev and c['target'] == tgt and c['mode'] == m and c['cond'] != 'none']
                 for m in ('open', 'camera', 'camera_tip')}
            print(f"| {lev} | {tgt} | " + ' | '.join(f"{np.mean([c['grams'] for c in L[m]]):.1f}" if L[m] else '-' for m in L)
                  + ' | ' + '/'.join(str(sum(c['abort'] >= 0 for c in L[m])) for m in L) + ' |')
