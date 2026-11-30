"""TRANSIC-style residual + gate for the floor scrape (torch; ~/molmo_exp/.venv). Adapted from transic_sim/train_e3.py.

Per episode: observation = wrist heightmap (2 x 32 x 32, height above the believed floor + seen mask) + 4 scalars
(base entry dx, dy in cm, touch-off reading in cm (0 without touch-off), base plannable). Label = the oracle's best
edit (normalised, 8-d) if its confirmed yield beats the base by >= THR g, else zero. Residual: small CNN, tanh outputs,
zero-initialised last layer. Gate: same CNN -> P(base underperforms: oracle - base >= THR and base < 0.75 oracle).
Two model families: 'nt' trained on E1 + E2 (no touch-off), 't' on E1T + E2T (with touch-off). Train on scenes with
scene % 4 != 3; data-efficiency subsets 20/50/100/all; 'mean' = mean training label (no observation);
'noisy' = labels corrupted with N(0, 0.3 x range) (range = 2 normalised units -> sd 0.6) and 20% replaced by a random
feasible edit from that episode's search.
  python train_st.py train OUT               -> OUT/preds.json, OUT/train.json, OUT/res_t.pt, OUT/res_nt.pt
  python train_st.py predict OUT MODEL REQ   -> REQ.out.npy
"""
import json, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

THR = .3
FAM = dict(nt=('E1', 'E2'), t=('E1T', 'E2T'))


def episode_table(OUT):
    E = json.loads((OUT/'episodes.json').read_text())
    O = np.load(OUT/'obs.npz')
    T = {}
    for l in (OUT/'trials.jsonl').read_text().splitlines():
        r = json.loads(l)
        T.setdefault(r['ep'], []).append(r)
    rows, obs = [], {}
    for e in E:
        rs = T.get(e['id'], [])
        sel = [r for r in rs if r['tag'] in ('base', 'heur', 'rand', 'cem')]
        if not any(r['tag'] == 'conf' for r in rs) or not sel:
            continue
        base = np.mean([r['grams'] for r in rs if r['tag'] in ('base', 'base_j')])
        b = max(sel, key=lambda r: r['score'])
        conf = np.mean([b['grams']] + [r['grams'] for r in rs if r['tag'] == 'conf'])
        tgt = np.array(b['d']) if conf >= base + THR else np.zeros(8)
        gate = float(conf - base >= THR and base < .75*conf)
        rand = [r['d'] for r in rs if r['tag'] == 'rand' and r['planned']]
        rows.append(dict(id=e['id'], typ=e['typ'], test=e['test'], scal=e['scal'], tgt=tgt, gate=gate, base=base,
                         oracle=conf, rand=rand))
        obs[e['id']] = O[e['id']]
    return rows, obs


class Net(nn.Module):
    def __init__(self, n_out, zero=True):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv2d(2, 16, 3, 2, 1), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
                                 nn.Conv2d(32, 32, 3, 2, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(4), nn.Flatten())
        self.mlp = nn.Sequential(nn.Linear(32*16 + 4, 64), nn.ReLU(), nn.Dropout(.2), nn.Linear(64, n_out))
        if zero:
            nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, o, s):
        return self.mlp(torch.cat([self.cnn(o), s], 1))


def tensors(rows, obs, mu, sd, key='tgt'):
    o = np.stack([obs[r['id']] for r in rows])
    s = (np.array([r['scal'] for r in rows]) - mu)/sd
    t = np.stack([r[key] for r in rows]).astype(np.float32)
    g = np.array([r['gate'] for r in rows], np.float32)
    return [torch.tensor(x, dtype=torch.float32) for x in (o, s, t, g)]


def fit(rows, obs, mu, sd, kind, key='tgt', steps=600, seed=0):
    torch.manual_seed(seed)
    o, s, t, g = tensors(rows, obs, mu, sd, key)
    net = Net(8 if kind == 'res' else 1, zero=(kind == 'res'))
    if kind == 'gate':
        p = g.mean().clamp(.05, .95)
        nn.init.constant_(net.mlp[-1].bias, float(torch.log(p/(1-p))))
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-3)
    for k in range(steps):
        net.train()
        out = net(o, s)
        loss = ((torch.tanh(out) - t)**2).mean() if kind == 'res' else \
            nn.functional.binary_cross_entropy_with_logits(out[:, 0], g)
        opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    return net, float(loss)


def train(OUT):
    rows, obs = episode_table(OUT)
    preds = dict(residual={}, gate={}, sizes={})
    info = dict(thr=THR, fams={})
    for fam, typs in FAM.items():
        R = [r for r in rows if r['typ'] in typs]
        train = [r for r in R if not r['test']]
        test = [r for r in R if r['test']]
        if not train:
            continue
        sc = np.array([r['scal'] for r in train])
        mu, sd = sc.mean(0), np.maximum(sc.std(0), .5)
        rng = np.random.default_rng(0)
        perm = [train[i] for i in rng.permutation(len(train))]
        sizes = [n for n in (20, 50, 100) if n < len(train)] + [len(train)]
        o, s, _, g = tensors(test, obs, mu, sd) if test else (None,)*4
        fi = dict(n_train=len(train), n_test=len(test), label_nonzero=float(np.mean([np.any(r['tgt'] != 0) for r in train])),
                  gate_pos_train=float(np.mean([r['gate'] for r in train])), fits={})
        for r in test:
            preds['residual'].setdefault(r['id'], {}); preds['gate'].setdefault(r['id'], {})
        # noisy labels
        nrng = np.random.default_rng(1)
        for r in train:
            if nrng.uniform() < .2 and r['rand']:
                r['tgt_noisy'] = np.array(r['rand'][nrng.integers(len(r['rand']))], float)
            else:
                r['tgt_noisy'] = np.clip(r['tgt'] + nrng.normal(0, .6, 8), -1, 1)
        fits = [(('rall' if n == len(train) else f'r{n}'), perm[:n], 'tgt') for n in sizes] + \
               [('noisy_rall', perm, 'tgt_noisy'), ('noisy_r50', perm[:50], 'tgt_noisy')]
        for name, sub, key in fits:
            res, l1 = fit(sub, obs, mu, sd, 'res', key)
            gate, l2 = fit(sub, obs, mu, sd, 'gate') if key == 'tgt' else (None, None)
            acc = None
            if test:
                with torch.no_grad():
                    d = torch.tanh(res(o, s)).numpy()
                    p = torch.sigmoid(gate(o, s)[:, 0]).numpy() if gate is not None else None
                for k, r in enumerate(test):
                    preds['residual'][r['id']][name] = np.round(d[k], 4).tolist()
                    if p is not None:
                        preds['gate'][r['id']][name] = float(p[k])
                if p is not None:
                    acc = float(((p > .5) == (g.numpy() > .5)).mean())
            preds['sizes'][f'{fam}:{name}'] = len(sub)
            fi['fits'][name] = dict(n=len(sub), res_loss=l1, gate_loss=l2, gate_test_acc=acc)
            print(fam, name, fi['fits'][name], flush=True)
            if name == 'rall':
                torch.save(dict(state=res.state_dict(), mu=mu.tolist(), sd=sd.tolist()), OUT/f'res_{fam}.pt')
        mean_d = np.mean([r['tgt'] for r in train], 0)
        for r in test:
            preds['residual'][r['id']]['mean'] = np.round(mean_d, 4).tolist()
        fi['mean_correction'] = np.round(mean_d, 3).tolist()
        fi['gate_pos_test'] = float(np.mean([r['gate'] for r in test])) if test else None
        info['fams'][fam] = fi
    (OUT/'preds.json').write_text(json.dumps(preds))
    (OUT/'train.json').write_text(json.dumps(info, indent=1))


def predict(OUT, model, req):
    ck = torch.load(OUT/f'{model}.pt')
    net = Net(8)
    net.load_state_dict(ck['state']); net.eval()
    z = np.load(req)
    o = torch.tensor(z['obs'], dtype=torch.float32)
    s = torch.tensor((z['scal'] - np.array(ck['mu']))/np.array(ck['sd']), dtype=torch.float32)
    with torch.no_grad():
        d = torch.tanh(net(o, s)).numpy()
    np.save(req + '.out.npy', d)


if __name__ == '__main__':
    if sys.argv[1] == 'train':
        train(Path(sys.argv[2]))
    else:
        predict(Path(sys.argv[2]), sys.argv[3], sys.argv[4])
