"""E3: TRANSIC-style residual + gate on the oracle corrections from E1/E2 (torch; ~/molmo_exp/.venv).

Per episode: observation = wrist heightmap (2 x 32 x 32: height above the believed floor, seen-mask) + 4 scalars
(believed surface above floor, base insert, base entry offset, base plannable). Oracle label = the search's best
edit (normalised, 8-d) if its confirmed yield beats the base by >= 1 g, else zero.
Residual: small CNN -> 8 bounded outputs (tanh), last layer zero-initialised (starts as "no correction").
Gate: same CNN -> P(base yields below 75% of the reachable yield and >= 1 g under it).
Train on non-test scenes (scene % 4 != 3); subsets of 20/50/100/all episodes for the data-efficiency curve.
  python train_e3.py OUT_DIR      -> OUT_DIR/e3_preds.json, OUT_DIR/e3_train.json
"""
import json, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

OUT = Path(sys.argv[1])
torch.manual_seed(0)


def episode_table():
    eps, obs, rows = [], {}, []
    for exp in ('E1', 'E2'):
        f = OUT/f'{exp}_episodes.json'
        if not f.exists():
            continue
        E = json.loads(f.read_text())
        O = np.load(OUT/f'{exp}_obs.npz')
        T = {}
        for l in (OUT/f'{exp}_trials.jsonl').read_text().splitlines():
            r = json.loads(l)
            T.setdefault(r['ep'], []).append(r)
        for e in E:
            rs = T.get(e['id'], [])
            sel = [r for r in rs if r['tag'] in ('base', 'heur', 'rand', 'cem')]
            if not any(r['tag'] == 'conf' for r in rs) or not sel:
                continue                                      # search not finished for this episode
            base = np.mean([r['grams'] for r in rs if r['tag'] in ('base', 'base_j')])
            b = max(sel, key=lambda r: r['score'])
            conf = np.mean([b['grams']] + [r['grams'] for r in rs if r['tag'] == 'conf'])
            tgt = np.array(b['d']) if conf >= base + 1 else np.zeros(8)
            gate = float(conf - base >= 1 and base < .75*conf)
            rows.append(dict(id=e['id'], level=e['level'], test=e['test'], scal=e['scal'], tgt=tgt, gate=gate,
                             base=base, oracle=conf))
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


SC_MU, SC_SD = np.array([2., 1.5, -2., .5]), np.array([1.5, 1., 1.5, .5])


def tensors(rows, obs, flip=False):
    o = np.stack([obs[r['id']] for r in rows])
    s = (np.array([r['scal'] for r in rows]) - SC_MU)/SC_SD
    t = np.stack([r['tgt'] for r in rows]).astype(np.float32)
    g = np.array([r['gate'] for r in rows], np.float32)
    if flip:                                   # mirror across the drag axis: y -> -y (bowl + arm ~ symmetric)
        o = o[:, :, :, ::-1].copy(); t = t.copy(); t[:, 1] *= -1
    return [torch.tensor(x, dtype=torch.float32) for x in (o, s, t, g)]


def fit(rows, obs, kind, steps=600):
    a, b = tensors(rows, obs), tensors(rows, obs, flip=True)
    o, s, t, g = [torch.cat([x, y]) for x, y in zip(a, b)]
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


def main():
    rows, obs = episode_table()
    train = [r for r in rows if not r['test']]
    test = [r for r in rows if r['test']]
    rng = np.random.default_rng(0)
    perm = [train[i] for i in rng.permutation(len(train))]
    sizes = [n for n in (20, 50, 100) if n < len(train)] + [len(train)]
    preds = dict(residual={r['id']: {} for r in test}, gate={r['id']: {} for r in test}, sizes={})
    info = dict(n_train=len(train), n_test=len(test), fits={})
    o, s, _, g = tensors(test, obs) if test else (None,)*4
    for n in sizes:
        name = 'rall' if n == len(train) else f'r{n}'
        sub = perm[:n]
        res, l1 = fit(sub, obs, 'res')
        gate, l2 = fit(sub, obs, 'gate')
        preds['sizes'][name] = n
        if test:
            with torch.no_grad():
                d = torch.tanh(res(o, s)).numpy()
                p = torch.sigmoid(gate(o, s)[:, 0]).numpy()
            for r, dd, pp in zip(test, d, p):
                preds['residual'][r['id']][name] = np.round(dd, 4).tolist()
                preds['gate'][r['id']][name] = float(pp)
            acc = float(((p > .5) == (g.numpy() > .5)).mean())
        else:
            acc = None
        info['fits'][name] = dict(n=n, res_loss=l1, gate_loss=l2, gate_test_acc=acc,
                                  gate_pos_rate_train=float(np.mean([r['gate'] for r in sub])))
        print(name, info['fits'][name], flush=True)
    mean_d = np.mean([r['tgt'] for r in train], 0)
    for r in test:
        preds['residual'][r['id']]['mean'] = np.round(mean_d, 4).tolist()
    info['mean_correction'] = np.round(mean_d, 3).tolist()
    info['gate_pos_rate_test'] = float(np.mean([r['gate'] for r in test])) if test else None
    (OUT/'e3_preds.json').write_text(json.dumps(preds))
    (OUT/'e3_train.json').write_text(json.dumps(info, indent=1))


if __name__ == '__main__':
    main()
