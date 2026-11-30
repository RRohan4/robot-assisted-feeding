"""E4 (Zhu et al. RSS 2023 style): deep-kernel GP predicting grams from (wrist heightmap, plan edit), adapted by BO.
torch only (no gpytorch); exact GP with an MLP feature extractor and an RBF kernel on the features.

  python gp_e4.py pretrain OUT_DIR   fit on the nominal E1 rollouts -> OUT_DIR/gp_e4.pt
  python gp_e4.py choose OUT_DIR     read OUT_DIR/e4_req.json, write OUT_DIR/e4_choice.json ({cand id: {cond: index}})
Conditions: bo_scratch = GP on the 8 edit parameters only, no prior data, starts at the base plan;
pre_noadapt = UCB on the pretrained posterior (never updated); pre_adapt = pretrained mean + a residual GP (pretrained
deep kernel) fitted to this sequence's shifted-domain outcomes.
"""
import json, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
OUT = Path(sys.argv[2])
BETA = 1.0
SC_MU, SC_SD = np.array([2., 1.5, -2., .5]), np.array([1.5, 1., 1.5, .5])


def feat_in(obs, scal, d):
    h = obs[0].reshape(8, 4, 8, 4).mean((1, 3)).ravel()          # 32x32 height (cm) -> 8x8
    return np.r_[h, (np.asarray(scal) - SC_MU)/SC_SD, np.asarray(d)]


class DK(nn.Module):
    def __init__(self, n_in=76):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(n_in, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 8))
        self.log_os = nn.Parameter(torch.tensor(np.log(25.)))
        self.log_noise = nn.Parameter(torch.tensor(np.log(4.)))
        self.mean = nn.Parameter(torch.tensor(0.))

    def k(self, a, b):
        fa, fb = self.f(a), self.f(b)
        return self.log_os.exp()*torch.exp(-.5*torch.cdist(fa, fb)**2)

    def nll(self, X, y):
        K = self.k(X, X) + (self.log_noise.exp() + .25)*torch.eye(len(X))     # noise floor 0.5 g sd
        L = torch.linalg.cholesky(K)
        r = (y - self.mean)[:, None]
        a = torch.cholesky_solve(r, L)
        return (.5*(r*a).sum() + torch.log(torch.diagonal(L)).sum())/len(X)


def post(kf, Xtr, ytr, Xs, os_, noise, mean):
    """GP posterior mean/std with kernel function kf."""
    if len(Xtr) == 0:
        return torch.full((len(Xs),), float(mean)), torch.full((len(Xs),), float(np.sqrt(os_)))
    K = kf(Xtr, Xtr) + (noise + 1e-4)*torch.eye(len(Xtr))
    L = torch.linalg.cholesky(K)
    ks = kf(Xtr, Xs)
    a = torch.cholesky_solve((ytr - mean)[:, None], L)
    mu = mean + (ks*a).sum(0)
    v = torch.cholesky_solve(ks, L)
    var = (os_ - (ks*v).sum(0)).clamp_min(1e-6)
    return mu, var.sqrt()


def pretrain():
    E = {e['id']: e for e in json.loads((OUT/'E1_episodes.json').read_text())}
    O = np.load(OUT/'E1_obs.npz')
    X, y = [], []
    for l in (OUT/'E1_trials.jsonl').read_text().splitlines():
        r = json.loads(l)
        if r['planned'] and r['ep'] in E:
            e = E[r['ep']]
            X.append(feat_in(O[r['ep']], e['scal'], r['d'])); y.append(r['grams'])
    X, y = torch.tensor(np.array(X)), torch.tensor(np.array(y))
    rng = np.random.default_rng(0)
    if len(X) > 4000:
        keep = rng.choice(len(X), 4000, replace=False)
        X, y = X[keep], y[keep]
    m = DK(X.shape[1])
    with torch.no_grad():
        m.mean.fill_(float(y.mean())); m.log_os.fill_(float(np.log(max(float(y.var()), 1.))))
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    for it in range(1500):
        idx = torch.tensor(rng.choice(len(X), min(512, len(X)), replace=False))
        loss = m.nll(X[idx], y[idx])
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 300 == 0:
            print(f'pretrain it {it}: nll/pt {float(loss):.3f}, noise sd {float((m.log_noise.exp() + .25).sqrt()):.2f} g, '
                  f'signal sd {float(m.log_os.exp().sqrt()):.2f} g', flush=True)
    # held-in fit quality (5-fold-ish check on 500 points)
    with torch.no_grad():
        te = torch.tensor(rng.choice(len(X), min(500, len(X)//5), replace=False))
        tr = torch.tensor(np.setdiff1d(np.arange(len(X)), te.numpy()))
        mu, sd = post(m.k, X[tr], y[tr], X[te], m.log_os.exp(), m.log_noise.exp() + .25, m.mean)
        rmse = float(((mu - y[te])**2).mean().sqrt()); r = float(np.corrcoef(mu.numpy(), y[te].numpy())[0, 1])
    print(f'pretrained on {len(X)} nominal E1 rollouts; held-out RMSE {rmse:.2f} g, corr {r:.2f}', flush=True)
    torch.save(dict(state=m.state_dict(), X=X, y=y, n_in=X.shape[1], rmse=rmse, corr=r, n=len(X)), OUT/'gp_e4.pt')
    (OUT/'gp_e4_info.json').write_text(json.dumps(dict(rmse=rmse, corr=r, n=len(X))))


def choose():
    req = json.loads((OUT/'e4_req.json').read_text())
    ck = torch.load(OUT/'gp_e4.pt', weights_only=False)
    m = DK(ck['n_in']); m.load_state_dict(ck['state']); m.eval()
    X, y = ck['X'], ck['y']
    os_, noise, mean = m.log_os.exp().detach(), m.log_noise.exp().detach() + .25, m.mean.detach()
    O = np.load(OUT/'E1_obs.npz')
    hist = req['history']
    out = {}
    with torch.no_grad():
        K = m.k(X, X) + (noise + 1e-4)*torch.eye(len(X))
        L = torch.linalg.cholesky(K)
        alpha = torch.cholesky_solve((y - mean)[:, None], L)

        def pre(Xs):
            ks = m.k(X, Xs)
            mu = mean + (ks*alpha).sum(0)
            var = (os_ - (ks*torch.cholesky_solve(ks, L)).sum(0)).clamp_min(1e-6)
            return mu, var.sqrt()
        for c in req['cands']:
            _, dom, lev, seq, step = c['id'].split('|')
            Xs = torch.tensor(np.array([feat_in(O[c['obs_key']], c['scal'], d) for d in c['d']]))
            Ds = torch.tensor(np.array(c['d'], float))
            ch = {}
            mu_p, sd_p = pre(Xs)
            ch['pre_noadapt'] = int(torch.argmax(mu_p + BETA*sd_p))
            H = [h for h in hist if h['domain'] == dom and h['level'] == lev and h['seq'] == seq and h['cond'] == 'pre_adapt']
            if H:
                Xh = torch.tensor(np.array([feat_in(O[h['obs_key']], h['scal'], h['d']) for h in H]))
                rh = torch.tensor([h['grams'] for h in H]) - pre(Xh)[0]
                mu_r, sd_r = post(m.k, Xh, rh, Xs, os_, noise, 0.)
                ch['pre_adapt'] = int(torch.argmax(mu_p + mu_r + BETA*sd_r))
            else:
                ch['pre_adapt'] = ch['pre_noadapt']
            H = [h for h in hist if h['domain'] == dom and h['level'] == lev and h['seq'] == seq and h['cond'] == 'bo_scratch']
            if H:
                Dh = torch.tensor(np.array([h['d'] for h in H], float))
                yh = torch.tensor([h['grams'] for h in H])
                kf = lambda a, b: 25.*torch.exp(-.5*torch.cdist(a/.5, b/.5)**2)
                mu, sd = post(kf, Dh, yh, Ds, 25., 4., float(yh.mean()))
                ch['bo_scratch'] = int(torch.argmax(mu + BETA*sd))
            else:
                ch['bo_scratch'] = 0                                # start from the base plan
            out[c['id']] = ch
    (OUT/'e4_choice.json').write_text(json.dumps(out))


if __name__ == '__main__':
    {'pretrain': pretrain, 'choose': choose}[sys.argv[1]]()
