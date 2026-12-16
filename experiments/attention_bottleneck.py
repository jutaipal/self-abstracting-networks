"""Does bottlenecking the whole read path of an attention memory stop it from memorising sampling noise,
while still learning shared and private mechanisms whose contexts must be inferred from the input?

Data (no supplied gates): x = z + M mu_c, z ~ N(0, I_16), c drawn with power-law prevalence c^-1.3 over
12 contexts; M spans an unknown 4-dim gate subspace and the context centres mu_c (norm 3) live there.
Response y = w_c . x + noise (SD 1), w_c in the 12-dim complement of the gate subspace, |w_c| = 1.5:
7-9 'shared' contexts with w_c in an unknown rank-3 basis U, the others 'private' (own direction) or
'null' (w_c = 0); the three most frequent contexts are shared. Task 'noise' keeps x but y ~ N(0, 1)
(memorisation control). Test risk is excess risk against the noiseless response.

Models (PyTorch, full-batch AdamW, early stopping on validation MSE; each family has a 3-point grid,
chosen on validation only):
  mlp           16-128-1 ReLU network; grid weight decay.
  episodic      attention over the raw training examples: yhat(x) = sum_i softmax_i(-|Q x - Q x_i|^2) y_i,
                Q learned (16x16; trained leave-one-out); the canonical memorising bridge. Grid weight decay.
  episodic_bn   the same with Q of rank r; grid r.
  attn_full     feature-memory attention: 32 slots, routing softmax(K (A x) + kb) with A 16x16, slot
                values b_s . x + c_s with free b_s in R^16; grid weight decay.
  attn_bn       bottleneck on the whole read path: query A x of rank r, keys in R^r, slot values
                a_s . (U^T x) through one shared learned basis U (16 x r), plus a private direction per
                slot under a group-L1 penalty (supported exceptions); grid r.
  attn_full_fx, attn_bn_fx   the same two models with features-first routing: contexts found from the
                inputs alone before training (features_first_init), then everything trained as above.
  oracle        true context and true basis: per-context least squares (privileged reference).
Pilots (seed 0, not reported): context separation 3 left every model near 40% of the signal; learning
rate 1e-2 overfitted by the first check. Settings fixed before the sweep: separation 5, lr 1e-3,
2000 steps, checks every 25. Episodic models run at n = 400 only (O(n^2) memory per step).
Run: python experiments/attention_bottleneck.py --jobs 2
"""
import argparse, csv, copy
from multiprocessing import Pool
from pathlib import Path
import numpy as np, torch
from torch import nn

D, G, C, RT, AMP, SEP, ALPHA, SIGMA, S, LAMP = 16, 4, 12, 3, 1.5, 5., 1.3, 1., 32, .01
STEPS, EVERY, LR = 2000, 25, 1e-3
GRIDS = {'mlp': ('wd', (1e-4, 1e-2, 1e-1)), 'episodic': ('wd', (1e-4, 1e-2, 1e-1)), 'episodic_bn': ('r', (2, 4, 8)),
         'attn_full': ('wd', (1e-4, 1e-2, 1e-1)), 'attn_bn': ('r', (2, 4, 8)),
         'attn_full_fx': ('wd', (1e-4, 1e-2, 1e-1)), 'attn_bn_fx': ('r', (2, 4, 8))}


def world(seed):
    rng = np.random.default_rng([seed, 0])
    Q = np.linalg.qr(rng.normal(size=(D, D)))[0]; M, Cp = Q[:, :G], Q[:, G:]
    mu = rng.normal(size=(C, G)); mu *= SEP / np.linalg.norm(mu, axis=1, keepdims=True)
    U = Cp @ np.linalg.qr(rng.normal(size=(D - G, RT)))[0]
    kinds = rng.choice(np.array(['shared', 'private', 'null']), size=C, p=[.6, .2, .2]); kinds[:3] = 'shared'
    W = np.zeros((C, D))
    for c in range(C):
        if kinds[c] == 'null': continue
        v = U @ rng.normal(size=RT) if kinds[c] == 'shared' else Cp @ rng.normal(size=D - G)
        W[c] = AMP * v / np.linalg.norm(v)
    prev = np.arange(1, C + 1) ** -ALPHA; prev /= prev.sum()
    return dict(M=M, Cp=Cp, mu=mu, U=U, kinds=kinds, W=W, prev=prev)


def sample(w, n, rng, task):
    c = rng.choice(C, size=n, p=w['prev']); x = rng.normal(size=(n, D)) + w['mu'][c] @ w['M'].T
    f = (w['W'][c] * x).sum(1) if task == 'what' else np.zeros(n)
    return x, f + SIGMA * rng.normal(size=n), f, c


class MLP(nn.Module):
    def __init__(self): super().__init__(); self.net = nn.Sequential(nn.Linear(D, 128), nn.ReLU(), nn.Linear(128, 1))
    def forward(self, x, **k): return self.net(x)[:, 0]
    def penalty(self): return 0.


class Attn(nn.Module):
    def __init__(self, r=None):
        super().__init__(); q = D if r is None else r; self.bn = r is not None
        self.A = nn.Parameter(torch.randn(q, D) / D ** .5); self.K = nn.Parameter(torch.randn(S, q) / q ** .5)
        self.kb = nn.Parameter(torch.zeros(S)); self.c = nn.Parameter(torch.zeros(S))
        if self.bn:
            self.U = nn.Parameter(torch.randn(D, r) / D ** .5); self.a = nn.Parameter(torch.randn(S, r) * .1)
            self.P = nn.Parameter(torch.zeros(S, D))
        else:
            self.B = nn.Parameter(torch.randn(S, D) * .1)
    def forward(self, x, **k):
        al = torch.softmax((x @ self.A.T) @ self.K.T + self.kb, 1)
        v = ((x @ self.U) @ self.a.T + x @ self.P.T if self.bn else x @ self.B.T) + self.c
        return (al * v).sum(1)
    def penalty(self): return LAMP * self.P.norm(dim=1).sum() if self.bn else 0.


def features_first_init(model, X, rng):
    """Contexts from the inputs before any response is fitted: k-means (S centres) in the model's query
    space, with A = leading principal directions of X for the bottleneck (cluster means add variance
    along the gate subspace) and the identity for the unrestricted model. Routing logits are then
    Gaussian responsibilities -|q - centre|^2 / 2 (up to a constant)."""
    with torch.no_grad():
        Xc = X - X.mean(0)
        if model.bn: model.A.copy_(torch.linalg.svd(Xc, full_matrices=False)[2][:model.A.shape[0]])
        else: model.A.copy_(torch.eye(D))
        Qx = (X @ model.A.T).numpy().astype(np.float64); cen = Qx[rng.choice(len(Qx), S, replace=False)]
        for _ in range(50):
            lab = ((Qx[:, None, :] - cen[None]) ** 2).sum(2).argmin(1)
            cen = np.stack([Qx[lab == s].mean(0) if (lab == s).any() else cen[s] for s in range(S)])
        model.K.copy_(torch.tensor(cen, dtype=torch.float32)); model.kb.copy_(torch.tensor(-.5 * (cen ** 2).sum(1), dtype=torch.float32))


class Episodic(nn.Module):
    def __init__(self, r=None):
        super().__init__(); q = D if r is None else r
        self.Q = nn.Parameter(torch.eye(D) if r is None else torch.linalg.qr(torch.randn(D, D))[0][:q])
    def forward(self, x, mem=None, loo=False):
        Xm, ym = mem; out = []
        for i in range(0, len(x), 4000):
            d2 = torch.cdist(x[i:i + 4000] @ self.Q.T, Xm @ self.Q.T) ** 2
            if loo: d2 = d2.masked_fill(torch.eye(len(Xm), dtype=torch.bool)[i:i + 4000], float('inf'))
            out.append(torch.softmax(-d2, 1) @ ym)
        return torch.cat(out)
    def penalty(self): return 0.


def nparams(m): return sum(p.numel() for p in m.parameters())


def fit(model, data, wd, lr):
    (Xt, yt, ft), (Xv, yv, fv), (Xs, ys, fs) = data
    mem = (Xt, yt); opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd); best = (np.inf, None, 0)
    for t in range(1, STEPS + 1):
        opt.zero_grad(); loss = ((model(Xt, mem=mem, loo=True) - yt) ** 2).mean() + model.penalty(); loss.backward(); opt.step()
        if t % EVERY == 0:
            with torch.no_grad(): v = float(((model(Xv, mem=mem) - yv) ** 2).mean())
            if v < best[0]: best = (v, copy.deepcopy(model.state_dict()), t)
    with torch.no_grad():
        fin = (float(((model(Xt, mem=mem) - yt) ** 2).mean()), float(((model(Xs, mem=mem) - fs) ** 2).mean()))
        model.load_state_dict(best[1])
        tr = float(((model(Xt, mem=mem) - yt) ** 2).mean()); te = float(((model(Xs, mem=mem) - fs) ** 2).mean())
    return best[0], te, tr, fin[0], fin[1], best[2]


def oracle(w, tr, te):
    (X, y, f, c), (Xs, ys, fs, cs) = tr, te; pred = np.zeros(len(Xs))
    for k in range(C):
        if w['kinds'][k] == 'null': continue
        B = w['U'] if w['kinds'][k] == 'shared' else w['Cp']; i, j = c == k, cs == k
        if i.sum() == 0: continue
        coef = np.linalg.lstsq(X[i] @ B, y[i], rcond=None)[0]; pred[j] = Xs[j] @ B @ coef
    return float(((pred - fs) ** 2).mean())


def run(job):
    task, seed, n = job; torch.set_num_threads(1); torch.manual_seed(seed)
    w = world(seed); parts = [sample(w, m, np.random.default_rng([seed, k, n]), task) for k, m in ((1, n), (2, n // 2), (3, 20000))]
    T = lambda a: torch.tensor(a, dtype=torch.float32)
    data = [(T(x), T(y), T(f)) for x, y, f, _ in parts]
    rows = [(task, seed, n, 'oracle', '', 0, np.nan, oracle(w, parts[0], parts[2]), np.nan, np.nan, np.nan, 0)]
    for name, (knob, vals) in GRIDS.items():
        if name.startswith('episodic') and n > 1000: continue      # O(n^2) per step: run at the small size only
        for v in vals:
            torch.manual_seed(seed)
            r = v if knob == 'r' else None; wd = v if knob == 'wd' else 1e-4
            m = MLP() if name == 'mlp' else Episodic(r) if name.startswith('episodic') else Attn(r)
            if name.endswith('_fx'): features_first_init(m, data[0][0], np.random.default_rng([seed, 9]))
            res = fit(m, data, wd, LR)
            rows.append((task, seed, n, name, f'{knob}={v}', nparams(m), *res))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sizes', type=int, nargs='+', default=[400, 2000]); ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--noise-seeds', type=int, default=3); ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--jobs', type=int, default=1); ap.add_argument('--tag', default='attention_bottleneck')
    a = ap.parse_args()
    jobs = [('what', s, n) for n in a.sizes for s in range(a.seed0, a.seed0 + a.seeds)]
    jobs += [('noise', s, n) for n in a.sizes for s in range(a.seed0, a.seed0 + a.noise_seeds)]
    out = Path(__file__).resolve().parents[1] / 'results' / f'{a.tag}.tsv'
    with out.open('w') as f, Pool(a.jobs) as pool:
        wr = csv.writer(f, delimiter='\t', lineterminator='\n')
        wr.writerow('task seed n model config params val_mse test_excess train_mse train_mse_final test_excess_final best_step'.split())
        for rows in pool.imap_unordered(run, jobs):
            wr.writerows(rows); f.flush()
            for r in rows: print(*r[:6], *(round(x, 4) if isinstance(x, float) else x for x in r[6:]), flush=True)


if __name__ == '__main__':
    main()
