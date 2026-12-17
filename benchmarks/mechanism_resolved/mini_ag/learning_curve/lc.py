"""MR001 learning curve. Reuses run.py (unmodified) for generator, features, model and training.
Differences from run.py main(), all needed to vary training size:
 - one larger pool per seed: val = first 1500, test = next 2000, training = nested prefixes of the rest
 - discovery bank uses the first 75% of the training set (run.py: 4500 of 6000 = 75%)
 - CNN epoch cap scales as max(30, 30*6000/n) so small n gets comparable gradient steps
"""
import sys, math, csv, json
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))
import numpy as np, torch
from sklearn.linear_model import Ridge
import run as R
torch.set_num_threads(1)

SIZES = [1500, 3000, 6000, 12000, 24000, 48000]
NV, NT = 1500, 2000

def data(seed, nmax):
    # identical to run.data except the pool size (9500 -> nmax+3500)
    r = np.random.default_rng(seed); ids = np.sort(np.unique(R.canon(np.arange(R.V)))); ids = r.choice(ids, R.M, replace=False); motifs = (ids[:, None] // R.POW) % 4
    beta = r.choice([-1., 1.], R.M) * r.uniform(2, 4, R.M); beta[5::6] = 0; prob = .5 * np.arange(1, R.M + 1) ** (-1.25)
    x = R.generate(r, nmax + NV + NT, motifs, prob); X = R.matrix(x); truth = X[:, ids] @ beta; y = truth + r.normal(0, 2, len(x))
    a = R.generate(r, R.M * 64, motifs, prob); b = a.copy()
    for i in range(len(a)):
        j = i // 64; p = int(r.integers(0, R.L - R.K + 1)); m = motifs[j]; b[i, p:p + R.K] = m if r.random() < .5 else 3 - m[::-1]
    A, B = R.matrix(a), R.matrix(b); delta = (B[:, ids] - A[:, ids]) @ beta
    return ids, beta, x, X, truth, y, a, b, A, B, delta

def bank(X, y, budget, recursive, nfit):
    # identical to run.bank except X[:4500] -> X[:nfit]
    X = X[:nfit]; y = y[:nfit]; c = np.asarray(X.sum(0)).ravel(); den = np.sqrt(np.maximum(c * (1 - c / len(y)), 1)); chosen = []; r = y.copy()
    for _ in range(4 if recursive else 1):
        s = np.abs(X.T @ (r - r.mean())) / den; s[c < 4] = -1; s[chosen] = -1; chosen.extend(np.argsort(-s)[:budget // (4 if recursive else 1)].tolist()); f = X[:, chosen].toarray(); r = y - Ridge(alpha=5).fit(f, y).predict(f)
    return np.array(chosen)

def metrics(ids, beta, A, B, d, pa, pb, p, t):
    # same definitions as run.record
    rec = pb - pa; rr = []; cm = []
    for j in range(R.M):
        s = slice(j * 64, (j + 1) * 64); ch = (B[s][:, ids] - A[s][:, ids]).toarray(); cl = (ch[:, j] == 1) & (np.count_nonzero(ch, axis=1) == 1)
        rr.append(float(rec[s][cl].mean() / beta[j]) if cl.any() and beta[j] else None); cm.append(float(np.mean((rec[s][cl] - d[s][cl]) ** 2)) if cl.any() else None)
    active = [j for j in range(R.M) if beta[j]]; ok = lambda v: v is not None and .5 <= v <= 1.5
    return dict(iid_excess=float(np.mean((p - t) ** 2)), functional_recovered=sum(ok(v) for v in rr),
                rarest10_recovered=sum(ok(rr[j]) for j in active[-10:]),
                bin4=float(np.mean([rr[j] for j in range(36, 48) if rr[j] is not None])),
                null_rms=float(np.sqrt(np.mean([cm[j] for j in range(R.M) if beta[j] == 0]))))

def main(seed):
    ids, beta, x, X, t, y, a, b, A, B, d = data(seed, max(SIZES))
    va, te = slice(0, NV), slice(NV, NV + NT); xv, xe = R.tensor(x[va]), R.tensor(x[te]); at, bt = R.tensor(a), R.tensor(b); xall = R.tensor(x)
    out = []; traces = {}
    for n in SIZES:
        tr = slice(NV + NT, NV + NT + n); Xtr, ytr = X[tr], y[tr]
        def ridge(q, target):
            return min([Ridge(alpha=l).fit(q[tr], target[tr]) for l in (1, 5, 20, 80)], key=lambda z: np.mean((z.predict(q[va]) - target[va]) ** 2))
        def row(method, pa, pb, p, **kw):
            r = dict(seed=seed, n_train=n, method=method, **metrics(ids, beta, A, B, d, pa, pb, p, t[te]), **kw); out.append(r); print(r, flush=True)
        for name, sel in [('one_pass64', bank(Xtr, ytr, 64, False, int(.75 * n))), ('recursive64', bank(Xtr, ytr, 64, True, int(.75 * n))), ('oracle', ids)]:
            q = X[:, sel].toarray(); m = ridge(q, y); row(name, m.predict(A[:, sel].toarray()), m.predict(B[:, sel].toarray()), m.predict(q[te]))
        ep = max(30, math.ceil(30 * 6000 / n))
        torch.manual_seed(seed); m, best, trace = R.fit(R.MiniAG(), R.tensor(x[tr]), y[tr], xv, y[va], seed, ep); traces[n] = trace
        pa, pb, pe = R.predict(m, at), R.predict(m, bt), R.predict(m, xe)
        row('mini_ag', pa, pb, pe, best_epoch=best, epoch_cap=ep)
        res = y - R.predict(m, xall); sel = bank(Xtr, res[tr], 64, True, int(.75 * n)); q = X[:, sel].toarray(); rg = ridge(q, res)
        row('mini_ag_residual', pa + rg.predict(A[:, sel].toarray()), pb + rg.predict(B[:, sel].toarray()), pe + rg.predict(q[te]), best_epoch=best, epoch_cap=ep)
        keys = sorted({k for r in out for k in r}, key=lambda k: list(out[-1]).index(k) if k in out[-1] else 99)
        with open(f'lc_{seed}.tsv', 'w') as f:
            w = csv.DictWriter(f, fieldnames=keys, delimiter='\t'); w.writeheader(); w.writerows(out)
        json.dump(traces, open(f'lc_trace_{seed}.json', 'w'))

if __name__ == '__main__':
    main(int(sys.argv[1]))
