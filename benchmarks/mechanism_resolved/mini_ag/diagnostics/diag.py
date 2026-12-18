"""Why does mini_ag miss weak motifs at n=6000? Five arms isolate the candidate causes.

  base        sigma=2, width 32                  reference
  noiseless   sigma=0, width 32                  is it memorisation of label noise?
  lownoise    sigma=0.5, width 32                dose-response on the same question
  narrow      sigma=2, width 8  (~2.6k params)   is it capacity available for memorisation?
  residual    sigma=2, width 32, target with the true contribution of ranks 1-12 removed
              -> is it interference from strong motifs crowding the shared filters?

The residual arm is the test that distinguishes "weak signal is unlearnable at this n" from
"weak signal is learnable but masked by stronger terms". Same sequences, same noise draw, only
the regression target changes; the weak motifs' own signal is untouched.

Reuses run.py (generator, MiniAG, fit, predict) and lc.py (pool layout) unchanged.
"""
import sys, math, csv, copy
from pathlib import Path
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent)); sys.path.insert(0, str(here.parent / 'learning_curve'))
import numpy as np, torch
from torch.nn import functional as F
from sklearn.linear_model import Ridge
import run as R, lc
torch.set_num_threads(1)

N, NV, NT, EPOCHS, PATIENCE = 6000, lc.NV, lc.NT, 60, 12

def data(seed, sigma):
    """lc.data at n=6000 with settable noise; rng draw order is identical across sigma."""
    r = np.random.default_rng(seed)
    ids = np.sort(np.unique(R.canon(np.arange(R.V)))); ids = r.choice(ids, R.M, replace=False)
    motifs = (ids[:, None] // R.POW) % 4
    beta = r.choice([-1., 1.], R.M) * r.uniform(2, 4, R.M); beta[5::6] = 0
    prob = .5 * np.arange(1, R.M + 1) ** (-1.25)
    x = R.generate(r, N + NV + NT, motifs, prob); X = R.matrix(x)
    truth = X[:, ids] @ beta; y = truth + r.normal(0, 1, len(x)) * sigma
    a = R.generate(r, R.M * 64, motifs, prob); b = a.copy()
    for i in range(len(a)):
        j = i // 64; p = int(r.integers(0, R.L - R.K + 1)); m = motifs[j]
        b[i, p:p + R.K] = m if r.random() < .5 else 3 - m[::-1]
    return ids, beta, x, X, truth, y, a, b, R.matrix(a), R.matrix(b)

def ratios(ids, beta, A, B, pa, pb):
    """Per-motif functional recovery on clean single-motif interventions (lc.metrics logic)."""
    rec = pb - pa; out = []
    for j in range(R.M):
        s = slice(j * 64, (j + 1) * 64); ch = (B[s][:, ids] - A[s][:, ids]).toarray()
        cl = (ch[:, j] == 1) & (np.count_nonzero(ch, axis=1) == 1)
        out.append(float(rec[s][cl].mean() / beta[j]) if cl.any() and beta[j] else None)
    return out

def summarise(rr, lo, hi):
    return sum(rr[j] is not None and .5 <= rr[j] <= 1.5 for j in range(lo, hi))

def main(seed):
    rows = []
    for arm, sigma, width, drop in [('base', 2., 32, 0), ('noiseless', 0., 32, 0), ('lownoise', .5, 32, 0),
                                    ('narrow', 2., 8, 0), ('residual', 2., 32, 12)]:
        ids, beta, x, X, truth, y, a, b, A, B = data(seed, sigma)
        tgt, btgt = y.copy(), beta.copy()
        if drop:  # remove the true contribution of the strongest `drop` motifs from the target
            tgt = y - X[:, ids[:drop]] @ beta[:drop]; truth = truth - X[:, ids[:drop]] @ beta[:drop]
            btgt = beta.copy(); btgt[:drop] = 0
        va, te = slice(0, NV), slice(NV, NV + NT); tr = slice(NV + NT, NV + NT + N)
        xv, xe, xt = R.tensor(x[va]), R.tensor(x[te]), R.tensor(x[tr]); at, bt = R.tensor(a), R.tensor(b)
        # recursive64 reference on the same target
        sel = lc.bank(X[tr], tgt[tr], 64, True, int(.75 * N)); q = X[:, sel].toarray()
        rg = min([Ridge(alpha=l).fit(q[tr], tgt[tr]) for l in (1, 5, 20, 80)], key=lambda z: np.mean((z.predict(q[va]) - tgt[va]) ** 2))
        rr = ratios(ids, btgt, A, B, rg.predict(A[:, sel].toarray()), rg.predict(B[:, sel].toarray()))
        rows.append(dict(seed=seed, arm=arm, sigma=sigma, width=width, dropped=drop, active_total=int(np.count_nonzero(btgt)), method='recursive64',
                         params=65, best_epoch=None, train_excess=None,
                         test_excess=float(np.mean((rg.predict(q[te]) - truth[te]) ** 2)),
                         func_all=summarise(rr, 0, 48), func_13_48=summarise(rr, 12, 48), func_37_48=summarise(rr, 36, 48)))
        print(rows[-1], flush=True)
        # mini_ag: run.fit body with early stopping
        torch.manual_seed(seed); m = R.MiniAG(width)
        rng = np.random.default_rng(seed); yt = torch.tensor(tgt[tr], dtype=torch.float32)
        opt = torch.optim.AdamW(m.parameters(), lr=.002, weight_decay=.001); best = (1e30, None, 0); since = 0
        for e in range(EPOCHS):
            m.train()
            for i in np.array_split(rng.permutation(N), math.ceil(N / 128)):
                z = xt[i]; z = z.flip((1, 2)) if rng.random() < .5 else z
                opt.zero_grad(); F.mse_loss(m(z), yt[i]).backward(); opt.step()
            v = float(np.mean((R.predict(m, xv) - tgt[va]) ** 2))
            if v < best[0]: best = (v, copy.deepcopy(m), e + 1); since = 0
            else: since += 1
            if since >= PATIENCE: break
        m = best[1]; rr = ratios(ids, btgt, A, B, R.predict(m, at), R.predict(m, bt))
        rows.append(dict(seed=seed, arm=arm, sigma=sigma, width=width, dropped=drop, active_total=int(np.count_nonzero(btgt)), method='mini_ag',
                         params=sum(p.numel() for p in m.parameters()), best_epoch=best[2],
                         train_excess=float(np.mean((R.predict(m, xt) - truth[tr]) ** 2)),
                         test_excess=float(np.mean((R.predict(m, xe) - truth[te]) ** 2)),
                         func_all=summarise(rr, 0, 48), func_13_48=summarise(rr, 12, 48), func_37_48=summarise(rr, 36, 48)))
        print(rows[-1], flush=True)
        with open(here / f'v2_diag_{seed}.tsv', 'w') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t'); w.writeheader(); w.writerows(rows)

if __name__ == '__main__':
    main(int(sys.argv[1]))
