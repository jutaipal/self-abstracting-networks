"""Does homology leakage (Rafi et al. 2025, bioRxiv 2025.01.22.634321) explain the MR001 result,
and what does it do to features-first and to conditional discovery?

MR001 as published has no leakage: test sequences are freshly drawn, and functional recovery is
measured on a causal intervention panel, so a memorised training association cannot score on it.
This script adds leakage of both kinds the paper distinguishes, and stratifies as it recommends.

  train redundancy   a fraction of the training set is near-duplicate copies (4 of 80 bp mutated,
                     ~95% identity) of other training sequences, each with its own noise draw.
                     Tests whether bank()'s variance-stabilised score, which assumes independent
                     samples, is miscalibrated by clustered duplicates -> false positives.
  test leakage       half the test set is near-duplicate copies of training sequences; the other
                     half is homology-free. Scores are reported per stratum.

Every sequence's target is recomputed from its own motif content after mutation, so function is
allowed to diverge exactly as the paper describes; nothing is copied but the sequence.

Reported per method and stratum: MSE against measured y (what a leaky benchmark would report),
excess MSE against the noiseless truth, and functional recovery on the intervention panel.
OverfitNN (1-nearest neighbour by Hamming distance, predicting that neighbour's measured y) is
the memorisation baseline the paper uses to expose an exploitable stratum.
"""
import sys, csv, math, copy
from pathlib import Path
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'mini_ag')); sys.path.insert(0, str(here.parent / 'mini_ag' / 'learning_curve'))
import numpy as np, torch
from torch.nn import functional as F
from sklearn.linear_model import Ridge
import run as R, lc
sys.path.insert(0, str(here.parent / 'trap'))
import models as TM
torch.set_num_threads(1)

N_UNIQUE, N_DUP, NV, N_CLEAN, N_LEAK = 4000, 2000, 1500, 1000, 1000
SIGMA, MUT, EPOCHS, PATIENCE = 2., 4, 60, 12

def mutate(x, rng, m=MUT):
    z = x.copy()
    for i in range(len(z)):
        p = rng.choice(R.L, m, replace=False); z[i, p] = rng.integers(0, 4, m, dtype=np.int16)
    return z

def build(seed, leaky_train, leaky_test):
    """Assemble train/val/test with the requested leakage; targets always recomputed from content."""
    r = np.random.default_rng(seed)
    ids = np.sort(np.unique(R.canon(np.arange(R.V)))); ids = r.choice(ids, R.M, replace=False)
    motifs = (ids[:, None] // R.POW) % 4
    beta = r.choice([-1., 1.], R.M) * r.uniform(2, 4, R.M); beta[5::6] = 0
    prob = .5 * np.arange(1, R.M + 1) ** (-1.25)
    n_tr_fresh = N_UNIQUE if leaky_train else N_UNIQUE + N_DUP
    fresh = R.generate(r, n_tr_fresh + NV + N_CLEAN, motifs, prob)
    tr_base = fresh[:n_tr_fresh]
    dup = mutate(tr_base[r.integers(0, n_tr_fresh, N_DUP)], r) if leaky_train else np.zeros((0, R.L), np.int16)
    x_tr = np.vstack([tr_base, dup])
    x_va = fresh[n_tr_fresh:n_tr_fresh + NV]; x_clean = fresh[n_tr_fresh + NV:]
    x_leak = mutate(x_tr[r.integers(0, len(x_tr), N_LEAK)], r) if leaky_test else R.generate(r, N_LEAK, motifs, prob)
    x = np.vstack([x_tr, x_va, x_clean, x_leak]); X = R.matrix(x)
    truth = X[:, ids] @ beta; y = truth + r.normal(0, SIGMA, len(x))
    a = R.generate(r, R.M * 64, motifs, prob); b = a.copy()
    for i in range(len(a)):
        j = i // 64; p = int(r.integers(0, R.L - R.K + 1)); m = motifs[j]
        b[i, p:p + R.K] = m if r.random() < .5 else 3 - m[::-1]
    n_tr = len(x_tr)
    sl = dict(tr=slice(0, n_tr), va=slice(n_tr, n_tr + NV), clean=slice(n_tr + NV, n_tr + NV + N_CLEAN),
              leak=slice(n_tr + NV + N_CLEAN, n_tr + NV + N_CLEAN + N_LEAK))
    return ids, beta, x, X, truth, y, a, b, R.matrix(a), R.matrix(b), sl

def overfit_nn(x, y, sl, strat):
    """1-NN by Hamming distance over the training set."""
    tr = x[sl['tr']].astype(np.int8); q = x[sl[strat]].astype(np.int8); out = np.empty(len(q))
    for i in range(0, len(q), 100):
        d = (q[i:i + 100, None, :] != tr[None, :, :]).sum(2)
        out[i:i + 100] = y[sl['tr']][d.argmin(1)]
    return out

def main(seed, leaky_train, leaky_test, tag):
    ids, beta, x, X, truth, y, a, b, A, B, sl = build(seed, leaky_train, leaky_test)
    names = [f'm{j+1}' for j in range(R.M)]
    rows = []
    def add(method, pred_fn, pa, pb, extra=None):
        rec = pb - pa; ratios = []; nulls = []
        for j in range(R.M):
            s = slice(j * 64, (j + 1) * 64); ch = (B[s][:, ids] - A[s][:, ids]).toarray()
            cl = (ch[:, j] == 1) & (np.count_nonzero(ch, axis=1) == 1)
            ratios.append(float(rec[s][cl].mean() / beta[j]) if cl.any() and beta[j] else None)
            if beta[j] == 0 and cl.any(): nulls.append(float(np.mean(rec[s][cl] ** 2)))
        d = dict(seed=seed, config=tag, method=method,
                 functional_recovered=sum(v is not None and .5 <= v <= 1.5 for v in ratios),
                 rarest12=sum(ratios[j] is not None and .5 <= ratios[j] <= 1.5 for j in range(36, 48)),
                 null_rms=float(np.sqrt(np.mean(nulls))) if nulls else None, **(extra or {}))
        for strat in ('clean', 'leak'):
            p = pred_fn(strat)
            d[f'mse_{strat}'] = float(np.mean((p - y[sl[strat]]) ** 2))
            d[f'excess_{strat}'] = float(np.mean((p - truth[sl[strat]]) ** 2))
        rows.append(d); print(d, flush=True)
    # OverfitNN memorisation baseline
    add('overfit_nn', lambda s: overfit_nn(x, y, sl, s), np.zeros(len(a)), np.zeros(len(a)))
    # features-first
    for name, rec in [('one_pass64', False), ('recursive64', True)]:
        sel = lc.bank(X[sl['tr']], y[sl['tr']], 64, rec, int(.75 * (sl['tr'].stop)))
        q = X[:, sel].toarray()
        m = min([Ridge(alpha=l).fit(q[sl['tr']], y[sl['tr']]) for l in (1, 5, 20, 80)],
                key=lambda z: np.mean((z.predict(q[sl['va']]) - y[sl['va']]) ** 2))
        add(name, lambda s, m=m, q=q: m.predict(q[sl[s]]), m.predict(A[:, sel].toarray()), m.predict(B[:, sel].toarray()),
            dict(n_terms=64, false_kmers=int(sum(k not in set(ids) for k in sel))))
    # conditional discovery (trap/models.py prototype)
    terms = TM.conditional(X, y, sl['tr'], int(.75 * sl['tr'].stop))
    f = TM.build(X, terms)
    m = min([Ridge(alpha=l).fit(f[sl['tr']], y[sl['tr']]) for l in (1, 5, 20, 80)],
            key=lambda z: np.mean((z.predict(f[sl['va']]) - y[sl['va']]) ** 2))
    fa, fb = TM.build(A, terms), TM.build(B, terms)
    add('conditional', lambda s, m=m, f=f: m.predict(f[sl[s]]), m.predict(fa), m.predict(fb),
        dict(n_terms=len(terms), false_kmers=int(sum(k not in set(ids) for k, _ in terms))))
    # end-to-end CNN
    torch.manual_seed(seed); mdl = R.MiniAG()
    xt, xv = R.tensor(x[sl['tr']]), R.tensor(x[sl['va']]); at, bt = R.tensor(a), R.tensor(b)
    n = sl['tr'].stop; rng = np.random.default_rng(seed); yt = torch.tensor(y[sl['tr']], dtype=torch.float32)
    opt = torch.optim.AdamW(mdl.parameters(), lr=.002, weight_decay=.001); best = (1e30, None, 0); since = 0
    for e in range(EPOCHS):
        mdl.train()
        for i in np.array_split(rng.permutation(n), math.ceil(n / 128)):
            z = xt[i]; z = z.flip((1, 2)) if rng.random() < .5 else z
            opt.zero_grad(); F.mse_loss(mdl(z), yt[i]).backward(); opt.step()
        v = float(np.mean((R.predict(mdl, xv) - y[sl['va']]) ** 2))
        if v < best[0]: best = (v, copy.deepcopy(mdl), e + 1); since = 0
        else: since += 1
        if since >= PATIENCE: break
    bm = best[1]; cache = {s: R.predict(bm, R.tensor(x[sl[s]])) for s in ('clean', 'leak')}
    add('mini_ag', lambda s: cache[s], R.predict(bm, at), R.predict(bm, bt),
        dict(n_terms=sum(p.numel() for p in bm.parameters()), best_epoch=best[2]))
    out = here / f'leakage_{seed}_{tag}.tsv'
    with open(out, 'w') as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for d in rows for k in d)), delimiter='\t')
        w.writeheader(); w.writerows(rows)

if __name__ == '__main__':
    seed = int(sys.argv[1]); tag = sys.argv[2]
    main(seed, 'trainleak' in tag, 'testleak' in tag, tag)
