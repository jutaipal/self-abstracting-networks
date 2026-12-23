"""Loss-weighting designs for an end-to-end CNN on MR001 (n = 6000), with post-hoc correction.

Reuses run.py / lc.py unmodified (generator, MiniAG, metrics, discovery bank). New here:
 - fit_w: a copy of run.fit whose only change is a per-sequence weight in the loss
   (F.mse_loss -> mean of w * squared error). Epoch cap, optimiser, augmentation, early stopping on
   UNWEIGHTED validation MSE are all as in run.fit.
 - weight designs built from the planted motif carriers (ORACLE: true motif identities, all 48 incl. nulls)
 - corrections applied to the trained weighted network, fitted on the UNWEIGHTED training set:
     affine : y ~ a * pred + b
     head   : ridge refit of the final linear layer on the 64 penultimate activations (alpha from val)
Reported per row: lc.metrics (functional_recovered/40, rarest10, bin4 = mean effect ratio of the rarest
active motifs, null_rms, iid_excess) plus bin1 = mean effect ratio of the 12 most frequent motifs.
"""
import sys, os, csv, math, copy
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, os.path.join(HERE, '..', 'learning_curve'))
import numpy as np, torch
from sklearn.linear_model import Ridge, LinearRegression
import run as R, lc
torch.set_num_threads(1)
N = 6000

def fit_w(m, x, y, w, v, yv, seed, epochs):
    r = np.random.default_rng(seed); y = torch.tensor(y, dtype=torch.float32); w = torch.tensor(w, dtype=torch.float32)
    opt = torch.optim.AdamW(m.parameters(), lr=.002, weight_decay=.001); best = (1e30, None, 0)
    for e in range(epochs):
        m.train()
        for i in np.array_split(r.permutation(len(x)), math.ceil(len(x) / 128)):
            z = x[i]; z = z.flip((1, 2)) if r.random() < .5 else z
            opt.zero_grad(); loss = (w[i] * (m(z) - y[i]) ** 2).mean(); loss.backward(); opt.step()   # only change vs run.fit
        vloss = float(np.mean((R.predict(m, v) - yv) ** 2))
        if vloss < best[0]: best = (vloss, copy.deepcopy(m), e + 1)
    return best[1], best[2]

def feats(m, x):
    """flip-averaged prediction and penultimate (GELU) activations"""
    m.eval(); store = []
    h = m.head[1].register_forward_hook(lambda mod, i, o: store.append(o.detach()))
    P, Fz = [], []
    with torch.no_grad():
        for z in x.split(256):
            store.clear(); p1 = m(z); f1 = store[0]; store.clear(); p2 = m(z.flip((1, 2))); f2 = store[0]
            P.append((p1 + p2) / 2); Fz.append((f1 + f2) / 2)
    h.remove(); return torch.cat(P).numpy(), torch.cat(Fz).numpy()

def effect_ratios(ids, beta, A, B, d, pa, pb):
    rec = pb - pa; rr = []
    for j in range(R.M):
        s = slice(j * 64, (j + 1) * 64); ch = (B[s][:, ids] - A[s][:, ids]).toarray()
        cl = (ch[:, j] == 1) & (np.count_nonzero(ch, axis=1) == 1)
        rr.append(float(rec[s][cl].mean() / beta[j]) if cl.any() and beta[j] else None)
    return rr

def designs(Xtr, ids, rng):
    P = np.asarray((Xtr[:, ids] > 0).todense()); f = P.mean(0); fr = np.maximum(f, 1e-4)
    def carrier_max(a):
        s = np.where(P, fr ** (-a), (fr.max()) ** (-a)); w = s.max(1); w = w / w.min(); return w
    out = {'none': np.ones(len(P))}
    w = carrier_max(.5); out['isqrt_max'] = w
    w2 = np.minimum(carrier_max(1.0), 20.); out['inv_max_cap20'] = w2
    rare = np.zeros(len(P), bool); active = [j for j in range(R.M) if j % 6 != 5]; rare_idx = active[-10:]
    rare[P[:, rare_idx].any(1)] = True; out['rare10_x5'] = np.where(rare, 5., 1.)
    out['random_like_isqrt'] = rng.permutation(out['isqrt_max'])
    for k in out: out[k] = out[k] / out[k].mean()
    return out, f

def main(seed):
    ids, beta, x, X, t, y, a, b, A, B, d = lc.data(seed, N)
    va, te = slice(0, lc.NV), slice(lc.NV, lc.NV + lc.NT); tr = slice(lc.NV + lc.NT, lc.NV + lc.NT + N)
    xv, xe, xt = R.tensor(x[va]), R.tensor(x[te]), R.tensor(x[tr]); at, bt = R.tensor(a), R.tensor(b)
    W, f = designs(X[tr], ids, np.random.default_rng(seed + 7))
    out = []
    def row(method, design, pa, pb, p, **kw):
        r = dict(seed=seed, design=design, method=method, **lc.metrics(ids, beta, A, B, d, pa, pb, p, t[te]), **kw)
        rr = effect_ratios(ids, beta, A, B, d, pa, pb); r['bin1'] = float(np.mean([v for v in rr[:12] if v is not None]))
        out.append(r); print(r, flush=True)
        with open(f'wt_{seed}.tsv', 'w') as fh:
            ks = list(dict.fromkeys(k for r_ in out for k in r_)); w_ = csv.DictWriter(fh, fieldnames=ks, delimiter='\t', restval=''); w_.writeheader(); w_.writerows(out)
    # reference: recursive discovery + ridge (as lc.py)
    sel = lc.bank(X[tr], y[tr], 64, True, int(.75 * N)); q = X[:, sel].toarray()
    rg = Ridge(alpha=5).fit(q[tr], y[tr]); row('recursive64', '-', rg.predict(A[:, sel].toarray()), rg.predict(B[:, sel].toarray()), rg.predict(q[te]))
    ep = max(30, math.ceil(30 * 6000 / N))
    for name, w in W.items():
        neff = float(w.sum() ** 2 / (w ** 2).sum())
        torch.manual_seed(seed); m, best = fit_w(R.MiniAG(), xt, y[tr], w, xv, y[va], seed, ep)
        pa, fa = feats(m, at); pb, fb = feats(m, bt); pe, fe = feats(m, xe); ptr, ftr = feats(m, xt)
        kw = dict(best_epoch=best, n_eff=round(neff, 1), w_max=round(float(w.max()), 2))
        row('raw', name, pa, pb, pe, **kw)
        lr = LinearRegression().fit(ptr[:, None], y[tr]); aff = lambda p: lr.predict(p[:, None])
        row('affine', name, aff(pa), aff(pb), aff(pe), **kw, slope=round(float(lr.coef_[0]), 3))
        al = min((1, 10, 100, 1000), key=lambda l: np.mean((Ridge(alpha=l).fit(ftr, y[tr]).predict(feats(m, xv)[1]) - y[va]) ** 2))
        hd = Ridge(alpha=al).fit(ftr, y[tr]); row('head', name, hd.predict(fa), hd.predict(fb), hd.predict(fe), **kw, head_alpha=al)

if __name__ == '__main__':
    main(int(sys.argv[1]))
