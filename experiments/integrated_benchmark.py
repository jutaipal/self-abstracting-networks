"""Integrated benchmark: does abstraction learned from frequent contexts make rare contexts learnable?

World (no supplied gates, no supplied features): 16 contexts with prevalence c^-1.3, identified only
through the input (x = z + M mu_c, centres of norm SEP = 8 in an unknown 4-dim gate subspace of R^16;
SEP = 5 as a harder discovery condition).
y = w_c . x + noise (SD 1), |w_c| = 1.5, w_c in the 12-dim complement: shared contexts use an unknown
rank-3 basis U, private contexts their own direction, null contexts w_c = 0; the 3 most frequent
contexts are shared. Rare contexts = prevalence ranks 5-16 (about 30% of the data).

Pre-registered hypotheses (fresh seeds 101-106, sizes 1000 and 3000, fixed before running):
  H1 staged has lower rare-context excess risk than joint_rrr, local, attn_bn_fx (+restarts), mlp.
  H2 staged recovers at least as many rare non-null contexts as staged_all, with fewer false
     responses in null contexts.
Methods (hyperparameters chosen on the validation split only):
  staged       features first, then abstraction, then particulars. Contexts: k-means (24 clusters) on
               the principal directions of x with variance > 1.5. Basis: OLS coefficient vectors of the
               clusters with >= 60 discovery examples, stacked with weights sqrt(n), top-r singular
               vectors (r on validation). Every cluster (rare ones included) is fitted in that basis;
               the shared response is always fitted in that basis (r + 1 parameters); a private residual
               direction is kept only if it predicts an independent confirmation split (30% of training)
               at one-sided Bonferroni 0.05 across clusters; accepted parts are refitted on all training data. Soft routing by Gaussian
               responsibilities in the cluster space.
  staged_all   same, private directions always kept (no confirmation).
  staged_strict  first design: the shared response must also pass confirmation.
  local        same clusters, independent ridge per cluster (no sharing; alpha on validation).
  joint_rrr    same clusters, joint reduced-rank regression over all clusters (rank on validation):
               holistic multitask sharing without staging or evidence.
  attn_bn_fx   bottlenecked attention with features-first routing (attention_bottleneck.py), r grid;
  attn_bn_fx_restarts  best of 3 initialisations per r by validation (3x compute).
  mlp          16-128-1, weight-decay grid.
  oracle       true contexts and basis (privileged).
Pilot (seed 0, excluded): at SEP 5 clusters were only 87% pure and every method failed on rare contexts,
also with true contexts; requiring confirmation of the shared response (staged_strict) lost to plain
local regression. Design fixed after the pilot, before the sweep: SEP 8 main, shared-by-default.
On the pilot joint_rrr was best on rare contexts (.47 vs staged .55), so H1 may well fail.
Run: python experiments/integrated_benchmark.py --jobs 2 ; python experiments/integrated_benchmark.py --jobs 2 --sep 5 --sizes 3000 --tag integrated_benchmark_sep5
"""
import argparse, csv
from multiprocessing import Pool
from pathlib import Path
import numpy as np, torch
from scipy.stats import norm
import attention_bottleneck as ab

D, G, C, RT, AMP, SEP, ALPHA, SIGMA = 16, 4, 16, 3, 1.5, 8., 1.3, 1.
K, NMIN, CONF, LEVEL, RS = 24, 60, .3, .05, (1, 2, 3, 4, 6)
RARE = np.arange(4, C)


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


def sample(w, n, rng):
    c = rng.choice(C, size=n, p=w['prev']); x = rng.normal(size=(n, D)) + w['mu'][c] @ w['M'].T
    f = (w['W'][c] * x).sum(1)
    return x, f + SIGMA * rng.normal(size=n), f, c


# ---------- features first: contexts from inputs ----------
def contexts(X, rng):
    mu = X.mean(0); _, s, Vt = np.linalg.svd(X - mu, full_matrices=False)
    g = max(1, int((s ** 2 / len(X) > 1.5).sum())); P = Vt[:g]
    Z = (X - mu) @ P.T; best = None
    for _ in range(5):
        cen = Z[rng.choice(len(Z), K, replace=False)]
        for _ in range(100):
            lab = ((Z[:, None] - cen[None]) ** 2).sum(2).argmin(1)
            new = np.stack([Z[lab == k].mean(0) if (lab == k).any() else cen[k] for k in range(K)])
            if np.allclose(new, cen): break
            cen = new
        inertia = ((Z - cen[lab]) ** 2).sum()
        if best is None or inertia < best[0]: best = (inertia, cen)
    cen = best[1]
    def resp(Xn):
        d2 = (((Xn - mu) @ P.T)[:, None] - cen[None]) ** 2
        L = -.5 * d2.sum(2); L -= L.max(1, keepdims=True); E = np.exp(L); return E / E.sum(1, keepdims=True)
    return resp


def lsq(A, y, alpha=1e-6):
    A1 = np.c_[A, np.ones(len(A))]; R = alpha * np.eye(A1.shape[1]); R[-1, -1] = 0
    return np.linalg.solve(A1.T @ A1 + R, A1.T @ y)


def lin(A, coef): return np.c_[A, np.ones(len(A))] @ coef


def confirm(pred, y):
    """One-sided directional z: does a fixed prediction track independent responses?"""
    if len(y) < 4 or pred.std() < 1e-12: return -np.inf
    r = np.corrcoef(pred, y)[0, 1]; return r * np.sqrt(len(y) - 2) / np.sqrt(max(1 - r * r, 1e-12))


def staged(Xtr, ytr, resp, Xv, yv, rng, mode='conf'):
    """mode 'conf': shared response always fitted in the basis, private direction only if confirmed;
    'all': private always kept; 'strict': the shared response also needs confirmation (first design)."""
    lab = resp(Xtr).argmax(1); idx = rng.permutation(len(Xtr)); B = np.zeros(len(Xtr), bool); B[idx[:int(CONF * len(Xtr))]] = True
    Ak = ~B; zthr = norm.ppf(1 - LEVEL / K); stack = []
    for k in range(K):                                            # abstraction from frequent clusters
        i = (lab == k) & Ak
        if i.sum() >= NMIN: stack.append(np.sqrt(i.sum()) * lsq(Xtr[i], ytr[i])[:D])
    if not stack:                                                 # no cluster reaches NMIN: use the 3 largest (crash fix)
        for k in np.argsort(-np.bincount(lab[Ak], minlength=K))[:3]:
            i = (lab == k) & Ak; stack.append(np.sqrt(i.sum()) * lsq(Xtr[i], ytr[i])[:D])
    Uall = np.linalg.svd(np.array(stack).T, full_matrices=False)[0]; best = None
    for r in RS:
        U = Uall[:, :min(r, Uall.shape[1])]; models = []
        for k in range(K):
            i, iA, iB = lab == k, (lab == k) & Ak, (lab == k) & B
            if i.sum() < 3: models.append(None); continue
            shA = lsq(Xtr[iA] @ U, ytr[iA], 1.) if iA.sum() >= 3 else None
            acc_sh = mode != 'strict' or (shA is not None and confirm(lin(Xtr[iB] @ U, shA), ytr[iB]) > zthr)
            sh = lsq(Xtr[i] @ U, ytr[i], 1.) if acc_sh else None
            base = lin(Xtr @ U, sh) if acc_sh else np.full(len(Xtr), ytr[i].mean())
            baseA = lin(Xtr @ U, shA) if (acc_sh and shA is not None) else np.full(len(Xtr), ytr[iA].mean() if iA.any() else 0.)
            pv = None
            if iA.sum() >= 8:                                     # private residual direction
                pa = lsq(Xtr[iA], ytr[iA] - baseA[iA], 10.)
                if mode == 'all' or confirm(lin(Xtr[iB], pa), ytr[iB] - baseA[iB]) > zthr: pv = lsq(Xtr[i], ytr[i] - base[i], 10.)
            models.append((U, sh, ytr[i].mean(), pv))
        pred = lambda Xn, ms=models: predict(ms, resp(Xn), Xn)
        v = float(((pred(Xv) - yv) ** 2).mean())
        if best is None or v < best[0]: best = (v, pred, r)
    return best


def predict(models, Rn, Xn):
    out = np.zeros(len(Xn)); tot = np.zeros(len(Xn))
    for k, m in enumerate(models):
        if m is None: continue
        U, sh, m0, pv = m; p = lin(Xn @ U, sh) if sh is not None else np.full(len(Xn), m0)
        if pv is not None: p = p + lin(Xn, pv)
        out += Rn[:, k] * p; tot += Rn[:, k]
    return out / np.maximum(tot, 1e-12)


def local(Xtr, ytr, resp, Xv, yv):
    lab = resp(Xtr).argmax(1); best = None
    for a in (.1, 1., 10., 100.):
        ms = [(np.eye(D), lsq(Xtr[lab == k], ytr[lab == k], a), 0., None) if (lab == k).sum() >= 3 else None for k in range(K)]
        pred = lambda Xn, ms=ms: predict(ms, resp(Xn), Xn); v = float(((pred(Xv) - yv) ** 2).mean())
        if best is None or v < best[0]: best = (v, pred, a)
    return best


def joint_rrr(Xtr, ytr, resp, Xv, yv, rng):
    lab = resp(Xtr).argmax(1); ks = [k for k in range(K) if (lab == k).sum() >= 3]; best = None
    for r in RS:
        U = np.linalg.qr(rng.normal(size=(D, r)))[0]
        for _ in range(30):                                       # alternate: per-cluster coefficients, shared basis
            co = {k: lsq(Xtr[lab == k] @ U, ytr[lab == k], 1.) for k in ks}
            rows, tgt = [], []
            for k in ks:                                          # y - b_k = (x kron a_k) . vec(U)
                i = lab == k; rows.append(np.einsum('nd,r->ndr', Xtr[i], co[k][:r]).reshape(i.sum(), -1)); tgt.append(ytr[i] - co[k][r])
            A = np.vstack(rows); vec = np.linalg.solve(A.T @ A + 1e-3 * np.eye(A.shape[1]), A.T @ np.concatenate(tgt))
            U = np.linalg.qr(vec.reshape(D, r))[0]
        co = {k: lsq(Xtr[lab == k] @ U, ytr[lab == k], 1.) for k in ks}
        ms = [(U, co[k], 0., None) if k in co else None for k in range(K)]
        pred = lambda Xn, ms=ms: predict(ms, resp(Xn), Xn); v = float(((pred(Xv) - yv) ** 2).mean())
        if best is None or v < best[0]: best = (v, pred, r)
    return best


def oracle(w, X, y, c, Xs, cs):
    pred = np.zeros(len(Xs))
    for k in range(C):
        if w['kinds'][k] == 'null': continue
        Bk = w['U'] if w['kinds'][k] == 'shared' else w['Cp']; i, j = c == k, cs == k
        if i.sum(): pred[j] = Xs[j] @ Bk @ np.linalg.lstsq(X[i] @ Bk, y[i], rcond=None)[0]
    return pred


def neural(name, data, seed, restarts):
    best = None; T = lambda a: torch.tensor(a, dtype=torch.float32)
    tdata = [(T(x), T(y), T(f)) for x, y, f in data]
    grid = (('r', (2, 4, 8)) if name != 'mlp' else ('wd', (1e-4, 1e-2, 1e-1)))
    for v in grid[1]:
        for rep in range(restarts):
            torch.manual_seed(1000 * seed + rep)
            m = ab.MLP() if name == 'mlp' else ab.Attn(v)
            if name != 'mlp': ab.features_first_init(m, tdata[0][0], np.random.default_rng([seed, 9, rep]))
            val, *_ = ab.fit(m, tdata, v if name == 'mlp' else 1e-4, ab.LR)
            if best is None or val < best[0]:
                with torch.no_grad(): best = (val, m(tdata[2][0]).numpy().astype(np.float64), f'{grid[0]}={v}')
    return best


def run(job):
    seed, n = job; torch.set_num_threads(1); w = world(seed)
    (X, y, f, c), (Xv, yv, fv, cv), (Xs, ys, fs, cs) = [sample(w, m, np.random.default_rng([seed, k, n])) for k, m in ((1, n), (2, n // 2), (3, 30000))]
    rng = np.random.default_rng([seed, 7]); resp = contexts(X, rng)
    preds = {'oracle': ('', oracle(w, X, y, c, Xs, cs))}
    for name, fn in (('staged', lambda: staged(X, y, resp, Xv, yv, np.random.default_rng([seed, 8]))),
                     ('staged_all', lambda: staged(X, y, resp, Xv, yv, np.random.default_rng([seed, 8]), 'all')),
                     ('staged_strict', lambda: staged(X, y, resp, Xv, yv, np.random.default_rng([seed, 8]), 'strict')),
                     ('local', lambda: local(X, y, resp, Xv, yv)), ('joint_rrr', lambda: joint_rrr(X, y, resp, Xv, yv, np.random.default_rng([seed, 6])))):
        v, pred, h = fn(); preds[name] = (str(h), pred(Xs))
    data = [(X, y, f), (Xv, yv, fv), (Xs, ys, fs)]
    for name, rs in (('attn_bn_fx', 1), ('attn_bn_fx_restarts', 3), ('mlp', 1)):
        v, p, h = neural('mlp' if name == 'mlp' else 'attn', data, seed, rs); preds[name] = (h, p)
    rows = []
    for name, (h, p) in preds.items():
        e = (p - fs) ** 2; per = np.array([e[cs == k].mean() for k in range(C)])
        sig = np.array([((w['W'][k] * Xs[cs == k]).sum(1) ** 2).mean() for k in range(C)])
        nn_ = w['kinds'] != 'null'; rare = np.zeros(C, bool); rare[RARE] = True
        rows.append((seed, n, name, h, float(e.mean()), float(e[np.isin(cs, RARE)].mean()),
                     int((per < .5 * sig)[nn_ & rare].sum()), int((nn_ & rare).sum()), int((per > .3)[~nn_ & rare].sum()), int((~nn_ & rare).sum())))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sizes', type=int, nargs='+', default=[1000, 3000]); ap.add_argument('--seeds', type=int, default=6)
    ap.add_argument('--seed0', type=int, default=101); ap.add_argument('--jobs', type=int, default=1); ap.add_argument('--tag', default='integrated_benchmark')
    ap.add_argument('--sep', type=float, default=SEP)
    a = ap.parse_args(); globals()['SEP'] = a.sep
    jobs = [(s, n) for n in a.sizes for s in range(a.seed0, a.seed0 + a.seeds)]
    out = Path(__file__).resolve().parents[1] / 'results' / f'{a.tag}.tsv'
    with out.open('w') as fh, Pool(a.jobs) as pool:
        wr = csv.writer(fh, delimiter='\t', lineterminator='\n')
        wr.writerow('seed n method hyper excess_all excess_rare rare_recovered rare_nonnull rare_null_false rare_null'.split())
        for rows in pool.imap_unordered(run, jobs):
            wr.writerows(rows); fh.flush()
            for r in rows: print(*r[:4], *(round(x, 4) if isinstance(x, float) else x for x in r[4:]), flush=True)


if __name__ == '__main__':
    main()
