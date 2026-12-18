"""Three method classes on MR-TRAP. Does the staircase separate them?

  recursive64   run.bank: 4 rounds of marginal screening on the running residual (the repo's
                current recursive discovery), then ridge. Residualising never breaks a balanced
                gate, so levels 1 and 2 should stay invisible.
  conditional   the same screening, but each round SPLITS the data on an already-discovered
                feature and re-screens inside the split, then fits with the interaction terms.
                This is the minimal prototype of abstraction that revises its own context.
  mini_ag       the end-to-end CNN (run.MiniAG), unchanged.

Reported per motif class: how many of R / A / B / C / Z are recovered, plus test excess MSE
against the noiseless truth. Z (null) counts are the false-positive check.
"""
import sys, csv, math, copy
from pathlib import Path
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here)); sys.path.insert(0, str(here.parent / 'mini_ag'))
import numpy as np, torch
from torch.nn import functional as F
from sklearn.linear_model import Ridge
import run as R, trap as T
torch.set_num_threads(1)

NV, NT, EPOCHS, PATIENCE = 2000, 4000, 60, 12

def fit_ridge(f, y, tr, va):
    return min([Ridge(alpha=l).fit(f[tr], y[tr]) for l in (1, 5, 20, 80)], key=lambda z: np.mean((z.predict(f[va]) - y[va]) ** 2))

def recursive(X, y, tr, nfit, rounds=4, per=16):
    """run.bank, verbatim in behaviour: marginal screening on the running residual."""
    Xf, yf = X[tr][:nfit], y[tr][:nfit]; c = np.asarray(Xf.sum(0)).ravel()
    den = np.sqrt(np.maximum(c * (1 - c / nfit), 1)); chosen = []; r = yf.copy()
    for _ in range(rounds):
        s = np.abs(Xf.T @ (r - r.mean())) / den; s[c < 4] = -1; s[chosen] = -1
        chosen.extend((-s).argsort()[:per].tolist())
        f = Xf[:, chosen].toarray(); r = yf - Ridge(alpha=5).fit(f, yf).predict(f)
    return [(j, None) for j in chosen]

def conditional(X, y, tr, nfit, depth=3, per=8):
    """Screen, then re-screen inside subpopulations defined by what was already found.

    A term is (kmer, context), where context is a list of (kmer, value) conditions. Contexts are
    expanded only from features that scored highly in the context above, which is the recursion
    the residual version lacks."""
    Xf, yf = X[tr][:nfit], y[tr][:nfit]; terms = []; frontier = [[]]; seen = set()
    for _ in range(depth):
        nxt = []
        for ctx in frontier:
            mask = np.ones(nfit, bool)
            for k, v in ctx: mask &= (np.asarray(Xf[:, k].todense()).ravel() > .5) == bool(v)
            if mask.sum() < 400: continue
            Xs, ys = Xf[mask], yf[mask]; c = np.asarray(Xs.sum(0)).ravel()
            den = np.sqrt(np.maximum(c * (1 - c / mask.sum()), 1))
            s = np.abs(Xs.T @ (ys - ys.mean())) / den; s[c < 4] = -1
            for k in (-s).argsort()[:per]:
                key = (k, tuple(sorted(ctx)))
                if key in seen: continue
                seen.add(key); terms.append((int(k), list(ctx)))
                nxt.append(ctx + [(int(k), 1)]); nxt.append(ctx + [(int(k), 0)])
        frontier = nxt
    return terms

def build(X, terms):
    """Indicator for each (kmer, context) term, over all sequences."""
    cols = []
    for k, ctx in terms:
        v = np.asarray(X[:, k].todense()).ravel() > .5
        for ck, cv in (ctx or []): v = v & ((np.asarray(X[:, ck].todense()).ravel() > .5) == bool(cv))
        cols.append(v.astype(np.float32))
    return np.stack(cols, 1)

def recovered(terms, ids, names):
    """Which designed motifs appear in the selected term set, by class."""
    sel = {k for k, _ in terms}; hit = {nm: int(ids[j] in sel) for j, nm in enumerate(names)}
    return {g: sum(v for nm, v in hit.items() if nm[0] == g) for g in 'RABCZ'}

def main(seed, n):
    r, ids, motifs, eff, prob = T.design(seed)
    x, present = T.generate(r, n + NV + NT, motifs, prob)
    truth = T.target(present, eff); y = truth + r.normal(0, T.SIGMA, len(x)); X = R.matrix(x)
    names = ['R'] + [f'A{j+1}' for j in range(T.NA)] + [f'B{k+1}' for k in range(T.NB)] + [f'C{i+1}' for i in range(T.NC)] + [f'Z{i+1}' for i in range(T.NZ)]
    va, te, tr = slice(0, NV), slice(NV, NV + NT), slice(NV + NT, NV + NT + n); nfit = int(.75 * n)
    rows = []
    for name, finder in [('recursive64', recursive), ('conditional', conditional)]:
        terms = finder(X, y, tr, nfit); f = build(X, terms); m = fit_ridge(f, y, tr, va)
        rows.append(dict(seed=seed, n_train=n, method=name, n_terms=len(terms),
                         test_excess=float(np.mean((m.predict(f[te]) - truth[te]) ** 2)), **recovered(terms, ids, names)))
        print(rows[-1], flush=True)
    torch.manual_seed(seed); m = R.MiniAG(length=x.shape[1])
    xt, xv, xe = R.tensor(x[tr]), R.tensor(x[va]), R.tensor(x[te])
    rng = np.random.default_rng(seed); yt = torch.tensor(y[tr], dtype=torch.float32)
    opt = torch.optim.AdamW(m.parameters(), lr=.002, weight_decay=.001); best = (1e30, None, 0); since = 0
    for e in range(EPOCHS):
        m.train()
        for i in np.array_split(rng.permutation(n), math.ceil(n / 128)):
            z = xt[i]; z = z.flip((1, 2)) if rng.random() < .5 else z
            opt.zero_grad(); F.mse_loss(m(z), yt[i]).backward(); opt.step()
        v = float(np.mean((R.predict(m, xv) - y[va]) ** 2))
        if v < best[0]: best = (v, copy.deepcopy(m), e + 1); since = 0
        else: since += 1
        if since >= PATIENCE: break
    bm = best[1]
    rows.append(dict(seed=seed, n_train=n, method='mini_ag', n_terms=sum(p.numel() for p in bm.parameters()),
                     test_excess=float(np.mean((R.predict(bm, xe) - truth[te]) ** 2)),
                     **{g: None for g in 'RABCZ'}, best_epoch=best[2], epochs_run=e + 1))
    print(rows[-1], flush=True)
    out = here / f'v2_models_{seed}_{n}.tsv'
    with open(out, 'w') as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for d in rows for k in d)), delimiter='\t'); w.writeheader(); w.writerows(rows)

if __name__ == '__main__':
    main(int(sys.argv[1]), int(sys.argv[2]))
