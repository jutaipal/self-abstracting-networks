"""Features-first, UMAP-style maps: a whole-plane layout built only from replicated feature evidence.

Simulated single-cell counts (negative binomial), 3000 cells x 1500 genes:
  7 cell types with power-law sizes (smallest 1%), each marked by 15 genes (log fold change LFC = 2,
  1.5 as a harder condition; at 1.0 in the pilot no method found the rare types);
  a gated state program (15 genes, +LFC) in a random 40% of cells of types B and C only;
  a strong cell-cycle program (40 genes, +1.5) in a random 30% of all cells (nuisance);
  300 'noisy' genes with heavy unstructured overdispersion (NB size .3): high variance, no structure;
  all other genes NB size 20; library sizes log-normal (SD .3).
Pipelines (UMAP n_neighbors 15, min_dist .3 for all):
  standard     normalise to 1e4, log1p, top 1000 genes by variance, scale, PCA 30, UMAP.
  standard_cc  as standard, but the score of a known cell-cycle gene list is regressed out first
               (the common practice; the gene list is privileged information).
  fx           features first. Count splitting (each count binomially split in half, A/B).
               On A: gene-gene correlations; edges r > r0, r0 = the largest correlation over all gene pairs
               after permuting cells independently per gene (family-wise; a 99.9th percentile gave one
               1400-gene component in the seed-0 pilot); modules = connected components with >= 5 genes.
               A second edge statistic, overlap of two genes' top-1% cells, has its own family-wise
               permutation threshold (programs confined to few cells are diluted in correlations over
               all cells; the seed-0 pilot missed the 25-cell type with correlation alone).
               On B: a module is kept only if its mean within-module correlation exceeds the 99.9th
               percentile of the same statistic for random gene sets of equal size (replication).
               Modules of >= 20 genes are split general -> particular by the second eigenvector when
               both parts replicate on B and are more coherent inside than across (the pilot merged
               types B, C and the B/C state program through bridging genes). Then a recursive round
               searches inside groups of cells defined by the confirmed modules.
               Module scores (mean z of log-normalised counts) from A and from B. Neighbour links are kept
               at full strength only if they appear in both halves' 30-NN graphs (others downweighted x3
               in distance). Layout: UMAP on B scores, initialised at the first two principal components of
               the module scores, so the global arrangement is set by the features and UMAP fills the plane.
  fx_cc        as fx, after dropping the module that best matches the same cell-cycle gene list.
Metrics (2-D layout, ground truth known): type purity of 10 nearest neighbours (all cells; rare type),
rare cells whose 10-NN majority is rare, cell-cycle readability (kNN accuracy predicting cycling from
2-D position, chance ~.7), gated-state readability within types B and C (chance ~.6), and per-module
R^2 of predicting its score from 2-D position (how tethered the map is to the features).
Run: python experiments/feature_umap.py --seeds 3 [--plot]
"""
import argparse, csv
from pathlib import Path
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors, KNeighborsClassifier, KNeighborsRegressor
from sklearn.model_selection import cross_val_score
import umap

N, GN, T = 3000, 1500, 7
SIZES = np.array([1.0, .55, .35, .22, .14, .08, .02]); NAMES = list('ABCDEFG')
NM, LFC, NCC, CCLFC, NNOISY = 15, 2.0, 40, 1.5, 300


def simulate(seed):
    rng = np.random.default_rng(seed)
    p = SIZES / SIZES.sum(); counts = np.maximum(1, np.round(p * N)).astype(int); counts[0] += N - counts.sum()
    typ = np.repeat(np.arange(T), counts); rng.shuffle(typ)
    genes = rng.permutation(GN); pos = 0
    def take(k):
        nonlocal pos; g = genes[pos:pos + k]; pos += k; return g
    markers = [take(NM) for _ in range(T)]; state_g = take(NM); cc_g = take(NCC); noisy = take(NNOISY)
    base = np.exp(rng.normal(-.5, 1., GN)); lib = np.exp(rng.normal(0, .3, N))
    logm = np.zeros((N, GN))
    for t in range(T): logm[np.ix_(typ == t, markers[t])] += LFC
    state = (np.isin(typ, [1, 2])) & (rng.random(N) < .4); logm[np.ix_(state, state_g)] += LFC
    cyc = rng.random(N) < .3; logm[np.ix_(cyc, cc_g)] += CCLFC
    mu = lib[:, None] * base[None] * np.exp(logm)
    size = np.full(GN, 20.); size[noisy] = .3
    X = rng.negative_binomial(size[None], size[None] / (size[None] + mu))
    return X, dict(typ=typ, state=state, cyc=cyc, cc_genes=cc_g, markers=markers, state_genes=state_g)


def lognorm(X):
    tot = X.sum(1, keepdims=True); return np.log1p(X / np.maximum(tot, 1) * 1e4)


def zscore(L):
    s = L.std(0); return (L - L.mean(0)) / np.where(s > 0, s, 1)


def standard(X, cc_genes=None, seed=0):
    L = lognorm(X)
    if cc_genes is not None:                                      # regress out the known cell-cycle score
        sc = zscore(L[:, cc_genes]).mean(1); sc = sc - sc.mean()
        L = L - np.outer(sc, (sc @ (L - L.mean(0))) / (sc @ sc))
    hv = np.argsort(-L.var(0))[:1000]
    Z = PCA(30, random_state=seed).fit_transform(zscore(L[:, hv]))
    return umap.UMAP(n_neighbors=15, min_dist=.3, random_state=seed).fit_transform(Z), None


def tails(Z, q, rng):
    """Boolean matrix marking each gene's top-q cells (random tie-breaking)."""
    Zt = Z + 1e-9 * rng.random(Z.shape); idx = np.argpartition(-Zt, q, axis=0)[:q]
    T_ = np.zeros(Z.shape, bool); T_[idx, np.arange(Z.shape[1])[None]] = True; return T_


def replicates(m, RB, rng, G):
    stat = RB[np.ix_(m, m)][np.triu_indices(len(m), 1)].mean()
    null = [RB[np.ix_(s, s)][np.triu_indices(len(m), 1)].mean() for s in (rng.choice(G, len(m), replace=False) for _ in range(200))]
    return stat > np.quantile(null, .999), stat


def split(m, RA, RB, rng, G, depth=0):
    """General -> particular: split a module by the sign of the second eigenvector of its half-A
    correlations; keep the split only if both parts replicate on half B and are more coherent
    inside than across."""
    if len(m) < 20 or depth > 3: return [m]
    w, V = np.linalg.eigh(RA[np.ix_(m, m)] + np.eye(len(m))); v = V[:, -2]
    a, b = m[v > 0], m[v <= 0]
    if min(len(a), len(b)) < 5: return [m]
    ok_a, sa = replicates(a, RB, rng, G); ok_b, sb = replicates(b, RB, rng, G); cross = RB[np.ix_(a, b)].mean()
    if ok_a and ok_b and cross < .5 * min(sa, sb):
        return split(a, RA, RB, rng, G, depth + 1) + split(b, RA, RB, rng, G, depth + 1)
    return [m]


def modules(LA, LB, rng):
    """Discover gene modules on half A, confirm on half B. Two edge statistics, each with a family-wise
    permutation threshold (largest value over all gene pairs after permuting cells per gene):
    Pearson correlation (broad programs) and overlap of the genes' top-1% cells (programs confined to
    a small group of cells, whose correlation over all cells is diluted)."""
    n, G = LA.shape; ZA = zscore(LA); R = (ZA.T @ ZA) / n; np.fill_diagonal(R, 0)
    P = np.stack([rng.permutation(ZA[:, j]) for j in range(G)], 1)
    Rn = (P.T @ P) / n; r0 = Rn[np.triu_indices_from(Rn, 1)].max()
    q = max(10, int(.01 * n)); TA = tails(ZA, q, rng).astype(np.int32); O = TA.T @ TA; np.fill_diagonal(O, 0)
    TP = tails(P, q, rng).astype(np.int32); On = TP.T @ TP; o0 = On[np.triu_indices_from(On, 1)].max()
    E = ((R > r0) | (O > o0)).astype(float); keep = E.sum(1) >= 2; E[~keep] = 0; E[:, ~keep] = 0
    ncomp, lab = connected_components(csr_matrix(E), directed=False)
    mods = [np.where(lab == c)[0] for c in range(ncomp) if (lab == c).sum() >= 5]
    ZB = zscore(LB); RB = (ZB.T @ ZB) / len(ZB); out = []
    for m in mods:
        if replicates(m, RB, rng, G)[0]: out += split(m, R, RB, rng, G)
    return out


def recursive_modules(LA, LB, rng, rounds=3, minc=100):
    """Recursive features-first discovery: after each round, cells are grouped by the confirmed module
    scores (k-means on half A, k = modules + 1) and the search is repeated inside every group with >= minc
    cells on the genes not yet used; weak programs concentrated in a group become detectable there."""
    from sklearn.cluster import KMeans
    mods = modules(LA, LB, rng)
    for _ in range(rounds):
        if not mods: break
        used = np.unique(np.concatenate(mods)); free = np.setdiff1d(np.arange(LA.shape[1]), used)
        S = zscore(np.stack([zscore(LA)[:, m].mean(1) for m in mods], 1))
        lab = KMeans(len(mods) + 1, n_init=5, random_state=0).fit_predict(S); new = []
        for k in range(len(mods) + 1):
            c = lab == k
            if c.sum() < minc: continue
            for m in modules(LA[np.ix_(c, free)], LB[np.ix_(c, free)], rng):
                new.append(free[m])
        if not new: break
        mods = mods + new
    return mods


def featuresfirst(X, cc_genes=None, seed=0, recursive=True):
    rng = np.random.default_rng([seed, 1]); XA = rng.binomial(X, .5); XB = X - XA
    LA, LB = lognorm(XA), lognorm(XB); mods = recursive_modules(LA, LB, rng) if recursive else modules(LA, LB, rng)
    if cc_genes is not None and mods:                             # drop the module that best matches the known list
        j = int(np.argmax([len(np.intersect1d(m, cc_genes)) / len(m) for m in mods])); mods = [m for i, m in enumerate(mods) if i != j]
    score = lambda L: np.stack([zscore(L)[:, m].mean(1) for m in mods], 1)
    SA, SB = zscore(score(LA)), zscore(score(LB))
    D = np.sqrt(((SB[:, None] - SB[None]) ** 2).sum(2))
    nnA = NearestNeighbors(n_neighbors=31).fit(SA).kneighbors(SA, return_distance=False)
    conf = np.zeros_like(D, bool); conf[np.repeat(np.arange(len(SA)), 31), nnA.ravel()] = True; conf |= conf.T
    D = np.where(conf, D, 3 * D)
    k = min(2, SB.shape[1]); init = PCA(k).fit_transform(SB)
    if k == 1: init = np.c_[init, np.zeros(len(init))]
    init = 10 * init / np.abs(init).max()
    Y = umap.UMAP(n_neighbors=15, min_dist=.3, metric='precomputed', init=init, random_state=seed).fit_transform(D)
    return Y, (mods, SB)


def metrics(Y, truth, feats):
    typ, cyc, st = truth['typ'], truth['cyc'], truth['state']
    nn = NearestNeighbors(n_neighbors=11).fit(Y).kneighbors(Y, return_distance=False)[:, 1:]
    same = (typ[nn] == typ[:, None]).mean(1); rare = typ == T - 1
    acc = lambda y, Xs: float(cross_val_score(KNeighborsClassifier(15), Xs, y, cv=5).mean())
    bc = np.isin(typ, [1, 2])
    out = dict(type_purity=float(same.mean()), rare_purity=float(same[rare].mean()), rare_majority=float((same[rare] > .5).mean()),
               cycle_readable=acc(cyc, Y), state_readable=acc(st[bc], Y[bc]))
    if feats is not None:
        out['module_r2_median'] = float(np.median([cross_val_score(KNeighborsRegressor(15), Y, feats[1][:, j], cv=5, scoring='r2').mean() for j in range(feats[1].shape[1])]))
        out['n_modules'] = len(feats[0])
    return out


def describe(mods, truth):
    """Name each module by the planted program it overlaps most (for reporting only)."""
    progs = {**{f'type {NAMES[t]}': g for t, g in enumerate(truth['markers'])}, 'state': truth['state_genes'], 'cycle': truth['cc_genes']}
    names = []
    for m in mods:
        best = max(progs, key=lambda k: len(np.intersect1d(m, progs[k])))
        names.append(f'{best} ({len(np.intersect1d(m, progs[best]))}/{len(m)})')
    return names


def plot(res, truth, path, feats={}):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    typ, cyc = truth['typ'], truth['cyc']; meths = ['standard', 'standard_cc', 'fx_cc']
    titles = {'standard': 'Standard UMAP', 'standard_cc': 'Standard UMAP, cycle regressed out', 'fx_cc': 'Features-first map, cycle module dropped'}
    fig, ax = plt.subplots(2, 3, figsize=(15, 9.6))
    for j, m in enumerate(meths):
        Y = res[m]
        for i in range(2):
            a = ax[i, j]; a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values(): s.set_visible(False)
            if i == 0:
                a.scatter(*Y[typ != T - 1].T, s=4, c='#c9c9c9', lw=0)
                a.scatter(*Y[typ == T - 1].T, s=14, c='#257de0', lw=.4, edgecolors='white', label='rare type G (2%)')
                span = np.ptp(Y, 0)
                for t in range(T):
                    c = np.median(Y[typ == t], 0) + np.array([.035, .035]) * span
                    a.text(*c, NAMES[t], fontsize=12, color='#191919', ha='left', va='bottom', weight='bold')
                if m in feats:                                    # feature compass: each module labelled at its top cells
                    for nm, sc in zip(feats[m][0], feats[m][1].T):
                        top = Y[np.argsort(-sc)[:10]]; c = top[np.argmin(((top[:, None] - top[None]) ** 2).sum(2).sum(1))] - np.array([.035, .035]) * span
                        a.text(*c, nm, fontsize=8, color='#666666', ha='right', va='top', style='italic')
                a.set_title(titles[m], fontsize=12, color='#191919', loc='left')
            else:
                a.scatter(*Y[~cyc].T, s=4, c='#c9c9c9', lw=0, label='not cycling')
                a.scatter(*Y[cyc].T, s=4, c='#f47230', lw=0, label='cycling (30%)')
                a.set_title('Same map, cycling cells', fontsize=11, color='#666666', loc='left')
            if j == 0: a.legend(loc='lower left', frameon=False, fontsize=9, markerscale=2)
    fig.text(.01, .005, 'Simulated counts with planted programs. Bold letters: median position of each cell type. Grey italics: discovered modules, '
             'at their top-scoring cells, named by the planted program they match.', fontsize=9, color='#666666')
    fig.tight_layout(rect=(0, .02, 1, 1)); fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--seeds', type=int, default=3); ap.add_argument('--seed0', type=int, default=1)
    ap.add_argument('--plot', action='store_true'); ap.add_argument('--tag', default='feature_umap')
    ap.add_argument('--lfc', type=float, default=2.0); a = ap.parse_args(); globals()['LFC'] = a.lfc
    root = Path(__file__).resolve().parents[1] / 'results'; rows = []
    for seed in range(a.seed0, a.seed0 + a.seeds):
        X, truth = simulate(seed); res = {}; fdisp = {}
        for m, fn in (('standard', lambda: standard(X, None, seed)), ('standard_cc', lambda: standard(X, truth['cc_genes'], seed)),
                      ('fx', lambda: featuresfirst(X, None, seed)), ('fx_cc', lambda: featuresfirst(X, truth['cc_genes'], seed))):
            Y, feats = fn(); res[m] = Y; r = metrics(Y, truth, feats)
            if feats is not None: fdisp[m] = ([d.split(' (')[0].replace('type ', 'markers ') for d in describe(feats[0], truth)], feats[1])
            if feats is not None and m == 'fx': print(f'seed {seed} modules:', '; '.join(describe(feats[0], truth)), flush=True)
            rows.append(dict(seed=seed, method=m, **r)); print(seed, m, {k: round(v, 3) for k, v in r.items()}, flush=True)
        if a.plot and seed == a.seed0: plot(res, truth, root / f'{a.tag}_seed{seed}.png', fdisp)
    keys = ['seed', 'method', 'type_purity', 'rare_purity', 'rare_majority', 'cycle_readable', 'state_readable', 'module_r2_median', 'n_modules']
    with (root / f'{a.tag}.tsv').open('w') as f:
        w = csv.DictWriter(f, keys, delimiter='\t', lineterminator='\n', restval=''); w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    main()
