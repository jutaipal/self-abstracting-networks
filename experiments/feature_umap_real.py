"""Features-first maps on real single-cell RNA-seq: 10x Chromium mixture of 5 lung adenocarcinoma cell lines
(Tian et al. 2019, sc_mixology, sce_sc_10x_5cl_qc; 3918 cells x 11786 genes, UMI counts). Labels are the
genotype-based demuxlet calls (cell_line_demuxlet), independent of expression; only singlets are used.
The data are obtained with experiments/extract_sc_mixology.py (not committed).

Rare-population design (fixed before running, after a pilot on subsample seed 0 that is not reported):
each of the 5 lines in turn is made rare by keeping only 30 or 15 of its cells (subsample seeds 1-2), all
other singlets kept: 20 datasets.
Methods (UMAP n_neighbors 15, min_dist .3 everywhere):
  standard   Scanpy: normalize_total 1e4, log1p, 2000 highly variable genes (seurat flavour), scale, PCA 30, UMAP.
  pearson    Scanpy analytic Pearson residuals: 2000 genes by residual variance, residuals, PCA 30, UMAP.
  fx         features first (feature_umap.featuresfirst): count splitting, modules found on half A with
             family-wise permutation thresholds (correlation and top-1% overlap), confirmed on half B, split
             general -> particular, recursive within-context round; replicated neighbour links; UMAP
             initialised from module scores. Candidate genes: the 4000 with the highest mean count (no
             variance or label information).
Metrics: rare purity (share of each rare cell's 10 nearest neighbours in 2-D that are rare), rare majority,
overall type purity, and whether some module marks the rare line (AUC of the module score for rare vs other
cells >= .95 for the best module).
Run: python experiments/feature_umap_real.py --data <pickle from extract_sc_mixology.py>
"""
import argparse, csv, pickle, warnings
from pathlib import Path
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score
import umap, anndata as ad, scanpy as sc
import feature_umap as fu

warnings.filterwarnings('ignore')
LINES = ['A549', 'H1975', 'H2228', 'H838', 'HCC827']


def load(path):
    d = pickle.load(open(path, 'rb')); dim, vals = d['dense']
    X = np.asarray(vals, dtype=np.int64).reshape(dim[1], dim[0])          # R column-major: cells x genes
    keep = d['demuxlet_cls'] == 'SNG'
    return X[keep], d['cell_line_demuxlet'][keep]


def dataset(X, lab, rare, k, seed):
    rng = np.random.default_rng([seed, LINES.index(rare), k])
    idx = np.where(lab != rare)[0]; r = rng.choice(np.where(lab == rare)[0], k, replace=False)
    sel = np.sort(np.r_[idx, r]); Xs = X[sel]; ls = lab[sel]
    g = (Xs > 0).sum(0) >= 3; return Xs[:, g], ls


def standard(X, seed):
    a = ad.AnnData(X.astype(np.float32)); sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a, n_top_genes=2000, flavor='seurat'); a = a[:, a.var.highly_variable].copy()
    sc.pp.scale(a, max_value=10); sc.pp.pca(a, n_comps=30, random_state=seed)
    return umap.UMAP(n_neighbors=15, min_dist=.3, random_state=seed).fit_transform(a.obsm['X_pca'])


def pearson(X, seed):
    a = ad.AnnData(X.astype(np.float32))
    sc.experimental.pp.highly_variable_genes(a, flavor='pearson_residuals', n_top_genes=2000)
    a = a[:, a.var.highly_variable].copy(); sc.experimental.pp.normalize_pearson_residuals(a)
    sc.pp.pca(a, n_comps=30, random_state=seed)
    return umap.UMAP(n_neighbors=15, min_dist=.3, random_state=seed).fit_transform(a.obsm['X_pca'])


def features_first(X, seed):
    top = np.argsort(-X.mean(0))[:4000]
    Y, (mods, S) = fu.featuresfirst(X[:, top], None, seed)
    return Y, S, len(mods)


def metrics(Y, lab, rare, S=None):
    nn = NearestNeighbors(n_neighbors=11).fit(Y).kneighbors(Y, return_distance=False)[:, 1:]
    same = (lab[nn] == lab[:, None]).mean(1); r = lab == rare
    out = dict(type_purity=float(same.mean()), rare_purity=float(same[r].mean()), rare_majority=float((same[r] > .5).mean()))
    if S is not None: out['rare_module_auc'] = float(max(roc_auc_score(r, S[:, j]) for j in range(S.shape[1])))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--seeds', type=int, nargs='+', default=[1, 2])
    ap.add_argument('--sizes', type=int, nargs='+', default=[30, 15]); ap.add_argument('--lines', nargs='+', default=LINES)
    ap.add_argument('--tag', default='feature_umap_real'); ap.add_argument('--plot', nargs=3, metavar=('LINE', 'SIZE', 'SEED'))
    a = ap.parse_args(); X, lab = load(a.data); print('singlets', X.shape, dict(zip(*np.unique(lab, return_counts=True))), flush=True)
    root = Path(__file__).resolve().parents[1] / 'results'; rows = []
    jobs = [(l, k, s) for l in a.lines for k in a.sizes for s in a.seeds]
    for rare, k, seed in jobs:
        Xs, ls = dataset(X, lab, rare, k, seed); res = {}
        res['standard'] = (standard(Xs, seed), None, None); res['pearson'] = (pearson(Xs, seed), None, None)
        Y, S, nm = features_first(Xs, seed); res['fx'] = (Y, S, nm)
        for m, (Y, S, nm) in res.items():
            r = metrics(Y, ls, rare, S); rows.append(dict(rare_line=rare, rare_cells=k, seed=seed, method=m, n_cells=len(ls), n_modules=nm if nm else '', **r))
            print(rare, k, seed, m, {q: round(v, 3) for q, v in r.items()}, nm or '', flush=True)
        if a.plot and (rare, str(k), str(seed)) == tuple(a.plot): plot(res, ls, rare, root / f'{a.tag}_{rare}_{k}_{seed}.png')
    keys = ['rare_line', 'rare_cells', 'seed', 'method', 'n_cells', 'n_modules', 'type_purity', 'rare_purity', 'rare_majority', 'rare_module_auc']
    with (root / f'{a.tag}.tsv').open('w') as f:
        w = csv.DictWriter(f, keys, delimiter='\t', lineterminator='\n', restval=''); w.writeheader(); w.writerows(rows)


def plot(res, lab, rare, path):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    titles = {'standard': 'Standard UMAP (Scanpy HVG + PCA)', 'pearson': 'UMAP on Pearson residuals', 'fx': 'Features-first map'}
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.4))
    for a_, m in zip(ax, ['standard', 'pearson', 'fx']):
        Y = res[m][0]; r = lab == rare; a_.set_xticks([]); a_.set_yticks([])
        for s in a_.spines.values(): s.set_visible(False)
        a_.scatter(*Y[~r].T, s=4, c='#c9c9c9', lw=0); a_.scatter(*Y[r].T, s=16, c='#257de0', lw=.4, edgecolors='white', label=f'rare line {rare} ({r.sum()} cells)')
        span = np.ptp(Y, 0)
        for l in LINES:
            c = np.median(Y[lab == l], 0) + np.array([.03, .03]) * span; a_.text(*c, l, fontsize=10, color='#191919', ha='left', va='bottom', weight='bold')
        a_.set_title(titles[m], fontsize=12, color='#191919', loc='left')
    ax[0].legend(loc='lower left', frameon=False, fontsize=9, markerscale=2)
    fig.text(.01, .01, 'Real 10x data: 5-cell-line mixture (Tian et al. 2019), labels from genotype (demuxlet); one line subsampled to make it rare.', fontsize=9, color='#666666')
    fig.tight_layout(rect=(0, .04, 1, 1)); fig.savefig(path, dpi=130)


if __name__ == '__main__':
    main()
