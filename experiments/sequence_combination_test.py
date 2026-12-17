"""Are motif-family combinations distinct, or does each family add the same amount regardless of partners?

Reads, splits and families as sequence_read_clusters.py. Logistic models of activity (active vs shuffled) fitted on
the discovery reads and evaluated on all held-out evaluation reads:
  count       number of families present (one slope)
  additive    one log-odds effect per family
  pairwise    additive + all 36 pairwise interactions
  position    additive + per family an extra effect when its best occurrence starts before position 40
Held-out log-loss and AUC per model; likelihood-ratio tests on the discovery reads (statsmodels, unpenalised);
per-combination comparison of observed held-out activity with the additive model's prediction (combinations with
>= 40 held-out reads), with binomial z of the deviation.
Run: python experiments/sequence_combination_test.py --signal ... --background ...
"""
import argparse, itertools, csv
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy.stats import chi2
from sklearn.metrics import log_loss, roc_auc_score
import sequence_feature_map as sfm, sequence_read_clusters as src

R = Path(__file__).resolve().parents[1] / 'results'


def design(P, pos, kind):
    F = P.shape[1]; cols = [np.ones(len(P))]
    if kind == 'count': cols.append(P.sum(1))
    else:
        cols += [P[:, f] for f in range(F)]
        if kind == 'pairwise': cols += [P[:, i] * P[:, j] for i, j in itertools.combinations(range(F), 2)]
        if kind == 'position': cols += [P[:, f] * (pos[:, f] < 40) for f in range(F)]
    return np.column_stack(cols).astype(float)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--signal', required=True); ap.add_argument('--background', required=True); a = ap.parse_args()
    S, B = sfm.read(a.signal), sfm.read(a.background); rng = np.random.default_rng(0)
    sS, sB = sfm.split(len(S), rng), sfm.split(len(B), rng)
    cl = pd.read_csv(R / 'huddinge_kmer_map_clusters.tsv', sep='\t'); kz = pd.read_csv(R / 'sequence_feature_map_kmers.tsv', sep='\t')
    zmap = dict(zip(kz.kmer, kz.z_discovery)); F = len(cl); names = list(cl.seed)
    fam_lut = np.full(4 ** 7, -1); z_lut = np.zeros(4 ** 7)
    for f, row in cl.iterrows():
        for w in row.members.split(','): c = src.canon(src.code(w)); fam_lut[c] = f; z_lut[c] = zmap.get(w, 0.)
    def data(iS, iB):
        X = np.r_[S[iS], B[iB]]; y = np.r_[np.ones(len(iS)), np.zeros(len(iB))]; P, pos = src.scan(X, fam_lut, z_lut, F); return P.astype(float), pos, y
    Pd, posd, yd = data(sS[0], sB[0]); Pe, pose, ye = data(sS[2], sB[2])
    fits, rows = {}, []
    for kind in ('count', 'additive', 'pairwise', 'position'):
        Xd = design(Pd, posd, kind); keep = Xd.std(0) > 0; keep[0] = True
        m = sm.Logit(yd, Xd[:, keep]).fit(disp=0, maxiter=200); fits[kind] = (m, keep)
        pe = m.predict(design(Pe, pose, kind)[:, keep])
        rows.append(dict(model=kind, parameters=int(keep.sum()), discovery_loglik=float(m.llf), heldout_logloss=float(log_loss(ye, pe)), heldout_auc=float(roc_auc_score(ye, pe))))
    for big in ('pairwise', 'position'):
        lr = 2 * (fits[big][0].llf - fits['additive'][0].llf); dfree = int(fits[big][1].sum() - fits['additive'][1].sum())
        for r in rows:
            if r['model'] == big: r.update(lr_vs_additive=float(lr), df=dfree, p=float(chi2.sf(lr, dfree)))
    lr = 2 * (fits['additive'][0].llf - fits['count'][0].llf); dfree = int(fits['additive'][1].sum() - fits['count'][1].sum())
    rows[1].update(lr_vs_count=float(lr), df=dfree, p=float(chi2.sf(lr, dfree)))
    tab = pd.DataFrame(rows); print(tab.round(4).to_string(index=False))
    tab.to_csv(R / 'sequence_combination_models.tsv', sep='\t', index=False)
    m, keep = fits['additive']; pe = m.predict(design(Pe, pose, 'additive')[:, keep])
    combo = np.array(['+'.join(names[f] for f in np.where(r > 0)[0]) or 'no family' for r in Pe])
    df = pd.DataFrame(dict(combo=combo, y=ye, p=pe)).groupby('combo').agg(n=('y', 'size'), observed=('y', 'mean'), additive=('p', 'mean'),
                                                                        var=('p', lambda v: float(np.sum(v * (1 - v))))).reset_index()
    df = df[df.n >= 40].copy(); df['z'] = (df.observed * df.n - df.additive * df.n) / np.sqrt(df['var'])
    df['k'] = [0 if c == 'no family' else len(c.split('+')) for c in df.combo]
    df.drop(columns='var').sort_values('z').to_csv(R / 'sequence_combination_deviations.tsv', sep='\t', index=False)
    print(df.drop(columns='var').sort_values('z').round(3).to_string(index=False))
    coef = pd.DataFrame(dict(family=names, log_odds=m.params[1:] if keep[1:].all() else np.nan))
    print(coef.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
