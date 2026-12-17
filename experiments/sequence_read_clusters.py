"""Cluster reads by enriched Huddinge motif families, using presence, evidence weight and position.

Data and splits as experiments/sequence_feature_map.py (autoseed STARR-seq promoter 80-bp reads vs shuffled,
60/20/20, seed 0). Families: the 9 Huddinge basins of replicated enriched 7-mers (huddinge_kmer_map_clusters.tsv).
Per read and family: presence (any member 7-mer on either strand), weight w_f = log2 of the family's frequency in
active vs shuffled discovery reads (so a rare but specific family counts as much per occurrence as a common one),
and position = start of the member occurrence with the highest discovery z (0-73), centred and scaled to [-1, 1].
Representations of held-out evaluation reads (up to 4000 per class):
  presence             binary presence of the 9 families
  weighted             presence x w_f
  weighted_position    presence x w_f, plus presence x w_f x position (motif location as extra coordinate)
UMAP (n_neighbors 15, min_dist .3, Euclidean, initialised at 2 principal components) for each. Metrics: activity
readability (15-NN AUC from 2-D position) and family neighbourhood purity (for reads with family f, the share of
their 15 nearest 2-D neighbours that also have f; reported per family and as the mean over families).
Clusters (on weighted_position reads): reads grouped by the set of families they contain; within a combination
of size 1 or 2 with >= 60 reads, split by position into 2 groups (k-means on positions) only if the split
separates activity better than chance? No: always reported descriptively, no claims. Combinations with < 30 reads
are pooled as 'other combinations'.
Run after sequence_feature_map.py and huddinge_kmer_map.py:
  python experiments/sequence_read_clusters.py --signal STARRseq_promoter_80bp.seq --background 80bpshuffled.seq
"""
import argparse, csv
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors, KNeighborsClassifier
from sklearn.model_selection import cross_val_score
import umap
import sequence_feature_map as sfm

K, MAXEVAL = 7, 4000; R = Path(__file__).resolve().parents[1] / 'results'


def code(w): return sum('ACGT'.index(ch) * 4 ** (K - 1 - j) for j, ch in enumerate(w))


def canon(c):
    w = ''.join('ACGT'[(c >> 2 * (K - 1 - j)) & 3] for j in range(K)); return min(c, code(sfm.rc(w)))


def scan(X, fam_lut, z_lut, F):
    """Per read: presence (n, F), position of the best member occurrence (n, F; -1 if absent)."""
    codes = sfm.kmer_codes(X, K); fid = fam_lut[codes]; zz = np.where(fid >= 0, z_lut[codes], -np.inf)
    P = np.zeros((len(X), F), bool); pos = np.full((len(X), F), -1)
    for f in range(F):
        s = np.where(fid == f, zz, -np.inf); has = np.isfinite(s).any(1); P[:, f] = has; pos[has, f] = s[has].argmax(1)
    return P, pos


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--signal', required=True); ap.add_argument('--background', required=True)
    ap.add_argument('--tag', default='sequence_read_clusters'); a = ap.parse_args()
    S, B = sfm.read(a.signal), sfm.read(a.background); rng = np.random.default_rng(0)
    sS, sB = sfm.split(len(S), rng), sfm.split(len(B), rng)                 # identical to sequence_feature_map.py
    cl = pd.read_csv(R / 'huddinge_kmer_map_clusters.tsv', sep='\t'); kz = pd.read_csv(R / 'sequence_feature_map_kmers.tsv', sep='\t')
    zmap = dict(zip(kz.kmer, kz.z_discovery)); F = len(cl); names = list(cl.seed)
    fam_lut = np.full(4 ** K, -1); z_lut = np.zeros(4 ** K)
    for f, row in cl.iterrows():
        for w in row.members.split(','):
            c = canon(code(w)); fam_lut[c] = f; z_lut[c] = zmap.get(w, 0.)
    Pd, _ = scan(S[sS[0]], fam_lut, z_lut, F); Qd, _ = scan(B[sB[0]], fam_lut, z_lut, F)
    w = np.log2((Pd.mean(0) + 1e-4) / (Qd.mean(0) + 1e-4))
    eS, eB = sS[2][:MAXEVAL], sB[2][:MAXEVAL]; X = np.r_[S[eS], B[eB]]; y = np.r_[np.ones(len(eS)), np.zeros(len(eB))].astype(int)
    P, pos = scan(X, fam_lut, z_lut, F); posc = np.where(P, (pos - 36.5) / 36.5, 0.)
    reps = {'presence': P.astype(float), 'weighted': P * w[None], 'weighted_position': np.c_[P * w[None], P * w[None] * posc]}
    rows, coords = [], {}
    for name, M in reps.items():
        init = PCA(2).fit_transform(M); init = 10 * init / np.abs(init).max()
        Y = umap.UMAP(n_neighbors=15, min_dist=.3, init=init, random_state=0).fit_transform(M); coords[name] = Y
        nn = NearestNeighbors(n_neighbors=16).fit(Y).kneighbors(Y, return_distance=False)[:, 1:]
        pur = [float(P[nn[P[:, f]], f].mean()) for f in range(F)]
        auc = float(cross_val_score(KNeighborsClassifier(15), Y, y, cv=5, scoring='roc_auc').mean())
        rows.append(dict(representation=name, activity_auc=auc, mean_family_purity=float(np.mean(pur)), **{f'purity_{names[f]}': pur[f] for f in range(F)}))
        print(name, 'activity AUC %.3f' % auc, 'family purity', [round(p, 2) for p in pur], flush=True)
    # clusters: family combinations, then position within small combinations
    combo = np.array(['+'.join(names[f] for f in np.where(r)[0]) or 'no family' for r in P])
    vc = pd.Series(combo).value_counts(); keep = set(vc[vc >= 30].index); lab = np.where(np.isin(combo, list(keep)), combo, 'other combinations')
    sub = lab.copy()
    from sklearn.cluster import KMeans
    for cmb in keep:
        idx = np.where(combo == cmb)[0]; fs = [names.index(n) for n in cmb.split('+')] if cmb != 'no family' else []
        if 1 <= len(fs) <= 2 and len(idx) >= 60:
            km = KMeans(2, n_init=5, random_state=0).fit(pos[np.ix_(idx, fs)].astype(float))
            ctr = km.cluster_centers_[:, 0]; order = np.argsort(ctr)
            for j, q in enumerate(order): sub[idx[km.labels_ == q]] = f'{cmb} @{int(round(ctr[q]))}'
    with (R / f'{a.tag}.tsv').open('w') as fh:
        wr = csv.DictWriter(fh, list(rows[0].keys()), delimiter='\t', lineterminator='\n'); wr.writeheader(); wr.writerows(rows)
    summ = pd.DataFrame(dict(cluster=lab, subcluster=sub, active=y)).groupby(['cluster', 'subcluster']).agg(reads=('active', 'size'), active_share=('active', 'mean')).reset_index()
    summ.to_csv(R / f'{a.tag}_clusters.tsv', sep='\t', index=False); print(summ.sort_values('reads', ascending=False).head(25).to_string(index=False))
    np.savez_compressed(R / f'{a.tag}.npz', P=P, pos=pos, w=w, y=y, names=np.array(names), combo=combo, lab=lab, sub=sub,
                        Pd_freq=Pd.mean(0), Qd_freq=Qd.mean(0), **{f'Y_{k}': v for k, v in coords.items()},
                        X=X.astype(np.int8))


if __name__ == '__main__':
    main()
