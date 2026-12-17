"""Map of k-mer space by Huddinge distance, coloured by enrichment (features first: the map is of features).

Huddinge distance (Nitta et al. 2015, eLife): d - a, d = defined bases (k for ungapped k-mers), a = the most
bases perfectly aligned at any shift; for canonical k-mers the minimum over both strands. A single substitution
or a one-base shift is distance 1. All 4^7/2 canonical 7-mers (8192) are laid out by UMAP on the exact distance
matrix (n_neighbors 15, min_dist .3, precomputed), so the whole plane is used. Colour: enrichment z of active
vs shuffled sequences from experiments/sequence_feature_map.py (same splits; discovery z, confirmation status).
Clusters: basins of attraction. Each k-mer climbs to its highest-z neighbour at distance 1 until it is a local
maximum (the Autoseed seed); confirmed enriched 7-mers are grouped by the seed they reach. (Single linkage at
distance 1 chained all 241 into one component in the first run and is reported for comparison.) Basin-tethered layout: Huddinge distance + 2 between k-mers whose climbs end at different local maxima.
Smoothness check: correlation between a k-mer's z and the mean
z of its 15 nearest neighbours in the 2-D map and in Huddinge distance (does enrichment vary smoothly over the map?).
Run after sequence_feature_map.py: python experiments/huddinge_kmer_map.py
"""
import csv
from pathlib import Path
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors
import umap

K = 7; R = Path(__file__).resolve().parents[1] / 'results'


def huddinge(A, B=None):
    """Exact Huddinge distances between ungapped k-mers (rows of base codes 0-3), min over both strands of B."""
    B = A if B is None else B; Brc = (3 - B)[:, ::-1]; best = np.zeros((len(A), len(B)), np.int8)
    for Bs in (B, Brc):
        for s in range(-(K - 1), K):
            a, b = (A[:, s:], Bs[:, :K - s]) if s >= 0 else (A[:, :K + s], Bs[:, -s:])
            for i in range(0, len(A), 512):
                m = (a[i:i + 512, None, :] == b[None]).sum(2).astype(np.int8)
                np.maximum(best[i:i + 512], m, out=best[i:i + 512])
    return (K - best).astype(np.float32)


def main():
    z = np.load(R / 'sequence_feature_map_coords.npz', allow_pickle=True)
    canon, d, c, conf, dconf = z['canon'], z['d'], z['c'], z['conf'], z['dconf']
    A = np.array([[(code >> 2 * (K - 1 - j)) & 3 for j in range(K)] for code in canon], np.int64)
    D = huddinge(A); print('distance matrix', D.shape, 'share of pairs at distance 1: %.4f' % (D == 1).mean(), flush=True)
    Y = umap.UMAP(n_neighbors=15, min_dist=.3, metric='precomputed', random_state=0).fit_transform(D)
    # single linkage at distance 1 (kept for comparison): chains motifs through shifts
    sub = D[np.ix_(conf, conf)] <= 1; n_single, _ = connected_components(csr_matrix(sub), directed=False)
    # basins: every k-mer climbs to its highest distance-1 neighbour while that is higher (discovery z as height),
    # ending at a local maximum over all its neighbours (the Autoseed seed definition); clusters = basins of the
    # confirmed enriched k-mers
    nb1 = [np.where(D[i] == 1)[0] for i in range(len(D))]
    up = np.array([nb[np.argmax(d[nb])] if len(nb) and d[nb].max() > d[i] else i for i, nb in enumerate(nb1)])
    top = up.copy()
    for _ in range(64): top = up[top]
    seeds = np.unique(top[conf]); clusters = sorted([conf[top[conf] == s_] for s_ in seeds], key=lambda m: -d[m].max())
    print('single linkage at distance 1:', n_single, 'component(s); basins:', len(clusters), flush=True)
    word = lambda i: ''.join('ACGT'[x] for x in A[i])
    nn2 = NearestNeighbors(n_neighbors=16).fit(Y).kneighbors(Y, return_distance=False)[:, 1:]
    order = np.argsort(D + 1e-3 * np.random.default_rng(0).random(D.shape), 1)[:, 1:16]
    smooth = dict(map_r=float(np.corrcoef(d, d[nn2].mean(1))[0, 1]), huddinge_r=float(np.corrcoef(d, d[order].mean(1))[0, 1]))
    print('enrichment smoothness:', {k_: round(v, 3) for k_, v in smooth.items()}, '| clusters', len(clusters), 'sizes', [len(m) for m in clusters[:12]], flush=True)
    with (R / 'huddinge_kmer_map_clusters.tsv').open('w') as f:
        w = csv.writer(f, delimiter='\t', lineterminator='\n'); w.writerow(['cluster', 'seed', 'seed_z', 'size', 'members'])
        for q, m in enumerate(clusters):
            sd = top[m[0]]; m = m[np.argsort(-d[m])]; w.writerow([q, word(sd), round(float(d[sd]), 2), len(m), ','.join(word(i) for i in m)])
    # basin-tethered layout: every k-mer's basin (local maximum it climbs to); distances between k-mers of different
    # basins get a fixed extra 2, so basins become islands while Huddinge structure is kept within and between them
    Db = D + 2 * (top[:, None] != top[None]); Yb = umap.UMAP(n_neighbors=15, min_dist=.3, metric='precomputed', random_state=0).fit_transform(Db)
    nnb = NearestNeighbors(n_neighbors=16).fit(Yb).kneighbors(Yb, return_distance=False)[:, 1:]
    smooth['basin_map_r'] = float(np.corrcoef(d, d[nnb].mean(1))[0, 1])
    print('local maxima over all 7-mers:', len(np.unique(top)), '| basin-tethered layout smoothness r = %.3f' % smooth['basin_map_r'], flush=True)
    down = np.array([nb[np.argmin(d[nb])] if len(nb) and d[nb].min() < d[i] else i for i, nb in enumerate(nb1)])
    np.savez_compressed(R / 'huddinge_kmer_map.npz', Y=Y, Yb=Yb, basin=top, up=up, down=down, d=d, c=c, conf=conf, dconf=dconf, words=np.array([word(i) for i in range(len(A))]),
                        cluster_seeds=np.array([top[m[0]] for m in clusters]), cluster_sizes=np.array([len(m) for m in clusters]), **smooth)


if __name__ == '__main__':
    main()
