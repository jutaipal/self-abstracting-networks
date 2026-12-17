"""Features-first sequence maps and k-mer enrichment on STARR-seq promoter sequences.

Data (github.com/jutaipal/autoseed at dbb1489): STARRseq_promoter_80bp.seq, 50,787 active 80-bp sequences
derived from the random library of Sahu et al. (Nat Genet 2022); 80bpshuffled.seq, shuffled background of
the same sequences (non-sequence log lines removed). Enrichment is therefore relative to composition-
matched shuffles, not to the input library.
Design (fixed before results): exact duplicates removed; each class split 60/20/20 into discovery,
confirmation and evaluation (seed 0).
  Features first: canonical 7-mers (k-mer and reverse complement merged), counted as the number of
  sequences containing them. Discovery: one-sided two-proportion z (signal > background) above the
  Bonferroni threshold for all canonical 7-mers (alpha .05). Confirmation: the same test on the
  confirmation split above Bonferroni for the discovered set. Depleted k-mers are tested the same way.
  Motifs: confirmed enriched 7-mers grouped greedily: the most enriched remaining k-mer seeds a group, and
  every remaining confirmed k-mer that matches the seed on either strand (in place with at most one mismatch,
  or shifted one base with an exact 6-base overlap) joins it. This rule was tightened after the first run
  (see aligns); the k-mer tests and splits are unchanged.
  Map: evaluation sequences (up to 4000 per class); features = presence of each motif group; UMAP
  (n_neighbors 15, min_dist .3, Euclidean distance on presence; Jaccard is undefined for sequences without motifs), initialised at the first two principal
  components of the motif matrix. Comparison (from the R009 protocol): canonical 5-mer counts,
  row-normalised, SVD 30, UMAP with the same parameters.
  Second motif map (added after the first collapsed into clumps of identical binary patterns): counts of all
  confirmed k-mers (enriched and depleted), each weighted by |z| on the confirmation split, SVD 20, UMAP.
  Third map (the R009 protocol's feature): per motif group a 9-wide weight matrix from its replicated 7-mers,
  each sequence scored by its best log-odds match on either strand; scores z-scored; UMAP.
  Metrics on evaluation sequences: activity readability (cross-validated AUC predicting signal vs
  background from 2-D position, 15-NN) and, for the motif map, how well each motif is readable from position.
Run: python experiments/sequence_feature_map.py --signal STARRseq_promoter_80bp.seq --background 80bpshuffled.seq
"""
import argparse, csv
from pathlib import Path
import numpy as np
from scipy.stats import norm
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
import umap

K, ALPHA, MAXEVAL = 7, .05, 4000
ENC = np.full(256, -1, np.int64)
for i, c in enumerate(b'ACGT'): ENC[c] = i


def read(path, L=80):
    seqs = [s.strip().upper() for s in open(path) if s.strip()]
    seqs = sorted({s for s in seqs if len(s) == L and set(s) <= set('ACGT')})
    return np.array([ENC[np.frombuffer(s.encode(), np.uint8)] for s in seqs])


def kmer_codes(S, k):
    """Canonical k-mer codes for every window: (n_seq, L - k + 1)."""
    n, L = S.shape; W = L - k + 1; f = np.zeros((n, W), np.int64); r = np.zeros((n, W), np.int64)
    for j in range(k):
        f = f * 4 + S[:, j:j + W]; r = r + (3 - S[:, j:j + W]) * 4 ** j
    return np.minimum(f, r)


def presence_counts(codes, k):
    s = np.sort(codes, 1); first = np.ones_like(s, bool); first[:, 1:] = s[:, 1:] != s[:, :-1]
    return np.bincount(s[first], minlength=4 ** k)


def ztest(a, na, b, nb):
    p = (a + b) / (na + nb); se = np.sqrt(np.maximum(p * (1 - p) * (1 / na + 1 / nb), 1e-300))
    return (a / na - b / nb) / se


def decode(c, k):
    return ''.join('ACGT'[(c >> 2 * (k - 1 - j)) & 3] for j in range(k))


def rc(s): return s[::-1].translate(str.maketrans('ACGT', 'TGCA'))


def aligns(a, b):
    """Same motif if, on either strand, b matches a in place with at most one mismatch or shifted by one
    base with an exact 6-base overlap. (A first rule, shift <= 2 with one mismatch over >= 5 bases,
    chained unrelated motifs into groups of 60-80 k-mers; tightened after seeing the groups.)"""
    for t in (b, rc(b)):
        if sum(x != y for x, y in zip(a, t)) <= 1: return True
        if a[1:] == t[:-1] or a[:-1] == t[1:]: return True
    return False


def group(kmers, scores):
    order = list(np.argsort(-scores)); left = set(order); groups = []
    for i in order:
        if i not in left: continue
        members = [j for j in order if j in left and aligns(kmers[i], kmers[j])]
        for j in members: left.discard(j)
        groups.append(members)
    return groups


def pwm(kmers, members, w):
    """9-wide log-odds matrix from the group's 7-mers aligned to the seed (in place or shifted one base,
    either strand), each weighted by its confirmation z; pseudocount 1 per base."""
    seed = kmers[members[0]]; M = np.ones((K + 2, 4))
    for j in members:
        for t in (kmers[j], rc(kmers[j])):
            for sh in (0, 1, -1):
                a, b = (seed[sh:], t[:K - sh]) if sh >= 0 else (seed[:K + sh], t[-sh:])
                if (sh == 0 and sum(x != y for x, y in zip(seed, t)) <= 1) or (sh != 0 and a == b):
                    for q, ch in enumerate(t): M[q + 1 - sh, 'ACGT'.index(ch)] += w[j]
                    break
            else: continue
            break
    return np.log2(M / M.sum(1, keepdims=True) / .25)


def pwm_scores(X, P):
    """Best log-odds match of each matrix anywhere in each sequence, both strands: (n_seq, n_motifs)."""
    from numpy.lib.stride_tricks import sliding_window_view
    O = np.eye(4)[X]; Orc = O[:, ::-1, ::-1]; w = P.shape[1]
    out = np.full((len(X), len(P)), -np.inf)
    for Z in (O, Orc):
        V = sliding_window_view(Z, (w, 4), axis=(1, 2))[:, :, 0]          # (n, L-w+1, w, 4)
        out = np.maximum(out, np.einsum('nlwb,mwb->nlm', V, P).max(1))
    return out


def split(n, rng):
    p = rng.permutation(n); a, b = int(.6 * n), int(.8 * n); return p[:a], p[a:b], p[b:]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--signal', required=True); ap.add_argument('--background', required=True)
    ap.add_argument('--tag', default='sequence_feature_map'); a = ap.parse_args()
    S, B = read(a.signal), read(a.background); rng = np.random.default_rng(0)
    print('unique sequences: signal', len(S), 'background', len(B), flush=True)
    sS, sB = split(len(S), rng), split(len(B), rng)
    cnt = lambda X, idx: presence_counts(kmer_codes(X[idx], K), K)
    canon = np.unique(kmer_codes(np.array([[0] * K]), K)) if False else None
    allc = np.arange(4 ** K); rcode = np.array([int(''.join(str(3 - int(x)) for x in np.base_repr(c, 4).zfill(K)[::-1]), 4) for c in allc])
    canon = allc[allc <= rcode]; nk = len(canon)
    d = ztest(cnt(S, sS[0])[canon], len(sS[0]), cnt(B, sB[0])[canon], len(sB[0]))
    c = ztest(cnt(S, sS[1])[canon], len(sS[1]), cnt(B, sB[1])[canon], len(sB[1]))
    zd = norm.isf(ALPHA / nk); out = {}
    for sign, name in ((1, 'enriched'), (-1, 'depleted')):
        disc = np.where(sign * d > zd)[0]; zc = norm.isf(ALPHA / max(1, len(disc)))
        conf = disc[sign * c[disc] > zc]; out[name] = (disc, conf)
        print(f'{name}: discovered {len(disc)}, confirmed {len(conf)} of {nk} canonical {K}-mers (thresholds z>{zd:.2f}, z>{zc:.2f})', flush=True)
    disc, conf = out['enriched']; kmers = [decode(canon[i], K) for i in conf]
    groups = group(kmers, d[conf]); print('motif groups', len(groups), flush=True)
    root = Path(__file__).resolve().parents[1] / 'results'
    with (root / f'{a.tag}_kmers.tsv').open('w') as f:
        w = csv.writer(f, delimiter='\t', lineterminator='\n'); w.writerow(['kmer', 'z_discovery', 'z_confirmation', 'status', 'group', 'group_seed'])
        gid = {conf[j]: (g, kmers[m[0]]) for g, m in enumerate(groups) for j in m}
        for sign, name in ((1, 'enriched'), (-1, 'depleted')):
            for i in out[name][0]:
                st = f'{name}_confirmed' if i in set(out[name][1]) else f'{name}_unconfirmed'
                g, seed = gid.get(i, ('', ''))
                w.writerow([decode(canon[i], K), round(float(d[i]), 3), round(float(c[i]), 3), st, g, seed])
    # evaluation maps
    eS, eB = sS[2][:MAXEVAL], sB[2][:MAXEVAL]; X = np.r_[S[eS], B[eB]]; y = np.r_[np.ones(len(eS)), np.zeros(len(eB))].astype(int)
    lut = np.full(4 ** K, -1);
    for g, m in enumerate(groups):
        for j in m: lut[canon[conf[j]]] = g
    codes = kmer_codes(X, K); G = np.zeros((len(X), len(groups)), bool)
    gi = lut[codes]; rows = np.repeat(np.arange(len(X)), codes.shape[1]); ok = gi.ravel() >= 0
    G[rows[ok], gi.ravel()[ok]] = True
    has = G.any(1)
    init = PCA(2).fit_transform(G.astype(float)); init = 10 * init / np.abs(init).max()
    Ym = umap.UMAP(n_neighbors=15, min_dist=.3, metric='euclidean', init=init, random_state=0).fit_transform(G)
    c5 = kmer_codes(X, 5); M5 = np.zeros((len(X), 4 ** 5)); np.add.at(M5, (np.repeat(np.arange(len(X)), c5.shape[1]), c5.ravel()), 1)
    M5 = M5[:, M5.sum(0) > 0]; M5 /= M5.sum(1, keepdims=True)
    Y5 = umap.UMAP(n_neighbors=15, min_dist=.3, random_state=0).fit_transform(TruncatedSVD(30, random_state=0).fit_transform(M5))
    # continuous features-first map: counts of every confirmed k-mer (enriched and depleted), weighted by its
    # confirmed enrichment (z on the confirmation split), SVD 20, UMAP (binary group presence collapsed into clumps)
    feat = np.r_[conf, out['depleted'][1]]; lutk = np.full(4 ** K, -1); lutk[canon[feat]] = np.arange(len(feat))
    Kc = np.zeros((len(X), len(feat))); ki = lutk[codes].ravel(); okk = ki >= 0
    np.add.at(Kc, (rows[okk], ki[okk]), 1); Kc *= np.abs(c[feat])[None]
    init2 = PCA(2).fit_transform(Kc); init2 = 10 * init2 / np.abs(init2).max()
    Yk = umap.UMAP(n_neighbors=15, min_dist=.3, init=init2, random_state=0).fit_transform(TruncatedSVD(20, random_state=0).fit_transform(Kc))
    # third map (the R009 protocol's choice): per motif group, a 9-wide weight matrix built from its replicated
    # 7-mers aligned to the seed (weights = confirmation z), scored as the best log-odds match anywhere in the
    # sequence on either strand; every sequence gets a graded score for every motif
    P = np.stack([pwm(kmers, m, c[conf]) for m in groups]); Sc = pwm_scores(X, P)
    Sz = (Sc - Sc.mean(0)) / Sc.std(0)
    init3 = PCA(2).fit_transform(Sz); init3 = 10 * init3 / np.abs(init3).max()
    Yp = umap.UMAP(n_neighbors=15, min_dist=.3, init=init3, random_state=0).fit_transform(Sz)
    auc = lambda Y: float(cross_val_score(KNeighborsClassifier(15), Y, y, cv=5, scoring='roc_auc').mean())
    rows_out = [dict(map='kmer5_svd_umap', activity_auc=auc(Y5)), dict(map='motif_umap', activity_auc=auc(Ym)), dict(map='confirmed_kmer_umap', activity_auc=auc(Yk)),
                dict(map='motif_pwm_umap', activity_auc=auc(Yp))]
    fracs = [(groups[g], G[:, g].mean(), G[y == 1, g].mean(), G[y == 0, g].mean()) for g in range(len(groups))]
    motif_read = [float(cross_val_score(KNeighborsClassifier(15), Ym, G[:, g], cv=5, scoring='roc_auc').mean()) for g in range(len(groups)) if 20 <= G[:, g].sum() <= len(X) - 20]
    rows_out[1]['median_motif_auc'] = float(np.median(motif_read)) if motif_read else ''
    mk = [float(cross_val_score(KNeighborsClassifier(15), Yk, G[:, g], cv=5, scoring='roc_auc').mean()) for g in range(len(groups)) if 20 <= G[:, g].sum() <= len(X) - 20]
    rows_out[2]['median_motif_auc'] = float(np.median(mk)) if mk else ''
    mp = [float(cross_val_score(KNeighborsClassifier(15), Yp, G[:, g], cv=5, scoring='roc_auc').mean()) for g in range(len(groups)) if 20 <= G[:, g].sum() <= len(X) - 20]
    rows_out[3]['median_motif_auc'] = float(np.median(mp)) if mp else ''
    rows_out[1]['share_with_any_motif'] = float(has.mean()); rows_out[1]['share_signal_with_motif'] = float(has[y == 1].mean()); rows_out[1]['share_background_with_motif'] = float(has[y == 0].mean())
    print(rows_out, flush=True)
    with (root / f'{a.tag}_maps.tsv').open('w') as f:
        w = csv.DictWriter(f, ['map', 'activity_auc', 'median_motif_auc', 'share_with_any_motif', 'share_signal_with_motif', 'share_background_with_motif'], delimiter='\t', lineterminator='\n', restval='')
        w.writeheader(); w.writerows(rows_out)
    np.savez_compressed(root / f'{a.tag}_coords.npz', Y5=Y5, Ym=Ym, Yk=Yk, Yp=Yp, Sc=Sc, y=y, G=G, seeds=np.array([kmers[m[0]] for m in groups]),
                        d=d, c=c, canon=canon, disc=out['enriched'][0], conf=conf, ddisc=out['depleted'][0], dconf=out['depleted'][1],
                        group_of=np.array([next(g for g, m in enumerate(groups) if j in m) for j in range(len(conf))]))


if __name__ == '__main__':
    main()
