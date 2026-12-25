"""When does a feature catalogue beat testing every candidate? A direct test of the bridge condition.

The project's features-first claim is that holding a catalogue of K features lowers the detection threshold
from sqrt(2 ln M) over all M candidates to sqrt(2 ln K), so weak features become detectable. The catch is
where the catalogue comes from. Built from the same data, the search has already been paid for and the data
spent on building it is no longer available for testing; built from independent evidence, it is free. This
script measures both on the paired Sahu promoters, where the truth can be checked on untouched pairs.

Data: autoseed STARRseq_promoter_80bp.seq and 80bpshuffled.seq (random library of Sahu et al. 2022), row
paired and composition matched (see experiments/sahu_spacing_grammar.py). Candidates: all M = 8192 canonical
7-mers. Evidence: the paired McNemar z of presence in a promoter versus its own shuffle.

Each of 10 random splits divides the pairs into test (40%), catalogue source (30%) and arbiter (30%).
A discovery counts only if the arbiter, which no strategy touches, agrees at |z| > 2.58 with the same sign.
Strategies, all at family-wise 0.05:
  direct        every one of the 8192 tested on the test pairs, Bonferroni over 8192.
  independent   catalogue = 7-mers passing a lenient |z| on the catalogue-source pairs, then tested on all
                the test pairs with Bonferroni over K and the same sign. Costs no test data: the case the
                theory says should win.
  same data     catalogue built on part of the test pairs and tested on the rest, which is what a single
                dataset actually allows.
  label-free    the K commonest 7-mers, no labels used, tested on all the test pairs.
Also recorded: catalogue coverage, the share of arbiter-supported 7-mers the catalogue contains, which is
what the threshold argument leaves out.

Writes results/catalogue_bridge_{reps,summary,coverage}.tsv.
Run: python experiments/catalogue_bridge.py --autoseed <checkout of jutaipal/autoseed>
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

K, Z_ARB = 7, stats.norm.isf(.005)
BUILD_Z = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
SAME_F = (0.5, 0.7, 0.9)
LF_K = (256, 512, 1024, 2048, 4096)
ENC = np.full(256, -1, np.int64)
for _i, _c in enumerate(b'ACGT'): ENC[_c] = _i


def read(p, L=80):
    return [s for s in (ln.strip().upper() for ln in open(p)) if len(s) == L and set(s) <= set('ACGT')]


def encode(q, L=80):
    return ENC[np.frombuffer(''.join(q).encode(), np.uint8).reshape(len(q), L)].astype(np.int8)


def kmer_codes(X, k=K):
    n, L = X.shape; Wn = L - k + 1; Xi = X.astype(np.int64)
    f = np.zeros((n, Wn), np.int64); r = np.zeros((n, Wn), np.int64)
    for j in range(k):
        f = f * 4 + Xi[:, j:j + Wn]; r = r + (3 - Xi[:, j:j + Wn]) * 4 ** j
    return np.minimum(f, r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--autoseed', required=True)
    ap.add_argument('--reps', type=int, default=10)
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[1] / 'results'
    sig = read(Path(a.autoseed) / 'STARRseq_promoter_80bp.seq')
    bg = read(Path(a.autoseed) / '80bpshuffled.seq')
    S, B = encode(sig), encode(bg); N = len(sig)
    allc = np.arange(4 ** K); rcc = np.zeros_like(allc)
    for j in range(K): rcc = rcc * 4 + (3 - ((allc >> (2 * j)) & 3))
    canon = allc[allc <= rcc]; M = len(canon)
    idx = np.full(4 ** K, -1); idx[canon] = np.arange(M)

    def presence_bits(X):
        out = np.zeros((len(X), M // 8), np.uint8)
        for k0 in range(0, len(X), 4000):
            c = idx[kmer_codes(X[k0:k0 + 4000])]
            P = np.zeros((c.shape[0], M), bool)
            P[np.repeat(np.arange(c.shape[0]), c.shape[1]), c.ravel()] = True
            out[k0:k0 + 4000] = np.packbits(P, axis=1)
        return out
    PS, PB = presence_bits(S), presence_bits(B)
    ONLY_S, ONLY_B = PS & ~PB, PB & ~PS

    def zscore(rows):
        b = np.zeros(M, np.int64); c = np.zeros(M, np.int64)
        for k0 in range(0, len(rows), 4000):
            r = rows[k0:k0 + 4000]
            b = b + np.unpackbits(ONLY_S[r], axis=1).sum(0, dtype=np.int64)
            c = c + np.unpackbits(ONLY_B[r], axis=1).sum(0, dtype=np.int64)
        return (b - c) / np.sqrt(np.maximum(b + c, 1e-9))
    cnt = np.bincount(idx[kmer_codes(S)].ravel(), minlength=M)
    n1, n2 = int(.4 * N), int(.3 * N)
    print(f'{N} pairs, {M} canonical {K}-mers; per split: test {n1}, catalogue source {n2}, arbiter {N-n1-n2}')

    rows, cov = [], []
    for rep in range(a.reps):
        pr = np.random.default_rng(1000 + rep).permutation(N)
        W_, C_, A_ = pr[:n1], pr[n1:n1 + n2], pr[n1 + n2:]
        zw, zc, za = zscore(W_), zscore(C_), zscore(A_)
        truth = set(np.where(np.abs(za) > Z_ARB)[0].tolist())

        def val(d, zd):
            ok = (np.abs(za[d]) > Z_ARB) & (np.sign(za[d]) == np.sign(zd[d])); return int(ok.sum())
        d = np.where(np.abs(zw) > stats.norm.isf(.025 / M))[0]
        rows.append((rep, 'direct', M, len(d), val(d, zw)))
        for bz in BUILD_Z:
            cand = np.where(np.abs(zc) > bz)[0]; th = stats.norm.isf(.025 / max(1, len(cand)))
            d = cand[(np.abs(zw[cand]) > th) & (np.sign(zw[cand]) == np.sign(zc[cand]))]
            rows.append((rep, f'independent z>{bz}', len(cand), len(d), val(d, zw)))
            cov.append((rep, f'independent z>{bz}', len(cand), len(set(cand.tolist()) & truth) / max(1, len(truth))))
        for f_ in SAME_F:
            q = np.random.default_rng(5000 + rep).permutation(W_); nt = int(f_ * len(W_))
            zt, zb = zscore(q[:nt]), zscore(q[nt:])
            cand = np.where(np.abs(zb) > stats.norm.isf(.025))[0]
            th = stats.norm.isf(.025 / max(1, len(cand)))
            d = cand[(np.abs(zt[cand]) > th) & (np.sign(zt[cand]) == np.sign(zb[cand]))]
            rows.append((rep, f'same data f={f_}', len(cand), len(d), val(d, zt)))
        for Kc in LF_K:
            sel = np.argsort(-cnt)[:Kc]; th = stats.norm.isf(.025 / Kc)
            d = sel[np.abs(zw[sel]) > th]
            rows.append((rep, f'label-free K={Kc}', Kc, len(d), val(d, zw)))
            cov.append((rep, f'label-free K={Kc}', Kc, len(set(sel.tolist()) & truth) / max(1, len(truth))))

    R = pd.DataFrame(rows, columns=['rep', 'strategy', 'K', 'discoveries', 'validated'])
    R.to_csv(root / 'catalogue_bridge_reps.tsv', sep='\t', index=False)
    g = R.groupby('strategy').agg(K=('K', 'mean'), validated=('validated', 'mean'), se=('validated', 'sem')).reset_index()
    tot = R.groupby('strategy').agg(v=('validated', 'sum'), d=('discoveries', 'sum'))
    g['precision'] = (tot.v / tot.d).values
    piv = R.pivot(index='rep', columns='strategy', values='validated')
    g['vs_direct'] = g.validated / g.loc[g.strategy == 'direct', 'validated'].iloc[0]
    g['paired_diff'] = [(piv[s] - piv['direct']).mean() for s in g.strategy]
    g['paired_t'] = [((piv[s] - piv['direct']).mean() / (piv[s] - piv['direct']).sem()) if s != 'direct' else np.nan
                     for s in g.strategy]
    g['theory_threshold_gain'] = np.sqrt(np.log(M) / np.log(g.K.clip(lower=2)))
    g.to_csv(root / 'catalogue_bridge_summary.tsv', sep='\t', index=False)
    C = pd.DataFrame(cov, columns=['rep', 'strategy', 'K', 'coverage']).groupby('strategy').agg(
        K=('K', 'mean'), coverage=('coverage', 'mean')).reset_index()
    C.to_csv(root / 'catalogue_bridge_coverage.tsv', sep='\t', index=False)
    print(g.sort_values('validated', ascending=False).round(3).to_string(index=False))
    print('written to', root)


if __name__ == '__main__':
    main()
