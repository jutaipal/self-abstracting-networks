#!/usr/bin/env python3
"""Provenance, positive controls and a conditioned test for the Sahu promoter library.

Three things the spacing and helical-phase scans needed and did not have.

1. Provenance.  Base and dinucleotide composition, CpG enrichment, per-sequence GC
   dispersion and 12-mer recurrence say whether the library is genomic or random
   synthetic.  It decides what a null result is about.

2. A positive control on the same code path.  Genomic DNA carries ~10.5 bp
   dinucleotide periodicity, so the periodogram of sahu_helical_phase.py is run on
   16 dinucleotide tracks instead of motif tracks, and then calibrated by planting
   an AA lattice on a 10.5 bp spacing in a known fraction of sequences.  Without
   this the periodogram's null says nothing.

3. A conditioned test.  Soft occupancy over all sequences dilutes a grammar used by
   a small subset.  Restricting to sequences that carry a strong match to both
   families turns the same question into a 2x2 odds ratio with an interpretable
   confidence interval: how much is the same helical face preferred over the
   opposite one, relative to the dinucleotide-shuffled control.

Families, split, shuffle control and TFin3D geometry are those of
sahu_helical_phase.py, whose families() this script imports.

Usage:
  python3 experiments/sahu_provenance_controls.py --autoseed <autoseed checkout>
"""
import argparse, os, random, sys
from collections import Counter
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sahu_spacing_grammar as sg
import sahu_helical_phase as hp

L, W, NT, TWIST = 80, 9, 16, 360 / 10.5
BITS = 8.0                      # a strong, specific site
# TFin3D output for the four families whose representative structure really holds the
# motif (>6 bits); see sahu_helical_phase.py.  (axial bp, azimuth deg, radius A)
GEO = {'ACTTCCG': (6.41, 262.59, 10.95), 'TGACTCA': (6.62, 303.05, 26.34),
       'CACGTGA': (4.66, 203.30, 26.91), 'CGCGAGA': (4.53, 208.67, 13.52)}
DINUC = [a + b for a in 'ACGT' for b in 'ACGT']


def provenance(S, sig, N, out):
    bc = np.bincount(S.ravel(), minlength=4) / S.size
    di = np.bincount((S[:, :-1] * 4 + S[:, 1:]).ravel(), minlength=16) / (N * (L - 1))
    cpg = di[1 * 4 + 2] / (bc[1] * bc[2])
    gc = (S == 1).sum(1) + (S == 2).sum(1)
    exp_sd = np.sqrt(L * (bc[1] + bc[2]) * (1 - bc[1] - bc[2])) / L
    c12 = Counter()
    for s in sig[:20000]:
        for p in range(0, L - 12 + 1, 4):
            c12[s[p:p + 12]] += 1
    rep = sum(v for v in c12.values() if v > 1) / sum(c12.values())
    print(f'1. provenance: {N} sequences of {L} bp')
    print(f'   base freq A {bc[0]:.3f} C {bc[1]:.3f} G {bc[2]:.3f} T {bc[3]:.3f}  (GC {bc[1]+bc[2]:.3f})')
    print(f'   CpG observed/expected {cpg:.3f}   (>1 marks a CpG island; genome-wide is ~0.2)')
    print(f'   per-sequence GC sd {gc.std()/L:.4f} vs {exp_sd:.4f} expected for independent bases')
    print(f'   12-mers recurring (every 4th position, 20000 sequences) {rep*100:.2f}%', flush=True)
    out += [('provenance', 'GC', bc[1] + bc[2]), ('provenance', 'CpG_obs_exp', cpg),
            ('provenance', 'G_minus_C', bc[2] - bc[1]), ('provenance', 'GC_sd', gc.std() / L),
            ('provenance', 'GC_sd_expected', exp_sd), ('provenance', 'repeat_12mer_frac', rep)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--autoseed', required=True)
    ap.add_argument('--blocks', type=int, default=400)
    ap.add_argument('--out', default='results')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    sig = sg.read(os.path.join(a.autoseed, 'STARRseq_promoter_80bp.seq'))
    bg = sg.read(os.path.join(a.autoseed, '80bpshuffled.seq'))
    S, B = sg.encode(sig), sg.encode(bg); N = len(sig)
    out = []
    provenance(S, sig, N, out)

    rng = np.random.default_rng(sg.SEED); perm = rng.permutation(N)
    nD, nC = int(.4 * N), int(.3 * N)
    DISC, CONF = perm[:nD], perm[nD:nD + nC]
    TGT = np.concatenate([DISC, CONF])

    def dishuffled(Sx, seed):
        """Altschul-Erikson dinucleotide shuffle of each sequence in the split."""
        rn = random.Random(seed)
        txt = [''.join('ACGT'[b] for b in row) for row in Sx]
        for i in TGT:
            r = sg.dishuffle(txt[i], rn)
            if r is not None and Counter(r) == Counter(txt[i]):
                txt[i] = r
        return sg.encode(txt)

    # 2. dinucleotide periodicity on the same code path ------------------------------
    NP = L - 1; FL = NT * NP
    off = np.subtract.outer(np.arange(NP), np.arange(NP)).T.ravel()
    MD = np.zeros((NP * NP, NP), np.float32)
    MD[np.arange(NP * NP)[off >= 0], off[off >= 0]] = 1.
    MD /= np.maximum(MD.sum(0, keepdims=True), 1)
    GL = np.arange(2, NP); periods = np.arange(6., 20.01, .25)

    def ditrack(X):
        c = X[:, :-1] * 4 + X[:, 1:]
        T = np.zeros((len(X), NT, NP), np.float32)
        T[np.repeat(np.arange(len(X)), NP), c.ravel(), np.tile(np.arange(NP), len(X))] = 1.
        return T

    def blocks(Sx, Dx, rows):
        res = []
        for k in range(0, len(rows), a.blocks):
            r = rows[k:k + a.blocks]
            if len(r) < a.blocks // 2:
                break
            XP = ditrack(Sx[r]).reshape(len(r), FL); XS = ditrack(Dx[r]).reshape(len(r), FL)
            XP = XP - XP.mean(0); XS = XS - XS.mean(0)
            G = (XP.T @ XP) / (len(r) - 1) - (XS.T @ XS) / (len(r) - 1)
            res.append(G.reshape(NT, NP, NT, NP).transpose(0, 2, 1, 3).reshape(NT * NT, NP * NP) @ MD)
        return np.stack(res)

    def comp(blk):
        x = blk[:, :, GL]; x = x - x.mean(2, keepdims=True)
        return np.einsum('bpg,gq->bpq', x, np.exp(2j * np.pi * np.outer(GL, 1 / periods))) / len(GL)

    def hotelling(Cx):
        n = Cx.shape[0]; V = np.stack([Cx.real, Cx.imag], -1); m = V.mean(0); d = V - m
        s11 = (d[..., 0] ** 2).sum(0) / (n - 1); s22 = (d[..., 1] ** 2).sum(0) / (n - 1)
        s12 = (d[..., 0] * d[..., 1]).sum(0) / (n - 1)
        det = np.maximum(s11 * s22 - s12 ** 2, 1e-300)
        return n * (m[..., 0] ** 2 * s22 - 2 * m[..., 0] * m[..., 1] * s12
                    + m[..., 1] ** 2 * s11) / det * (n - 2) / (2 * (n - 1)), n

    def periodogram(Sx, Dx):
        FD, n1 = hotelling(comp(blocks(Sx, Dx, DISC)))
        FC, n2 = hotelling(comp(blocks(Sx, Dx, CONF)))
        t1 = stats.f.isf(.05 / FD.size, 2, n1 - 2); h = FD > t1
        t2 = stats.f.isf(.05 / max(1, h.sum()), 2, n2 - 2)
        return FD, FC, h, (h & (FC > t2)), t1

    Dn = dishuffled(S, sg.SEED)
    FD, FC, hit, rep, thr = periodogram(S, Dn)
    k = np.unravel_index(FD.argmax(), FD.shape); u, v = divmod(k[0], NT)
    print(f'\n2. dinucleotide periodogram: {FD.size} tests, separations 2-{GL[-1]} bp')
    print(f'   discovery F>{thr:.1f}: {hit.sum()} hits, {rep.sum()} replicated; '
          f'strongest {DINUC[u]}->{DINUC[v]} at {periods[k[1]]:.2f} bp, F = {FD.max():.0f} '
          f'(confirmation {FC[k]:.0f})', flush=True)
    amp = np.abs(comp(blocks(S, Dn, DISC)).mean(0))
    for lo, hi in ((6, 9), (10, 11), (11, 12), (12, 20)):
        out.append(('dinuc_amplitude', f'{lo}-{hi}bp', amp[:, (periods >= lo) & (periods < hi)].mean()))
    out += [('dinuc_periodogram', 'discovery_hits', hit.sum()),
            ('dinuc_periodogram', 'replicated', rep.sum()), ('dinuc_periodogram', 'max_F', FD.max())]

    print('   calibration: an AA lattice planted on a 10.5 bp spacing', flush=True)
    for q in (0.0, 0.002, 0.01, 0.05, 0.2):
        rg = np.random.default_rng(2026); Sp = S.copy()
        pick = TGT[rg.random(len(TGT)) < q]
        for i in pick:
            ph = rg.integers(0, 11)
            for p in np.round(np.arange(8) * 10.5).astype(int) + ph:
                if p + 1 < L:
                    Sp[i, p] = 0; Sp[i, p + 1] = 0
        Fd, Fc, h, r, _ = periodogram(Sp, dishuffled(Sp, 2026))
        aa = Fd[0, (periods >= 10) & (periods <= 11)].max()
        print(f'      planted {q*100:5.1f}% ({len(pick):5d} sequences): {h.sum():4d} hits, '
              f'{r.sum():4d} replicated, AA->AA F = {aa:8.1f}', flush=True)
        out += [(f'dinuc_planted_{q}', 'replicated', r.sum()), (f'dinuc_planted_{q}', 'F_AA', aa)]

    # 3. conditioned same-face odds ratio --------------------------------------------
    names, P3, _, _, _ = hp.families(S, B, N)
    NF = len(names)

    def scores(X):
        O = np.eye(4, dtype=np.float32)[X]
        V = np.lib.stride_tricks.sliding_window_view(O, (W, 4), axis=(1, 2))[:, :, 0]
        return np.concatenate([np.einsum('nlwb,mwb->nml', V, P3, optimize=True),
                               np.einsum('nlwb,mwb->nml', V, P3[:, ::-1, ::-1], optimize=True)], 1)

    hitS, hitB = scores(S) >= BITS, scores(Dn) >= BITS
    GOOD = [n for n in names if n in GEO]; fi = {n: names.index(n) for n in GOOD}

    def phi(n, ori, p):
        ax, ph_, r = GEO[n]
        return (TWIST * p + ph_) if ori == 0 else (TWIST * (p + W - 1) - ph_)

    rec = []
    for nu in GOOD:
        for nv in GOOD:
            for ou in (0, 1):
                for ov in (0, 1):
                    u, v = fi[nu] + ou * NF, fi[nv] + ov * NF
                    for X, tag in ((hitS, 'promoter'), (hitB, 'shuffle')):
                        iu, pu = np.nonzero(X[:, u, :]); iv, pv = np.nonzero(X[:, v, :])
                        mg = pd.DataFrame({'i': iu, 'p': pu}).merge(
                            pd.DataFrame({'i': iv, 'p': pv}), on='i', suffixes=('u', 'v'))
                        d = (mg.pv - mg.pu).values; d = d[d >= W]
                        if not len(d):
                            continue
                        dp = ((phi(nv, ov, 0) + TWIST * d) - phi(nu, ou, 0) + 180) % 360 - 180
                        rec.append(pd.DataFrame({'set': tag, 'd': d, 'dphi': dp}))
    CO = pd.concat(rec, ignore_index=True)
    face = np.where(CO.dphi.abs() < 60, 'same', np.where(CO.dphi.abs() > 120, 'opp', 'mid'))
    tab = pd.crosstab(CO.set, face)
    aa, bb = tab.loc['promoter', 'same'], tab.loc['promoter', 'opp']
    cc, dd = tab.loc['shuffle', 'same'], tab.loc['shuffle', 'opp']
    orr = (aa / bb) / (cc / dd); se = np.sqrt(1 / aa + 1 / bb + 1 / cc + 1 / dd)
    lo, hi = np.exp(np.log(orr) - 1.96 * se), np.exp(np.log(orr) + 1.96 * se)
    print(f'\n3. conditioned on both sites at >= {BITS} bits, families {GOOD}')
    print(f'   site pairs at separation >= {W} bp: {(CO.set=="promoter").sum()} promoter, '
          f'{(CO.set=="shuffle").sum()} shuffle')
    print(f'   same {aa}/{cc}, opposite {bb}/{dd} (promoter/shuffle)')
    print(f'   same-vs-opposite face odds ratio {orr:.4f}  95% CI {lo:.4f}-{hi:.4f}  '
          f'z = {np.log(orr)/se:+.2f}', flush=True)
    out += [('conditioned', 'odds_ratio', orr), ('conditioned', 'ci_low', lo),
            ('conditioned', 'ci_high', hi), ('conditioned', 'z', np.log(orr) / se),
            ('conditioned', 'pairs_promoter', (CO.set == 'promoter').sum()),
            ('conditioned', 'pairs_shuffle', (CO.set == 'shuffle').sum())]

    pd.DataFrame(out, columns=['test', 'quantity', 'value']).to_csv(
        os.path.join(a.out, 'sahu_provenance_controls.tsv'), sep='\t', index=False)
    print(f"\nwrote {a.out}/sahu_provenance_controls.tsv")


if __name__ == '__main__':
    main()
