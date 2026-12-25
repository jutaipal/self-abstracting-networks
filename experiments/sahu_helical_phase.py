#!/usr/bin/env python3
"""Helical-phase grammar in the paired Sahu promoters, using TFin3D protein geometry.

Two tests that the per-base-pair spacing scan in sahu_spacing_grammar.py cannot do:

  (a) structure-free: is the co-occurrence-beyond-independent-positioning profile of
      any motif-family pair periodic near 10.5 bp?  A phase-invariant Hotelling T^2
      on the complex Fourier component pools coherently over ~60 separations.

  (b) structure-based: TFin3D (github.com/jutaipal/TFin3D) gives each family's bound
      protein centre of mass in cylindrical coordinates relative to the first base
      pair of its motif.  That fixes each family's azimuth, so pairs can be pooled
      onto a common protein-to-protein angle and tested for a same-face preference,
      and against the predicted centre-of-mass separation in 3D.

Families, split and occupancy are re-derived exactly as in sahu_spacing_grammar.py,
whose module-level helpers this script imports.  Structures are read from a local
directory (PDBe serves the same files as RCSB, which refuses automated requests
from some hosts).

Usage:
  python3 experiments/sahu_helical_phase.py --autoseed <autoseed checkout> \
      --tfin3d <TFin3D checkout> --pdb <directory of .pdb files>
"""
import argparse, io, os, random, subprocess, sys
from collections import Counter
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sahu_spacing_grammar as sg

K, W = 7, 9
RISE, TWIST = 3.4, 360 / 10.5          # ideal B-DNA, TFin3D's convention
SAME_FACE = [10, 21, 31, 42]           # separations on the same helical face as 0
# family -> (PDB id, DNA chains, protein chains); only matches above MIN_BITS are used
STRUCT = {'ACTTCCG': ('1pue', ['A', 'B'], ['E']),
          'ACGTCAT': ('1dh3', ['B', 'D'], ['A', 'C']),
          'ACATGCC': ('1tup', ['F', 'E'], ['A', 'B', 'C']),
          'TGACTCA': ('1fos', ['A', 'B'], ['E', 'F']),
          'CACGTGA': ('1nkp', ['F', 'G'], ['A', 'B']),
          'CGCATGC': ('1tup', ['F', 'E'], ['A', 'B', 'C']),
          'AATGGCG': ('1ubd', ['A', 'B'], ['C']),
          'CCGGGCA': ('2wbs', ['F', 'G'], ['A']),
          'CGCGAGA': ('1cf7', ['C', 'D'], ['A', 'B'])}
MIN_BITS = 6.0                         # below this the structure's DNA lacks the motif


def families(S, B, N):
    """Re-derive the motif families, PWMs and split of sahu_spacing_grammar.py."""
    allc = np.arange(4 ** K); rcc = np.zeros_like(allc)
    for j in range(K):
        rcc = rcc * 4 + (3 - ((allc >> (2 * j)) & 3))
    CANON = np.minimum(allc, rcc); canon_ids = allc[allc <= rcc]; NCk = len(canon_ids)
    idx_of = np.full(4 ** K, -1); idx_of[canon_ids] = np.arange(NCk)
    rng = np.random.default_rng(sg.SEED); perm = rng.permutation(N)
    nD, nC = int(.4 * N), int(.3 * N)
    DISC, CONF = perm[:nD], perm[nD:nD + nC]

    def presence(X, rows):
        c = idx_of[sg.kmer_codes(X[rows])]; P = np.zeros((len(rows), NCk), bool)
        P[np.repeat(np.arange(len(rows)), c.shape[1]), c.ravel()] = True
        return P

    def pz(rows):
        Ps, Pb = presence(S, rows), presence(B, rows)
        b = (Ps & ~Pb).sum(0).astype(float); c = (~Ps & Pb).sum(0).astype(float)
        return (b - c) / np.sqrt(np.maximum(b + c, 1e-9))

    zD, zC = pz(DISC), pz(CONF)
    enr = np.where(zD > stats.norm.isf(.05 / NCk))[0]
    conf_e = enr[zC[enr] > stats.norm.isf(.05 / max(1, len(enr)))]

    def neigh(ci):
        w = sg.word(canon_ids[ci]); out = set()
        for base in (w, sg.rcw(w)):
            for p in range(K):
                for ch in 'ACGT':
                    if ch != base[p]:
                        out.add(idx_of[CANON[sg.code(base[:p] + ch + base[p + 1:])]])
            for ch in 'ACGT':
                out.add(idx_of[CANON[sg.code(base[1:] + ch)]])
                out.add(idx_of[CANON[sg.code(ch + base[:-1])]])
        out.discard(ci); return np.array(sorted(out))

    NB = [neigh(i) for i in range(NCk)]
    up = np.array([nb[np.argmax(zD[nb])] if len(nb) and zD[nb].max() > zD[i] else i
                   for i, nb in enumerate(NB)])
    top = up.copy()
    for _ in range(64):
        top = up[top]
    fam = {}
    for i in conf_e:
        fam.setdefault(top[i], []).append(i)
    fam = sorted(fam.items(), key=lambda kv: -zD[kv[0]])

    def build_pwm(s, mem):
        seed = sg.word(canon_ids[s]); M = np.ones((W, 4))
        for j in mem:
            t0 = sg.word(canon_ids[j]); wt = max(zC[j], 0.)
            for t in (t0, sg.rcw(t0)):
                for sh in (0, 1, -1):
                    p, q = (seed[sh:], t[:K - sh]) if sh >= 0 else (seed[:K + sh], t[-sh:])
                    if (sh == 0 and sum(x != y for x, y in zip(seed, t)) <= 1) or (sh != 0 and p == q):
                        for o, ch in enumerate(t):
                            M[o + 1 - sh, 'ACGT'.index(ch)] += wt
                        break
                else:
                    continue
                break
        return np.log2(M / M.sum(1, keepdims=True) / .25), M

    nm = [sg.word(canon_ids[s]) for s, _ in fam]
    pw = np.stack([build_pwm(s, m)[0] for s, m in fam]).astype(np.float32)
    cnt = [build_pwm(s, m)[1] for s, m in fam]
    return nm, pw, cnt, DISC, CONF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--autoseed', required=True, help='autoseed checkout holding the .seq files')
    ap.add_argument('--tfin3d', help='TFin3D checkout (dna_motif_vector.py)')
    ap.add_argument('--pdb', help='directory of .pdb files named <id>.pdb')
    ap.add_argument('--blocks', type=int, default=400)
    ap.add_argument('--out', default='results')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    sig = sg.read(os.path.join(a.autoseed, 'STARRseq_promoter_80bp.seq'))
    bg = sg.read(os.path.join(a.autoseed, '80bpshuffled.seq'))
    S, B = sg.encode(sig), sg.encode(bg); N = len(sig)
    names, P3, COUNTS, DISC, CONF = families(S, B, N)
    NF = len(names); NT = 2 * NF; NP = 80 - W + 1; FL = NT * NP
    print(f'{N} paired sequences, {NF} motif families: {names}', flush=True)

    rnd = random.Random(sg.SEED); Dfull = list(sig)
    for i in np.concatenate([DISC, CONF]):
        r = sg.dishuffle(sig[i], rnd)
        if r is not None and Counter(r) == Counter(sig[i]):
            Dfull[i] = r
    Dn = sg.encode(Dfull)

    def occupancy(X):
        O = np.eye(4, dtype=np.float32)[X]
        V = np.lib.stride_tricks.sliding_window_view(O, (W, 4), axis=(1, 2))[:, :, 0]
        A = np.exp2(np.concatenate([np.einsum('nlwb,mwb->nml', V, P3, optimize=True),
                                    np.einsum('nlwb,mwb->nml', V, P3[:, ::-1, ::-1], optimize=True)], 1))
        return (A / A.sum(2, keepdims=True)).astype(np.float32)

    off = np.subtract.outer(np.arange(NP), np.arange(NP)).T.ravel()
    MD = np.zeros((NP * NP, NP), np.float32)
    MD[np.arange(NP * NP)[off >= 0], off[off >= 0]] = 1.
    MD /= np.maximum(MD.sum(0, keepdims=True), 1)

    def blocks(Sx, rows):
        """Per block, co-occurrence beyond independent positioning, by separation."""
        out = []
        for k in range(0, len(rows), a.blocks):
            r = rows[k:k + a.blocks]
            if len(r) < a.blocks // 2:
                break
            XP = occupancy(Sx[r]).reshape(len(r), FL); XS = occupancy(Dn[r]).reshape(len(r), FL)
            XP = XP - XP.mean(0); XS = XS - XS.mean(0)
            G = (XP.T @ XP) / (len(r) - 1) - (XS.T @ XS) / (len(r) - 1)
            out.append(G.reshape(NT, NP, NT, NP).transpose(0, 2, 1, 3).reshape(NT * NT, NP * NP) @ MD)
        return np.stack(out)

    bD, bC = blocks(S, DISC), blocks(S, CONF)
    GL = np.arange(W, NP)                                  # separate sites only
    rows_out = []

    # (a) structure-free periodicity -------------------------------------------------
    periods = np.arange(6., 20.01, .25)

    def comp(blk):
        x = blk[:, :, GL]; x = x - x.mean(2, keepdims=True)
        ph = np.exp(2j * np.pi * np.outer(GL, 1 / periods))
        return np.einsum('bpg,gq->bpq', x, ph) / len(GL)

    def hotelling(Cx):
        n = Cx.shape[0]; V = np.stack([Cx.real, Cx.imag], -1)
        m = V.mean(0); d = V - m
        s11 = (d[..., 0] ** 2).sum(0) / (n - 1); s22 = (d[..., 1] ** 2).sum(0) / (n - 1)
        s12 = (d[..., 0] * d[..., 1]).sum(0) / (n - 1)
        det = np.maximum(s11 * s22 - s12 ** 2, 1e-300)
        T2 = n * (m[..., 0] ** 2 * s22 - 2 * m[..., 0] * m[..., 1] * s12 + m[..., 1] ** 2 * s11) / det
        return T2 * (n - 2) / (2 * (n - 1)), n

    FD, nD_ = hotelling(comp(bD)); FC, nC_ = hotelling(comp(bC))
    thr = stats.f.isf(.05 / FD.size, 2, nD_ - 2); hit = FD > thr
    thrC = stats.f.isf(.05 / max(1, hit.sum()), 2, nC_ - 2)
    print(f'(a) periodogram: {FD.size} tests, {hit.sum()} pass discovery (F>{thr:.1f}), '
          f'{(hit & (FC > thrC)).sum()} replicate; max F = {FD.max():.1f} at '
          f'{periods[np.unravel_index(FD.argmax(), FD.shape)[1]]:.2f} bp', flush=True)
    amp = np.abs(comp(bD).mean(0))
    for lo, hi in ((6, 9), (9.5, 10.), (10., 11.), (11., 12.), (12, 20)):
        msk = (periods >= lo) & (periods < hi)
        rows_out.append(('periodogram_amplitude', f'{lo}-{hi}bp', amp[:, msk].mean()))
    rows_out += [('periodogram', 'tests', FD.size), ('periodogram', 'discovery_hits', hit.sum()),
                 ('periodogram', 'replicated', (hit & (FC > thrC)).sum()), ('periodogram', 'max_F', FD.max())]

    # (b) TFin3D geometry ------------------------------------------------------------
    GEO = {}
    if a.tfin3d and a.pdb:
        os.makedirs(os.path.join(a.out, 'pfm'), exist_ok=True)
        for nm, C in zip(names, COUNTS):
            np.savetxt(os.path.join(a.out, 'pfm', nm + '.pfm'),
                       np.round(C.T * 100).astype(int), fmt='%d', delimiter='\t')
        for nm in names:
            if nm not in STRUCT:
                continue
            pid, dna, prot = STRUCT[nm]
            path = os.path.join(a.pdb, pid + '.pdb')
            if not os.path.exists(path):
                print(f'    {nm}: {path} missing', flush=True); continue
            r = subprocess.run(['python3', 'dna_motif_vector.py', os.path.abspath(path),
                                '--dna', *dna, '--protein', *prot,
                                '--pfm', os.path.abspath(os.path.join(a.out, 'pfm', nm + '.pfm'))],
                               cwd=a.tfin3d, capture_output=True, text=True)
            if r.returncode or not r.stdout.strip():
                print(f'    {nm} {pid.upper()}: TFin3D failed', flush=True); continue
            d = pd.read_csv(io.StringIO(r.stdout), sep='\t'); b = d.loc[d.score_bits.idxmax()]
            used = b.score_bits >= MIN_BITS
            print(f'    {nm} {pid.upper()} {b["match"]:<12s} {b.score_bits:6.2f} bits  '
                  f'axial {b.pfm_position:6.2f} bp  phi {b.phi_deg:7.2f} deg  r {b.r_A:6.2f} A'
                  f'{"" if used else "   [dropped: motif absent]"}', flush=True)
            rows_out.append(('geometry', f'{nm}_{pid}_bits', float(b.score_bits)))
            if used:
                GEO[nm] = (float(b.pfm_position), float(b.phi_deg), float(b.r_A))
    GOOD = [n for n in names if n in GEO]
    print(f'(b) families with usable geometry: {GOOD}', flush=True)

    if len(GOOD) >= 2:
        fi = {n: names.index(n) for n in GOOD}

        def lab(n, ori, p):
            """Protein centre of mass in the sequence frame for a window starting at p."""
            ax, phi, rr = GEO[n]
            if ori == 0:
                return rr, TWIST * p + phi, RISE * (p + ax)
            return rr, TWIST * (p + W - 1) - phi, RISE * (p + W - 1 - ax)   # minus strand

        def xyz(rr, phi, z):
            return np.array([rr * np.cos(np.radians(phi)), rr * np.sin(np.radians(phi)), z])

        rec = []
        for nu in GOOD:
            for ou in (0, 1):
                for nv in GOOD:
                    for ov in (0, 1):
                        for dd in GL:
                            cu, cv = xyz(*lab(nu, ou, 0)), xyz(*lab(nv, ov, dd))
                            dphi = (lab(nv, ov, dd)[1] - lab(nu, ou, 0)[1] + 180) % 360 - 180
                            rec.append((fi[nu] + ou * NF, fi[nv] + ov * NF, dd, dphi,
                                        float(np.linalg.norm(cv - cu))))
        PR = pd.DataFrame(rec, columns=['u', 'v', 'd', 'dphi', 'dist'])
        sel = (PR.u * NT + PR.v).values, (PR.d - W).values
        sm = (PR.dphi.abs() < 60).values; op = (PR.dphi.abs() > 120).values

        def pooled(bx):
            w = bx[:, sel[0], sel[1]]; s = w[:, sm].mean(1) - w[:, op].mean(1)
            return s.mean(), s.mean() / (s.std(ddof=1) / np.sqrt(len(s))), len(s)

        def distcorr(bx):
            w = bx[:, sel[0], sel[1]]
            rb = np.array([stats.pearsonr(PR.dist, w[b])[0] for b in range(w.shape[0])])
            return rb.mean(), rb.mean() / (rb.std(ddof=1) / np.sqrt(len(rb))), len(rb)

        for tag, bx in (('discovery', bD), ('confirmation', bC)):
            e, t, n = pooled(bx)
            print(f'    {tag:12s} same-minus-opposite face {e:+.3e}  t({n-1}) = {t:+.2f}  '
                  f'p = {2*stats.t.sf(abs(t), n-1):.3f}', flush=True)
            rows_out += [(f'sameface_{tag}', 'effect', e), (f'sameface_{tag}', 't', t)]
            r_, t_, n_ = distcorr(bx)
            print(f'    {tag:12s} corr(excess, COM-COM distance) r = {r_:+.4f}  t({n_-1}) = {t_:+.2f}  '
                  f'p = {2*stats.t.sf(abs(t_), n_-1):.3f}', flush=True)
            rows_out += [(f'distcorr_{tag}', 'r', r_), (f'distcorr_{tag}', 't', t_)]

        # planted same-face rule: sensitivity of the pooled test --------------------
        cons = {n: ''.join('ACGT'[i] for i in P3[names.index(n)].argmax(1)) for n in GOOD[:2]}
        ca = np.array(['ACGT'.index(c) for c in cons[GOOD[0]]])
        cb = np.array(['ACGT'.index(c) for c in cons[GOOD[1]]])
        print(f'    planted pair {GOOD[0]}={cons[GOOD[0]]} + {GOOD[1]}={cons[GOOD[1]]} '
              f'at separations {SAME_FACE}', flush=True)
        for q in (0.0, 0.0025, 0.005, 0.0075, 0.01, 0.02):
            for sd in (777, 778, 779):
                Sp = S.copy(); rg = np.random.default_rng(sd)
                tgt = np.concatenate([DISC, CONF])
                for i in tgt[rg.random(len(tgt)) < q]:
                    sep = SAME_FACE[rg.integers(len(SAME_FACE))]
                    p = rg.integers(0, 80 - W - sep - W + 1)
                    Sp[i, p:p + W] = ca; Sp[i, p + sep:p + sep + W] = cb
                _, td, _ = pooled(blocks(Sp, DISC)); _, tc, _ = pooled(blocks(Sp, CONF))
                print(f'      planted {q*100:5.2f}%  seed {sd}  t discovery {td:+.2f}  '
                      f'confirmation {tc:+.2f}', flush=True)
                rows_out += [(f'planted_{q}_{sd}', 't_discovery', td),
                             (f'planted_{q}_{sd}', 't_confirmation', tc)]
                if q == 0.0:
                    break                      # the unplanted case does not depend on the seed

    pd.DataFrame(rows_out, columns=['test', 'quantity', 'value']).to_csv(
        os.path.join(a.out, 'sahu_helical_phase_summary.tsv'), sep='\t', index=False)
    np.savez_compressed(os.path.join(a.out, 'sahu_helical_phase.npz'),
                        names=np.array(names), periods=periods, F_discovery=FD, F_confirmation=FC,
                        amp=amp, gaps=GL, nblocks=np.array([nD_, nC_]))
    print(f'wrote {a.out}/sahu_helical_phase_summary.tsv and .npz', flush=True)


if __name__ == '__main__':
    main()
