"""Is there a spacing or orientation grammar between motifs in the Sahu STARR-seq promoter library?

Data: github.com/jutaipal/autoseed (dbb1489) STARRseq_promoter_80bp.seq and 80bpshuffled.seq, the random
library of Sahu et al. (Nat Genet 2022). After dropping 15 non-sequence lines from the shuffled file, row i
of one file is a shuffle of row i of the other: all 50,787 row pairs match in mononucleotide composition, so
the design is paired and composition-matched. (Earlier work in this repo sorted and deduplicated the files,
which destroyed that pairing.)
Pairs are split 40/30/30 into discovery, confirmation and evaluation (seed 20261224), independent of every
earlier split here.

Motif features, re-derived on this split so no earlier catalogue is reused:
  - canonical 7-mers tested by a paired McNemar statistic (promoter has it, its own shuffle does not, and the
    reverse), Bonferroni over all 8192 on discovery, replicated on confirmation;
  - replicated 7-mers grouped into families by climbing to a local maximum of discovery z among Huddinge
    distance-1 neighbours (the Autoseed seed rule; single linkage chains them into one component);
  - each family becomes a 9-bp weight matrix from its members aligned to the seed.

Spacing test. Every sequence gets a soft occupancy track per family and strand (2^log-odds at each of the 72
start positions), normalised to sum 1, so motif content and sequence composition cannot drive the result
(R012 used hard score thresholds and reached zero confirmations). For each ordered pair of the 18 tracks and
each separation 0-71, co-occurrence is pooled over positions as X'X of the stacked tracks, reduced along
diagonals -- so the whole 324 x 72 table is two matrix products per block of pairs.
Two statistics:
  marginal  uncentred: co-occurrence at a separation, which mixes in each motif's own positional preference;
  spacing   centred within class (covariance): co-occurrence beyond independent positioning, i.e. each
            motif's positional distribution held fixed. This is the spacing question.
Both are taken as promoter minus control per block of pairs, t-tested over blocks, Bonferroni over the 23,328
features on discovery, then required to replicate on confirmation with the same sign.
Controls: the file's own mononucleotide shuffle, and a dinucleotide-preserving Altschul-Erikson shuffle made
here (the mononucleotide shuffle cannot rule out dinucleotide composition).
Sensitivity: ETS and CREB consensus sites are planted at a fixed 20-bp separation in a known fraction of
promoters and the same pipeline is rerun, which turns a null result into a bound.

Writes results/sahu_spacing_{summary,families,features}.tsv and results/sahu_spacing_grammar.npz.
Run: python experiments/sahu_spacing_grammar.py --autoseed <checkout of jutaipal/autoseed>
"""
import argparse, random
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

K, W, SEED = 7, 9, 20261224
ENC = np.full(256, -1, np.int64)
for _i, _c in enumerate(b'ACGT'): ENC[_c] = _i


def read(p, L=80):
    return [s for s in (ln.strip().upper() for ln in open(p)) if len(s) == L and set(s) <= set('ACGT')]


def encode(seqs, L=80):
    return ENC[np.frombuffer(''.join(seqs).encode(), np.uint8).reshape(len(seqs), L)].astype(np.int8)


def kmer_codes(X, k=K):
    n, L = X.shape; Wn = L - k + 1; Xi = X.astype(np.int64)
    f = np.zeros((n, Wn), np.int64); r = np.zeros((n, Wn), np.int64)
    for j in range(k):
        f = f * 4 + Xi[:, j:j + Wn]; r = r + (3 - Xi[:, j:j + Wn]) * 4 ** j
    return np.minimum(f, r)


def word(c, k=K): return ''.join('ACGT'[(c >> 2 * (k - 1 - j)) & 3] for j in range(k))
def code(w): return sum('ACGT'.index(ch) * 4 ** (K - 1 - j) for j, ch in enumerate(w))
def rcw(s): return s[::-1].translate(str.maketrans('ACGT', 'TGCA'))


def dishuffle(s, rnd):
    """Altschul-Erikson: uniform shuffle preserving every dinucleotide count."""
    last = s[-1]; edges = {}
    for a, b in zip(s, s[1:]): edges.setdefault(a, []).append(b)
    verts = [v for v in edges if v != last]
    for _ in range(200):
        pick = {v: rnd.randrange(len(edges[v])) for v in verts}; ok = True
        for v in verts:
            seen = set(); u = v
            while u != last:
                if u in seen or u not in pick: ok = False; break
                seen.add(u); u = edges[u][pick[u]]
            if not ok: break
        if ok: break
    else: return None
    out = {}
    for v, e in edges.items():
        if v == last: rest = e[:]; rnd.shuffle(rest); out[v] = rest
        else:
            rest = e[:pick[v]] + e[pick[v] + 1:]; rnd.shuffle(rest); out[v] = rest + [e[pick[v]]]
    res = [s[0]]; pos = {v: 0 for v in out}; cur = s[0]
    for _ in range(len(s) - 1):
        nxt = out[cur][pos[cur]]; pos[cur] += 1; res.append(nxt); cur = nxt
    return ''.join(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--autoseed', required=True, help='checkout of github.com/jutaipal/autoseed')
    ap.add_argument('--blocks', type=int, default=400, help='pairs per block for the t-test over blocks')
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[1] / 'results'
    sig = read(Path(a.autoseed) / 'STARRseq_promoter_80bp.seq')
    bg = read(Path(a.autoseed) / '80bpshuffled.seq')
    matched = sum(Counter(x) == Counter(y) for x, y in zip(sig, bg))
    print(f'pairs {len(sig)}; mononucleotide composition identical in {matched}')
    assert matched == len(sig) == len(bg)
    S, B = encode(sig), encode(bg)

    allc = np.arange(4 ** K)
    rc = np.zeros_like(allc)
    for j in range(K): rc = rc * 4 + (3 - ((allc >> (2 * j)) & 3))
    CANON = np.minimum(allc, rc); canon_ids = allc[allc <= rc]; NCk = len(canon_ids)
    idx_of = np.full(4 ** K, -1); idx_of[canon_ids] = np.arange(NCk)

    rng = np.random.default_rng(SEED); perm = rng.permutation(len(sig))
    nD, nC = int(.4 * len(sig)), int(.3 * len(sig))
    DISC, CONF, EVAL = perm[:nD], perm[nD:nD + nC], perm[nD + nC:]

    def presence(X, rows):
        c = idx_of[kmer_codes(X[rows])]
        P = np.zeros((len(rows), NCk), bool)
        P[np.repeat(np.arange(len(rows)), c.shape[1]), c.ravel()] = True
        return P

    def paired_z(rows):
        Ps, Pb = presence(S, rows), presence(B, rows)
        b = (Ps & ~Pb).sum(0).astype(float); c = (~Ps & Pb).sum(0).astype(float)
        return (b - c) / np.sqrt(np.maximum(b + c, 1e-9))
    zD, zC = paired_z(DISC), paired_z(CONF)
    thr_k = stats.norm.isf(.05 / NCk)
    enr = np.where(zD > thr_k)[0]; dep = np.where(zD < -thr_k)[0]
    conf_e = enr[zC[enr] > stats.norm.isf(.05 / max(1, len(enr)))]
    conf_d = dep[zC[dep] < -stats.norm.isf(.05 / max(1, len(dep)))]
    print(f'7-mers: enriched {len(enr)} -> {len(conf_e)} replicated; depleted {len(dep)} -> {len(conf_d)}')

    def neighbours1(ci):
        w = word(canon_ids[ci]); out = set()
        for base in (w, rcw(w)):
            for p in range(K):
                for ch in 'ACGT':
                    if ch != base[p]: out.add(idx_of[CANON[code(base[:p] + ch + base[p + 1:])]])
            for ch in 'ACGT':
                out.add(idx_of[CANON[code(base[1:] + ch)]]); out.add(idx_of[CANON[code(ch + base[:-1])]])
        out.discard(ci); return np.array(sorted(out))
    NB = [neighbours1(i) for i in range(NCk)]
    up = np.array([nb[np.argmax(zD[nb])] if len(nb) and zD[nb].max() > zD[i] else i for i, nb in enumerate(NB)])
    top = up.copy()
    for _ in range(64): top = up[top]
    fams = {}
    for i in conf_e: fams.setdefault(top[i], []).append(i)
    fams = sorted(fams.items(), key=lambda kv: -zD[kv[0]])
    print('families:', [(word(canon_ids[s]), len(m)) for s, m in fams])

    def build_pwm(seed_ci, members):
        seed = word(canon_ids[seed_ci]); M = np.ones((W, 4))
        for j in members:
            t0 = word(canon_ids[j]); wt = max(zC[j], 0.)
            for t in (t0, rcw(t0)):
                for sh in (0, 1, -1):
                    p, q = (seed[sh:], t[:K - sh]) if sh >= 0 else (seed[:K + sh], t[-sh:])
                    if (sh == 0 and sum(x != y for x, y in zip(seed, t)) <= 1) or (sh != 0 and p == q):
                        for o, ch in enumerate(t): M[o + 1 - sh, 'ACGT'.index(ch)] += wt
                        break
                else: continue
                break
        return np.log2(M / M.sum(1, keepdims=True) / .25)
    names = [word(canon_ids[s]) for s, _ in fams]
    P3 = np.stack([build_pwm(s, m) for s, m in fams]).astype(np.float32)
    NF = len(names); NT = 2 * NF; NP = 80 - W + 1; FL = NT * NP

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

    def profiles(Xsig, rows, other, centred, bs):
        """per block: promoter profile and promoter-minus-control difference, pooled by separation"""
        outP, outD = [], []
        for k in range(0, len(rows), bs):
            r = rows[k:k + bs]
            if len(r) < bs // 2: break
            XP = occupancy(Xsig[r]).reshape(len(r), FL); XS = occupancy(other[r]).reshape(len(r), FL)
            if centred:
                XP = XP - XP.mean(0); XS = XS - XS.mean(0)
                GP = (XP.T @ XP) / (len(r) - 1); GS = (XS.T @ XS) / (len(r) - 1)
            else:
                GP = (XP.T @ XP) / len(r); GS = (XS.T @ XS) / len(r)
            for G, acc in ((GP, outP), (GP - GS, outD)):
                acc.append(G.reshape(NT, NP, NT, NP).transpose(0, 2, 1, 3).reshape(NT * NT, NP * NP) @ MD)
        return np.stack(outP), np.stack(outD)

    def tstat(x): m = x.mean(0); return m, m / np.maximum(x.std(0, ddof=1) / np.sqrt(len(x)), 1e-30)

    rnd = random.Random(SEED); Dfull = list(sig)
    for i in np.concatenate([DISC, CONF]):
        r = dishuffle(sig[i], rnd)
        if r is not None and Counter(r) == Counter(sig[i]): Dfull[i] = r
    Dn = encode(Dfull)

    NTEST = NT * NT * NP; gaps = np.tile(np.arange(NP), (NT * NT, 1))
    res = {}
    for centred, tag in ((False, 'marginal'), (True, 'spacing')):
        for other, ctl in ((B, 'mono'), (Dn, 'di')):
            pd_, dd = profiles(S, DISC, other, centred, a.blocks)
            pc_, dc = profiles(S, CONF, other, centred, a.blocks)
            mD, tD = tstat(dd); mC, tC = tstat(dc)
            thr = stats.t.isf(.05 / NTEST / 2, len(dd) - 1)
            hit = np.abs(tD) > thr
            cf = hit & (np.abs(tC) > stats.t.isf(.05 / max(1, hit.sum()) / 2, len(dc) - 1)) & (np.sign(mC) == np.sign(mD))
            res[(tag, ctl)] = dict(mD=mD, tD=tD, mC=mC, tC=tC, hit=hit, conf=cf, prof=pd_.mean(0), thr=thr,
                                   nblocks=len(dd), nblocksC=len(dc))
            print(f'{tag:9s} vs {ctl:4s}: {int(hit.sum()):5d} on discovery, {int(cf.sum()):5d} replicated '
                  f'({int((cf & (gaps < W)).sum())} overlapping, {int((cf & (gaps >= W)).sum())} separate)')
    for tag in ('marginal', 'spacing'):
        r1, r2 = res[(tag, 'mono')], res[(tag, 'di')]
        res[tag + '_both'] = r1['conf'] & r2['conf'] & (np.sign(r1['mD']) == np.sign(r2['mD']))
        b = res[tag + '_both']
        print(f'{tag:9s} both controls: {int(b.sum()):5d} ({int((b & (gaps < W)).sum())} overlapping, '
              f'{int((b & (gaps >= W)).sum())} separate)')

    UF, VF, GAP = 0, 1, 20
    sens = []
    for frac in (0.002, 0.005, 0.01, 0.015, 0.02, 0.03):
        r = np.random.default_rng(7); X = S.copy()
        rows = np.concatenate([DISC, CONF]); sel = rows[r.random(len(rows)) < frac]
        q = r.integers(1, 80 - W - GAP - K, len(sel))
        for i, p0 in zip(sel, q):
            for o, ch in enumerate(names[UF]): X[i, p0 + o] = ENC[ord(ch)]
            for o, ch in enumerate(names[VF]): X[i, p0 + GAP + o] = ENC[ord(ch)]
        _, dd = profiles(X, DISC, B, True, a.blocks); _, dc = profiles(X, CONF, B, True, a.blocks)
        mD, tD = tstat(dd); mC, tC = tstat(dc)
        hit = np.abs(tD) > res[('spacing', 'mono')]['thr']
        cf = hit & (np.abs(tC) > stats.t.isf(.05 / max(1, hit.sum()) / 2, len(dc) - 1)) & (np.sign(mC) == np.sign(mD))
        kk = UF * NT + VF
        sens.append((len(sel), 100 * len(sel) / len(rows), float(tD[kk, GAP]), float(tC[kk, GAP]), bool(cf[kk, GAP])))
        print(f'planted in {len(sel):5d} pairs ({sens[-1][1]:.1f}%): discovery t {tD[kk,GAP]:6.1f}, found {sens[-1][4]}')

    pd.DataFrame([dict(family=word(canon_ids[s]), kmers=len(m), discovery_z=round(float(zD[s]), 2),
                       confirmation_z=round(float(zC[s]), 2),
                       members=','.join(word(canon_ids[j]) for j in sorted(m, key=lambda j: -zD[j])))
                  for s, m in fams]).to_csv(root / 'sahu_spacing_families.tsv', sep='\t', index=False)
    pn = [f'{names[u % NF]}{"+" if u < NF else "-"}' for u in range(NT)]
    sp1, sp2 = res[('spacing', 'mono')], res[('spacing', 'di')]
    rows_out = []
    for ui, vi in np.ndindex(NT, NT):
        k = ui * NT + vi
        for d in range(NP):
            if sp1['conf'][k, d] or sp2['conf'][k, d]:
                rows_out.append(dict(left=pn[ui], right=pn[vi], separation=d, overlapping=int(d < W),
                                     cov_diff_mono=sp1['mD'][k, d], conf_t_mono=round(float(sp1['tC'][k, d]), 2),
                                     cov_diff_di=sp2['mD'][k, d], conf_t_di=round(float(sp2['tC'][k, d]), 2),
                                     passes_mono=int(sp1['conf'][k, d]), passes_di=int(sp2['conf'][k, d]),
                                     passes_both=int(res['spacing_both'][k, d])))
    pd.DataFrame(rows_out).sort_values('conf_t_di', key=np.abs, ascending=False).to_csv(
        root / 'sahu_spacing_features.tsv', sep='\t', index=False)
    mb = res['marginal_both']; sb = res['spacing_both']
    pd.DataFrame([
        dict(quantity='pairs (discovery/confirmation/evaluation)', value=f'{len(DISC)}/{len(CONF)}/{len(EVAL)}'),
        dict(quantity='canonical 7-mers tested', value=NCk),
        dict(quantity='7-mers enriched (discovery Bonferroni) / replicated', value=f'{len(enr)}/{len(conf_e)}'),
        dict(quantity='7-mers depleted (discovery Bonferroni) / replicated', value=f'{len(dep)}/{len(conf_d)}'),
        dict(quantity='motif families', value=len(fams)),
        dict(quantity='spacing/orientation features tested', value=NTEST),
        dict(quantity='marginal-position test: replicated vs mono / both controls',
             value=f"{int(res[('marginal','mono')]['conf'].sum())}/{int(mb.sum())}"),
        dict(quantity='spacing test (positions held fixed): replicated vs mono',
             value=int(sp1['conf'].sum())),
        dict(quantity='spacing test: replicated vs dinucleotide shuffle', value=int(sp2['conf'].sum())),
        dict(quantity='spacing test: replicated vs both controls', value=int(sb.sum())),
        dict(quantity='   of these, overlapping windows (separation < 9 bp)', value=int((sb & (gaps < W)).sum())),
        dict(quantity='   of these, separate sites (separation >= 9 bp)', value=int((sb & (gaps >= W)).sum())),
        dict(quantity='separate-site tests', value=int((gaps >= W).sum())),
        dict(quantity='planted 20-bp rule detected at',
             value=', '.join(f'{p:.1f}%:{"yes" if f else "no"}' for _, p, _, _, f in sens)),
    ]).to_csv(root / 'sahu_spacing_summary.tsv', sep='\t', index=False)
    np.savez_compressed(root / 'sahu_spacing_grammar.npz', names=np.array(names), gaps=gaps, sens=np.array(sens),
                        **{f'{key[0]}_{key[1]}_{k}': v for key, r in res.items() if isinstance(key, tuple)
                           for k, v in r.items() if isinstance(v, np.ndarray)},
                        marginal_both=mb, spacing_both=sb,
                        thr_spacing=res[('spacing', 'mono')]['thr'],
                        nblocks=np.array([sp1['nblocks'], sp1['nblocksC']]))
    print('written to', root)


if __name__ == '__main__':
    main()
