"""Layer-profiled, subset-aware position overweighting on MR001 (n = 6000).

Model MiniAGL = MiniAG with a copied forward whose only change is four gradient-scaling points (identity forward):
  stem out (80), enc out (80), down out (20), attn out (20).  Each point multiplies the backward gradient by
  mask**alpha_k at the positions on the feature's path. Gradient scales multiply along a path, so the CUMULATIVE
  exponent seen by layer l is the sum of alpha at and above it; profiles are given as alpha and their cumulative form
  (stem, enc, down, attn; dec and head are never scaled):
    stem        alpha (1,0,0,0)             cumulative (1, 0, 0, 0)    [= earlier best design]
    decay_lin   alpha (.25,.25,.25,.25)     cumulative (1,.75,.5,.25)  higher layers get less
    decay_steep alpha (.5,.25,.25,0)        cumulative (1,.5,.25,0)
    flat        alpha (0,0,0,1)             cumulative (1,1,1,1)       whole path equal
    increase    alpha (-.25,-.25,-.25,1)    cumulative (.25,.5,.75,1)  higher layers get more (contrast)
Mask positions: motif span [p,p+6] at the stem; dilated by 2 (conv width 5) at enc; max-pooled by 4 at 20-resolution.
Weights: isqrt = (f/f_max)^-0.5 over all 48 oracle motifs; inv20 = min(f_max/f, 20); const5 = 5 on a SUBSET of the
active motifs (the "discovered" ones: common12 / rare12 / random12), 1 elsewhere. Masks are mean-normalised to 1.
Controls: none (mask 1) and a rolled-position mask (same mass, wrong place).
Recovery is reported by frequency group (ranks 1-12 common, 13-24, 25-36, 37-48 rare; 10 active motifs each) and,
for subset designs, separately for boosted (known) and non-boosted (unknown) active motifs.
"""
import sys, math, csv, json
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np, torch
from torch.nn import functional as F
import wt as W, wt_pos as P
R, lc = W.R, W.lc
PROFILES = {'stem': (1, 0, 0, 0), 'decay_lin': (.25, .25, .25, .25), 'decay_steep': (.5, .25, .25, 0),
            'flat': (0, 0, 0, 1), 'increase': (-.25, -.25, -.25, 1)}

class MiniAGL(R.MiniAG):
    alpha = (1, 0, 0, 0)
    def forward(self, x):
        mk = P.CUR[0]
        if mk is not None:
            m_s = mk; m_e = F.max_pool1d(mk, 5, 1, 2); m_q = F.max_pool1d(m_e, 4); a = self.alpha
            g = lambda t, m, e: P.GS.apply(t, m ** e) if e != 0 else t
        else: g = lambda t, m, e: t; m_s = m_e = m_q = None; a = (0, 0, 0, 0)
        s = g(self.stem(x), m_s, a[0]); z = g(self.enc(s), m_e, a[1]); q = g(self.down(F.max_pool1d(z, 4)), m_q, a[2])
        q = g(self.attn(q.transpose(1, 2) + self.pos).transpose(1, 2), m_q, a[3])
        d = self.dec(z + F.interpolate(q, size=80, mode='nearest'))
        return self.head(torch.cat([d.amax(-1), d.mean(-1), q.amax(-1)], 1)).squeeze(1)

def stem_mask(x, ids, wj):
    a = R.canon(np.lib.stride_tricks.sliding_window_view(x, R.K, axis=1) @ R.POW); mask = np.ones((len(x), R.L), np.float32)
    for j in range(R.M):
        if wj[j] == 1: continue
        hit = (a == ids[j])
        if not hit.any(): continue
        for o in range(R.K):
            seg = mask[:, o:o + a.shape[1]]; np.maximum(seg, np.where(hit, wj[j], 1.).astype(np.float32), out=seg)
    return mask

def groups(rr, known=None):
    ok = lambda v: v is not None and .5 <= v <= 1.5; act = [j for j in range(R.M) if j % 6 != 5]; o = {}
    for name, lo in (('C', 0), ('M1', 12), ('M2', 24), ('Rr', 36)):
        js = [j for j in act if lo <= j < lo + 12]; o['rec_' + name] = sum(ok(rr[j]) for j in js)
        o['ratio_' + name] = float(np.mean([rr[j] for j in js if rr[j] is not None]))
    if known is not None:
        for tag, js in (('known', [j for j in act if j in known]), ('unknown', [j for j in act if j not in known])):
            o['n_' + tag] = len(js); o['rec_' + tag] = sum(ok(rr[j]) for j in js); o['ratio_' + tag] = float(np.mean([rr[j] for j in js if rr[j] is not None]))
    return o

def main(seed):
    N = W.N; ids, beta, x, X, t, y, a, b, A, B, d = lc.data(seed, N)
    va, te = slice(0, lc.NV), slice(lc.NV, lc.NV + lc.NT); tr = slice(lc.NV + lc.NT, lc.NV + lc.NT + N)
    xv, xe, xt = R.tensor(x[va]), R.tensor(x[te]), R.tensor(x[tr]); at, bt = R.tensor(a), R.tensor(b)
    f = np.asarray((X[tr][:, ids] > 0).mean(0)).ravel(); fr = np.maximum(f, 1e-4); rng = np.random.default_rng(seed + 17)
    act = [j for j in range(R.M) if j % 6 != 5]
    w_isq = (fr / fr.max()) ** -.5; w_inv = np.minimum(fr.max() / fr, 20.)
    def const5(S): w = np.ones(R.M); w[list(S)] = 5.; return w
    subsets = {'common12': set(act[:12]), 'rare12': set(act[-12:]), 'random12': set(rng.choice(act, 12, replace=False).tolist())}
    roll = lambda mk: np.stack([np.roll(row, int(rng.integers(0, R.L))) for row in mk])
    D = [('none', 'stem', np.ones(R.M), None, False)]
    D += [(f'isqrt_{p}', p, w_isq, None, False) for p in ('stem', 'decay_lin', 'decay_steep', 'flat', 'increase')]
    D += [('isqrt_decay_lin_rolled', 'decay_lin', w_isq, None, True)]
    D += [(f'inv20_{p}', p, w_inv, None, False) for p in ('stem', 'decay_lin')]
    D += [(f'{s}x5_{p}', p, const5(S), S, False) for s, S in subsets.items() for p in ('stem', 'decay_lin')]
    out = []
    ep = max(30, math.ceil(30 * 6000 / N))
    for name, prof, wj, S, rolled in D:
        mask = stem_mask(x[tr], ids, wj); mask = roll(mask) if rolled else mask; mask = (mask / mask.mean()).astype(np.float32)
        torch.manual_seed(seed); m = MiniAGL(); m.alpha = PROFILES[prof]
        m, best = P.fit_p(m, xt, y[tr], mask, xv, y[va], seed, ep)
        pa, _ = W.feats(m, at); pb, _ = W.feats(m, bt); pe, _ = W.feats(m, xe)
        rr = W.effect_ratios(ids, beta, A, B, d, pa, pb)
        r_ = dict(seed=seed, design=name, profile=prof, best_epoch=best, **lc.metrics(ids, beta, A, B, d, pa, pb, pe, t[te]), **groups(rr, S),
                  rr=json.dumps(rr))
        out.append(r_); print({k: v for k, v in r_.items() if k != 'rr'}, flush=True)
        with open(f'wtlay_{seed}.tsv', 'w') as fh:
            ks = list(dict.fromkeys(k for q in out for k in q)); w_ = csv.DictWriter(fh, fieldnames=ks, delimiter='\t', restval=''); w_.writeheader(); w_.writerows(out)

if __name__ == '__main__':
    main(int(sys.argv[1]))
