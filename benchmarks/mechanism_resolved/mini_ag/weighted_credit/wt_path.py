"""End-to-end path overweighting: gradient scaled ONCE at the readout, only along paths from the feature.

MiniAGP is MiniAG with a copied forward whose only change is that the two tensors feeding the head
(d: decoder output used by amax/mean; q: attention output used by amax) pass through GS, an identity in the
forward pass whose backward multiplies the gradient by a per-position mask. The skip path (d -> dec -> enc -> stem)
and the pooled path (d -> interpolate -> attn -> down -> enc -> stem) both inherit that factor once, so every layer
along a feature's path sees ~w x its ordinary gradient from that feature, while contributions from other
positions are not scaled up. (The earlier 'res80' design scaled at three layers and compounded to w^3.)
q keeps an unscaled copy for the interpolation path, so the q readout path is not scaled twice.
Mask = motif positions [p, p+6] dilated by R_DIL = 4 on each side (about the stem filter's reach); 20-res mask by
max-pool 4. Mask weights as in wt_pos.py (f_j^-0.5 normalised to min 1, or 5 on the rarest-10 active motifs).
"""
import sys, math, csv
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np, torch
from torch.nn import functional as F
from sklearn.linear_model import Ridge, LinearRegression
import wt as W, wt_pos as P
R, lc = W.R, W.lc
R_DIL = 4

class MiniAGP(R.MiniAG):
    def forward(self, x):
        z = self.enc(self.stem(x)); q = self.down(F.max_pool1d(z, 4)); q = self.attn(q.transpose(1, 2) + self.pos).transpose(1, 2)
        d = self.dec(z + F.interpolate(q, size=80, mode='nearest'))
        if P.CUR[0] is not None:                      # only change vs MiniAG.forward
            m80 = P.CUR[0]; m20 = F.max_pool1d(m80, 4); dr, qr = P.GS.apply(d, m80), P.GS.apply(q, m20)
        else: dr, qr = d, q
        return self.head(torch.cat([dr.amax(-1), dr.mean(-1), qr.amax(-1)], 1)).squeeze(1)

def build_masks_dil(x, ids, f, kind, r):
    a = R.canon(np.lib.stride_tricks.sliding_window_view(x, R.K, axis=1) @ R.POW); fr = np.maximum(f, 1e-4)
    if kind == 'isqrt': wj = fr ** -.5; wj = wj / wj.min()
    else:
        wj = np.ones(R.M); active = [j for j in range(R.M) if j % 6 != 5]; wj[active[-10:]] = 5.
    pad = np.ones((len(x), R.L + 2 * r), np.float32)
    for j in range(R.M):
        hit = (a == ids[j])
        if wj[j] == 1 or not hit.any(): continue
        val = np.where(hit, wj[j], 1.).astype(np.float32)
        for o in range(-r, R.K + r):
            seg = pad[:, o + r:o + r + a.shape[1]]; np.maximum(seg, val, out=seg)
    return pad[:, r:r + R.L]

def main(seed):
    N = W.N
    ids, beta, x, X, t, y, a, b, A, B, d = lc.data(seed, N)
    va, te = slice(0, lc.NV), slice(lc.NV, lc.NV + lc.NT); tr = slice(lc.NV + lc.NT, lc.NV + lc.NT + N)
    xv, xe, xt = R.tensor(x[va]), R.tensor(x[te]), R.tensor(x[tr]); at, bt = R.tensor(a), R.tensor(b)
    f = np.asarray((X[tr][:, ids] > 0).mean(0)).ravel(); rng = np.random.default_rng(seed + 13)
    isq, r10 = build_masks_dil(x[tr], ids, f, 'isqrt', R_DIL), build_masks_dil(x[tr], ids, f, 'rare10', R_DIL)
    roll = lambda mk: np.stack([np.roll(row, int(rng.integers(0, R.L))) for row in mk])
    designs = {'path_isqrt': isq, 'path_rare10x5': r10, 'path_random_isqrt': roll(isq)}
    out = []
    def row(method, design, pa, pb, p, **kw):
        r_ = dict(seed=seed, design=design, method=method, **lc.metrics(ids, beta, A, B, d, pa, pb, p, t[te]), **kw)
        rr = W.effect_ratios(ids, beta, A, B, d, pa, pb); r_['bin1'] = float(np.mean([v for v in rr[:12] if v is not None]))
        out.append(r_); print(r_, flush=True)
        with open(f'wtpath_{seed}.tsv', 'w') as fh:
            ks = list(dict.fromkeys(k for q in out for k in q)); w_ = csv.DictWriter(fh, fieldnames=ks, delimiter='\t', restval=''); w_.writeheader(); w_.writerows(out)
    ep = max(30, math.ceil(30 * 6000 / N))
    for name, mask in designs.items():
        mask = (mask / mask.mean()).astype(np.float32)
        torch.manual_seed(seed); m = MiniAGP()
        m, best = P.fit_p(m, xt, y[tr], mask, xv, y[va], seed, ep)
        pa, fa = W.feats(m, at); pb, fb = W.feats(m, bt); pe, fe = W.feats(m, xe); ptr, ftr = W.feats(m, xt)
        kw = dict(best_epoch=best, mask_max=round(float(mask.max()), 2), frac_up=round(float((mask > 1.0001).mean()), 3))
        row('raw', name, pa, pb, pe, **kw)
        lr = LinearRegression().fit(ptr[:, None], y[tr]); aff = lambda p: lr.predict(p[:, None])
        row('affine', name, aff(pa), aff(pb), aff(pe), **kw, slope=round(float(lr.coef_[0]), 3))
        al = min((1, 10, 100, 1000), key=lambda l: np.mean((Ridge(alpha=l).fit(ftr, y[tr]).predict(W.feats(m, xv)[1]) - y[va]) ** 2))
        hd = Ridge(alpha=al).fit(ftr, y[tr]); row('head', name, hd.predict(fa), hd.predict(fb), hd.predict(fe), **kw, head_alpha=al)

if __name__ == '__main__':
    main(int(sys.argv[1]))
