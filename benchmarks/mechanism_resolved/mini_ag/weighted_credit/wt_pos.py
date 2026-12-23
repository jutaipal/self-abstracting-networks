"""Position-level overweighting: only the paths leading from the feature's location are upweighted.

The loss is the ordinary unweighted MSE. Instead, the GRADIENT flowing back through selected activation
tensors is multiplied by a per-position mask that is >1 only at the input positions where a planted motif
(ORACLE: true identities, all 48) sits, so a read's other positions and its other motifs get weight 1.
Forward pass is unchanged (identity). Two scopes:
  stem : mask applied to the stem conv output only (changes updates of the stem filters, nothing deeper)
  res80: mask applied to stem, enc-block and dec-block outputs (all 80-position tensors)
Masks: weight f_j^-0.5 (normalised to min 1) at the 7 positions of each motif occurrence; 'rare10x5' = 5 at the
10 rarest active motifs only; control = same masks rolled by a random offset per read (right mass, wrong place).
Mask mean is normalised to 1 so overall gradient scale matches the baseline. Eval/early stopping unchanged.
"""
import sys, copy, math, csv
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np, torch
from sklearn.linear_model import Ridge, LinearRegression
import wt as W
R, lc = W.R, W.lc
CUR = [None]

class GS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, m): ctx.m = m; return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return g * ctx.m, None

def install(m, scope):
    mods = [m.stem] + ([m.enc, m.dec] if scope == 'res80' else [])
    for mod in mods: mod.register_forward_hook(lambda mod_, i, o: o if CUR[0] is None else GS.apply(o, CUR[0]))

def build_masks(x, ids, f, kind, rng):
    n = len(x); a = R.canon(np.lib.stride_tricks.sliding_window_view(x, R.K, axis=1) @ R.POW)
    fr = np.maximum(f, 1e-4)
    if kind == 'isqrt': wj = fr ** -.5; wj = wj / wj.min()
    else:
        wj = np.ones(R.M); active = [j for j in range(R.M) if j % 6 != 5]; wj[active[-10:]] = 5.
    mask = np.ones((n, R.L), np.float32)
    for j in range(R.M):
        hit = (a == ids[j])
        if wj[j] == 1 or not hit.any(): continue
        for o in range(R.K):
            seg = mask[:, o:o + a.shape[1]]; np.maximum(seg, np.where(hit, wj[j], 1.).astype(np.float32), out=seg)
    return mask

def fit_p(m, x, y, mask, v, yv, seed, epochs):
    r = np.random.default_rng(seed); y = torch.tensor(y, dtype=torch.float32); mask = torch.tensor(mask)[:, None, :]
    opt = torch.optim.AdamW(m.parameters(), lr=.002, weight_decay=.001); best = (1e30, None, 0)
    for e in range(epochs):
        m.train()
        for i in np.array_split(r.permutation(len(x)), math.ceil(len(x) / 128)):
            z = x[i]; mk = mask[i]
            if r.random() < .5: z = z.flip((1, 2)); mk = mk.flip((2,))
            CUR[0] = mk; opt.zero_grad(); loss = torch.nn.functional.mse_loss(m(z), y[i]); loss.backward(); opt.step()
        CUR[0] = None
        vloss = float(np.mean((R.predict(m, v) - yv) ** 2))
        if vloss < best[0]: best = (vloss, copy.deepcopy(m), e + 1)
    return best[1], best[2]

def main(seed):
    N = W.N
    ids, beta, x, X, t, y, a, b, A, B, d = lc.data(seed, N)
    va, te = slice(0, lc.NV), slice(lc.NV, lc.NV + lc.NT); tr = slice(lc.NV + lc.NT, lc.NV + lc.NT + N)
    xv, xe, xt = R.tensor(x[va]), R.tensor(x[te]), R.tensor(x[tr]); at, bt = R.tensor(a), R.tensor(b)
    f = np.asarray((X[tr][:, ids] > 0).mean(0)).ravel(); rng = np.random.default_rng(seed + 11)
    isq, r10 = build_masks(x[tr], ids, f, 'isqrt', rng), build_masks(x[tr], ids, f, 'rare10', rng)
    roll = lambda mk: np.stack([np.roll(row, int(rng.integers(0, R.L))) for row in mk])
    designs = {'none_p': ('stem', np.ones_like(isq)), 'pos_isqrt_stem': ('stem', isq), 'pos_isqrt_res80': ('res80', isq),
               'pos_rare10x5_stem': ('stem', r10), 'pos_rare10x5_res80': ('res80', r10),
               'pos_random_isqrt_res80': ('res80', roll(isq)), 'pos_random_isqrt_stem': ('stem', roll(isq))}
    suffix = ''
    if len(sys.argv) > 2: designs = {k: v for k, v in designs.items() if k in sys.argv[2].split(',')}; suffix = '_' + sys.argv[3]
    out = []
    def row(method, design, pa, pb, p, **kw):
        r_ = dict(seed=seed, design=design, method=method, **lc.metrics(ids, beta, A, B, d, pa, pb, p, t[te]), **kw)
        rr = W.effect_ratios(ids, beta, A, B, d, pa, pb); r_['bin1'] = float(np.mean([v for v in rr[:12] if v is not None]))
        out.append(r_); print(r_, flush=True)
        with open(f'wtpos_{seed}{suffix}.tsv', 'w') as fh:
            ks = list(dict.fromkeys(k for q in out for k in q)); w_ = csv.DictWriter(fh, fieldnames=ks, delimiter='\t', restval=''); w_.writeheader(); w_.writerows(out)
    ep = max(30, math.ceil(30 * 6000 / N))
    for name, (scope, mask) in designs.items():
        mask = (mask / mask.mean()).astype(np.float32)
        torch.manual_seed(seed); m = R.MiniAG(); install(m, scope)
        m, best = fit_p(m, xt, y[tr], mask, xv, y[va], seed, ep)
        pa, fa = W.feats(m, at); pb, fb = W.feats(m, bt); pe, fe = W.feats(m, xe); ptr, ftr = W.feats(m, xt)
        kw = dict(best_epoch=best, mask_max=round(float(mask.max()), 2), frac_up=round(float((mask > 1.0001).mean()), 3))
        row('raw', name, pa, pb, pe, **kw)
        lr = LinearRegression().fit(ptr[:, None], y[tr]); aff = lambda p: lr.predict(p[:, None])
        row('affine', name, aff(pa), aff(pb), aff(pe), **kw, slope=round(float(lr.coef_[0]), 3))
        al = min((1, 10, 100, 1000), key=lambda l: np.mean((Ridge(alpha=l).fit(ftr, y[tr]).predict(W.feats(m, xv)[1]) - y[va]) ** 2))
        hd = Ridge(alpha=al).fit(ftr, y[tr]); row('head', name, hd.predict(fa), hd.predict(fb), hd.predict(fe), **kw, head_alpha=al)

if __name__ == '__main__':
    main(int(sys.argv[1]))
