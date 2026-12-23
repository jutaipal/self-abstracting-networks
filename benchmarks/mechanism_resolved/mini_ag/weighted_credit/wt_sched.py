"""Staged schedule: gradient emphasis starts at the stem and extends to higher layers as training proceeds.

Same model, masks (oracle isqrt weights, motif positions) and metrics as wt_lay.py. Only change: fit_s, a copy of
wt_pos.fit_p that sets m.alpha at the start of each epoch from a schedule of CUMULATIVE exponents
c = (stem, enc, down, attn) via alpha_attn = c4, alpha_down = c3-c4, alpha_enc = c2-c3, alpha_stem = c1-c2.
 sched_stagger : c = (1, ramp(e;3,6), ramp(e;6,6), ramp(e;9,6))   each higher layer joins 3 epochs after the one below
 sched_allramp : c = (1, ramp(e;5,10), ramp(e;5,10), ramp(e;5,10)) all higher layers ramp together, stem-only -> flat
 sched_stagger_rolled : stagger with the mask rolled to random positions (control)
ramp(e;s,w) = clip((e-s)/w, 0, 1), e = 0-based epoch.
"""
import sys, math, csv, json, copy
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np, torch
import wt as W, wt_pos as P, wt_lay as WL
R, lc = W.R, W.lc
ramp = lambda e, s, w: float(min(1., max(0., (e - s) / w)))
SCHED = {'sched_stagger': lambda e: (1, ramp(e, 3, 6), ramp(e, 6, 6), ramp(e, 9, 6)),
         'sched_allramp': lambda e: (1, ramp(e, 5, 10), ramp(e, 5, 10), ramp(e, 5, 10)),
         'sched_stagger_rolled': lambda e: (1, ramp(e, 3, 6), ramp(e, 6, 6), ramp(e, 9, 6))}
def to_alpha(c): return (c[0] - c[1], c[1] - c[2], c[2] - c[3], c[3])

def fit_s(m, x, y, mask, v, yv, seed, epochs, sched):
    r = np.random.default_rng(seed); y = torch.tensor(y, dtype=torch.float32); mask = torch.tensor(mask)[:, None, :]
    opt = torch.optim.AdamW(m.parameters(), lr=.002, weight_decay=.001); best = (1e30, None, 0)
    for e in range(epochs):
        m.alpha = to_alpha(sched(e)); m.train()
        for i in np.array_split(r.permutation(len(x)), math.ceil(len(x) / 128)):
            z = x[i]; mk = mask[i]
            if r.random() < .5: z = z.flip((1, 2)); mk = mk.flip((2,))
            P.CUR[0] = mk; opt.zero_grad(); loss = torch.nn.functional.mse_loss(m(z), y[i]); loss.backward(); opt.step()
        P.CUR[0] = None
        vloss = float(np.mean((R.predict(m, v) - yv) ** 2))
        if vloss < best[0]: best = (vloss, copy.deepcopy(m), e + 1)
    return best[1], best[2]

def main(seed):
    N = W.N; ids, beta, x, X, t, y, a, b, A, B, d = lc.data(seed, N)
    va, te = slice(0, lc.NV), slice(lc.NV, lc.NV + lc.NT); tr = slice(lc.NV + lc.NT, lc.NV + lc.NT + N)
    xv, xe, xt = R.tensor(x[va]), R.tensor(x[te]), R.tensor(x[tr]); at, bt = R.tensor(a), R.tensor(b)
    f = np.asarray((X[tr][:, ids] > 0).mean(0)).ravel(); fr = np.maximum(f, 1e-4); w_isq = (fr / fr.max()) ** -.5
    rng = np.random.default_rng(seed + 17)      # same stream start as wt_lay so rolled masks are comparable in kind
    roll = lambda mk: np.stack([np.roll(row, int(rng.integers(0, R.L))) for row in mk])
    out = []; ep = max(30, math.ceil(30 * 6000 / N))
    for name, sched in SCHED.items():
        mask = WL.stem_mask(x[tr], ids, w_isq); mask = roll(mask) if name.endswith('rolled') else mask; mask = (mask / mask.mean()).astype(np.float32)
        torch.manual_seed(seed); m = WL.MiniAGL()
        m, best = fit_s(m, xt, y[tr], mask, xv, y[va], seed, ep, sched)
        pa, _ = W.feats(m, at); pb, _ = W.feats(m, bt); pe, _ = W.feats(m, xe)
        rr = W.effect_ratios(ids, beta, A, B, d, pa, pb)
        r_ = dict(seed=seed, design=name, profile='schedule', best_epoch=best, **lc.metrics(ids, beta, A, B, d, pa, pb, pe, t[te]), **WL.groups(rr, None), rr=json.dumps(rr))
        out.append(r_); print({k: v for k, v in r_.items() if k != 'rr'}, flush=True)
        with open(f'wtsched_{seed}.tsv', 'w') as fh:
            ks = list(dict.fromkeys(k for q in out for k in q)); w_ = csv.DictWriter(fh, fieldnames=ks, delimiter='\t', restval=''); w_.writeheader(); w_.writerows(out)

if __name__ == '__main__':
    main(int(sys.argv[1]))
