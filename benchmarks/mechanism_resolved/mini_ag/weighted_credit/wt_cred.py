"""Match-gated, shuffled-control, curriculum and weight-strength tests, plus a false-epistasis diagnostic (MR001).

Base = the best design so far: oracle motif POSITIONS, depth-decaying gradient profile 'decay_steep' (cumulative
exponents 1,.5,.25,0 at stem/enc/down/attn), mask weight w_j = (f_j/f_max)^-gamma on the motif's 7 positions.
New here (everything else as wt_lay.py / wt_pos.fit_p):
  gate_match0 / gate_match10 : an occurrence is boosted only if the current stem 'matches' it: one of the two stem channels
        most selective for that motif (z-score of window max vs the channel's global distribution, recomputed every epoch)
        has its peak within +-2 positions of the motif centre and fires above mean+1sd.  10 = a random 10% of misses are
        also boosted (the 'repair' fraction); 0 = strict gate.
  gate_random10 : same number of boosted occurrences as the matched gate that epoch, chosen at random (+10% of the rest).
  shuffled_w    : the same w_j values permuted across the 48 motifs (distribution kept, assignment destroyed).
  curriculum    : epochs 0-9 boost only the 24 most frequent motifs, then all 48.
  gamma sweep   : gamma = .25 / .5 (= decay_steep) / 1.0 capped at 20, versus none (gamma 0).
  *_cap60, *_n3000 : 60-epoch cap; training size 3000 (cap scaled as in lc.py, 60 epochs).
False-epistasis diagnostic: 24 motif pairs (12 among the 24 most frequent active, 12 among the 24 rarest), 64 test
reads each; insert a, b, a+b at separate positions; model interaction f(ab)-f(a)-f(b)+f(0) minus the TRUE interaction
(from the generator's own truth function). MR001 is additive, so a nonzero residual is spurious epistasis.
"""
import sys, math, csv, json, copy
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np, torch
import wt as W, wt_pos as P, wt_lay as WL
R, lc = W.R, W.lc
STEEP = WL.PROFILES['decay_steep']

def occurrences(x, ids):
    a = R.canon(np.lib.stride_tricks.sliding_window_view(x, R.K, axis=1) @ R.POW); oi, op, oj = [], [], []
    for j in range(R.M):
        i_, p_ = np.nonzero(a == ids[j]); oi.append(i_); op.append(p_); oj.append(np.full(len(i_), j))
    return np.concatenate(oi), np.concatenate(op), np.concatenate(oj)

def mask_from(n, oi, op, w_occ):
    mask = np.ones((n, R.L), np.float32)
    for o in range(R.K): np.maximum.at(mask, (oi, op + o), w_occ.astype(np.float32))
    return mask

def match_flags(m, xt, oi, op, oj):
    m.eval()
    with torch.no_grad(): S = torch.cat([m.stem(z) for z in xt.split(512)])                    # (n, C, 80)
    Smax, peak = S.amax(2), S.argmax(2); mu, sd = Smax.mean(0), Smax.std(0) + 1e-6
    cen = torch.tensor(op + R.K // 2); ti = torch.tensor(oi)
    pos = torch.clamp(cen[:, None] + torch.arange(-2, 3), 0, R.L - 1)
    win = S[ti[:, None], :, pos].amax(1)                                                       # (occ, C)
    match = np.zeros(len(oi), bool)
    for j in range(R.M):
        sel = np.nonzero(oj == j)[0]
        if len(sel) < 3: continue
        top = torch.argsort((win[sel].mean(0) - mu) / sd, descending=True)[:2]
        for c in top.tolist():
            pk = peak[ti[sel], c]; ok = ((pk - cen[sel]).abs() <= 2) & (Smax[ti[sel], c] > mu[c] + sd[c]); match[sel] |= ok.numpy()
    return match

def fit_g(m, x, y, mask_fn, v, yv, seed, epochs):
    r = np.random.default_rng(seed); y = torch.tensor(y, dtype=torch.float32)
    opt = torch.optim.AdamW(m.parameters(), lr=.002, weight_decay=.001); best = (1e30, None, 0); info_log = []
    for e in range(epochs):
        mk, info = mask_fn(m, e); mk = torch.tensor((mk / mk.mean()).astype(np.float32))[:, None, :]; info_log.append(info); m.train()
        for i in np.array_split(r.permutation(len(x)), math.ceil(len(x) / 128)):
            z = x[i]; mb = mk[i]
            if r.random() < .5: z = z.flip((1, 2)); mb = mb.flip((2,))
            P.CUR[0] = mb; opt.zero_grad(); loss = torch.nn.functional.mse_loss(m(z), y[i]); loss.backward(); opt.step()
        P.CUR[0] = None
        vloss = float(np.mean((R.predict(m, v) - yv) ** 2))
        if vloss < best[0]: best = (vloss, copy.deepcopy(m), e + 1)
    return best[1], best[2], info_log

def interaction(m, xbase, ids, beta, pairs, rng):
    motifs = (ids[:, None] // R.POW) % 4; errs = {'rare': [], 'common': []}
    def put(seq, j, p, flip): seq[p:p + R.K] = (3 - motifs[j][::-1]) if flip else motifs[j]
    for tag, (a, b) in pairs:
        n = len(xbase); X = [xbase.copy() for _ in range(4)]               # base, +a, +b, +ab
        for i in range(n):
            pa, pb = int(rng.integers(0, 20)), int(rng.integers(40, 60)); fa, fb = rng.random() < .5, rng.random() < .5
            put(X[1][i], a, pa, fa); put(X[3][i], a, pa, fa); put(X[2][i], b, pb, fb); put(X[3][i], b, pb, fb)
        f = [R.predict(m, R.tensor(Z)) for Z in X]; t = [R.matrix(Z)[:, ids] @ beta for Z in X]
        errs[tag].append((f[3] - f[1] - f[2] + f[0]) - (t[3] - t[1] - t[2] + t[0]))
    allr = np.concatenate(sum(errs.values(), [])); rms = lambda z: float(np.sqrt(np.mean(np.concatenate(z) ** 2)))
    return dict(int_rms=float(np.sqrt(np.mean(allr ** 2))), int_rms_rare=rms(errs['rare']), int_rms_common=rms(errs['common']))

def main(seed):
    ids, beta, x, X, t, y, a, b, A, B, d = lc.data(seed, W.N)
    va, te = slice(0, lc.NV), slice(lc.NV, lc.NV + lc.NT); xv, xe = R.tensor(x[va]), R.tensor(x[te]); at, bt = R.tensor(a), R.tensor(b)
    rng = np.random.default_rng(seed + 23); act = [j for j in range(R.M) if j % 6 != 5]
    pairs = [('common', tuple(rng.choice(act[:24], 2, replace=False).tolist())) for _ in range(12)] + \
            [('rare', tuple(rng.choice(act[-24:], 2, replace=False).tolist())) for _ in range(12)]
    out = []
    DES = ['none', 'steep', 'gate_match10', 'gate_match0', 'gate_random10', 'shuffled_w', 'curriculum', 'gamma025', 'gamma1cap',
           'none_cap60', 'steep_cap60', 'none_n3000', 'steep_n3000']
    for name in DES:
        n = 3000 if name.endswith('n3000') else W.N; tr = slice(lc.NV + lc.NT, lc.NV + lc.NT + n)
        xt = R.tensor(x[tr]); f = np.asarray((X[tr][:, ids] > 0).mean(0)).ravel(); fr = np.maximum(f, 1e-4)
        w = lambda g, cap=1e9: np.minimum((fr / fr.max()) ** -g, cap)
        oi, op, oj = occurrences(x[tr], ids); wj = w(.5); rs = np.random.default_rng(seed + 29)
        ep = 60 if name.endswith(('cap60', 'n3000')) else 30
        def static(wv):
            mk = mask_from(n, oi, op, wv[oj]); return lambda m, e: (mk, {})
        if name in ('none', 'none_cap60', 'none_n3000'): fn = static(np.ones(R.M))
        elif name in ('steep', 'steep_cap60', 'steep_n3000'): fn = static(wj)
        elif name == 'gamma025': fn = static(w(.25))
        elif name == 'gamma1cap': fn = static(w(1.0, 20.))
        elif name == 'shuffled_w': fn = static(rs.permutation(wj))
        elif name == 'curriculum':
            mk_c, mk_a = mask_from(n, oi, op, np.where(np.isin(np.arange(R.M), act[:20]), wj, 1.)[oj]), mask_from(n, oi, op, wj[oj])
            fn = lambda m, e: (mk_c if e < 10 else mk_a, {})
        else:
            q = 0. if name == 'gate_match0' else .1
            def fn(m, e, name=name, q=q):
                if name == 'gate_random10':
                    M = int(match_flags(m, xt, oi, op, oj).sum()) if e else 0; G = np.zeros(len(oi), bool); G[rs.permutation(len(oi))[:M]] = True
                else: G = match_flags(m, xt, oi, op, oj) if e else np.zeros(len(oi), bool)
                G = G | (rs.random(len(oi)) < q); return mask_from(n, oi, op, np.where(G, wj[oj], 1.)), dict(gate_rate=float(G.mean()))
        torch.manual_seed(seed); m = WL.MiniAGL(); m.alpha = STEEP
        m, best, info = fit_g(m, xt, y[tr], fn, xv, y[va], seed, ep)
        pa, _ = W.feats(m, at); pb, _ = W.feats(m, bt); pe, _ = W.feats(m, xe); rr = W.effect_ratios(ids, beta, A, B, d, pa, pb)
        gr = [i.get('gate_rate') for i in info if 'gate_rate' in i]
        r_ = dict(seed=seed, design=name, n_train=n, epoch_cap=ep, best_epoch=best, **lc.metrics(ids, beta, A, B, d, pa, pb, pe, t[te]),
                  **WL.groups(rr, None), **interaction(m, x[te][:64], ids, beta, pairs, np.random.default_rng(seed + 31)),
                  gate_rate_mean=round(float(np.mean(gr)), 4) if gr else '', gate_rate_last=round(gr[best - 1], 4) if gr else '', rr=json.dumps(rr))
        out.append(r_); print({k: v for k, v in r_.items() if k != 'rr'}, flush=True)
        with open(f'wtcred_{seed}.tsv', 'w') as fh:
            ks = list(dict.fromkeys(k for q_ in out for k in q_)); w_ = csv.DictWriter(fh, fieldnames=ks, delimiter='\t', restval=''); w_.writeheader(); w_.writerows(out)

if __name__ == '__main__':
    main(int(sys.argv[1]))
