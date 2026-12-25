"""The learning spectrum with an out-of-family generator.

Earlier runs in this directory put a free block of PWM filters beside leashed PWM
features, so the free block could only ever do what the feature family already
does.  That is the most confusable case and the least useful one.  Here the
generator contains structure no PWM max-pool can express, and the free block is
given channels that can express it, so the free block has a legitimate job.

Generator = sum_k beta_k * maxpool_k                      (main PWM effects)
          + gamma * maxpool_i * maxpool_j                  (motif-motif interaction)
          + delta * count_c                                (site multiplicity)
          + N(0, sigma^2)
The interacting pair and the multiplicity motif are all *supplied* motifs, so a
features-first learner has the right parts but the wrong function of them.

Free-block channels, from m free filters:
  max-pool score, soft site count, and pairwise products of the first n_prod filters.
The filters are revised by Gauss-Newton through the max-pool channels only; the
count and product channels are recomputed from the current filters each step but
do not contribute to the filter gradient.  This is a documented partial-gradient
approximation, not an exact Gauss-Newton step for those channels.

Arms (the three points of the spectrum, plus the two projections):
  leashed_only  supplied features alone, no free block        (features-first)
  none          leashed + free, free channels entered raw     (intermediate)
  phi           leashed + free, free residualised on [1, Phi]
  phi_tan       leashed + free, free residualised on [1, Phi, dPhi/dtheta]
  free_only     free block alone, no supplied features        (end-to-end-like)

Run:  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python spectrum_test.py
Writes spectrum_summary.csv and spectrum_motifs.csv.
"""
import time, numpy as np, pandas as pd
import projection_test as pt

A, W = pt.A, pt.W


# ------------------------------------------------------------------ generator
def soft_count(win, M, thr, tau=1.0):
    """sum over positions of sigmoid((score - thr)/tau), per filter"""
    n, P, Dp = win.shape
    z = (win.reshape(n * P, Dp) @ M.T).reshape(n, P, -1)
    sig = 1.0 / (1.0 + np.exp(-(z - thr[None, None, :]) / tau))
    return sig.sum(1)


def build_oof(seed, n_tr=8000, n_te=8000, n_ex=5000, L=100, K_true=16, n_supplied=12,
              sigma=1.0, pert=0.8, pair=(0, 3), mult=1, gamma=0.15, delta=0.80):
    """as projection_test.build, plus an interaction and a multiplicity term"""
    rng = np.random.default_rng(seed)
    pfms = [pt.make_pfm(rng) for _ in range(K_true)]
    fracs = 0.30 * (np.arange(1, K_true + 1) ** -1.15)
    betas = 1.0 * (np.arange(1, K_true + 1) ** -0.55) * rng.choice([-1, 1], K_true)
    Mtrue = np.stack([pt.logodds(p) for p in pfms]).reshape(K_true, -1)
    # multiplicity threshold: a high quantile of the motif's own window scores
    S0 = pt.make_seqs(rng, 3000, L, pfms, fracs)
    w0, _ = pt.windows_of(S0)
    z0 = (w0.reshape(-1, W * A) @ Mtrue[mult]).reshape(3000, -1)
    thr_mult = float(np.quantile(z0, 0.98))
    out = {}
    for name, n in (('tr', n_tr), ('te', n_te), ('ex', n_ex)):
        S = pt.make_seqs(rng, n, L, pfms, fracs)
        win, flat = pt.windows_of(S)
        s, _ = pt.scores_and_argmax(win, Mtrue)
        cnt = soft_count(win, Mtrue[mult:mult + 1], np.array([thr_mult]))[:, 0]
        f = s @ betas + gamma * s[:, pair[0]] * s[:, pair[1]] + delta * cnt
        out[name] = dict(S=S, win=win, flat=flat, strue=s, cnt=cnt, f=f,
                         y=f + rng.normal(0, sigma, n))
    Mleash = Mtrue[:n_supplied] + pert * rng.normal(size=(n_supplied, W * A))
    out.update(pfms=pfms, fracs=fracs, betas=betas, Mtrue=Mtrue,
               Mleash=Mleash.astype(np.float32), n_supplied=n_supplied, K_true=K_true,
               L=L, sigma=sigma, seed=seed, pair=pair, mult=mult, gamma=gamma,
               delta=delta, thr_mult=thr_mult)
    return out


# ------------------------------------------------------------------ free block
def free_channels(win, MF, thr, n_prod=6):
    """(columns, max-pool scores, argmax positions) for the free block"""
    G, pos = pt.scores_and_argmax(win, MF)
    C = soft_count(win, MF, thr)
    prods = [G[:, i] * G[:, j] for i in range(n_prod) for j in range(i + 1, n_prod)]
    cols = np.hstack([G.astype(float), C, np.stack(prods, 1)]) if prods else \
        np.hstack([G.astype(float), C])
    return cols, G, pos


def free_thresholds(win, MF, q=0.995):
    n, P, Dp = win.shape
    z = (win.reshape(n * P, Dp) @ MF.T).reshape(n, P, -1)
    return np.quantile(z, q, axis=(0, 1))


# ------------------------------------------------------------------ learner
def run_arm(D, arm, iters=60, m_free=12, n_prod=6, T0=15, eta=0.5, lam_gn=1.0,
            lam_grid=(1e-3, 1e-2, 1e-1, 1.0, 10.0), shuffle_y=False):
    rng = np.random.default_rng(2000 + D['seed'])
    tr, ex = D['tr'], D['ex']
    ytr = tr['y'].copy()
    if shuffle_y:
        rng.shuffle(ytr)
    vi = np.zeros(len(ytr), bool)
    vi[rng.permutation(len(ytr))[:2000]] = True
    use_leash = arm != 'free_only'
    use_free = arm != 'leashed_only'
    setting = arm if arm in ('phi', 'phi_tan') else 'none'
    ML = D['Mleash'].copy()
    nrmL = np.linalg.norm(ML, axis=1, keepdims=True)
    MF = (0.3 * rng.normal(size=(m_free, W * A))).astype(np.float32)
    nrmF = np.full((m_free, 1), float(nrmL.mean()))
    MF *= nrmF / np.linalg.norm(MF, axis=1, keepdims=True)
    lam_sel = None
    a = np.zeros(ML.shape[0])
    b = None
    C = None
    for t in range(iters):
        free_on = use_free and (t >= T0 or not use_leash)
        one_t = np.ones((len(ytr), 1))
        one_e = np.ones((ex['y'].shape[0], 1))
        blocks_t = [one_t]
        if use_leash:
            PhiT, pL = pt.scores_and_argmax(tr['win'], ML)
            JLT = pt.tangents(tr['win'], pL)
            PhiE, pLe = pt.scores_and_argmax(ex['win'], ML)
            JLE = pt.tangents(ex['win'], pLe)
            blocks_t.append(PhiT)
        if free_on:
            thr = free_thresholds(ex['win'], MF)
            FT, GT, pF = free_channels(tr['win'], MF, thr, n_prod)
            FE, GE, pFe = free_channels(ex['win'], MF, thr, n_prod)
            JFT = pt.tangents(tr['win'], pF)
            JFE = pt.tangents(ex['win'], pFe)
            if setting == 'none' or not use_leash:
                BT = FT
                C = None
                proj = None
            else:
                Dtr = np.hstack([one_t, PhiT])
                Dex = np.hstack([one_e, PhiE])
                if setting == 'phi_tan':
                    Dtr = np.hstack([Dtr, JLT])
                    Dex = np.hstack([Dex, JLE])
                C = pt.proj_coef(Dex, FE)
                BT = FT - Dtr @ C
                M = Dex.T @ Dex
                M[np.diag_indices_from(M)] += 1e-3 * np.trace(M) / M.shape[0]
                Pm = np.linalg.solve(M, Dex.T)
                proj = (Dtr, Pm)
            blocks_t.append(BT)
        Xd = np.hstack(blocks_t)
        if lam_sel is None or t % 10 == 0:
            best = (np.inf, lam_grid[0])
            for lam in lam_grid:
                w = pt.ridge_fit(Xd[~vi], ytr[~vi], lam)
                v = float(np.mean((Xd[vi] @ w - ytr[vi]) ** 2))
                if v < best[0]:
                    best = (v, lam)
            lam_sel = best[1]
        w = pt.ridge_fit(Xd, ytr, lam_sel)
        k0 = 1
        if use_leash:
            a = w[k0:k0 + PhiT.shape[1]]
            k0 += PhiT.shape[1]
        b = w[k0:] if free_on else None
        r = ytr - Xd @ w
        if use_leash:
            ML = ML + (eta * pt.gn_step(JLT, a, r, lam_gn)).astype(np.float32)
            ML *= (nrmL / np.linalg.norm(ML, axis=1, keepdims=True)).astype(np.float32)
        if free_on and np.abs(b).max() > 1e-12:
            b_max = b[:m_free]                      # max-pool channels only
            if proj is None:
                JF_eff = JFT
            else:
                Dtr_, Pm = proj
                JF_eff = JFT - Dtr_ @ (Pm @ JFE)
            if np.abs(b_max).max() > 1e-12:
                MF = MF + (eta * pt.gn_step(JF_eff, b_max, r, lam_gn)).astype(np.float32)
                MF *= (nrmF / np.linalg.norm(MF, axis=1, keepdims=True)).astype(np.float32)
    return dict(ML=ML, MF=MF, w=w, lam=lam_sel, arm=arm, setting=setting, C=C,
                use_leash=use_leash, free_on=use_free, m_free=m_free, n_prod=n_prod,
                thr=free_thresholds(ex['win'], MF))


def parts(D, fit, win):
    """leashed and free contributions on the given windows"""
    one = np.ones((win.shape[0], 1))
    k0 = 1
    pl = np.full(win.shape[0], fit['w'][0])
    if fit['use_leash']:
        Phi, pL = pt.scores_and_argmax(win, fit['ML'])
        JL = pt.tangents(win, pL)
        nk = Phi.shape[1]
        pl = pl + Phi @ fit['w'][k0:k0 + nk]
        k0 += nk
    pf = np.zeros(win.shape[0])
    if fit['free_on'] and len(fit['w']) > k0:
        F, _, _ = free_channels(win, fit['MF'], fit['thr'], fit['n_prod'])
        if fit['C'] is None:
            B = F
        else:
            Dm = np.hstack([one, Phi]) if fit['setting'] == 'phi' else np.hstack([one, Phi, JL])
            B = F - Dm @ fit['C']
        pf = B @ fit['w'][k0:]
    return pl, pf


def evaluate(D, fit, n_int=600):
    pl, pf = parts(D, fit, D['te']['win'])
    mse = float(np.mean((D['te']['y'] - pl - pf) ** 2))
    rows = []
    for k in range(D['K_true']):
        (win_w, f_w), (win_o, f_o) = pt.make_intervention(D, k, n_int)
        plw, pfw = parts(D, fit, win_w)
        plo, pfo = parts(D, fit, win_o)
        dt = float(np.mean(f_w - f_o))
        dl = float(np.mean(plw - plo))
        df_ = float(np.mean(pfw - pfo))
        ratio = (dl + df_) / dt if dt != 0 else np.nan
        rows.append(dict(motif=k, supplied=int(k < D['n_supplied']),
                         frac=float(D['fracs'][k]), beta=float(D['betas'][k]),
                         in_pair=int(k in D['pair']), is_mult=int(k == D['mult']),
                         d_true=dt, d_leash=dl, d_free=df_, ratio=ratio,
                         recovered=int(0.5 <= ratio <= 1.5),
                         leash_share=abs(dl) / (abs(dl) + abs(df_) + 1e-12)))
    return mse, rows


def main(arms=('leashed_only', 'none', 'phi', 'phi_tan', 'free_only'),
         seeds=(0, 1, 2, 3, 4), iters=60, nulls=True):
    res, rows_all = [], []
    t0 = time.time()
    for sd in seeds:
        D = build_oof(sd)
        for arm in arms:
            for sh in ((False, True) if nulls else (False,)):
                fit = run_arm(D, arm, iters=iters, shuffle_y=sh)
                mse, rows = evaluate(D, fit)
                s = [r for r in rows if r['supplied']]
                w_ = [r for r in rows if not r['supplied']]
                rare = sorted(rows, key=lambda r: r['frac'])[:6]
                res.append(dict(seed=sd, arm=arm, shuffled=int(sh), test_mse=mse,
                                excess=mse - D['sigma'] ** 2,
                                rec_supplied=sum(r['recovered'] for r in s),
                                rec_withheld=sum(r['recovered'] for r in w_),
                                rec_rare=sum(r['recovered'] for r in rare),
                                rec_pair=sum(r['recovered'] for r in rows if r['in_pair']),
                                rec_mult=sum(r['recovered'] for r in rows if r['is_mult']),
                                leash_share_supplied=float(np.mean([r['leash_share'] for r in s])),
                                lam=fit['lam']))
                for r in rows:
                    rows_all.append(dict(r, seed=sd, arm=arm, shuffled=int(sh)))
        print(f"  seed {sd} {time.time() - t0:.0f}s", flush=True)
    SP = pd.DataFrame(res)
    SP.to_csv('spectrum_summary.csv', index=False)
    pd.DataFrame(rows_all).to_csv('spectrum_motifs.csv', index=False)
    cols = ['excess', 'rec_supplied', 'rec_withheld', 'rec_rare', 'rec_pair', 'rec_mult',
            'leash_share_supplied']
    print(SP[SP.shuffled == 0].groupby('arm')[cols].mean().round(3).to_string())
    if nulls:
        print('\nNULL (y shuffled):')
        print(SP[SP.shuffled == 1].groupby('arm')[['excess', 'rec_supplied']].mean().round(3).to_string())
    return SP


if __name__ == '__main__':
    main()
