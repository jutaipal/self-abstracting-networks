"""Intermediate dimensionality: does residual-orthogonality stop the free block
from stealing credit from leashed (supplied) features?

Three settings for an m-filter free block added to K leashed PWM features:
  none     free-filter outputs enter the readout raw
  phi      free outputs residualised against span([1, Phi])
  phi_tan  free outputs residualised against span([1, Phi, dPhi/dtheta])

Projection coefficients are fitted on a separate unlabelled sequence set, so
orthogonality has to generalise out of sample.  The leashed readout is refitted
analytically at every step (variable projection) and the free readout is
zero-initialised for the first T0 steps, so the features take credit first.

Generator: K_true PWM motifs with long-tailed frequency and effect size; the
first n_supplied are given to the learner as *perturbed* copies (so feature
revision matters), the remainder are withheld and are the free block's
legitimate target.  Collapse = the free block carrying the intervention effect
of a *supplied* motif.

Run:  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python projection_test.py
Writes projection_summary.csv and projection_motifs.csv in the working dir.
"""
import numpy as np, pandas as pd, time
from numpy.lib.stride_tricks import as_strided

A, W = 4, 8

# ---------------------------------------------------------------- sequences
def make_pfm(rng, conc=0.3):
    return rng.dirichlet(np.ones(A) * conc, size=W)

def logodds(pfm):
    return (np.log(np.clip(pfm, 1e-3, None)) - np.log(0.25)).astype(np.float32)

def sample_letters(rng, pfm, k):
    cdf = pfm.cumsum(1)
    u = rng.random((k, W))
    return (u[:, :, None] > cdf[None, :, :]).sum(2).clip(0, A - 1)

def make_seqs(rng, n, L, pfms, fracs):
    S = rng.integers(0, A, size=(n, L))
    for k, (pfm, f) in enumerate(zip(pfms, fracs)):
        sel = np.flatnonzero(rng.random(n) < f)
        if sel.size == 0:
            continue
        pos = rng.integers(0, L - W + 1, size=sel.size)
        lets = sample_letters(rng, pfm, sel.size)
        for j in range(W):
            S[sel, pos + j] = lets[:, j]
    return S

def windows_of(S):
    """zero-copy (n, P, W*A) float32 view of the one-hot windows of S"""
    n, L = S.shape
    oh = np.zeros((n, L, A), np.float32)
    np.put_along_axis(oh, S[:, :, None], 1.0, axis=2)
    flat = np.ascontiguousarray(oh.reshape(n, L * A))
    P = L - W + 1
    it = flat.itemsize
    return as_strided(flat, (n, P, W * A), (flat.strides[0], A * it, it)), flat

def scores_and_argmax(win, M):
    n, P, Dp = win.shape
    z = (win.reshape(n * P, Dp) @ M.T).reshape(n, P, -1)
    pos = z.argmax(1)
    return np.take_along_axis(z, pos[:, None, :], 1)[:, 0, :], pos

def tangents(win, pos):
    """max-pool subgradient: the argmax window of each filter, per sequence"""
    n = win.shape[0]
    return win[np.arange(n)[:, None], pos].reshape(n, -1)

# ---------------------------------------------------------------- generator
def build(seed, n_tr=8000, n_te=8000, n_ex=5000, L=100, K_true=16, n_supplied=12,
          sigma=1.0, pert=0.35):
    rng = np.random.default_rng(seed)
    pfms = [make_pfm(rng) for _ in range(K_true)]
    fracs = 0.30 * (np.arange(1, K_true + 1) ** -1.15)
    betas = 1.0 * (np.arange(1, K_true + 1) ** -0.55) * rng.choice([-1, 1], K_true)
    Mtrue = np.stack([logodds(p) for p in pfms]).reshape(K_true, -1)
    out = {}
    for name, n in (('tr', n_tr), ('te', n_te), ('ex', n_ex)):
        S = make_seqs(rng, n, L, pfms, fracs)
        win, flat = windows_of(S)
        s, _ = scores_and_argmax(win, Mtrue)
        f = s @ betas
        out[name] = dict(S=S, win=win, flat=flat, strue=s, f=f,
                         y=f + rng.normal(0, sigma, n))
    Mleash = Mtrue[:n_supplied] + pert * rng.normal(size=(n_supplied, W * A))
    out.update(pfms=pfms, fracs=fracs, betas=betas, Mtrue=Mtrue,
               Mleash=Mleash.astype(np.float32), n_supplied=n_supplied,
               K_true=K_true, L=L, sigma=sigma, seed=seed)
    return out

# ---------------------------------------------------------------- learner
def ridge_fit(Xd, y, lam):
    G = Xd.T @ Xd
    G[np.diag_indices_from(G)] += lam
    return np.linalg.solve(G, Xd.T @ y)

def proj_coef(D_ex, G_ex, lam=1e-3):
    M = D_ex.T @ D_ex
    M[np.diag_indices_from(M)] += lam * np.trace(M) / M.shape[0]
    return np.linalg.solve(M, D_ex.T @ G_ex)

def gn_step(Jblocks, coefs, r, lam_gn):
    """one damped Gauss-Newton step for the filter parameters"""
    n, FD = Jblocks.shape
    F = coefs.size
    Dp = FD // F
    Xd = Jblocks * np.repeat(coefs, Dp)[None, :]
    sc = np.sqrt((Xd * Xd).sum(0)) + 1e-9
    return (ridge_fit(Xd / sc, r, lam_gn) / sc).reshape(F, Dp)

def run_setting(D, setting, iters=60, m_free=12, T0=15, eta=0.5, lam_gn=1.0,
                lam_grid=(1e-3, 1e-2, 1e-1, 1.0, 10.0), seed_off=0, shuffle_y=False):
    rng = np.random.default_rng(1000 + D['seed'] + seed_off)
    tr, ex = D['tr'], D['ex']
    ytr = tr['y'].copy()
    if shuffle_y:
        rng.shuffle(ytr)
    vi = np.zeros(len(ytr), bool)
    vi[rng.permutation(len(ytr))[:2000]] = True
    ML = D['Mleash'].copy()
    nrmL = np.linalg.norm(ML, axis=1, keepdims=True)
    MF = (0.3 * rng.normal(size=(m_free, W * A))).astype(np.float32)
    nrmF = np.full((m_free, 1), float(nrmL.mean()))
    MF *= nrmF / np.linalg.norm(MF, axis=1, keepdims=True)
    a = np.zeros(ML.shape[0]); b = np.zeros(m_free); lam_sel = None
    for t in range(iters):
        use_free = t >= T0
        PhiT, pL = scores_and_argmax(tr['win'], ML); JLT = tangents(tr['win'], pL)
        PhiE, pLe = scores_and_argmax(ex['win'], ML); JLE = tangents(ex['win'], pLe)
        GT, pF = scores_and_argmax(tr['win'], MF); JFT = tangents(tr['win'], pF)
        GE, pFe = scores_and_argmax(ex['win'], MF); JFE = tangents(ex['win'], pFe)
        one_t = np.ones((len(ytr), 1)); one_e = np.ones((PhiE.shape[0], 1))
        if setting == 'none':
            BT = GT.astype(float); C = None
            dB = lambda JF_t, JF_e: JF_t
        else:
            Dtr = np.hstack([one_t, PhiT]); Dex = np.hstack([one_e, PhiE])
            if setting == 'phi_tan':
                Dtr = np.hstack([Dtr, JLT]); Dex = np.hstack([Dex, JLE])
            C = proj_coef(Dex, GE.astype(float))
            BT = GT - Dtr @ C
            def dB(JF_t, JF_e, Dtr_=Dtr, Dex_=Dex):
                M = Dex_.T @ Dex_
                M[np.diag_indices_from(M)] += 1e-3 * np.trace(M) / M.shape[0]
                return JF_t - Dtr_ @ np.linalg.solve(M, Dex_.T @ JF_e)
        Xd = np.hstack([one_t, PhiT] + ([BT] if use_free else []))
        if lam_sel is None or t % 10 == 0:
            best = (np.inf, lam_grid[0])
            for lam in lam_grid:
                w = ridge_fit(Xd[~vi], ytr[~vi], lam)
                v = float(np.mean((Xd[vi] @ w - ytr[vi]) ** 2))
                if v < best[0]:
                    best = (v, lam)
            lam_sel = best[1]
        w = ridge_fit(Xd, ytr, lam_sel)
        a = w[1:1 + PhiT.shape[1]]
        b = w[1 + PhiT.shape[1]:] if use_free else np.zeros(m_free)
        r = ytr - Xd @ w
        ML = ML + (eta * gn_step(JLT, a, r, lam_gn)).astype(np.float32)
        ML *= (nrmL / np.linalg.norm(ML, axis=1, keepdims=True)).astype(np.float32)
        if use_free and np.abs(b).max() > 1e-12:
            MF = MF + (eta * gn_step(dB(JFT, JFE), b, r, lam_gn)).astype(np.float32)
            MF *= (nrmF / np.linalg.norm(MF, axis=1, keepdims=True)).astype(np.float32)
    return dict(ML=ML, MF=MF, a=a, b=b, w=w, lam=lam_sel, setting=setting, C=C)

def predict_parts(D, fit, key, win=None):
    win = D[key]['win'] if win is None else win
    Phi, pL = scores_and_argmax(win, fit['ML']); JL = tangents(win, pL)
    G, _ = scores_and_argmax(win, fit['MF'])
    one = np.ones((Phi.shape[0], 1))
    if fit['C'] is None:
        B = G.astype(float)
    else:
        Dm = np.hstack([one, Phi]) if fit['setting'] == 'phi' else np.hstack([one, Phi, JL])
        B = G - Dm @ fit['C']
    return fit['w'][0] + Phi @ fit['a'], B @ fit['b']

# ---------------------------------------------------------------- evaluation
def make_intervention(D, k, n_int=600, seed=7):
    """matched pairs: background + motif k vs background + position-shuffled motif k"""
    rng = np.random.default_rng(10_000 + 97 * k + seed + D['seed'])
    L = D['L']
    S = rng.integers(0, A, size=(n_int, L))
    pos = rng.integers(0, L - W + 1, size=n_int)
    Sw, So = S.copy(), S.copy()
    lw = sample_letters(rng, D['pfms'][k], n_int)
    lo = sample_letters(rng, D['pfms'][k][rng.permutation(W)], n_int)
    for j in range(W):
        Sw[np.arange(n_int), pos + j] = lw[:, j]
        So[np.arange(n_int), pos + j] = lo[:, j]
    out = []
    for Sx in (Sw, So):
        win, _ = windows_of(Sx)
        s, _ = scores_and_argmax(win, D['Mtrue'])
        out.append((win, s @ D['betas']))
    return out

def evaluate(D, fit, n_int=600):
    pl, pf = predict_parts(D, fit, 'te')
    mse = float(np.mean((D['te']['y'] - pl - pf) ** 2))
    rows = []
    for k in range(D['K_true']):
        (win_w, f_w), (win_o, f_o) = make_intervention(D, k, n_int)
        plw, pfw = predict_parts(D, fit, 'te', win=win_w)
        plo, pfo = predict_parts(D, fit, 'te', win=win_o)
        dt = float(np.mean(f_w - f_o))
        dl = float(np.mean(plw - plo)); df_ = float(np.mean(pfw - pfo))
        ratio = (dl + df_) / dt if dt != 0 else np.nan
        rows.append(dict(motif=k, supplied=int(k < D['n_supplied']),
                         frac=float(D['fracs'][k]), beta=float(D['betas'][k]),
                         d_true=dt, d_leash=dl, d_free=df_, ratio=ratio,
                         recovered=int(0.5 <= ratio <= 1.5),
                         leash_share=abs(dl) / (abs(dl) + abs(df_) + 1e-12)))
    return mse, rows

def dfs(D, fit):
    """effective degrees of freedom of each block at the selected ridge"""
    Phi, pL = scores_and_argmax(D['tr']['win'], fit['ML']); JL = tangents(D['tr']['win'], pL)
    G, _ = scores_and_argmax(D['tr']['win'], fit['MF'])
    one = np.ones((Phi.shape[0], 1))
    if fit['C'] is None:
        B = G.astype(float)
    else:
        Dm = np.hstack([one, Phi]) if fit['setting'] == 'phi' else np.hstack([one, Phi, JL])
        B = G - Dm @ fit['C']
    Xd = np.hstack([one, Phi, B]); kL = Phi.shape[1]
    M = Xd.T @ Xd
    M[np.diag_indices_from(M)] += fit['lam']
    H = np.linalg.solve(M, Xd.T)
    return (float(np.einsum('ij,ji->', Xd, H)),
            float(np.einsum('ij,ji->', Xd[:, 1:1 + kL], H[1:1 + kL])),
            float(np.einsum('ij,ji->', Xd[:, 1 + kL:], H[1 + kL:])))

# ---------------------------------------------------------------- driver
def main(settings=('none', 'phi', 'phi_tan'), seeds=(0, 1, 2, 3, 4), iters=60,
         T0=15, out_prefix=''):
    res, allrows = [], []
    t0 = time.time()
    for sd in seeds:
        D = build(sd)
        for st in settings:
            for sh in (False, True):
                fit = run_setting(D, st, iters=iters, T0=T0, shuffle_y=sh)
                mse, rows = evaluate(D, fit)
                d_all, d_L, d_F = dfs(D, fit)
                s_rows = [r for r in rows if r['supplied']]
                w_rows = [r for r in rows if not r['supplied']]
                rare = sorted(rows, key=lambda r: r['frac'])[:6]
                res.append(dict(seed=sd, setting=st, shuffled=int(sh), test_mse=mse,
                                excess=mse - D['sigma'] ** 2,
                                rec_supplied=sum(r['recovered'] for r in s_rows),
                                rec_withheld=sum(r['recovered'] for r in w_rows),
                                rec_rare=sum(r['recovered'] for r in rare),
                                leash_share_supplied=float(np.mean([r['leash_share'] for r in s_rows])),
                                leash_share_withheld=float(np.mean([r['leash_share'] for r in w_rows])),
                                df_all=d_all, df_leash=d_L, df_free=d_F, lam=fit['lam']))
                for r in rows:
                    allrows.append(dict(r, seed=sd, setting=st, shuffled=int(sh)))
        print(f"seed {sd} done {time.time() - t0:.0f}s", flush=True)
    R = pd.DataFrame(res)
    R.to_csv(f'{out_prefix}projection_summary.csv', index=False)
    pd.DataFrame(allrows).to_csv(f'{out_prefix}projection_motifs.csv', index=False)
    cols = ['excess', 'rec_supplied', 'rec_withheld', 'rec_rare',
            'leash_share_supplied', 'leash_share_withheld', 'df_leash', 'df_free']
    print(R[R.shuffled == 0].groupby('setting')[cols].mean().round(3).to_string())
    print('\nNULL (y shuffled):')
    print(R[R.shuffled == 1].groupby('setting')[['excess', 'rec_supplied',
                                                 'rec_withheld']].mean().round(3).to_string())
    return R

if __name__ == '__main__':
    main()
