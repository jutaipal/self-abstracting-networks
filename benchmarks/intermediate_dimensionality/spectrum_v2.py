"""Intermediate dimensionality, v2: full filter gradient + structured (footprint) interaction channels.

What changed relative to spectrum_test.py (which is left untouched):
  1. Count and pairwise-product channels of the free block now receive the exact filter
     gradient (max-pool argmax subgradient for products, analytic sigmoid Jacobian for
     soft counts).  arm 'free_partial' reproduces the old partial-gradient behaviour
     (max-pool channels only) so the effect of the fix is measured directly.
  2. New generator: interaction between PWM sites depends on helical phase and spacing
     (and steric overlap) -- structure a position-blind product of max-pool scores cannot
     express.  Variants: 'helical' (true rule), 'window' (wrong rule: spacing window),
     'null' (no interaction).  Interaction variance is calibrated to sd_int.
  3. New 'fp' channels: two shared-rule channels (helical synergy, steric clash) summed over
     pairs of leashed filters, using a per-motif face angle phi_hat that stands in for a
     structural footprint prior, with Gaussian error sigma_phi (0 = oracle, 'rand' =
     uninformative).  Gradient flows through the soft site occupancy only; positions are
     treated as constants (argmax subgradient) -- documented approximation.
  4. After the last step the readout is re-solved at the final filters (v1 did not).
  5. Multiplicity term and the old max-pool-product interaction are removed from this generator.
Run: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python spectrum_v2.py
"""
import sys, time
import numpy as np, pandas as pd
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import projection_test as pt

A, W = pt.A, pt.W
PERIOD = 10.5
TAU = 1.0


# ----------------------------------------------------------------- primitives
def onehot(S, dtype=np.float32):
    n, L = S.shape
    oh = np.zeros((n, L, A), dtype)
    np.put_along_axis(oh, S[:, :, None], 1.0, axis=2)
    return oh


def zscores(oh, M):
    n, L, _ = oh.shape
    P = L - W + 1
    m = M.shape[0]
    M3 = np.asarray(M, oh.dtype).reshape(m, W, A)
    z = np.zeros((n, P, m), oh.dtype)
    for j in range(W):
        z += oh[:, j:j + P, :] @ M3[:, j, :].T
    return z


def maxpool(z):
    pos = z.argmax(1)
    return np.take_along_axis(z, pos[:, None, :], 1)[:, 0, :], pos


def tangent(oh, pos):
    n, m = pos.shape
    idx = pos[:, :, None] + np.arange(W)[None, None, :]
    return oh[np.arange(n)[:, None, None], idx].reshape(n, m, W * A)


def sigm(x):
    return 1.0 / (1.0 + np.exp(-x))


def soft_count(z, thr):
    return sigm((z - thr[None, None, :]) / TAU).sum(1)


def soft_count_jac(oh, z, thr):
    n, P, m = z.shape
    sg = sigm((z - thr[None, None, :]) / TAU)
    wt = np.ascontiguousarray((sg * (1 - sg) / TAU).astype(oh.dtype).transpose(0, 2, 1))
    J = np.zeros((n, m, W, A), oh.dtype)
    for j in range(W):
        J[:, :, j, :] = wt @ oh[:, j:j + P, :]
    return J.reshape(n, m, W * A)


def quantile_thr(z, q):
    zf = z.reshape(-1, z.shape[2])
    k = int(q * zf.shape[0])
    return np.partition(zf, k, axis=0)[k]


def pairs_of(n_prod):
    return [(i, j) for i in range(n_prod) for j in range(i + 1, n_prod)]


def free_cols(z, thr, n_prod):
    G, pos = maxpool(z)
    Cn = soft_count(z, thr)
    pr = pairs_of(n_prod)
    prods = np.stack([G[:, i] * G[:, j] for i, j in pr], 1) if pr else np.zeros((len(G), 0))
    return np.hstack([G.astype(float), Cn.astype(float), prods]), G, pos


def free_jeff(T, JC, G, b, m, pr, full=True):
    Je = b[:m][None, :, None] * T
    if full:
        Je = Je + b[m:2 * m][None, :, None] * JC
        for (i, j), c in zip(pr, b[2 * m:]):
            Je[:, i, :] += c * G[:, j][:, None] * T[:, i, :]
            Je[:, j, :] += c * G[:, i][:, None] * T[:, j, :]
    return Je


def fp_channels(s, pos, thr, phi, want_grad=False):
    """shared-rule interaction channels over pairs of filters (n,K scores, positions)"""
    K = s.shape[1]
    o = sigm((s - thr[None, :]) / TAU)
    d = pos[:, None, :] - pos[:, :, None]                       # p_j - p_i
    H = -np.cos((phi[None, None, :] - phi[None, :, None]) + 2 * np.pi * d / PERIOD)
    Cl = (np.abs(d) < W).astype(float)
    mask = 1.0 - np.eye(K)
    oo = o[:, :, None] * o[:, None, :]
    syn = 0.5 * (oo * H * mask).sum((1, 2))
    cl = 0.5 * (oo * Cl * mask).sum((1, 2))
    if not want_grad:
        return syn, cl
    dod = o * (1 - o) / TAU
    return syn, cl, (o[:, None, :] * H * mask).sum(2) * dod, (o[:, None, :] * Cl * mask).sum(2) * dod


def gn_eff(Xd, r, lam):
    sc = np.sqrt((Xd * Xd).sum(0)) + 1e-9
    return pt.ridge_fit(Xd / sc, r, lam) / sc


# ----------------------------------------------------------------- generator
def true_parts(D, oh):
    z = zscores(oh, D['Mtrue'])
    s, pos = maxpool(z)
    d = pos[:, None, :] - pos[:, :, None]
    if D['gen'] == 'window':
        H = np.exp(-((np.abs(d) - 15.0) ** 2) / 32.0)
    else:
        H = -np.cos((D['phi'][None, None, :] - D['phi'][None, :, None]) + 2 * np.pi * d / D['period'])
    o = sigm((s - D['thr_true'][None, :]) / TAU)
    mask = 1.0 - np.eye(D['K_true'])
    oo = o[:, :, None] * o[:, None, :]
    syn = 0.5 * (oo * H * mask).sum((1, 2))
    cl = 0.5 * (oo * (np.abs(d) < W) * mask).sum((1, 2))
    return s, syn, cl


def true_f(D, oh):
    s, syn, cl = true_parts(D, oh)
    return s @ D['betas'] + D['gamma'] * (syn - cl)


def build(seed, gen='helical', n_tr=8000, n_te=8000, n_ex=5000, L=100, K_true=16, n_supplied=12,
          sigma=1.0, pert=0.8, sd_int=1.0, period=PERIOD):
    if gen.startswith('helical_p'):          # true helical period differs from the learner's 10.5
        period = float(gen.split('_p')[1])
    rng = np.random.default_rng(seed)
    pfms = [pt.make_pfm(rng) for _ in range(K_true)]
    fracs = 0.30 * (np.arange(1, K_true + 1) ** -1.15)
    betas = (np.arange(1, K_true + 1) ** -0.55) * rng.choice([-1, 1], K_true)
    Mtrue = np.stack([pt.logodds(p) for p in pfms]).reshape(K_true, -1)
    phi = rng.uniform(0, 2 * np.pi, K_true)
    D = dict(gen=gen, pfms=pfms, fracs=fracs, betas=betas, Mtrue=Mtrue, phi=phi, period=period,
             K_true=K_true, n_supplied=n_supplied, L=L, sigma=sigma, seed=seed, gamma=1.0)
    bg = onehot(rng.integers(0, A, size=(3000, L)))
    D['thr_true'] = quantile_thr(zscores(bg, Mtrue), 0.99)
    for name, n in (('tr', n_tr), ('te', n_te), ('ex', n_ex)):
        S = pt.make_seqs(rng, n, L, pfms, fracs)
        D[name] = dict(S=S, oh=onehot(S))
        if name == 'tr':
            s, syn, cl = true_parts(D, D['tr']['oh'])
            sd1 = float(np.std(syn - cl))
            D['gamma'] = 0.0 if gen == 'null' else sd_int / sd1
        D[name]['f'] = true_f(D, D[name]['oh'])
        D[name]['y'] = D[name]['f'] + rng.normal(0, sigma, n)
    s_tr, syn_tr, cl_tr = true_parts(D, D['tr']['oh'])
    D['var_main'] = float(np.var(s_tr @ betas))
    D['var_int'] = float(np.var(D['gamma'] * (syn_tr - cl_tr)))
    D['Mleash'] = (Mtrue[:n_supplied] + pert * rng.normal(size=(n_supplied, W * A))).astype(np.float32)
    return D


# ----------------------------------------------------------------- arms
ARMS = {
    'leashed_only': dict(leash=1, free=0, fp=None, full=1),
    'free_partial': dict(leash=1, free=1, fp=None, full=0),
    'free_full':    dict(leash=1, free=1, fp=None, full=1),
    'fp0':          dict(leash=1, free=0, fp=0.0, full=1),
    'fp45':         dict(leash=1, free=0, fp=45.0, full=1),
    'fp90':         dict(leash=1, free=0, fp=90.0, full=1),
    'fprand':       dict(leash=1, free=0, fp='rand', full=1),
    'free_fp45':    dict(leash=1, free=1, fp=45.0, full=1),
    'free_only':    dict(leash=0, free=1, fp=None, full=1),
}


def phi_hat_for(D, sig):
    K = D['n_supplied']
    if sig == 'rand':
        return np.random.default_rng(8000 + D['seed']).uniform(0, 2 * np.pi, K)
    z = np.random.default_rng(7000 + D['seed']).normal(size=K)
    return D['phi'][:K] + np.deg2rad(sig) * z


def fit_arm(D, arm, iters=60, T0=15, m_free=12, n_prod=6, eta=0.5, lam_gn=1.0,
            lam_grid=(1e-3, 1e-2, 1e-1, 1.0, 10.0), shuffle_y=False):
    sp = ARMS[arm]
    rng = np.random.default_rng(3000 + D['seed'])
    tr, ex = D['tr'], D['ex']
    ytr = tr['y'].copy()
    if shuffle_y:
        rng.shuffle(ytr)
    n = len(ytr)
    vi = np.zeros(n, bool)
    vi[rng.permutation(n)[:2000]] = True
    ML = D['Mleash'].copy()
    nrmL = np.linalg.norm(ML, axis=1, keepdims=True)
    MF = (0.3 * rng.normal(size=(m_free, W * A))).astype(np.float32)
    nrmF = np.full((m_free, 1), float(nrmL.mean()))
    MF *= nrmF / np.linalg.norm(MF, axis=1, keepdims=True)
    pr = pairs_of(n_prod)
    phi_hat = phi_hat_for(D, sp['fp']) if sp['fp'] is not None else None
    K = ML.shape[0]
    st = dict(lam=None)
    one = np.ones((n, 1))

    def design(MLc, MFc, active, sc_fp=None, thr_fp=None, thr_f=None, want=False):
        """training design matrix [1, Phi, FP, free] and what the updates need"""
        aux = {}
        cols = [one]
        if sp['leash']:
            zL = zscores(tr['oh'], MLc)
            Phi, pL = maxpool(zL)
            aux.update(Phi=Phi, pL=pL)
            cols.append(Phi)
        if sp['fp'] is not None and active:
            if thr_fp is None:
                thr_fp = quantile_thr(zscores(ex['oh'], MLc), 0.99)
            syn, cl, dsyn, dcl = fp_channels(Phi, pL, thr_fp, phi_hat, want_grad=True)
            FP = np.stack([syn, cl], 1)
            if sc_fp is None:
                sc_fp = FP.std(0) + 1e-9
            cols.append(FP / sc_fp)
            aux.update(dsyn=dsyn, dcl=dcl, sc_fp=sc_fp, thr_fp=thr_fp)
        if sp['free'] and (active or not sp['leash']):
            if thr_f is None:
                thr_f = quantile_thr(zscores(ex['oh'], MFc), 0.995)
            zF = zscores(tr['oh'], MFc)
            FT, G, pF = free_cols(zF, thr_f, n_prod)
            cols.append(FT)
            aux.update(G=G, pF=pF, zF=zF, thr_f=thr_f)
        return np.hstack(cols), aux

    def offsets(active):
        k = 1
        o = {}
        if sp['leash']:
            o['L'] = (k, k + K); k += K
        if sp['fp'] is not None and active:
            o['FP'] = (k, k + 2); k += 2
        if sp['free'] and (active or not sp['leash']):
            o['F'] = (k, None)
        return o

    for t in range(iters):
        active = t >= T0
        Xd, aux = design(ML, MF, active)
        if st['lam'] is None or t % 10 == 0:
            best = (np.inf, lam_grid[0])
            for lam in lam_grid:
                w = pt.ridge_fit(Xd[~vi], ytr[~vi], lam)
                v = float(np.mean((Xd[vi] @ w - ytr[vi]) ** 2))
                if v < best[0]:
                    best = (v, lam)
            st['lam'] = best[1]
        w = pt.ridge_fit(Xd, ytr, st['lam'])
        r = ytr - Xd @ w
        off = offsets(active)
        if sp['leash']:
            a = w[off['L'][0]:off['L'][1]]
            TL = tangent(tr['oh'], aux['pL'])
            Je = a[None, :, None] * TL
            if 'FP' in off:
                wf = w[off['FP'][0]:off['FP'][1]] / aux['sc_fp']
                Je = Je + (wf[0] * aux['dsyn'] + wf[1] * aux['dcl'])[:, :, None] * TL
            ML = ML + (eta * gn_eff(Je.reshape(n, -1), r, lam_gn).reshape(K, -1)).astype(np.float32)
            ML *= (nrmL / np.linalg.norm(ML, axis=1, keepdims=True)).astype(np.float32)
        if 'F' in off:
            b = w[off['F'][0]:]
            if np.abs(b).max() > 1e-12:
                TF = tangent(tr['oh'], aux['pF'])
                JC = soft_count_jac(tr['oh'], aux['zF'], aux['thr_f']) if sp['full'] else None
                Je = free_jeff(TF, JC, aux['G'], b, m_free, pr, bool(sp['full']))
                MF = MF + (eta * gn_eff(Je.reshape(n, -1), r, lam_gn).reshape(m_free, -1)).astype(np.float32)
                MF *= (nrmF / np.linalg.norm(MF, axis=1, keepdims=True)).astype(np.float32)
    # re-solve the readout at the final filters (variable projection endpoint)
    active = True
    Xd, aux = design(ML, MF, active)
    w = pt.ridge_fit(Xd, ytr, st['lam'])
    return dict(arm=arm, spec=sp, ML=ML, MF=MF, w=w, lam=st['lam'], phi_hat=phi_hat, m_free=m_free,
                n_prod=n_prod, thr_fp=aux.get('thr_fp'), sc_fp=aux.get('sc_fp'), thr_f=aux.get('thr_f'),
                off=offsets(active))


def predict(fit, oh):
    sp, w, off = fit['spec'], fit['w'], fit['off']
    n = oh.shape[0]
    pl = np.full(n, w[0])
    pf = np.zeros(n)
    pi = np.zeros(n)
    if sp['leash']:
        Phi, pL = maxpool(zscores(oh, fit['ML']))
        pl = pl + Phi @ w[off['L'][0]:off['L'][1]]
    if 'FP' in off:
        syn, cl = fp_channels(Phi, pL, fit['thr_fp'], fit['phi_hat'])
        pi = (np.stack([syn, cl], 1) / fit['sc_fp']) @ w[off['FP'][0]:off['FP'][1]]
    if 'F' in off:
        FT, _, _ = free_cols(zscores(oh, fit['MF']), fit['thr_f'], fit['n_prod'])
        pf = FT @ w[off['F'][0]:]
    return pl, pf, pi


# ----------------------------------------------------------------- evaluation
def plant(rng, oh_bg_S, k_letters):
    S = oh_bg_S.copy()
    for (pos, lets) in k_letters:
        for j in range(W):
            S[np.arange(len(S)), pos + j] = lets[:, j]
    return S


def single_intervention(D, k, n_int=600):
    rng = np.random.default_rng(10_000 + 97 * k + D['seed'])
    L = D['L']
    S = rng.integers(0, A, size=(n_int, L))
    pos = rng.integers(0, L - W + 1, size=n_int)
    lw = pt.sample_letters(rng, D['pfms'][k], n_int)
    lo = pt.sample_letters(rng, D['pfms'][k][rng.permutation(W)], n_int)
    return plant(rng, S, [(pos, lw)]), plant(rng, S, [(pos, lo)])


def best_spacings(D, i, j):
    ds = np.arange(12, 41)
    if D['gen'] == 'window':
        h = np.exp(-((ds - 15.0) ** 2) / 32.0)
    else:
        h = -np.cos(D['phi'][j] - D['phi'][i] + 2 * np.pi * ds / D['period'])
    return int(ds[h.argmax()]), int(ds[h.argmin()])


def pair_intervention(D, i, j, n_int=300):
    rng = np.random.default_rng(20_000 + 131 * i + 7 * j + D['seed'])
    L = D['L']
    d_hi, d_lo = best_spacings(D, i, j)
    S = rng.integers(0, A, size=(n_int, L))
    p_i = rng.integers(0, L - W + 1 - 40, size=n_int)
    li = pt.sample_letters(rng, D['pfms'][i], n_int)
    lj = pt.sample_letters(rng, D['pfms'][j], n_int)
    Shi = plant(rng, S, [(p_i, li), (p_i + d_hi, lj)])
    Slo = plant(rng, S, [(p_i, li), (p_i + d_lo, lj)])
    return Shi, Slo


def evaluate(D, fit, n_pair_motifs=6):
    te = D['te']
    pl, pf, pi = predict(fit, te['oh'])
    mse = float(np.mean((te['y'] - pl - pf - pi) ** 2))
    rows = []
    for k in range(D['K_true']):
        Sw, So = single_intervention(D, k)
        ohw, oho = onehot(Sw), onehot(So)
        dt = float(np.mean(true_f(D, ohw) - true_f(D, oho)))
        pw, po = predict(fit, ohw), predict(fit, oho)
        dl, df_, di = [float(np.mean(a - b)) for a, b in zip(pw, po)]
        ratio = (dl + df_ + di) / dt if dt != 0 else np.nan
        rows.append(dict(motif=k, supplied=int(k < D['n_supplied']), frac=float(D['fracs'][k]),
                         d_true=dt, d_leash=dl, d_free=df_, d_fp=di, ratio=ratio,
                         recovered=int(0.5 <= ratio <= 1.5),
                         leash_share=abs(dl) / (abs(dl) + abs(df_) + abs(di) + 1e-12)))
    prow = []
    for i in range(n_pair_motifs):
        for j in range(i + 1, n_pair_motifs):
            Shi, Slo = pair_intervention(D, i, j)
            ohh, ohl = onehot(Shi), onehot(Slo)
            dt = float(np.mean(true_f(D, ohh) - true_f(D, ohl)))
            ph, plo = predict(fit, ohh), predict(fit, ohl)
            dl, df_, di = [float(np.mean(a - b)) for a, b in zip(ph, plo)]
            prow.append(dict(i=i, j=j, d_true=dt, d_leash=dl, d_free=df_, d_fp=di,
                             d_pred=dl + df_ + di))
    return mse, rows, prow


def summarize(D, fit, mse, rows, prow, seed, gen, arm, sh):
    s = [r for r in rows if r['supplied']]
    wd = [r for r in rows if not r['supplied']]
    rare = sorted(rows, key=lambda r: r['frac'])[:6]
    dt = np.array([p['d_true'] for p in prow])
    dp = np.array([p['d_pred'] for p in prow])
    base = dict(seed=seed, gen=gen, arm=arm, shuffled=int(sh), test_mse=mse,
                excess=mse - D['sigma'] ** 2, lam=fit['lam'],
                rec_supplied=sum(r['recovered'] for r in s), rec_withheld=sum(r['recovered'] for r in wd),
                rec_rare=sum(r['recovered'] for r in rare),
                leash_share_supplied=float(np.mean([r['leash_share'] for r in s])),
                pair_true_sum=float(dt.sum()), pair_pred_sum=float(dp.sum()),
                pair_captured=float(dp.sum() / dt.sum()) if abs(dt.sum()) > 1e-9 else np.nan,
                pair_pred_abs_mean=float(np.abs(dp).mean()),
                pair_fp_share=float(np.sum([p['d_fp'] for p in prow]) / (dp.sum() + 1e-12)),
                pair_free_share=float(np.sum([p['d_free'] for p in prow]) / (dp.sum() + 1e-12)),
                var_main=D['var_main'], var_int=D['var_int'])
    if abs(dt.sum()) > 1e-9:
        rat = dp / np.where(dt == 0, np.nan, dt)
        base['pair_rec'] = int(np.sum((rat >= 0.5) & (rat <= 1.5)))
    else:
        base['pair_rec'] = np.nan
    return base


# ----------------------------------------------------------------- driver (resumable)
def run_grid(plan, seeds, iters=60, prefix='v2_'):
    """plan = [(gen, arms, with_nulls), ...]; appends to <prefix>summary/motifs/pairs.csv"""
    import os
    sf, mf, pf_ = prefix + 'summary.csv', prefix + 'motifs.csv', prefix + 'pairs.csv'
    done = set()
    if os.path.exists(sf):
        d = pd.read_csv(sf)
        done = set(zip(d.seed, d.gen, d.arm, d.shuffled))
    t0 = time.time()
    for seed in seeds:
        for gen, arms, nulls in plan:
            D = None
            for arm in arms:
                for sh in ((False, True) if nulls else (False,)):
                    if (seed, gen, arm, int(sh)) in done:
                        continue
                    if D is None:
                        D = build(seed, gen)
                    fit = fit_arm(D, arm, iters=iters, shuffle_y=sh)
                    mse, rows, prow = evaluate(D, fit)
                    rec = summarize(D, fit, mse, rows, prow, seed, gen, arm, sh)
                    key = dict(seed=seed, gen=gen, arm=arm, shuffled=int(sh))
                    for fn, data in ((sf, [rec]), (mf, [dict(r, **key) for r in rows]),
                                     (pf_, [dict(p, **key) for p in prow])):
                        pd.DataFrame(data).to_csv(fn, mode='a', header=not os.path.exists(fn), index=False)
                    print(f"seed {seed} {gen} {arm} sh={int(sh)} excess={rec['excess']:.3f} "
                          f"pair_cap={rec['pair_captured']:.3f} {time.time() - t0:.0f}s", flush=True)
