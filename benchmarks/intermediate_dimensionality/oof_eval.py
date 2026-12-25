"""Direct intervention tests for the out-of-family effects, plus a free-capacity sweep.

The spectrum test measured intervention recovery only for the *motifs that
participate* in the interaction and multiplicity terms, so those columns saturated
and the out-of-family claim rested on excess MSE alone. These two contrasts test
the out-of-family terms themselves.

Interaction, as a difference in differences on matched backgrounds:
    DiD = [f(i+, j+) - f(i+, j-)] - [f(i-, j+) - f(i-, j-)]
where "+" inserts the motif and "-" inserts a position-shuffled version of it at
the same place, so composition is matched. Main effects cancel; only the
gamma * maxpool_i * maxpool_j term survives in the truth.

Multiplicity, as one copy against two at non-overlapping positions:
    D2 = f(two copies of motif c) - f(one copy)
A PWM max-pool model predicts close to zero here, because the max is nearly
unchanged by the second site; the truth gains delta * (one extra count).

Run:  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python oof_eval.py
Writes oof_summary.csv and capacity_summary.csv.
"""
import time, numpy as np, pandas as pd
import projection_test as pt
import spectrum_test as st

A, W = pt.A, pt.W


def true_f(D, win):
    """the generator's noiseless value on the given windows"""
    s, _ = pt.scores_and_argmax(win, D['Mtrue'])
    cnt = st.soft_count(win, D['Mtrue'][D['mult']:D['mult'] + 1],
                        np.array([D['thr_mult']]))[:, 0]
    i, j = D['pair']
    return s @ D['betas'] + D['gamma'] * s[:, i] * s[:, j] + D['delta'] * cnt


def _place(rng, S, pfm, pos, shuffled):
    p = pfm[rng.permutation(W)] if shuffled else pfm
    lets = pt.sample_letters(rng, p, S.shape[0])
    for j in range(W):
        S[np.arange(S.shape[0]), pos + j] = lets[:, j]
    return S


def interaction_contrast(D, fit, n_int=800, seed=11):
    """difference-in-differences isolating the motif-motif interaction"""
    rng = np.random.default_rng(50_000 + seed + D['seed'])
    L = D['L']
    i, j = D['pair']
    base = rng.integers(0, A, size=(n_int, L))
    pos_i = rng.integers(0, L // 2 - W, size=n_int)
    pos_j = rng.integers(L // 2, L - W, size=n_int)
    out = {}
    for tag, si, sj in (('--', True, True), ('+-', False, True),
                        ('-+', True, False), ('++', False, False)):
        S = base.copy()
        S = _place(rng, S, D['pfms'][i], pos_i, si)
        S = _place(rng, S, D['pfms'][j], pos_j, sj)
        win, _ = pt.windows_of(S)
        pl, pf = st.parts(D, fit, win)
        out[tag] = (float(np.mean(true_f(D, win))), float(np.mean(pl)), float(np.mean(pf)))
    did_true = (out['++'][0] - out['+-'][0]) - (out['-+'][0] - out['--'][0])
    did_leash = (out['++'][1] - out['+-'][1]) - (out['-+'][1] - out['--'][1])
    did_free = (out['++'][2] - out['+-'][2]) - (out['-+'][2] - out['--'][2])
    return did_true, did_leash, did_free


def multiplicity_contrast(D, fit, n_int=800, seed=13):
    """effect of a second site of the multiplicity motif, holding the first fixed.

    The raw contrast is confounded: adding a second real site raises the motif's
    max-pool score as well as its count, so beta_c * delta_max partly cancels
    delta * delta_count, and for a motif with negative beta the true contrast can
    sit near zero. A ratio is then meaningless. So the true contrast is decomposed
    into its count (out-of-family) part and its max-pool part, and the statistic
    reported is the fraction of the count part that the model's contrast captures:

        captured = 1 - |pred - true| / |delta * delta_count|

    A model with no multiplicity term predicts the max-pool part only, so its
    error equals the whole count part and captured is about 0; a model that
    captures multiplicity exactly scores 1.
    """
    rng = np.random.default_rng(60_000 + seed + D['seed'])
    L = D['L']
    c = D['mult']
    base = rng.integers(0, A, size=(n_int, L))
    pos1 = rng.integers(0, L // 2 - W, size=n_int)
    pos2 = rng.integers(L // 2, L - W, size=n_int)
    vals, comp = {}, {}
    for tag, second in (('one', True), ('two', False)):
        S = base.copy()
        S = _place(rng, S, D['pfms'][c], pos1, False)
        S = _place(rng, S, D['pfms'][c], pos2, second)   # shuffled = only one real site
        win, _ = pt.windows_of(S)
        pl, pf = st.parts(D, fit, win)
        vals[tag] = (float(np.mean(true_f(D, win))), float(np.mean(pl)), float(np.mean(pf)))
        s, _ = pt.scores_and_argmax(win, D['Mtrue'])
        cnt = st.soft_count(win, D['Mtrue'][c:c + 1], np.array([D['thr_mult']]))[:, 0]
        comp[tag] = (float(np.mean(cnt)), float(np.mean(s[:, c])))
    d_true = vals['two'][0] - vals['one'][0]
    d_leash = vals['two'][1] - vals['one'][1]
    d_free = vals['two'][2] - vals['one'][2]
    oof = D['delta'] * (comp['two'][0] - comp['one'][0])
    maxpart = D['betas'][c] * (comp['two'][1] - comp['one'][1])
    return d_true, d_leash, d_free, oof, maxpart


def ratio_row(name, t, l, f):
    tot = l + f
    return {f'{name}_true': t, f'{name}_leash': l, f'{name}_free': f,
            f'{name}_ratio': (tot / t) if abs(t) > 1e-9 else np.nan,
            f'{name}_recovered': int(abs(t) > 1e-9 and 0.5 <= tot / t <= 1.5)}


def run_grid(arms=('leashed_only', 'none', 'phi', 'phi_tan', 'free_only'),
             seeds=(0, 1, 2, 3, 4), iters=60, m_free=12, n_prod=6, nulls=True,
             tag='oof'):
    res = []
    t0 = time.time()
    for sd in seeds:
        D = st.build_oof(sd)
        for arm in arms:
            for sh in ((False, True) if nulls else (False,)):
                fit = st.run_arm(D, arm, iters=iters, m_free=m_free, n_prod=n_prod,
                                 shuffle_y=sh)
                mse, rows = st.evaluate(D, fit)
                s = [r for r in rows if r['supplied']]
                w_ = [r for r in rows if not r['supplied']]
                rare = sorted(rows, key=lambda r: r['frac'])[:6]
                row = dict(seed=sd, arm=arm, shuffled=int(sh), m_free=m_free,
                           n_prod=n_prod, test_mse=mse, excess=mse - D['sigma'] ** 2,
                           rec_supplied=sum(r['recovered'] for r in s),
                           rec_withheld=sum(r['recovered'] for r in w_),
                           rec_rare=sum(r['recovered'] for r in rare),
                           leash_share_supplied=float(np.mean([r['leash_share'] for r in s])),
                           lam=fit['lam'])
                row.update(ratio_row('inter', *interaction_contrast(D, fit)))
                mt, ml, mf, oof, mx = multiplicity_contrast(D, fit)
                row.update(mult_true=mt, mult_leash=ml, mult_free=mf,
                           mult_oof_part=oof, mult_max_part=mx,
                           mult_captured=(1 - abs((ml + mf) - mt) / abs(oof))
                           if abs(oof) > 1e-9 else np.nan)
                res.append(row)
        print(f"  [{tag}] seed {sd} {time.time() - t0:.0f}s", flush=True)
    return res


def main():
    R = pd.DataFrame(run_grid())
    R.to_csv('oof_summary.csv', index=False)
    cols = ['excess', 'inter_true', 'inter_leash', 'inter_free', 'inter_ratio',
            'inter_recovered', 'mult_true', 'mult_leash', 'mult_free',
            'mult_oof_part', 'mult_max_part', 'mult_captured']
    print("\n=== out-of-family contrasts ===")
    print(R[R.shuffled == 0].groupby('arm')[cols].mean().round(3).to_string())
    print("\nNULL (y shuffled):")
    print(R[R.shuffled == 1].groupby('arm')[['inter_recovered', 'mult_captured',
                                             'inter_free', 'mult_free']].mean().round(3).to_string())
    # free-capacity sweep on the winning arm
    cap = []
    for m in (4, 8, 20):
        cap += run_grid(arms=('none',), m_free=m, n_prod=min(6, m), nulls=False,
                        tag=f'cap m={m}')
    CAP = pd.concat([pd.DataFrame(cap), R[(R.arm == 'none') & (R.shuffled == 0)]],
                    ignore_index=True)
    CAP.to_csv('capacity_summary.csv', index=False)
    print("\n=== free-capacity sweep, arm = none ===")
    print(CAP.groupby('m_free')[['excess', 'rec_supplied', 'rec_withheld', 'rec_rare',
                                 'inter_recovered', 'mult_captured',
                                 'leash_share_supplied']].mean().round(3).to_string())
    return R, CAP


if __name__ == '__main__':
    main()
