"""No-warm-start ablation for the intermediate-dimensionality test.

Removes the features-first credit ordering (T0 = 0, so the free readout is fitted
from the first step) and runs two free-block sizes.  The prediction on record
before running was that `phi` would lose leashed credit share badly and that
`phi_tan` would hold it; collapse under `none` did NOT appear.

Run:  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python ablation_no_warm_start.py
Writes ablation_summary.csv and ablation_motifs.csv.  About 30 min on two CPU cores.
"""
import time, numpy as np, pandas as pd
import projection_test as pt


def grid(T0, m_free, seeds=(0, 1, 2, 3, 4), settings=('none', 'phi', 'phi_tan'), iters=60):
    res, rows_all = [], []
    t0 = time.time()
    for sd in seeds:
        D = pt.build(sd)
        for st in settings:
            for sh in (False, True):
                fit = pt.run_setting(D, st, iters=iters, m_free=m_free, T0=T0, shuffle_y=sh)
                mse, rows = pt.evaluate(D, fit)
                d_all, d_L, d_F = pt.dfs(D, fit)
                s = [r for r in rows if r['supplied']]
                w = [r for r in rows if not r['supplied']]
                rare = sorted(rows, key=lambda r: r['frac'])[:6]
                res.append(dict(T0=T0, m_free=m_free, seed=sd, setting=st, shuffled=int(sh),
                                test_mse=mse, excess=mse - D['sigma'] ** 2,
                                rec_supplied=sum(r['recovered'] for r in s),
                                rec_withheld=sum(r['recovered'] for r in w),
                                rec_rare=sum(r['recovered'] for r in rare),
                                leash_share_supplied=float(np.mean([r['leash_share'] for r in s])),
                                leash_share_withheld=float(np.mean([r['leash_share'] for r in w])),
                                df_leash=d_L, df_free=d_F, lam=fit['lam']))
                for r in rows:
                    rows_all.append(dict(r, T0=T0, m_free=m_free, seed=sd,
                                         setting=st, shuffled=int(sh)))
        print(f"  T0={T0} m={m_free} seed {sd} {time.time() - t0:.0f}s", flush=True)
    return res, rows_all


def main():
    RES, ROWS = [], []
    for T0, m in ((0, 12), (0, 24)):
        r, a = grid(T0, m)
        RES += r
        ROWS += a
    AB = pd.DataFrame(RES)
    AB.to_csv('ablation_summary.csv', index=False)
    pd.DataFrame(ROWS).to_csv('ablation_motifs.csv', index=False)
    cols = ['excess', 'rec_supplied', 'rec_withheld', 'rec_rare',
            'leash_share_supplied', 'df_free']
    print(AB[AB.shuffled == 0].groupby(['m_free', 'setting'])[cols].mean().round(3).to_string())
    print('\nNULL (y shuffled):')
    print(AB[AB.shuffled == 1].groupby(['m_free', 'setting'])[['excess', 'rec_supplied']]
          .mean().round(3).to_string())
    return AB


if __name__ == '__main__':
    main()
