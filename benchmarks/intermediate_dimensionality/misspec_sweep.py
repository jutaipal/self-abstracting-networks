"""Misspecification sweep: look for a regime in which the free block actually
takes credit from the supplied (leashed) features.

The knob is `pert`, the SD of the Gaussian noise added to the true log-odds
matrices before they are handed to the learner. As it grows, a free filter can
represent a true motif better than the revised leashed one can, which is the
condition under which the free block should take over.

Also records cos_init and cos_final: the mean cosine between each supplied filter
and its true log-odds matrix, before and after the 60 Gauss-Newton steps. This
separates credit sharing from the stronger failure of interest, a free block that
stops the features being revised at all.

Run:  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python misspec_sweep.py
Writes misspec_summary.csv and misspec_motifs.csv. About 17 min on two CPU cores.
"""
import time, numpy as np, pandas as pd
import projection_test as pt


def cos_to_truth(D, ML):
    T = D['Mtrue'][:D['n_supplied']]
    num = (ML * T).sum(1)
    return float(np.mean(num / (np.linalg.norm(ML, axis=1) * np.linalg.norm(T, axis=1))))


def sweep(perts=(0.35, 0.8, 1.5, 2.5), seeds=(0, 1, 2, 3, 4),
          settings=('none', 'phi', 'phi_tan'), iters=60, T0=15, m_free=12,
          null_at=(2.5,)):
    res, rows_all = [], []
    t0 = time.time()
    for pe in perts:
        for sd in seeds:
            D = pt.build(sd, pert=pe)
            c0 = cos_to_truth(D, D['Mleash'].astype(float))
            for st in settings:
                for sh in ((False, True) if pe in null_at else (False,)):
                    fit = pt.run_setting(D, st, iters=iters, m_free=m_free, T0=T0, shuffle_y=sh)
                    mse, rows = pt.evaluate(D, fit)
                    d_all, d_L, d_F = pt.dfs(D, fit)
                    s = [r for r in rows if r['supplied']]
                    w = [r for r in rows if not r['supplied']]
                    rare = sorted(rows, key=lambda r: r['frac'])[:6]
                    res.append(dict(pert=pe, seed=sd, setting=st, shuffled=int(sh),
                                    test_mse=mse, excess=mse - D['sigma'] ** 2,
                                    rec_supplied=sum(r['recovered'] for r in s),
                                    rec_withheld=sum(r['recovered'] for r in w),
                                    rec_rare=sum(r['recovered'] for r in rare),
                                    leash_share_supplied=float(np.mean([r['leash_share'] for r in s])),
                                    cos_init=c0, cos_final=cos_to_truth(D, fit['ML'].astype(float)),
                                    df_leash=d_L, df_free=d_F, lam=fit['lam']))
                    for r in rows:
                        rows_all.append(dict(r, pert=pe, seed=sd, setting=st, shuffled=int(sh)))
            print(f"  pert={pe} seed {sd} {time.time() - t0:.0f}s", flush=True)
    return res, rows_all


def main():
    RES, ROWS = sweep()
    SW = pd.DataFrame(RES)
    SW.to_csv('misspec_summary.csv', index=False)
    pd.DataFrame(ROWS).to_csv('misspec_motifs.csv', index=False)
    cols = ['excess', 'rec_supplied', 'rec_withheld', 'leash_share_supplied',
            'cos_init', 'cos_final']
    print(SW[SW.shuffled == 0].groupby(['pert', 'setting'])[cols].mean().round(3).to_string())
    print('\nNULL:')
    print(SW[SW.shuffled == 1].groupby(['pert', 'setting'])[['excess', 'rec_supplied']]
          .mean().round(3).to_string())
    return SW


if __name__ == '__main__':
    main()
