"""Description-length Fourier sleep (msleep) vs low-rank sleep, nuclear-norm decay, weight decay.
kappa is selected per data fraction on seeds 0-4 (validation only); seeds 5-14 are out of sample."""
import numpy as np, pandas as pd
from scipy import stats
R = str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'results') + '/'; STEPS = 20000
pd.set_option('display.width', 220)
def rd(f, **flt):
    try: r = pd.read_csv(R + f, sep='\t')
    except FileNotFoundError: return pd.DataFrame()
    for k, v in flt.items(): r = r[np.isclose(r[k], v)] if isinstance(v, float) else r[r[k] == v]
    return r
cols = ['seed', 'method', 'hp', 't_val', 't_test', 'stopped', 'val_acc', 'test_acc']
for F in (30, 20, 10):
    s1 = rd(f'grokking_msleep_clean{F}_s0to4.tsv')
    if s1.empty: continue
    s1 = s1.copy(); s1['sel'] = s1.t_val.fillna(2 * STEPS)
    m = s1.groupby('hp').agg(sel=('sel', 'mean'), val=('val_acc', 'mean')).reset_index().sort_values(['sel', 'val'], ascending=[True, False])
    kappa = float(m.hp.iloc[0])
    print(f'\n=== clean, {F}% data: kappa selected on seeds 0-4 = {kappa} ===')
    print(s1.groupby('hp').agg(reached=('t_test', 'count'), held=('stopped', lambda x: int((x < STEPS).sum())),
                               t_med=('t_test', lambda x: x.fillna(STEPS).median()), test=('test_acc', 'mean')).to_string())
    ms = pd.concat([s1[np.isclose(s1.hp, kappa)], rd(f'grokking_msleep_clean{F}_s5to14.tsv')])[cols]
    if F == 30:
        w = rd('grokking_wake_sleep.tsv', frac=.3)
        base = pd.concat([w[(w.method == 'sleep') & np.isclose(w.hp, .6)], w[(w.method == 'wd') & np.isclose(w.hp, 1.)],
                          rd('grokking_baselines_clean30.tsv', method='nuc', hp=10.), rd('grokking_baselines_clean30_seeds5to19.tsv')])
    else:
        base = pd.concat([rd(f'grokking_baselines_clean{F}.tsv'), rd(f'grokking_baselines_clean{F}_wd.tsv')])
    r = pd.concat([ms, base[cols]]); r = r[r.seed < 15]
    r['t_c'] = r.t_test.fillna(STEPS); r['reached'] = r.t_test.notna(); r['held'] = r.stopped < STEPS
    print(r.groupby('method').agg(n=('seed', 'size'), reached=('reached', 'sum'), held=('held', 'sum'), t_median=('t_c', 'median'),
                                  test=('test_acc', 'mean')).round(3).to_string())
    for b in ('sleep', 'nuc', 'wd'):
        A = r[r.method == 'msleep'].set_index('seed'); B = r[r.method == b].set_index('seed'); idx = A.index.intersection(B.index)
        if not len(idx): continue
        A, B = A.loc[idx], B.loc[idx]; oa, ob = int((A.reached & ~B.reached).sum()), int((~A.reached & B.reached).sum())
        pm = stats.binomtest(oa, oa + ob).pvalue if oa + ob else float('nan')
        d = np.log2(A.t_c) - np.log2(B.t_c); pw = stats.wilcoxon(d).pvalue if (d != 0).sum() else float('nan')
        print(f'  msleep vs {b}: n={len(idx)}, reached only msleep {oa}, only {b} {ob} (McNemar p={pm:.3g}); '
              f'time ratio {2 ** d.median():.2f} (Wilcoxon p={pw:.3g})')
