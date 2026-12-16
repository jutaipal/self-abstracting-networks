"""Analyse results/grokking_wake_sleep.tsv: validation-only selection, paired seed comparisons."""
import sys, numpy as np, pandas as pd
from scipy import stats
path = sys.argv[1] if len(sys.argv) > 1 else str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'results' / 'grokking_wake_sleep.tsv')
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
r = pd.read_csv(path, sep='\t')
for c in ('t_train', 't_val', 't_test'):
    r[c + '_c'] = r[c].fillna(STEPS)          # censored at the step budget (not reached)
r['sel'] = r['t_val'].fillna(2 * STEPS)       # selection score: failures penalised
print('runs', len(r), 'seeds', r.seed.nunique(), 'fracs', sorted(r.frac.unique()))
# hp selection per (frac, method) by mean validation score over seeds
best = r.groupby(['frac', 'method', 'hp'])['sel'].mean().reset_index()
best = best.loc[best.groupby(['frac', 'method'])['sel'].idxmin()][['frac', 'method', 'hp']]
print('\nselected hp (validation):'); print(best.pivot(index='frac', columns='method', values='hp').to_string())
s = r.merge(best, on=['frac', 'method', 'hp'])
s['grok'] = s['t_test'].notna()
tab = s.groupby(['frac', 'method']).agg(grokked=('grok', 'sum'), n=('grok', 'size'), t_test_median=('t_test_c', 'median'),
                                        t_val_median=('t_val_c', 'median'), fourier5=('fourier_top5', 'mean'), effrank=('eff_rank_E', 'mean'))
print('\nselected configs (t censored at budget):'); print(tab.round(3).to_string())
def paired(A, B, label):
    m = A.merge(B, on=['frac', 'seed'], suffixes=('_a', '_b'))
    d = np.log2(m.t_test_c_a) - np.log2(m.t_test_c_b)
    w = stats.wilcoxon(d).pvalue if (d != 0).sum() > 0 else float('nan')
    print(f'  {label}: n={len(d)} median time ratio={2 ** np.median(d):.2f}  faster in {(d < 0).sum()}/{len(d)}, slower in {(d > 0).sum()}  Wilcoxon p={w:.3g}')
    for f, g in m.groupby('frac'):
        dd = np.log2(g.t_test_c_a) - np.log2(g.t_test_c_b)
        print(f'     frac {f}: ratio={2 ** np.median(dd):.2f} faster {(dd < 0).sum()}/{len(dd)}  grokked {g.t_test_a.notna().sum()} vs {g.t_test_b.notna().sum()}')
pick = lambda m: s[s.method == m][['frac', 'seed', 't_test', 't_test_c']]
fixed = lambda m, hp: r[(r.method == m) & (r.hp == hp)][['frac', 'seed', 't_test', 't_test_c']]
print('\npaired test-set time to 99% (selected configs):')
paired(pick('sleep'), pick('wd'), 'sleep vs tuned wd')
paired(pick('sleep'), pick('shrink'), 'sleep vs norm-matched shrink')
paired(pick('shrink'), pick('wd'), 'shrink vs tuned wd')
print('\nsame weight decay (wd=1), every lam:')
for lam in sorted(r[r.method == 'sleep'].hp.unique()):
    paired(fixed('sleep', lam), fixed('wd', 1.0), f'sleep lam={lam} vs wd=1')
