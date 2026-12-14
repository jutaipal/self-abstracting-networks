"""Climbing out of the memorising solution (experiments/grokking_climb.py), clean addition mod 59, 30% data.
'rim' = relative distance (fraction of ||theta||) climbed on the training cross-entropy before training
accuracy falls below 0.9; probes for wd/sleep/msleep/sam use step .0005, the 'climb' method its own step."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
R = Path(__file__).resolve().parents[1] / 'results'; TAG = 'grokking_climb_clean30_s5to9'
pd.set_option('display.width', 220)
r = pd.read_csv(R / f'{TAG}.tsv', sep='\t'); h = pd.read_csv(R / f'{TAG}_climbs.tsv', sep='\t')
t = pd.read_csv(R / f'{TAG}_trace.tsv', sep='\t')
r['grokked'] = r.t_test.notna()
print('=== grokking within 20k steps (test acc >= .99), seeds', sorted(r.seed.unique()), '===')
print(r.groupby(['method', 'hp']).agg(n=('seed', 'size'), grokked=('grokked', 'sum'), t_median=('t_test', 'median'),
                                      test=('test_acc', 'mean'), norm=('norm', 'mean')).round(3).to_string())
W = r[r.method == 'wd'].set_index('seed').grokked
for (m, hp), g in r[r.method != 'wd'].groupby(['method', 'hp']):
    A = g.set_index('seed').grokked; i = A.index.intersection(W.index); oa, ob = int((A[i] & ~W[i]).sum()), int((~A[i] & W[i]).sum())
    print(f'  {m} {hp} vs wd: grokked only {m} {oa}, only wd {ob}, exact McNemar p={stats.binomtest(oa, oa + ob).pvalue if oa + ob else float("nan"):.3g}')
step = np.where(h.method == 'climb', h.hp, .0005); h['rim'] = h.climb_steps * step
h = h.merge(r[['seed', 'method', 'hp', 't_test']], on=['seed', 'method', 'hp'])
h = h.merge(t[['seed', 'method', 'hp', 'step', 'test_acc']], on=['seed', 'method', 'hp', 'step'], how='left')
p = h[(h.method != 'climb') & (h.train_acc_before >= .9)]
print('\n=== probe rim distance (fraction of ||theta||) by phase; grokking runs split at their t_test ===')
p = p.assign(phase=np.where(p.t_test.isna(), 'never grokked', np.where(p.step < p.t_test - 2000, 'before (>2k steps)',
                     np.where(p.step < p.t_test, 'last 2k steps before', 'after'))))
print(p.groupby(['method', 'phase']).rim.agg(['size', 'mean', 'median']).round(4).to_string())
print('\nSpearman correlation of rim distance with test accuracy at the same step, per method (all probes):')
for m, g in p.groupby('method'):
    g = g.dropna(subset=['test_acc'])
    if g.test_acc.nunique() > 1: print(f'  {m}: rho={stats.spearmanr(g.rim, g.test_acc)[0]:+.2f} (n={len(g)})')
