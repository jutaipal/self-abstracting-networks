"""Summarise wormhole_atoms.tsv: generalisation by task, data fraction and variant."""
import numpy as np, pandas as pd
from scipy import stats
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300)
r = pd.read_csv(str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'results' / 'wormhole_atoms.tsv'), sep='\t')
r['solved'] = r.test_acc >= .99
print('seeds with test accuracy >= 99% (of 5):')
print(r.pivot_table(index=['task', 'frac'], columns='variant', values='solved', aggfunc='sum').to_string())
print('\nmean test accuracy:')
print(r.pivot_table(index=['task', 'frac'], columns='variant', values='test_acc', aggfunc='mean').round(3).to_string())
c = r[r.variant == 'compete']
print('\ncompete: atoms and description length (means):')
print(c.groupby(['task', 'frac'])[['n_bool', 'n_phase', 'n_real', 'n_char', 'n_free', 'description_nats', 'inserted', 'forgotten', 'seconds']].mean().round(2).to_string())
print('\nmost common compete atom sets:')
for (t, f), g in c.groupby(['task', 'frac']):
    if g.tags.notna().any(): print(f'  {t:8s} {f:.2f}', g.tags.fillna('-').value_counts().head(2).to_dict())
for a, b in (('compete', 'reform'), ('compete', 'phase'), ('compete', 'bool')):
    A = r[r.variant == a].set_index(['task', 'frac', 'seed']).test_acc; B = r[r.variant == b].set_index(['task', 'frac', 'seed']).test_acc
    d = (A - B).dropna(); nz = d[d != 0]
    p = stats.wilcoxon(nz).pvalue if len(nz) else float('nan')
    print(f'{a} - {b}: mean {d.mean():+.4f}, higher in {(d > 0).sum()}, lower in {(d < 0).sum()} of {len(d)} (Wilcoxon p={p:.3g})')
