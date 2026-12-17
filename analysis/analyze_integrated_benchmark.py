"""Integrated benchmark (experiments/integrated_benchmark.py): does abstraction from frequent contexts make
rare contexts learnable? Primary: excess risk in rare contexts (prevalence ranks 5-16) and recovery of
rare non-null contexts (context excess < half its signal variance); false = null rare context with excess > .3."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
R = Path(__file__).resolve().parents[1] / 'results'
pd.set_option('display.width', 220)
for tag in ('integrated_benchmark', 'integrated_benchmark_sep5'):
    f = R / f'{tag}.tsv'
    if not f.exists(): continue
    r = pd.read_csv(f, sep='\t'); print(f'\n===== {tag} (seeds {sorted(r.seed.unique())}) =====')
    print(r.groupby(['n', 'method']).agg(runs=('seed', 'size'), excess_all=('excess_all', 'mean'), excess_rare=('excess_rare', 'mean'),
          rare_recovered=('rare_recovered', 'sum'), rare_nonnull=('rare_nonnull', 'sum'), null_false=('rare_null_false', 'sum'),
          rare_null=('rare_null', 'sum')).round(3).to_string())
    print('H1, rare-context excess risk, staged minus each (paired by seed):')
    for n, g in r.groupby('n'):
        S = g[g.method == 'staged'].set_index('seed').excess_rare
        for m in ('joint_rrr', 'local', 'attn_bn_fx', 'attn_bn_fx_restarts', 'mlp', 'staged_all', 'staged_strict'):
            B = g[g.method == m].set_index('seed').excess_rare; i = S.index.intersection(B.index); d = (S[i] - B[i]).values
            p = stats.wilcoxon(d).pvalue if np.any(d != 0) else float('nan')
            print(f'  n={n}: staged - {m} = {d.mean():+.3f} (staged lower in {(d < 0).sum()}/{len(d)}, Wilcoxon p={p:.3g})')
