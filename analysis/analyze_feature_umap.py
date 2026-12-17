"""Features-first UMAP-style maps (experiments/feature_umap.py), simulated counts with planted programs.
Chance levels: cycle_readable ~.70 (30% cycling), state_readable ~.60 within types B and C."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
R = Path(__file__).resolve().parents[1] / 'results'
pd.set_option('display.width', 220)
for tag, label in (('feature_umap_lfc2', 'marker log fold change 2'), ('feature_umap_lfc15', 'marker log fold change 1.5')):
    f = R / f'{tag}.tsv'
    if not f.exists(): continue
    r = pd.read_csv(f, sep='\t'); print(f'\n=== {label} (seeds {sorted(r.seed.unique())}) ===')
    print(r.groupby('method')[['type_purity', 'rare_purity', 'rare_majority', 'cycle_readable', 'state_readable', 'module_r2_median', 'n_modules']].mean().round(3).to_string())
    for a_, b_ in (('fx_cc', 'standard_cc'), ('fx', 'standard')):
        A = r[r.method == a_].set_index('seed').rare_purity; B = r[r.method == b_].set_index('seed').rare_purity
        d = (A - B).values; print(f'  rare purity {a_} - {b_}: {d.mean():+.3f} ({a_} higher in {(d > 0).sum()}/{len(d)}, Wilcoxon p={stats.wilcoxon(d).pvalue if np.any(d != 0) else float("nan"):.3g})')
