"""Bottlenecked attention to memory with input-inferred contexts (experiments/attention_bottleneck.py).
Each family's grid point is chosen per run by validation MSE. 'what': excess risk vs the noiseless
response (signal variance about 2, noise variance 1). 'noise': pure-noise labels; memorised = 1 - final
training MSE (share of noise variance fitted after 2000 steps), harm = test excess."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
R = Path(__file__).resolve().parents[1] / 'results'
pd.set_option('display.width', 220)
r = pd.read_csv(R / 'attention_bottleneck.tsv', sep='\t')
o = r[r.model == 'oracle']; m = r[r.model != 'oracle']
b = m.loc[m.groupby(['task', 'seed', 'n', 'model']).val_mse.idxmin()]
for task in ('what', 'noise'):
    g = b[b.task == task]
    print(f'\n=== task {task!r} (validation-selected) ===')
    t = g.groupby(['n', 'model']).agg(runs=('seed', 'size'), test_excess=('test_excess', 'mean'), train_mse=('train_mse', 'mean'),
                                       final_train=('train_mse_final', 'mean'), final_test_excess=('test_excess_final', 'mean'),
                                       params=('params', 'median'), config=('config', lambda x: ','.join(sorted(set(x))))).round(3)
    print(t.to_string())
    if task == 'what': print('oracle test excess by n:', o[o.task == task].groupby('n').test_excess.mean().round(3).to_dict())
    if task == 'what':
        for a_, b_ in (('attn_bn', 'attn_full'), ('attn_bn_fx', 'attn_full_fx'), ('attn_bn_fx', 'attn_bn'), ('attn_bn_fx', 'mlp'), ('attn_bn', 'mlp'), ('episodic_bn', 'episodic')):
            for n, h in g.groupby('n'):
                A = h[h.model == a_].set_index('seed').test_excess; B = h[h.model == b_].set_index('seed').test_excess
                i = A.index.intersection(B.index)
                if len(i) == 0: continue
                d = (A[i] - B[i]).values; p = stats.wilcoxon(d).pvalue if np.any(d != 0) else float('nan')
                print(f'  n={n}: {a_} - {b_} = {d.mean():+.3f} ({a_} lower in {(d < 0).sum()}/{len(d)}, Wilcoxon p={p:.3g})')
