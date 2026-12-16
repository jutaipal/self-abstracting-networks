"""Symmetry-discovering sleep on scrambled-sensor signals (experiments/symmetry_sleep_signals.py).
Weight decay is chosen per seed by validation loss; 'select' chooses among dense and sym (both weight
decays) by validation loss. Chance accuracy is 0.25 in both tasks."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
R = Path(__file__).resolve().parents[1] / 'results'
pd.set_option('display.width', 220)
def rd(name):
    f = R / name
    return pd.read_csv(f, sep='\t') if f.exists() else pd.DataFrame()
def pick(r, methods, label, key='val_loss'):
    """Per (task, m, seed): the run with the lowest validation loss (or key) among the given methods."""
    s = r[r.method.isin(methods)].reset_index(drop=True)
    s = s.loc[s.groupby(['task', 'm', 'seed'])[key].idxmin()].copy()
    s['chosen'] = s.method; s['method'] = label
    return s
def summary(r):
    return r.groupby(['m', 'method']).agg(n=('seed', 'size'), test=('test_acc', 'mean'), sd=('test_acc', 'std'),
                                           ge90=('test_acc', lambda x: int((x >= .9).sum())), order=('order_accuracy', 'mean')).round(3)
def paired(r, a, b):
    for m, g in r.groupby('m'):
        A = g[g.method == a].set_index('seed').test_acc; B = g[g.method == b].set_index('seed').test_acc
        i = A.index.intersection(B.index); d = (A.loc[i] - B.loc[i]).values
        p = stats.wilcoxon(d).pvalue if len(d) > 1 and np.any(d != 0) else float('nan')
        print(f'  m={m}: {a} - {b} = {d.mean():+.3f} (n={len(d)}, {a} higher on {(d > 0).sum()}, Wilcoxon p={p:.3g})')
for task in ('what', 'where'):
    r = pd.concat([rd(f'symmetry_sleep_signals_{task}.tsv'), rd(f'symmetry_sleep_signals_{task}_reset.tsv')])
    if r.empty: continue
    best = pd.concat([pick(r, [mm], mm) for mm in r.method.unique()] + [pick(r, ['dense', 'sym'], 'select')])
    print(f'\n=== task {task!r}: test accuracy (weight decay chosen on validation) ===')
    print(summary(best).to_string())
    sel = best[best.method == 'select']
    print('  select chose:', sel.groupby('m').chosen.value_counts().unstack(fill_value=0).to_dict('index'))
    for a, b in (('sym', 'dense'), ('select', 'dense'), ('sym', 'oracle'), ('sym', 'wrong'), ('reset', 'sym'), ('reset', 'oracle')):
        if {a, b} <= set(best.method): print(f' {a} vs {b}:'); paired(best, a, b)
    c = rd(f'symmetry_sleep_signals_{task}_cal.tsv')         # rerun of dense and sym with the calibrated column
    if c.empty: continue
    cb = pd.concat([pick(c, ['dense'], 'dense'), pick(c, ['sym'], 'sym'), pick(c, ['dense', 'sym'], 'select'),
                    pick(c, ['dense', 'sym'], 'select_cal', 'val_loss_cal')])
    for s0, label in ((0, 'all seeds'), (5, 'fresh seeds 5-9 (the gate was designed after seeing seeds 0-4)')):
        if task == 'what' and s0: continue
        g = cb[cb.seed >= s0]
        print(f'\n--- task {task!r}, calibrated gate (post hoc), {label} ---'); print(summary(g).to_string())
        print('  select_cal chose:', g[g.method == 'select_cal'].groupby('m').chosen.value_counts().unstack(fill_value=0).to_dict('index'))
        print(' select_cal vs dense:'); paired(g, 'select_cal', 'dense')
big = rd('symmetry_sleep_signals_dense_large.tsv')
if not big.empty:
    print('\n=== dense network with more data (task what) ===')
    print(summary(pick(big, ['dense'], 'dense')).to_string())
