"""Analyse grokking_memoriser results: validation-only selection, paired seed comparisons."""
import sys, numpy as np, pandas as pd
from scipy import stats
R = str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'results') + '/'
STEPS = 20000
pd.set_option('display.width', 250)

def load(f):
    r = pd.read_csv(R + f, sep='\t')
    for c in ('t_val', 't_test'): r[c + '_c'] = r[c].fillna(STEPS)
    r['sel'] = r['t_val'].fillna(2 * STEPS)
    return r

def select(r):
    m = r.groupby(['cond', 'method', 'hp']).agg(sel=('sel', 'mean'), val=('val_acc', 'mean')).reset_index()
    m = m.sort_values(['cond', 'method', 'sel', 'val'], ascending=[True, True, True, False])
    best = m.groupby(['cond', 'method']).head(1)[['cond', 'method', 'hp']]
    return best, r.merge(best, on=['cond', 'method', 'hp'])

def paired(s, a, b, col, lower_better=True, log=False):
    for cond, g in s.groupby('cond'):
        A = g[g.method == a].set_index('seed')[col]; B = g[g.method == b].set_index('seed')[col]
        if A.empty or B.empty: continue
        d = (np.log2(A) - np.log2(B)) if log else (A - B); d = d.dropna()
        better = (d < 0).sum() if lower_better else (d > 0).sum(); worse = (d > 0).sum() if lower_better else (d < 0).sum()
        p = stats.wilcoxon(d).pvalue if (d != 0).sum() else float('nan')
        stat = f'median ratio {2 ** d.median():.2f}' if log else f'mean diff {d.mean():+.4f}'
        print(f'  {cond}: {a} vs {b} on {col}: {stat}, better {better}/{len(d)}, worse {worse}, Wilcoxon p={p:.3g}')

r = load('grokking_memoriser.tsv')
best, s = select(r)
print('selected hp:'); print(best.pivot(index='cond', columns='method', values='hp').to_string())
s['grok'] = s.t_test.notna(); s['sustained'] = s.stopped < STEPS
cols = dict(grokked=('grok', 'sum'), sustained=('sustained', 'sum'), t_test_med=('t_test_c', 'median'),
            test_acc=('test_acc', 'mean'), test_abstractor=('test_acc_abstractor', 'mean'),
            rows=('mem_row', 'mean'), cols=('mem_col', 'mean'), pairs=('mem_pair', 'mean'),
            inserted=('inserted', 'mean'), freed=('freed', 'mean'), exc_rows=('exc_rows_stored', 'mean'))
print(s.groupby(['cond', 'method']).agg(**cols).round(3).to_string())
print('\npaired time to 99% test accuracy (selected configs):')
for a, b in (('memo', 'wd'), ('memo', 'memo_flat'), ('memo', 'sleep'), ('memo_flat', 'wd'), ('sleep', 'wd')):
    paired(s, a, b, 't_test_c', log=True)
print('\nexception rows stored by memo at every cap:'); print(r[(r.cond == 'exception') & (r.method == 'memo')].groupby('hp')[['exc_rows_stored', 'test_acc', 'test_acc_abstractor', 't_test_c']].mean().round(3).to_string())

try:
    q = load('grokking_memoriser_noise_d8.tsv')
except FileNotFoundError:
    sys.exit()
print('\nnoise, d=8 (all hp):')
print(q.groupby(['method', 'hp']).agg(n=('seed', 'size'), t_test_grok=('t_test', 'count'), val=('val_acc', 'mean'), test=('test_acc', 'mean'),
      train=('train_acc', 'mean'), recall=('noise_recall', 'mean'), precision=('noise_precision', 'mean'),
      abstr_true_on_noisy=('abstractor_true_on_noisy', 'mean')).round(3).to_string())
m = q.groupby(['method', 'hp']).val_acc.mean().reset_index(); bq = m.loc[m.groupby('method').val_acc.idxmax()]
print('selected by final validation accuracy:', dict(zip(bq.method, bq.hp)))
sq = q.merge(bq[['method', 'hp']], on=['method', 'hp'])
paired(sq.assign(cond='noise_d8'), 'memo', 'wd', 'test_acc', lower_better=False)
paired(sq.assign(cond='noise_d8'), 'memo', 'wd', 'abstractor_true_on_noisy', lower_better=False)
