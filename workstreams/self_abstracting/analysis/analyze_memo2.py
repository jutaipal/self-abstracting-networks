"""Analyse memoriser runs: first results + memo_rel/memo_sleep (v2) + noise with d=32."""
import numpy as np, pandas as pd
from scipy import stats
R = str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'results') + '/'; STEPS = 20000
pd.set_option('display.width', 250)
def prep(r):
    for c in ('t_val', 't_test'): r[c + '_c'] = r[c].fillna(STEPS)
    r['sel'] = r['t_val'].fillna(2 * STEPS); r['grok'] = r.t_test.notna(); r['sustained'] = r.stopped < STEPS
    return r
r = prep(pd.concat([pd.read_csv(R + 'grokking_memoriser.tsv', sep='\t'), pd.read_csv(R + 'grokking_memoriser_v2.tsv', sep='\t')]))
m = r.groupby(['cond', 'method', 'hp']).agg(sel=('sel', 'mean'), val=('val_acc', 'mean')).reset_index()
best = m.sort_values(['cond', 'method', 'sel', 'val'], ascending=[True, True, True, False]).groupby(['cond', 'method']).head(1)[['cond', 'method', 'hp']]
s = r.merge(best, on=['cond', 'method', 'hp'])
print('selected hp:'); print(best.pivot(index='cond', columns='method', values='hp').to_string())
print(s.groupby(['cond', 'method']).agg(grokked=('grok', 'sum'), sustained=('sustained', 'sum'), t_test_med=('t_test_c', 'median'),
      test_acc=('test_acc', 'mean'), test_abstr=('test_acc_abstractor', 'mean'), rows=('mem_row', 'mean'), pairs=('mem_pair', 'mean'),
      inserted=('inserted', 'mean'), freed=('freed', 'mean'), exc_rows=('exc_rows_stored', 'mean')).round(3).to_string())
def paired(df, a, b, col, log=True, lower=True):
    for cond, g in df.groupby('cond'):
        A = g[g.method == a].set_index('seed')[col]; B = g[g.method == b].set_index('seed')[col]
        if A.empty or B.empty: continue
        d = (np.log2(A) - np.log2(B)) if log else (A - B)
        p = stats.wilcoxon(d).pvalue if (d != 0).sum() else float('nan')
        better, worse = ((d < 0).sum(), (d > 0).sum()) if lower else ((d > 0).sum(), (d < 0).sum())
        st = f'median ratio {2 ** d.median():.2f}' if log else f'mean diff {d.mean():+.4f}'
        print(f'  {cond}: {a} vs {b} [{col}]: {st}, better {better}/{len(d)}, worse {worse}, p={p:.3g}')
print('\npaired, time to 99% test accuracy:')
for a, b in (('memo_rel', 'wd'), ('memo_rel', 'memo'), ('memo_rel', 'sleep'), ('memo_sleep', 'sleep'), ('memo_sleep', 'memo_rel')):
    paired(s, a, b, 't_test_c')
print('paired, final test accuracy:')
for a, b in (('memo_rel', 'wd'), ('memo_rel', 'sleep'), ('memo_sleep', 'sleep')):
    paired(s, a, b, 'test_acc', log=False, lower=False)
try:
    q = prep(pd.read_csv(R + 'grokking_memoriser_noise_d32.tsv', sep='\t'))
    print('\nnoise, d=32 (all configs, 5 seeds):')
    print(q.groupby(['method', 'hp']).agg(n=('seed', 'size'), grokked=('grok', 'sum'), train=('train_acc', 'mean'), val=('val_acc', 'mean'),
          test=('test_acc', 'mean'), pairs=('mem_pair', 'mean'), recall=('noise_recall', 'mean'), precision=('noise_precision', 'mean'),
          abstr_true_on_noisy=('abstractor_true_on_noisy', 'mean')).round(3).to_string())
except FileNotFoundError:
    pass
