"""Our methods vs published baselines (nuclear-norm decay, Grokfast) on three tasks.
Selection per (task, method) on validation only: mean first step with val acc >= .99
(failures count as 2x budget), ties broken by mean final val accuracy."""
import numpy as np, pandas as pd
from scipy import stats
R = str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'results') + '/'; STEPS = 20000
pd.set_option('display.width', 250)
COLS = ['seed', 'method', 'hp', 't_val', 't_test', 'stopped', 'val_acc', 'test_acc']
def rd(f, **flt):
    try: r = pd.read_csv(R + f, sep='\t')
    except FileNotFoundError: return pd.DataFrame(columns=COLS)
    for k, v in flt.items(): r = r[np.isclose(r[k], v)] if isinstance(v, float) else r[r[k] == v]
    return r
tasks = {
    'exception, 50% data': pd.concat([rd('grokking_memoriser.tsv', cond='exception'), rd('grokking_memoriser_v2.tsv', cond='exception'),
                                      rd('grokking_baselines_exc50.tsv')]),
    'clean, 30% data': pd.concat([rd('grokking_wake_sleep.tsv', frac=.3), rd('grokking_baselines_clean30.tsv')]),
    'exception, 30% data': rd('grokking_baselines_exc30.tsv'),
}
OURS, THEIRS = ('sleep', 'memo_rel', 'memo_sleep'), ('nuc', 'grokfast')
for name, r in tasks.items():
    if r.empty: continue
    r = r.copy(); r['t_test_c'] = r.t_test.fillna(STEPS); r['sel'] = r.t_val.fillna(2 * STEPS)
    m = r.groupby(['method', 'hp']).agg(sel=('sel', 'mean'), val=('val_acc', 'mean'), n=('seed', 'size')).reset_index()
    best = m.sort_values(['method', 'sel', 'val'], ascending=[True, True, False]).groupby('method').head(1)
    s = r.merge(best[['method', 'hp']], on=['method', 'hp'])
    tab = s.groupby('method').agg(hp=('hp', 'first'), n=('seed', 'size'), grokked=('t_test', 'count'),
                                  sustained=('stopped', lambda x: int((x < STEPS).sum())), t_test_median=('t_test_c', 'median'),
                                  test_acc=('test_acc', 'mean'), test_min=('test_acc', 'min'))
    if 'test_acc_abstractor' in s: tab['test_abstractor'] = s.groupby('method').test_acc_abstractor.mean()
    print(f'\n=== {name} ==='); print(tab.round(3).to_string())
    for a in OURS:
        for b in THEIRS + ('wd',):
            A = s[s.method == a].set_index('seed'); B = s[s.method == b].set_index('seed')
            if A.empty or B.empty: continue
            d = np.log2(A.t_test_c) - np.log2(B.t_test_c); e = A.test_acc - B.test_acc
            pd_ = stats.wilcoxon(d).pvalue if (d != 0).sum() else float('nan'); pe = stats.wilcoxon(e).pvalue if (e != 0).sum() else float('nan')
            print(f'  {a:10s} vs {b:8s}: time ratio {2 ** d.median():.2f} (faster {(d < 0).sum()}/{len(d)}, p={pd_:.2g});'
                  f' final test {e.mean():+.3f} (higher {(e > 0).sum()}/{len(e)}, p={pe:.2g})')
