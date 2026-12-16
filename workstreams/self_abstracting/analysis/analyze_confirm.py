"""Clean task, 30% data: sleep (lam .6) vs nuclear-norm decay (mu 10) vs weight decay (wd 1).
Settings were chosen on seeds 0-4; seeds 5-19 are an out-of-sample check."""
import numpy as np, pandas as pd
from scipy import stats
R = str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'results') + '/'; STEPS = 20000
w = pd.read_csv(R + 'grokking_wake_sleep.tsv', sep='\t'); w = w[np.isclose(w.frac, .3)]
old = pd.concat([w[(w.method == 'sleep') & np.isclose(w.hp, .6)], w[(w.method == 'wd') & np.isclose(w.hp, 1.)]])
b = pd.read_csv(R + 'grokking_baselines_clean30.tsv', sep='\t'); old = pd.concat([old, b[(b.method == 'nuc') & np.isclose(b.hp, 10.)]])
new = pd.read_csv(R + 'grokking_baselines_clean30_seeds5to19.tsv', sep='\t')
cols = ['seed', 'method', 'hp', 't_test', 'stopped', 'test_acc']
for label, r in (('seeds 5-19 (new)', new[cols]), ('all seeds 0-19', pd.concat([old[cols], new[cols]]))):
    r = r.copy(); r['t_c'] = r.t_test.fillna(STEPS); r['grok'] = r.t_test.notna(); r['held'] = r.stopped < STEPS
    print(f'\n=== {label} ===')
    print(r.groupby('method').agg(n=('seed', 'size'), grokked=('grok', 'sum'), held=('held', 'sum'), t_median=('t_c', 'median'),
                                  test_mean=('test_acc', 'mean'), test_ge95=('test_acc', lambda x: int((x >= .95).sum()))).round(3).to_string())
    for a, c in (('sleep', 'nuc'), ('sleep', 'wd'), ('nuc', 'wd')):
        A = r[r.method == a].set_index('seed'); B = r[r.method == c].set_index('seed'); A, B = A.loc[B.index.intersection(A.index)], B.loc[B.index.intersection(A.index)]
        only_a = int((A.grok & ~B.grok).sum()); only_b = int((~A.grok & B.grok).sum())
        p_mc = stats.binomtest(only_a, only_a + only_b).pvalue if only_a + only_b else float('nan')
        d = np.log2(A.t_c) - np.log2(B.t_c); p_t = stats.wilcoxon(d).pvalue if (d != 0).sum() else float('nan')
        e = A.test_acc - B.test_acc; p_e = stats.wilcoxon(e).pvalue if (e != 0).sum() else float('nan')
        print(f'  {a} vs {c}: grokked only {a} {only_a}, only {c} {only_b} (exact McNemar p={p_mc:.3g}); '
              f'time ratio {2 ** d.median():.2f} (p={p_t:.3g}); final test {e.mean():+.3f} (p={p_e:.3g})')
