"""Symmetry-discovering sleep (dsleep) on multiplication and addition mod 59.
kappa = 0.1 was chosen on addition (analyze_msleep.py) and is not re-tuned here."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
R = Path(__file__).resolve().parents[1] / 'results'; STEPS = 20000
pd.set_option('display.width', 220)
def rd(name):
    f = R / name
    return pd.read_csv(f, sep='\t') if f.exists() else pd.DataFrame()
def table(r):
    r = r.copy(); r['t_c'] = r.t_test.fillna(STEPS); r['reached'] = r.t_test.notna(); r['held'] = r.stopped < STEPS
    return r, r.groupby('method').agg(n=('seed', 'size'), reached=('reached', 'sum'), held=('held', 'sum'),
                                      t_median=('t_c', 'median'), test=('test_acc', 'mean')).round(3)
def paired(r, a, b):
    A = r[r.method == a].set_index('seed'); B = r[r.method == b].set_index('seed'); idx = A.index.intersection(B.index)
    if not len(idx): return
    A, B = A.loc[idx], B.loc[idx]; oa, ob = int((A.reached & ~B.reached).sum()), int((~A.reached & B.reached).sum())
    pm = stats.binomtest(oa, oa + ob).pvalue if oa + ob else float('nan')
    print(f'  {a} vs {b}: n={len(idx)}, reached only {a} {oa}, only {b} {ob} (exact McNemar p={pm:.3g})')
for F in (30, 20):
    r = pd.concat([rd(f'grokking_dsleep_mul{F}.tsv'), rd(f'grokking_mul{F}_baselines.tsv')])
    if r.empty: continue
    r, t = table(r)
    print(f'\n=== multiplication, {F}% data ===  discovery notes (dsleep):', r[r.method == 'dsleep'].note.value_counts().to_dict())
    print(t.to_string())
    for b in ('msleep', 'sleep', 'nuc', 'wd'): paired(r, 'dsleep', b)
d = rd('grokking_dsleep_clean20.tsv')
if not d.empty:
    m = pd.concat([rd('grokking_msleep_clean20_s0to4.tsv'), rd('grokking_msleep_clean20_s5to14.tsv')])
    m = m[np.isclose(m.hp, .1)]
    r, t = table(pd.concat([d, m]))
    print('\n=== addition, 20% data: discovered basis (dsleep) vs given Fourier basis (msleep) ===  notes:', d.note.value_counts().to_dict())
    print(t.to_string()); paired(r, 'dsleep', 'msleep')
