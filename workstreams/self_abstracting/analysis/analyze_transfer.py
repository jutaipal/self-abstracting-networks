"""Analyse grokking_transfer runs: does a building block abstracted on addition make
subtraction (shared Fourier basis) learnable from less data, and not multiplication?"""
import numpy as np, pandas as pd
from scipy import stats
R = str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'results') + '/'; STEPS = 10000
pd.set_option('display.width', 250)
p1 = pd.read_csv(R + 'grokking_transfer_sub30_phase1.tsv', sep='\t')
print('phase 1 (addition, 50% data), per source:')
print(p1.groupby('source').agg(n=('seed', 'size'), t_test_median=('t_test', 'median'), test=('test_acc', 'mean'),
                               fourier5=('fourier_top5', 'mean'), eff_rank=('eff_rank_E', 'mean')).round(3).to_string())
def summary(f):
    try: r = pd.read_csv(R + f, sep='\t')
    except FileNotFoundError: return None
    r['cfg'] = np.where(r.source == 'scratch', 'scratch', r.source + ':' + r.init)
    r['reached'] = r.t_test.notna(); r['held'] = r.stopped < STEPS; r['t_c'] = r.t_test.fillna(STEPS)
    return r
def paired(r, a, b):
    A = r[r.cfg == a].set_index('seed'); B = r[r.cfg == b].set_index('seed'); idx = A.index.intersection(B.index)
    A, B = A.loc[idx], B.loc[idx]
    oa, ob = int((A.reached & ~B.reached).sum()), int((~A.reached & B.reached).sum())
    pm = stats.binomtest(oa, oa + ob).pvalue if oa + ob else float('nan')
    d = np.log2(A.t_c) - np.log2(B.t_c); pw = stats.wilcoxon(d).pvalue if (d != 0).sum() else float('nan')
    return f'{a} vs {b}: reached only-first {oa}, only-second {ob} (McNemar p={pm:.3g}); time ratio {2 ** d.median():.2f} (Wilcoxon p={pw:.3g})'
for f in ('grokking_transfer_sub30.tsv', 'grokking_transfer_sub20.tsv', 'grokking_transfer_sub10.tsv', 'grokking_transfer_mul30.tsv'):
    r = summary(f)
    if r is None: continue
    print(f'\n=== {f} ===')
    print(r.groupby('cfg').agg(n=('seed', 'size'), reached=('reached', 'sum'), held=('held', 'sum'), t_median=('t_c', 'median'),
                               test=('test_acc', 'mean')).round(3).to_string())
    for src in ('wd', 'sleep', 'nuc'):
        print('  ' + paired(r, f'{src}:emb', 'scratch')); print('  ' + paired(r, f'{src}:emb', f'{src}:emb_perm'))
        print('  ' + paired(r, f'{src}:emb_frozen', f'{src}:emb'))
    for a, b in (('nuc:emb', 'sleep:emb'), ('nuc:emb', 'wd:emb'), ('sleep:emb', 'wd:emb'), ('nuc:emb_frozen', 'sleep:emb_frozen'), ('nuc:emb_frozen', 'wd:emb_frozen')):
        print('  ' + paired(r, a, b))
    m = r[r.init.isin(['emb', 'emb_frozen'])].merge(p1[['seed', 'source', 'fourier_top5']].rename(columns={'fourier_top5': 'f1'}), on=['seed', 'source'])
    rho = stats.spearmanr(m.f1, m.t_c)
    print(f'  phase-1 Fourier concentration vs phase-2 time (transferred runs): Spearman rho={rho.statistic:.2f}, p={rho.pvalue:.3g}')
