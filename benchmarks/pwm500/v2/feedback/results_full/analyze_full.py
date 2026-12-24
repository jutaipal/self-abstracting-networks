"""Analysis of the independent/full stage: per-arm means and paired exact tests.

Run on the machine holding the run outputs:
    python analyze_full.py ~/pwm500-v2-feedback/independent/full

Writes means_genuine.tsv, means_permuted.tsv and contrasts.tsv beside the outputs.
Paired exact sign-flip tests over the 8 seeds (minimum attainable p = 2/256 = 0.0078),
Benjamini-Hochberg across all contrasts. No test is run on an endpoint that is
constant, so the primary endpoint yields no contrasts at all (see RESULTS.md).
"""
import os, sys
import numpy as np, pandas as pd

d = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser('~/pwm500-v2-feedback/independent/full')
p = pd.read_csv(os.path.join(d, 'primary.tsv'), sep='\t')
assert p.is_primary.all(), 'primary.tsv should hold one primary row per fit'
S = 1 - 2 * ((np.arange(256)[:, None] >> np.arange(8)) & 1)

def exact_p(x):
    x = np.asarray(x, float); n = len(x); s = S[:2**n, :n]
    return float((np.abs(s @ x) / n >= abs(x.mean()) - 1e-12).mean())

GEN = ['rare_strong_sensitivity', 'rare_strong_found_spec95', 'rare_strong_ap',
       'common_strong_sensitivity', 'weak_sensitivity', 'specificity', 'clean_r2',
       'mse', 'false', 'best_epoch', 'wall_s']
g = p[p.perm == 0]
g.groupby(['n', 'arm'])[GEN].mean().round(4).to_csv(os.path.join(d, 'means_genuine.tsv'), sep='\t')
p[p.perm == 1].groupby(['n', 'arm'])[['rare_strong_ap', 'specificity', 'clean_r2']].mean().round(4) \
    .to_csv(os.path.join(d, 'means_permuted.tsv'), sep='\t')

# Does any arm's ranking statistic exceed its OWN permuted null? This is the check that
# decides whether rare_strong_ap may be read as mechanism recovery at all.
print('=== rare_strong_ap against its permuted null, paired per seed')
for n_, q in p.groupby('n'):
    for arm in sorted(q.arm.unique()):
        a = q[(q.arm == arm) & (q.perm == 0)].set_index('seed').rare_strong_ap
        b = q[(q.arm == arm) & (q.perm == 1)].set_index('seed').rare_strong_ap
        dif = (a - b).dropna()
        print(f'  n={n_:5d} {arm:24s} genuine {a.mean():.4f} permuted {b.mean():.4f} '
              f'diff {dif.mean():+.4f} p={exact_p(dif.values):.4f}')

rows = []
for metric in ('rare_strong_ap', 'weak_ap', 'common_strong_sensitivity', 'weak_sensitivity',
               'mse', 'clean_r2', 'specificity'):
    if metric not in p.columns:
        continue
    controls = ('baseline', 'two_hit') if metric == 'rare_strong_ap' else ('baseline',)
    for n_, q in p[p.perm == 0].groupby('n'):
        W = q.pivot(index='seed', columns='arm', values=metric)
        for ctrl in controls:
            for arm in [a for a in W.columns if a != ctrl]:
                dif = (W[arm] - W[ctrl]).dropna()
                rows.append((n_, metric, arm, ctrl, len(dif), round(W[ctrl].mean(), 4),
                             round(W[arm].mean(), 4), round(dif.mean(), 4),
                             int((dif < 0).sum()), exact_p(dif.values)))
r = pd.DataFrame(rows, columns='n metric arm control n_seeds control_mean arm_mean diff n_lower p'.split())
k = r.p.argsort().values
q = r.p.values[k] * len(r) / np.arange(1, len(r) + 1)
r.loc[k, 'q_BH'] = np.minimum(np.minimum.accumulate(q[::-1])[::-1], 1)
r.sort_values(['n', 'metric', 'arm']).to_csv(os.path.join(d, 'contrasts.tsv'), sep='\t', index=False)

# Grouping by what each arm actually switches on, rather than by arm name.
MEM = {'memory_two_hit', 'combined_feedback'}
FB = {'direct_feedback_two_hit', 'memory_feedback_two_hit', 'combined_feedback'}
gg = g.copy(); gg['feature_memory'] = gg.arm.isin(MEM); gg['grad_feedback'] = gg.arm.isin(FB)
print('\n=== by feature-memory bank'); print(gg.groupby(['n', 'feature_memory'])[['mse', 'clean_r2', 'rare_strong_sensitivity']].mean().round(4))
print('\n=== by gradient feedback');   print(gg.groupby(['n', 'grad_feedback'])[['mse', 'clean_r2', 'rare_strong_sensitivity']].mean().round(4))
print('\n=== overfitting');            print(g.groupby('n')[['best_epoch', 'epoch', 'val_best', 'val_final']].mean().round(3))
print('\n=== contrasts at q_BH < 0.10'); print(r[r.q_BH < 0.10].sort_values('p').to_string(index=False))
