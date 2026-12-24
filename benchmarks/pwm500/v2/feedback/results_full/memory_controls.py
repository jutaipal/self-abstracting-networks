"""Is the [mid, final] gain 'historical memory', or just more readout columns?

Holds the trained network fixed: baseline, two_hit and memory_two_hit share identical
detectors (feedback off, same init and batch order), so they differ only in what the
readout is handed. Recomputes the readout from the saved feature matrices with the
run's own fit_confirmation_heads, varying only the input columns.

    $HOME/pwm500-runs/venv/bin/python memory_controls.py [OUTDIR]

Variants (F = 628 detectors):
  final        [z_final]                 F     the baseline readout
  mid          [z_mid]                   F     mid-epoch features alone
  mid_final    [z_mid, z_final]         2F     the memory arm, recomputed
  final_dup    [z_final, z_final]       2F     column count alone, zero new information
  final_noise  [z_final+e, z_final]     2F     a second view, noise matched to ||z_mid - z_final||
  rand_proj    [z_final@R, z_final]     2F     same span, rotated; no new information
  avg_preds    mean of two readouts      F     ensembling instead of concatenation
"""
import os, sys, gc, json
import numpy as np, pandas as pd

R = os.path.expanduser('~/claude-science/self-abstracting-networks/benchmarks/pwm500')
for q in (R + '/v2/feedback', R + '/v2', R):
    if q not in sys.path:
        sys.path.insert(0, q)
from readout import fit_confirmation_heads

FULL = os.path.expanduser('~/pwm500-v2-feedback/independent/full')
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser('~/claude-science/full_results')
SEEDS = list(range(67001, 67009))
SIZES = [4096, 16384]

def load(seed, n, arm='baseline'):
    d = f'{FULL}/{seed}_{n}_0_{arm}'
    t = np.load(d + '/truth.npz')
    ep = sorted(int(f[1:-4]) for f in os.listdir(d) if f.startswith('e') and f.endswith('.npz'))
    return t, np.load(f'{d}/e{ep[0]}.npz')['z'], np.load(f'{d}/e{ep[1]}.npz')['z']

def score(z_all, y_conf, clean, seed):
    out = fit_confirmation_heads(z_all, y_conf, seed)
    return out['two_hit'][0][:len(clean)]

def mse_r2(pred, clean):
    mse = float(((pred - clean) ** 2).mean())
    var = float(((clean - clean.mean(0)) ** 2).mean())
    return mse, 1.0 - mse / var

rows = []
for n in SIZES:
    for seed in SEEDS:
        t, zm, zf = load(seed, n)
        cut = n // 2
        y_conf = t['y'][cut:]
        clean = t['clean']
        rng = np.random.default_rng([seed, n, 4242])
        # noise matched per column to how far mid sits from final
        sd = np.abs(zm - zf).std(axis=0).astype(np.float32)
        zn = zf + rng.standard_normal(zf.shape, dtype=np.float32) * sd
        Rm = np.linalg.qr(rng.standard_normal((zf.shape[1], zf.shape[1])))[0].astype(np.float32)
        variants = {
            'final':       lambda: zf,
            'mid':         lambda: zm,
            'mid_final':   lambda: np.column_stack((zm, zf)),
            'final_dup':   lambda: np.column_stack((zf, zf)),
            'final_noise': lambda: np.column_stack((zn, zf)),
            'rand_proj':   lambda: np.column_stack((zf @ Rm, zf)),
        }
        preds = {}
        for name, make in variants.items():
            z = make()
            preds[name] = score(z, y_conf, clean, seed)
            del z; gc.collect()
        preds['avg_preds'] = 0.5 * (preds['mid'] + preds['final'])
        for name, pr in preds.items():
            m, r2 = mse_r2(pr, clean)
            rows.append(dict(n=n, seed=seed, variant=name, mse=m, r2=r2,
                             cols=628 if name in ('final', 'mid', 'avg_preds') else 1256))
        print(f'n={n} seed={seed} ' + '  '.join(f'{k}={mse_r2(v, clean)[0]:.3f}' for k, v in preds.items()), flush=True)
        del t, zm, zf, zn, Rm, preds; gc.collect()

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, 'memory_controls_raw.tsv'), sep='\t', index=False)

# paired exact sign-flip tests over the 8 seeds, each variant against final-only
S = 1 - 2 * ((np.arange(256)[:, None] >> np.arange(8)) & 1)
def exact_p(x):
    x = np.asarray(x, float); k = len(x); s = S[:2**k, :k]
    return float((np.abs(s @ x) / k >= abs(x.mean()) - 1e-12).mean())

out = []
for n, q in df.groupby('n'):
    W = q.pivot(index='seed', columns='variant', values='mse')
    for v in [c for c in W.columns if c != 'final']:
        dif = (W[v] - W['final']).dropna()
        out.append(dict(n=n, variant=v, cols=int(q[q.variant == v].cols.iloc[0]),
                        final_mse=round(W['final'].mean(), 4), variant_mse=round(W[v].mean(), 4),
                        diff=round(dif.mean(), 4), n_better=int((dif < 0).sum()),
                        p=exact_p(dif.values)))
c = pd.DataFrame(out)
k = c.p.argsort().values
qq = c.p.values[k] * len(c) / np.arange(1, len(c) + 1)
c.loc[k, 'q_BH'] = np.minimum(np.minimum.accumulate(qq[::-1])[::-1], 1)
c.to_csv(os.path.join(OUT, 'memory_controls.tsv'), sep='\t', index=False)
print('\n=== test MSE against final-only readout (lower is better)')
print(c.sort_values(['n', 'diff']).to_string(index=False))
