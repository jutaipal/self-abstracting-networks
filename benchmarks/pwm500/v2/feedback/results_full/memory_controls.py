"""Is the [mid, final] gain historical memory, or just more readout columns?

baseline, two_hit and memory_two_hit share identical trained detectors (feedback off,
same init and batch order), so they differ only in what the readout receives. This
recomputes the readout from the saved feature matrices using the run's own
fit_confirmation_heads, varying only the input columns. Validated to reproduce the
recorded values exactly (seed 67001, n=16384: final-only 58.9434 = recorded two_hit;
[mid,final] 54.3774 = recorded memory_two_hit).

    $HOME/pwm500-runs/venv/bin/python memory_controls.py OUT.tsv
"""
import sys, os, gc, csv, re
import numpy as np

R = os.path.expanduser('~/claude-science/self-abstracting-networks/benchmarks/pwm500')
for q in (R + '/v2/feedback', R + '/v2', R):
    if q not in sys.path:
        sys.path.insert(0, q)
from readout import fit_confirmation_heads

FULL = os.path.expanduser('~/pwm500-v2-feedback/independent/full')
OUT = sys.argv[1]
SEEDS = list(range(67001, 67009))
SIZES = [4096, 16384]
WIDE = ('mid_final', 'final_dup', 'final_noise', 'rand_proj')

def predict(z_all, y_conf, n_clean, seed):
    return fit_confirmation_heads(z_all, y_conf, seed)['two_hit'][0][:n_clean]

rows = []
for n in SIZES:
    for seed in SEEDS:
        d = f'{FULL}/{seed}_{n}_0_baseline'
        t = np.load(d + '/truth.npz')
        ep = sorted(int(m.group(1)) for m in (re.fullmatch(r'e(\d+)\.npz', f) for f in os.listdir(d)) if m)
        zm = np.load(f'{d}/e{ep[0]}.npz')['z']
        zf = np.load(f'{d}/e{ep[1]}.npz')['z']
        yc = t['y'][n // 2:]
        clean = t['clean']
        var = float(((clean - clean.mean(0)) ** 2).mean())
        rng = np.random.default_rng([seed, n, 4242])
        sd = np.abs(zm - zf).std(axis=0).astype(np.float32)   # match how far mid sits from final
        zn = zf + rng.standard_normal(zf.shape, dtype=np.float32) * sd
        Rm = np.linalg.qr(rng.standard_normal((zf.shape[1], zf.shape[1])))[0].astype(np.float32)
        make = {
            'final':       lambda: zf,
            'mid':         lambda: zm,
            'mid_final':   lambda: np.column_stack((zm, zf)),
            'final_dup':   lambda: np.column_stack((zf, zf)),
            'final_noise': lambda: np.column_stack((zn, zf)),
            'rand_proj':   lambda: np.column_stack((zf @ Rm, zf)),
        }
        pr = {}
        for name, f in make.items():
            z = f()
            pr[name] = predict(z, yc, len(clean), seed)
            del z; gc.collect()
        pr['avg_preds'] = 0.5 * (pr['mid'] + pr['final'])
        for name, v in pr.items():
            m = float(((v - clean) ** 2).mean())
            rows.append(dict(n=n, seed=seed, variant=name, cols=1256 if name in WIDE else 628,
                             mse=m, r2=1.0 - m / var))
        print(f'n={n} seed={seed} ' + '  '.join(
            f'{k}={float(((v - clean) ** 2).mean()):.3f}' for k, v in pr.items()), flush=True)
        del t, zm, zf, zn, Rm, pr; gc.collect()

with open(OUT, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter='\t')
    w.writeheader(); w.writerows(rows)
print('wrote', OUT, len(rows), 'rows')
