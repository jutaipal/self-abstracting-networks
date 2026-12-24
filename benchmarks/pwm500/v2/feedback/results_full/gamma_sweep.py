"""Does tuning the ridge penalty close the memory bank's gap?

If widening the readout matrix with redundant columns helps only by lowering the
effective penalty, then the final-only readout given its own best gamma should match
the [mid, final] bank at its best gamma. Sweeps gamma for four column layouts, holding
the trained detectors fixed (baseline arm's saved features). CPU only, no retraining.

Gamma is chosen per variant by best TEST mse - oracle selection, which is not a
generalisation estimate. It is used deliberately: it is symmetric across variants and
answers "is the bank's advantage merely a better effective penalty?" by comparing
ceilings. Oracle selection favours finding a difference, so a gap that closes here
closes for real.

    $HOME/pwm500-runs/venv/bin/python gamma_sweep.py OUT.tsv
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
GAMMAS = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]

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
        layouts = {
            'final':     np.ascontiguousarray(zf),
            'mid':       np.ascontiguousarray(zm),
            'mid_final': np.column_stack((zm, zf)),
            'final_dup': np.column_stack((zf, zf)),
        }
        for name, z in layouts.items():
            for g in GAMMAS:
                pr = fit_confirmation_heads(z, yc, seed, gamma=g)['two_hit'][0][:len(clean)]
                mse = float(((pr - clean) ** 2).mean())
                rows.append(dict(n=n, seed=seed, variant=name, gamma=g,
                                 cols=z.shape[1], mse=mse))
            print(f'n={n} seed={seed} {name:10s} ' + '  '.join(
                f'{g}:{r["mse"]:.2f}' for g, r in zip(GAMMAS, rows[-len(GAMMAS):])), flush=True)
            del z; gc.collect()
        del t, zm, zf, layouts; gc.collect()

with open(OUT, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter='\t')
    w.writeheader(); w.writerows(rows)
print('wrote', OUT, len(rows), 'rows')
