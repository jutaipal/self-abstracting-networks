"""Allow a particular input to use a linear combination of general profiles."""
import csv
from pathlib import Path

import numpy as np

from layer import CASES, RANKS, evaluate
from pool import choose, pool, routing, sample, similarity

HERE = Path(__file__).resolve().parent


def candidates(w, se, source):
    """The same final estimator is used with and without signed pooling."""
    _, s, v = np.linalg.svd(source, full_matrices=False)
    for r in (*RANKS, len(s)):
        if r == len(s):
            # Explicit fallback to no sharing, even if source is deficient.
            g, diag = w, np.ones(w.shape[1])
        elif s[r-1] <= 1e-10:
            continue
        else:
            g = (w @ v[:r].T) @ v[:r]
            diag = (v[:r]**2).sum(0)
        sd = se * np.sqrt(diag)
        for z in (0., 2., 2.5, 3., 3.5, 4.):
            shared = g * (abs(g) > z * sd)
            private = np.where(abs(w - shared) > 4 * se, w - shared, 0.)
            yield shared + private, r, z, np.count_nonzero(private)


def estimate(w, val, se):
    p = routing(similarity(w, se), .3)
    signed = pool(w, se, p, z=3, exceptions=False)[0]
    gated = np.where(abs(w) > 2 * se, w, 0.)
    best = {}
    for label, source in [('gated', gated), ('signed', signed)]:
        for pred, rank, z, n in candidates(w, se, source):
            loss = np.mean((pred-val)**2)
            names = [label + '_span']
            if z == 0:
                names.append(label + '_linear')
            if rank == w.shape[1]:
                names.append('identity')
            for name in names:
                if name not in best or loss < best[name][0]:
                    best[name] = loss, pred, rank, z, n
    # Control for the extra denoising of the input to the spectral step.
    # With identity routing the same pooled shrinkage is just a 3-SE gate.
    for t in (0., 1.5, 2., 2.5, 3., 3.5, 4.):
        b = w * (abs(w) > t * se)
        for pred, rank, z, n in candidates(w, se, b):
            loss = np.mean((pred-val)**2)
            for name in (['adaptive', 'self_only'] if t == 3 else ['adaptive']):
                if name not in best or loss < best[name][0]:
                    best[name] = loss, pred, rank, z, n
    # Independent validation tuning of the earlier single-profile estimator.
    loss, pred, _, z, h, scale, e = choose(w, val, se)['signed']
    best['single'] = loss, pred, -1, z, np.count_nonzero(e)
    best['choice'] = min((best[x] for x in ('single', 'signed_span')), key=lambda x: x[0])
    return best


def run(path, seeds, cases=CASES + ('random_rare', 'mixed')):
    with path.open('w') as f:
        out = csv.writer(f, delimiter='\t', lineterminator='\n')
        out.writerow(['case', 'seed', 'method', 'rank', 'pooled_z', 'restored', 'nonzero',
                      'validation', 'risk', 'rare_mse', 'rare_recall',
                      'private_mse', 'null_mse', 'null_fp'])
        for case in cases:
            for seed in seeds:
                w, val, se, truth, rare, private = sample(seed, case)
                for name, (loss, pred, rank, z, n) in estimate(w, val, se).items():
                    scores = evaluate(pred, truth, rare, private)
                    out.writerow([case, seed, name, rank, z, n, np.count_nonzero(pred),
                                  *(f'{v:.9g}' for v in (loss, *scores))])
            print(case, 'done', flush=True)


if __name__ == '__main__':
    run(HERE / 'compose.tsv', range(8401, 8421))
