"""Diagnostic for the additive two-context MR004 benchmark. See README.md."""
import csv
import os
from pathlib import Path
import sys
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '2'
import numpy as np
from scipy.special import expit
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from numpy_reference import (K,M,V,POW,canon,construct,design,feats,gen,grow,
                             matrix,pairs_test,truth)

def audit(seed, metrics, coverage):
    r, pwm, p, beta, gate, pairs, gamma = construct(seed)
    gamma[:] = 0
    lo = np.log2(np.maximum(pwm, 1e-5) / .25)
    f = (lo - lo.max(1, keepdims=True)).astype('f')
    x, c = gen(r, 9500, pwm, p, pairs)
    w = np.arange(V)
    digits = (w[:, None] // POW) % 4
    rev = (3 - digits[:, ::-1]) @ POW
    scores = np.zeros((V, M), dtype='f')
    for j in range(K):
        scores += f[:, digits[:, j], j].T
    scores = np.maximum(scores, scores[rev])

    def affinity(x):
        keys = np.lib.stride_tricks.sliding_window_view(x, K, axis=1) @ POW
        peak = np.concatenate([scores[z].max(1) for z in np.array_split(keys, 40)])
        return expit(3 * (peak + 1.5))

    a = affinity(x)
    t = truth(a, c, beta, gate, pairs, gamma)
    y = t + r.normal(0, 2, len(x))
    ab, c1, _ = pairs_test(r, pwm, p, pairs)
    a0, a1 = map(affinity, ab[:2])
    td = truth(a1, c1, beta, gate, pairs, gamma) - truth(a0, c1, beta, gate, pairs, gamma)
    X = matrix(np.vstack([x, ab[0], ab[1]])).tocsc()
    selected = grow(X[:4500], y[:4500], c[:4500], 'supported')
    members = set().union(*selected)
    single = [(int(k),) for k in canon(np.argmax(pwm, axis=1) @ POW)]
    # Four major variants per PWM, occasionally three after strand collapse.
    groups = [tuple(np.flatnonzero((w < rev) & (col > -1.5))) for col in scores.T]
    assert all(1 <= len(g) <= 4 for g in groups)
    for j, g in enumerate(groups):
        coverage.writerow([seed, j+1, int(beta[j] != 0), len(g), len(members.intersection(g))])

    def report(name, H):
        A = design(H, np.r_[c, c1, c1])
        models = [Ridge(alpha=l).fit(A[:6000], y[:6000]) for l in (1, 5, 20, 80)]
        model = min(models, key=lambda z: np.mean((z.predict(A[6000:7500])-y[6000:7500])**2))
        pred = model.predict(A)
        delta = pred[9500+len(c1):] - pred[9500:9500+len(c1)]
        rows, null = [], []
        for j in range(M):
            for k in (0, 1):
                ix = (np.arange(len(td))//32 == j) & (c1 == k)
                u, v = td[ix], delta[ix]
                if not beta[j]:
                    null.append(np.mean((u-v)**2))
                if beta[j] and gate[j] in (0, k+1):
                    ratio = v.mean()/u.mean() if abs(u.mean()) > 1e-8 else np.nan
                    rows.append([j, .5 <= ratio <= 1.5, 1-np.mean((u-v)**2)/max(np.mean(u*u), 1e-6)])
        rows = np.array(rows)
        rare = rows[rows[:, 0] >= 72]
        out = [seed, name, H.shape[1], model.alpha, int(rows[:,1].sum()), len(rows),
               int(rare[:,1].sum()), len(rare), rare[:,2].mean(),
               np.mean((pred[7500:9500]-t[7500:])**2), np.mean(null)]
        metrics.writerow(out)
        print(*out, flush=True)

    report('discovered', feats(X, selected))
    report('known_consensus', feats(X, single))
    report('known_variants_separate', feats(X, [(k,) for g in groups for k in g]))
    report('known_families_if_hit', feats(X, [g for g in groups if members.intersection(g)]))
    report('known_families', feats(X, groups))
    report('known_pwm', np.vstack([a, a0, a1]))

with open('metrics.tsv', 'w', newline='') as mf, open('coverage.tsv', 'w', newline='') as cf:
    metrics, coverage = (csv.writer(f, delimiter='\t', lineterminator='\n') for f in (mf, cf))
    metrics.writerow('seed model channels alpha recovered total rare_recovered rare_total rare_skill excess_mse null_mse'.split())
    coverage.writerow('seed rank active unique_major_variants selected_major_variants'.split())
    for seed in range(42006, 42011):
        audit(seed, metrics, coverage)

