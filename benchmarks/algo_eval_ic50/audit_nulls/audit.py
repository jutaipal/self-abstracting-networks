"""Independent CPU audit of Rung 1 at 1124e045. No solver or historical score changes.

Run from benchmarks/algo_eval_ic50/audit_nulls with Python 3.12 / NumPy 2.3.5.
The PWM sampler and ridge fit below are copied from ../eval_ic50.py.
Replicate make_problem in ../enumerate_algos.py with a 7-mer lookup table.
"""
import csv
from pathlib import Path
from typing import List, Tuple

import numpy as np


RC_IDX = np.array([3, 2, 1, 0], dtype=np.int64)


def pwm_to_logodds(probs: np.ndarray) -> np.ndarray:
    lo = np.log2(np.clip(probs, 1e-4, 1.0) / 0.25)
    # Zero-center per column so uniform background has mean score 0
    lo = lo - lo.mean(axis=0, keepdims=True)
    return lo.astype(np.float32)


def sample_distinct_pwms(
    n_motifs: int, width: int, rng: np.random.Generator, conc: float = 0.08
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample high-IC, pairwise-distinct PWMs (probabilities and centered log-odds)."""
    probs_list: List[np.ndarray] = []
    lo_list: List[np.ndarray] = []
    consensus_list: List[np.ndarray] = []
    attempts = 0
    while len(probs_list) < n_motifs:
        attempts += 1
        if attempts > n_motifs * 200:
            raise RuntimeError("Could not sample distinct PWMs")
        cols = rng.dirichlet(np.full(4, conc), size=width).T  # [4, W]
        # Ensure sharp consensus (at least width-1 columns with max prob >= 0.80)
        if np.sum(cols.max(axis=0) >= 0.80) < max(width - 1, 5):
            continue
        cons = cols.argmax(axis=0)
        rc_cons = RC_IDX[cons[::-1]]
        # Reject palindromes or near-duplicates against existing motifs (both strands)
        if np.sum(cons != rc_cons) < 2:
            continue
        too_close = False
        for prev in consensus_list:
            if np.sum(cons != prev) < 3 or np.sum(rc_cons != prev) < 3:
                too_close = True
                break
        if too_close:
            continue
        probs_list.append(cols.astype(np.float32))
        lo_list.append(pwm_to_logodds(cols))
        consensus_list.append(cons)
    return np.stack(probs_list, axis=0), np.stack(lo_list, axis=0)


def fit_oracle_ridge(
    occ_tr: np.ndarray, y_tr: np.ndarray, occ_va: np.ndarray, y_va: np.ndarray
) -> Tuple[np.ndarray, float]:
    """Known-PWM ridge oracle (information-theoretic / known-feature ceiling)."""
    x_tr = np.hstack([occ_tr, np.ones((len(occ_tr), 1), dtype=np.float32)])
    x_va = np.hstack([occ_va, np.ones((len(occ_va), 1), dtype=np.float32)])
    d = x_tr.shape[1]
    eye = np.eye(d, dtype=np.float64)
    eye[-1, -1] = 0.0
    xtx = x_tr.T.astype(np.float64) @ x_tr.astype(np.float64)
    xty = x_tr.T.astype(np.float64) @ y_tr.astype(np.float64)
    best_mse = float("inf")
    best_w = None
    for lam in (1e-3, 1e-2, 1e-1, 1.0, 10.0):
        w = np.linalg.solve(xtx + lam * eye, xty)
        mse = float(np.mean((x_va @ w - y_va) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_w = w
    return best_w.astype(np.float32), best_mse


def audit(m, seed):
    rng = np.random.default_rng(1000 + 10*m + seed)
    p, lo = sample_distinct_pwms(10+m, 7, rng)
    words = np.arange(4**7)
    digits = (words[:, None] >> (2*np.arange(7))) % 4
    def scores(x):
        return sum(lo[:, x[:, j], j].T for j in range(7))
    table = np.maximum(scores(digits), scores(3-digits[:, ::-1]))
    def scan(x):
        ids = np.lib.stride_tricks.sliding_window_view(x, 7, axis=1) @ (4**np.arange(7))
        return np.vstack([table[ids[i:i+128]].max(1) for i in range(0, len(x), 128)])
    bg = rng.integers(0, 4, (512, 80), dtype=np.int8)
    p99 = np.percentile(scan(bg), 99., axis=0)
    tau = (p99 + .22*np.maximum(lo.max(1).sum(1)-p99, 1.)).astype(np.float32)
    def occ(x):
        return (1/(1+np.exp(-2.5*(scan(x)-tau).astype(float)))).astype(np.float32)
    beta = np.array([2., -2.]*3 + [0.]*4 + [2.5, -2.5]* (m//2), np.float32)
    prob = np.array([.08]*6 + [.10]*4 + [.25]*m, np.float32)
    # Match rng.choice(p=...) cumulative probabilities and the per-site strand draw.
    cdf = (p/p.sum(axis=1, keepdims=True)).cumsum(axis=1, dtype=float)
    cdf /= cdf[:, -1:, :]
    def draw(k, n):
        u = rng.random((n, 8))
        x = (u[:, None, :7] >= cdf[k]).sum(1).astype(np.int8)
        return np.where(u[:, 7:] < .5, 3-x[:, ::-1], x)
    def sample(n, excluded=None):
        x = rng.integers(0, 4, (n, 80), dtype=np.int8)
        for k, chance in enumerate(prob):
            idx = np.flatnonzero(rng.random(n) < (0. if k == excluded else chance))
            if len(idx):
                starts = rng.integers(0, 74, size=len(idx))
                x[idx[:, None], starts[:, None]+np.arange(7)] = draw(k, len(idx))
        noise = rng.normal(0., .5 if excluded is None else 0., size=n).astype(np.float32)
        if excluded is not None:
            return x
        z = occ(x)
        return z, z@beta + noise
    tr, y = sample(2400)
    va, yv = sample(500)
    te, yt = sample(500)
    contrast = []
    for k in range(10):
        x = sample(100, k)
        a, b = x.copy(), x.copy()
        starts = rng.integers(0, 74, size=len(x))
        for i, j in enumerate(starts):
            instance = draw(k, 1)[0]
            a[i, j:j+7] = instance
            rng.shuffle(instance)
            b[i, j:j+7] = instance
        contrast.append(occ(a)-occ(b))
    delta = np.stack(contrast).astype(float)
    truth = (delta@beta).mean(1)
    direct = delta.mean(1).diagonal()*beta[:10]
    ridge, _ = fit_oracle_ridge(tr, y, va, yv)
    # Rows within each partition are IID under this simulator.
    perm, _ = fit_oracle_ridge(tr, rng.permutation(y), va, rng.permutation(yv))
    missing = beta.copy()
    missing[:6] = 0.
    # Post-hoc functional projection. Only the evaluator sees the true dictionary.
    # Fit all directions jointly to remove changes in other motifs from each contrast.
    # This describes behavior on the probe distribution, not model internals.
    design = delta.reshape(-1, len(beta))
    condition = np.linalg.cond(design)
    project = None
    if np.isfinite(condition) and condition <= 1e6:
        project = np.linalg.pinv(design)
    else:
        print(f"m={m} seed={seed}: projection unavailable, condition={condition}", flush=True)
    for name, w in [('truth', np.r_[beta, 0.]), ('ridge', ridge),
                    ('omit_rare', np.r_[missing, 0.]), ('shuffled', perm)]:
        diffs = delta@w[:-1]
        prediction = diffs.mean(1)
        slopes = np.full(len(beta), np.nan)
        projected = np.nan
        if project is not None:
            slopes = project@diffs.ravel()
            relative = slopes[:6]/beta[:6]
            projected = np.mean((relative >= .5) & (relative <= 1.5))
            if name == 'truth':
                np.testing.assert_allclose(slopes, beta, atol=1e-9, rtol=0)
        r2 = 1 - np.mean((te@w[:-1]+w[-1]-yt)**2)/np.var(yt)
        # Compare the full vector of 100 edit effects, in units of the change
        # from the target mechanism alone. No inversion or prediction-dependent cutoff.
        own = delta[np.arange(6), :, np.arange(6)] * beta[:6, None]
        denom = np.linalg.norm(own, axis=1)
        if np.any(denom <= 1e-8):
            raise ValueError("Uninformative rare probe")
        relative_error = np.linalg.norm((diffs-delta@beta)[:6], axis=1)/denom
        result = compare(prediction, truth)
        yield [m, seed, name, *result, r2, *truth, *direct[:6], *prediction,
               condition, projected, *slopes[:10], np.mean(relative_error<=.5), *relative_error]


def compare(pred, true):
    """First six are rare and last four are zero-coefficient edit targets."""
    raw = np.sqrt(np.mean(pred[6:]**2))
    error = np.sqrt(np.mean((pred[6:]-true[6:])**2))
    ratio = np.divide(pred[:6], true[:6], out=np.zeros(6), where=abs(true[:6])>1e-6)
    within = (ratio >= .5) & (ratio <= 1.5)
    def rec(noise):
        return np.mean(within & (abs(pred[:6]) > max(3*noise, .15)))
    return [raw, error, rec(raw), rec(error), np.clip(ratio, -.5, 1.5).mean(),
            np.sqrt(np.mean((pred[:6]-true[:6])**2))]


def main():
    with Path('../results/rung1_consolidate_m50.tsv').open() as f:
        ref = {(int(r['m_bg']), int(r['seed'])): r for r in csv.DictReader(f, delimiter='\t')
               if r['method']=='oracle_true_pwms'}
    assert set(ref)=={(m, s) for m in (0, 4, 16, 48) for s in (10, 11)}
    fields = ['m_bg','seed','model','raw_null_rms','null_error_rms','legacy_recall',
              'error_gate_recall','clipped_ratio','rare_delta_rmse','test_r2']
    fields += [f'{label}_{i}' for label,n in [('truth',10), ('direct',6), ('pred',10)] for i in range(n)]
    fields += ['condition', 'projected_recall'] + [f'slope_{i}' for i in range(10)]
    fields += ['paired_recall'] + [f'relative_error_{i}' for i in range(6)]
    with Path('audit.tsv').open('w', newline='') as f:
        out = csv.writer(f, delimiter='\t', lineterminator='\n')
        out.writerow(fields)
        for m, seed in [*sorted(ref), *((48,s) for s in [*range(100,116), *range(200,216), *range(300,316)])]:
            for row in audit(m, seed):
                if (m, seed) in ref and row[2]=='ridge':
                    keys = ['null_rms','rare_rec_frac','rare_mean_ratio','test_r2']
                    expected = [float(ref[m,seed][k]) for k in keys]
                    np.testing.assert_allclose([row[j] for j in (3,5,7,9)], expected, atol=0.0001, rtol=0)
                if row[2]=='truth':
                    assert row[4]==0 and row[8]==0
                out.writerow(row[:3] + [format(float(x),'.9g') for x in row[3:]])
            print(m, seed, 'ok', flush=True)


if __name__ == '__main__':
    main()
