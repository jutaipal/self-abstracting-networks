"""Ick-triggered graph surgery: proposal/confirmation separated by independent data.

Toy known-feature sufficient-statistic model, not a trained neural network.
Three independently generated estimates per feature: discovery, confirmation, fitting.
A separate independent ground truth evaluates prediction. No oracle selection.
"""
import json
import numpy as np
from scipy.stats import norm

K = 40
ALPHA = 0.05
Z = float(norm.isf(ALPHA / (2 * K * K)))  # <= K^2 confirm tests, union bound
METHODS = ("frozen", "independent", "standard", "ick_first", "ick_guarded")
SCENARIOS = ("shared", "rare_exception", "continuous", "pure_noise", "discovery_spike", "batch_confounded")


def simulate(seed, scenario):
    rng = np.random.default_rng(seed)
    n = np.maximum(8, np.rint(960 / np.geomspace(1, 120, K))).astype(int)
    true = np.ones(K)
    if scenario == "shared":
        true[::9] = -1
        true[4::11] = 0
    elif scenario == "rare_exception":
        true[-3:] = [-2, 0, -2]
    elif scenario == "continuous":
        true = rng.normal(0, 1, K)
    elif scenario in ("pure_noise", "discovery_spike", "batch_confounded"):
        true[:] = 0
    else:
        raise ValueError(scenario)
    a, b, c = true + rng.normal(size=(3, K)) / np.sqrt(n)
    if scenario == "discovery_spike":
        a[-1] += 8  # isolated catastrophic measurement, not real mechanism
    if scenario == "batch_confounded":
        # Shared feature-specific technical batch distortion in discovery and
        # 'confirmation'; violates the necessary independence assumption.
        shared = np.zeros(K)
        shared[-3:] = [-2, -2, -2]
        a += shared
        b += shared
    return n, true, a, b, c


def fitting(n, a, b, c, method):
    estimates = np.empty(K)
    splits = [0]
    considered = [0]
    z = Z

    def recur(ids):
        weights = n[ids]
        estimates[ids] = np.average(c[ids], weights=weights)
        if ids.size == 1 or method == "frozen":
            return
        order = ids[np.argsort(a[ids])]
        candidates = []
        for cut in range(1, len(order)):
            left, right = order[:cut], order[cut:]
            nl, nr = n[left].sum(), n[right].sum()
            se = np.sqrt(1 / nl + 1 / nr)
            da = np.average(a[right], weights=n[right]) - np.average(a[left], weights=n[left])
            db = np.average(b[right], weights=n[right]) - np.average(b[left], weights=n[left])
            # Conventional discovery: confidence-weighted contrast.
            # Ick discovery: large conditional effect even if rare.
            score = abs(da) / se if method == "standard" else abs(da)
            candidates.append((score, cut, abs(db) / se, db, nl, nr))
        candidates.sort(key=lambda x: -x[0])
        considered[0] += len(candidates)
        if method in ("standard", "ick_first"):
            chosen = [candidates[0]]
        elif method == "ick_guarded":
            # A candidate may be explored freely; only statistically confirmed
            # choices can change the active representation. If multiple are
            # confirmed, prefer large confirmation-set expected loss reduction.
            valid = [x for x in candidates if x[2] > z]
            chosen = sorted(valid, key=lambda x: -((x[3]**2 - (1/x[4]+1/x[5])) * (x[4]*x[5]/(x[4]+x[5]))))[:1]
        else:
            raise ValueError(method)
        if chosen and chosen[0][2] > z:
            cut = chosen[0][1]
            splits[0] += 1
            recur(order[:cut])
            recur(order[cut:])

    if method == "independent":
        return c.copy(), 0, 0
    recur(np.arange(K))
    return estimates, splits[0], considered[0]


def run(seed, scenario):
    n, truth, a, b, c = simulate(seed, scenario)
    out = {}
    rare = np.arange(K) >= 30
    for method in METHODS:
        pred, splits, considered = fitting(n, a, b, c, method)
        errs = abs(pred - truth)
        out[method] = dict(mse=float(np.mean((pred - truth)**2)),
                           rare_mse=float(np.mean((pred[rare] - truth[rare])**2)),
                           catastrophic=float(np.mean(errs > 1)),
                           null_fp=float(np.mean(abs(pred[truth == 0]) > .5)) if (truth == 0).any() else None,
                           rare_recall=float(np.mean(errs[rare & (truth != 0)] < .5)) if (rare & (truth != 0)).any() else None,
                           splits=splits, candidates=considered)
    return out


def summarize(seeds=100):
    summary = {}
    for scenario in SCENARIOS:
        records = [run(s + 51000, scenario) for s in range(seeds)]
        summary[scenario] = {}
        for method in METHODS:
            summary[scenario][method] = {
                key: float(np.mean([r[method][key] for r in records if r[method][key] is not None]))
                for key in ("mse", "rare_mse", "catastrophic", "null_fp", "rare_recall", "splits", "candidates")
                if any(r[method][key] is not None for r in records)
            }
    return summary


if __name__ == "__main__":
    result = summarize()
    assert run(51042, "rare_exception") == run(51042, "rare_exception")
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump({"seed_range": [51000, 51099], "alpha": ALPHA, "z": Z,
                   "notes": "Known feature identities. Confirmation independent except deliberately confounded negative control.",
                   "results": result}, f, indent=2)
    for scenario in SCENARIOS:
        print(scenario)
        for m in METHODS:
            v = result[scenario][m]
            print(f"  {m:14s} MSE={v['mse']:.5f} rare={v['rare_mse']:.5f} catastrophe={v['catastrophic']:.4f} splits={v['splits']:.2f}")
