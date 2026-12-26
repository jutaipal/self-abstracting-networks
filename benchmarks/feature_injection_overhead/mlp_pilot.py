#!/usr/bin/env python3
"""
mlp_pilot.py — Track-1 Neural Architecture Pilot for Feature-Injection Overhead
(Pure Python standard library, zero external deps).

Tests the neural consequences of the three information-theoretic laws proved in
jutaipal/reasoning_helper (research/feature-injection-overhead/feature_injection/):
  - Law 1 (blind internal weight overwrite): collateral damage to trained circuits
  - Law 2 (hard bottleneck): permanent DPI floor as N scales (Bitter Lesson crossover)
  - Law 3 (wide uncalibrated side-channel): p*m finite-sample wiring overhead
  - Constructive recipe (zero-init calibrated residual, p_cal = 1)
  - Shuffled-prior null control (permuted phi in zero-init residual)

Task: x ~ N(0, I_6), y = 1.5 * sign(x_0) + 1.5 * (x_1 * x_2) + eps (sigma = 0.3).
  - True coarse feature: phi(x) = sign(x_0) (100% true, misses x_1*x_2 interaction)
  - Hard-bottleneck DPI floor: Var(1.5*x_1*x_2) + 0.3^2 = 2.25 + 0.09 = 2.34
  - Irreducible noise floor: 0.09
"""

import json
import math
import os
import random


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def train_and_eval_mlp(X_tr, y_tr, X_te, y_te, phi_tr=None, phi_te=None,
                       hidden=16, epochs=220, lr=0.05, momentum=0.8, seed=0,
                       blind_overwrite=False, zero_init_res=False):
    rng = random.Random(seed)
    d_in = len(X_tr[0])
    scale = 1.0 / math.sqrt(d_in)
    W1 = [[rng.gauss(0.0, scale) for _ in range(d_in)] for _ in range(hidden)]
    b1 = [0.0] * hidden
    w2 = [rng.gauss(0.0, 1.0 / math.sqrt(hidden)) for _ in range(hidden)]
    b2 = 0.0
    alpha = 0.0  # zero-init calibrated scalar gate (p_cal = 1)

    vW1 = [[0.0] * d_in for _ in range(hidden)]
    vb1 = [0.0] * hidden
    vw2 = [0.0] * hidden
    vb2 = 0.0
    v_alpha = 0.0

    n = len(X_tr)
    for ep in range(epochs):
        gW1 = [[0.0] * d_in for _ in range(hidden)]
        gb1 = [0.0] * hidden
        gw2 = [0.0] * hidden
        gb2 = 0.0
        g_alpha = 0.0
        for i in range(n):
            xi = X_tr[i]
            h = [math.tanh(dot(W1[j], xi) + b1[j]) for j in range(hidden)]
            pred = dot(w2, h) + b2 + (alpha * phi_tr[i] if zero_init_res else 0.0)
            err = 2.0 * (pred - y_tr[i]) / n
            gb2 += err
            if zero_init_res:
                g_alpha += err * phi_tr[i]
            for j in range(hidden):
                gw2[j] += err * h[j]
                dh = err * w2[j] * (1.0 - h[j] * h[j])
                gb1[j] += dh
                for k in range(d_in):
                    gW1[j][k] += dh * xi[k]
        vb2 = momentum * vb2 + gb2
        b2 -= lr * vb2
        if zero_init_res:
            v_alpha = momentum * v_alpha + g_alpha
            alpha -= lr * v_alpha
        for j in range(hidden):
            vw2[j] = momentum * vw2[j] + gw2[j]
            w2[j] -= lr * vw2[j]
            vb1[j] = momentum * vb1[j] + gb1[j]
            b1[j] -= lr * vb1[j]
            for k in range(d_in):
                vW1[j][k] = momentum * vW1[j][k] + gW1[j][k]
                W1[j][k] -= lr * vW1[j][k]

        if blind_overwrite and ep == int(0.85 * epochs):
            for j in range(hidden // 4):
                W1[j] = [rng.gauss(0.0, 1.0) for _ in range(d_in)]
                w2[j] = rng.gauss(0.0, 1.0)

    tot = 0.0
    for i in range(len(X_te)):
        xi = X_te[i]
        h = [math.tanh(dot(W1[j], xi) + b1[j]) for j in range(hidden)]
        pred = dot(w2, h) + b2 + (alpha * phi_te[i] if zero_init_res else 0.0)
        tot += (pred - y_te[i]) ** 2
    return tot / len(X_te)


def main():
    d_in = 6
    N_te = 400
    n_seeds = 6
    all_regimes = {}

    for N_tr, epochs in [(80, 160), (400, 260)]:
        methods = {
            "e2e_baseline": [],
            "hard_bottleneck_L2": [],
            "blind_overwrite_L1": [],
            "wide_uncalibrated_side_L3": [],
            "zero_init_calibrated_res": [],
            "zero_init_shuffled_null": [],
        }
        for s in range(n_seeds):
            rng = random.Random(9000 + N_tr * 10 + s)

            def make_data(n):
                X, phi, y = [], [], []
                for _ in range(n):
                    x = [rng.gauss(0.0, 1.0) for _ in range(d_in)]
                    p = 1.0 if x[0] >= 0.0 else -1.0
                    yi = 1.5 * p + 1.5 * (x[1] * x[2]) + rng.gauss(0.0, 0.3)
                    X.append(x)
                    phi.append(p)
                    y.append(yi)
                return X, phi, y

            X_tr, phi_tr, y_tr = make_data(N_tr)
            X_te, phi_te, y_te = make_data(N_te)

            methods["e2e_baseline"].append(
                train_and_eval_mlp(X_tr, y_tr, X_te, y_te, epochs=epochs, seed=100 + s)
            )
            methods["hard_bottleneck_L2"].append(
                train_and_eval_mlp([[p] for p in phi_tr], y_tr, [[p] for p in phi_te], y_te,
                                   epochs=epochs, seed=100 + s)
            )
            methods["blind_overwrite_L1"].append(
                train_and_eval_mlp(X_tr, y_tr, X_te, y_te, epochs=epochs, seed=100 + s,
                                   blind_overwrite=True)
            )
            rng_w = random.Random(7700 + N_tr * 10 + s)
            X_tr_w = [x + [p] + [rng_w.gauss(0.0, 1.0) for _ in range(15)] for x, p in zip(X_tr, phi_tr)]
            X_te_w = [x + [p] + [rng_w.gauss(0.0, 1.0) for _ in range(15)] for x, p in zip(X_te, phi_te)]
            methods["wide_uncalibrated_side_L3"].append(
                train_and_eval_mlp(X_tr_w, y_tr, X_te_w, y_te, epochs=epochs, seed=100 + s)
            )
            methods["zero_init_calibrated_res"].append(
                train_and_eval_mlp(X_tr, y_tr, X_te, y_te, phi_tr=phi_tr, phi_te=phi_te,
                                   epochs=epochs, seed=100 + s, zero_init_res=True)
            )
            # Shuffled-prior null control
            rng_null = random.Random(3300 + N_tr * 10 + s)
            phi_tr_null = phi_tr[:]
            phi_te_null = phi_te[:]
            rng_null.shuffle(phi_tr_null)
            rng_null.shuffle(phi_te_null)
            methods["zero_init_shuffled_null"].append(
                train_and_eval_mlp(X_tr, y_tr, X_te, y_te, phi_tr=phi_tr_null, phi_te=phi_te_null,
                                   epochs=epochs, seed=100 + s, zero_init_res=True)
            )

        summary = {}
        for k, vals in methods.items():
            m = sum(vals) / len(vals)
            se = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) * (len(vals) - 1)))
            summary[k] = {"mean_test_mse": round(m, 4), "se": round(se, 4)}
        all_regimes[f"N_{N_tr}"] = summary

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(out_path, "w") as f:
        json.dump({
            "task": "y = 1.5*sign(x0) + 1.5*(x1*x2) + eps (sigma=0.3)",
            "dpi_floor": 2.34,
            "noise_floor": 0.09,
            "n_seeds": n_seeds,
            "regimes": all_regimes,
        }, f, indent=2)

    print("=== Track-1 MLP Bitter-Lesson Crossover (6 seeds, DPI floor=2.34, noise floor=0.09) ===")
    for reg, summary in all_regimes.items():
        print(f"  -- {reg} --")
        for k, v in summary.items():
            print(f"    {k:28s}: MSE = {v['mean_test_mse']:.4f} +/- {v['se']:.4f}")


if __name__ == "__main__":
    main()
