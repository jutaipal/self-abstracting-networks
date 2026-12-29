"""Fast exact vectorized empirical verification of Law 2 (Zero-Val-Peeking Warp Kraft Accounting):
Tests ALL THREE predictions of Law 2 (`WormholeFluidAndRoleTheory.lean` Theorems 6–9) across
200 pure-null corpora AND 100 weak-barrier signal corpora (`d = 200` internal warp candidates,
`W = 8` warp excursions -> 1,600 total internal candidate evaluations per run!):
  1. `Unguarded_FixedGate_Warp` (val-peeking with fixed 3.0-bit margin): violates FWER severely
     and degrades held-out test MSE on nulls.
  2. `ValPeeking_NaiveKraft_Warp` (val-peeking with honest union bound over M=200 -> ~15.0 bits):
     controls null FWER cleanly, BUT hits a statistical pricing wall on weak/rare ~11-bit barriers!
  3. `Law2_ZeroValPeek_Kraft_Warp` (runs entire M=200 search strictly on TRAIN, submits ONLY
     K_out=1 crystallized endpoint to unwarped VAL -> ~7.3 bits): achieves <=5% null FWER AND
     tunnels through the pricing wall with high escape rate on weak/rare barriers!
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

OUT_JSON = Path(__file__).resolve().parent / "results" / "wormhole_fluid_crystallizer_results.json"


def kraft_warp_bits(k_out: int, warp_idx: int, alpha_warp: float = 0.05) -> float:
    u_k = 1.0 / float(max(warp_idx, 1) * (max(warp_idx, 1) + 1))
    return math.log2(2.0 * max(int(k_out), 1) / max(float(alpha_warp) * u_k, 1e-12))


def run_law2_stress_test(
    n_nulls: int = 200,
    n_barriers: int = 100,
    d_warp: int = 200,
    n_warps: int = 8,
    n_tr: int = 320,
    n_va: int = 160,
    n_te: int = 400,
) -> dict:
    modes = ("unguarded_fixed", "val_peeking_kraft", "law2_zero_val_peek_kraft")

    def _eval_one(rng: np.random.Generator, has_barrier: bool) -> dict:
        # True barrier: 1 rare sparse interaction feature (index 0, active in 12% of samples with beta=1.35 -> ~11 bits on val!)
        X_tr = rng.normal(0.0, 1.0, size=(n_tr, d_warp))
        X_va = rng.normal(0.0, 1.0, size=(n_va, d_warp))
        X_te = rng.normal(0.0, 1.0, size=(n_te, d_warp))
        # Make feature 0 a rare epistatic barrier indicator (12% active)
        b_tr = (rng.random(n_tr) < 0.12).astype(np.float64)
        b_va = (rng.random(n_va) < 0.12).astype(np.float64)
        b_te = (rng.random(n_te) < 0.12).astype(np.float64)
        X_tr[:, 0] = (b_tr - b_tr.mean()) / max(b_tr.std(), 1e-6)
        X_va[:, 0] = (b_va - b_va.mean()) / max(b_va.std(), 1e-6)
        X_te[:, 0] = (b_te - b_te.mean()) / max(b_te.std(), 1e-6)

        beta_true = 0.34 if has_barrier else 0.0  # R^2 ~ 0.10 -> ~11.5 bits on N_va=160!
        y_tr = beta_true * X_tr[:, 0] + rng.normal(0.0, 1.0, size=n_tr)
        y_va = beta_true * X_va[:, 0] + rng.normal(0.0, 1.0, size=n_va)
        y_te = beta_true * X_te[:, 0] + rng.normal(0.0, 1.0, size=n_te)

        # Standardize columns on train
        mu_x = X_tr.mean(axis=0)
        sd_x = np.maximum(X_tr.std(axis=0), 1e-6)
        X_tr = (X_tr - mu_x) / sd_x
        X_va = (X_va - mu_x) / sd_x
        X_te = (X_te - mu_x) / sd_x
        y_mu = y_tr.mean()
        y_tr_c = y_tr - y_mu
        y_va_c = y_va - y_mu
        y_te_c = y_te - y_mu

        # Precompute 1D ridge-fit slopes strictly on TRAIN for all d_warp candidates: w_j = (x_j^T y) / (x_j^T x_j + 2)
        denom = np.sum(X_tr ** 2, axis=0) + 2.0
        w_tr_all = (X_tr.T @ y_tr_c) / denom  # (d_warp,)
        # Train RSS reduction (for Law 2 train-only endpoint selection — ZERO val peeking!)
        pred_tr_all = X_tr * w_tr_all[None, :]
        rss_tr_all = np.sum((y_tr_c[:, None] - pred_tr_all) ** 2, axis=0)
        # Val RSS reduction (only touched on val for peeking modes, or ONLY at index j_star for Law 2!)
        rss_va_0 = float(np.sum(y_va_c ** 2))
        pred_va_all = X_va * w_tr_all[None, :]
        rss_va_all = np.sum((y_va_c[:, None] - pred_va_all) ** 2, axis=0)
        gain_va_all = 0.5 * n_va * np.log2(np.maximum(rss_va_0, 1e-12) / np.maximum(rss_va_all, 1e-12))
        mse_te_0 = float(np.mean(y_te_c ** 2))

        # Partition d_warp=200 candidates across W=8 warps (25 new candidates explored per warp!)
        # For signal runs, place the true barrier feature 0 inside warp 2!
        perm = rng.permutation(np.arange(1, d_warp))
        chunks = np.array_split(perm, n_warps)
        if has_barrier:
            chunks[1] = np.concatenate([[0], chunks[1]])
        else:
            chunks[0] = np.concatenate([[0], chunks[0]])

        out = {}
        for m in modes:
            accepted = False
            chosen_j = -1
            for w_i, idx_w in enumerate(chunks, start=1):
                if m == "unguarded_fixed":
                    # Peeks at val across all candidates in warp w_i, fixed 3.0-bit margin
                    j_best = int(idx_w[int(np.argmax(gain_va_all[idx_w]))])
                    if float(gain_va_all[j_best]) > 3.0:
                        accepted = True; chosen_j = j_best; break
                elif m == "val_peeking_kraft":
                    # Peeks at val across all M_w candidates -> honest union bound over len(idx_w)
                    j_best = int(idx_w[int(np.argmax(gain_va_all[idx_w]))])
                    req = kraft_warp_bits(k_out=len(idx_w) * n_warps, warp_idx=w_i, alpha_warp=0.05)
                    if float(gain_va_all[j_best]) > req:
                        accepted = True; chosen_j = j_best; break
                else:  # law2_zero_val_peek_kraft
                    # Searches all candidates STRICTLY on TRAIN (zero val peeking!), submits ONLY K_out=1!
                    j_train = int(idx_w[int(np.argmin(rss_tr_all[idx_w]))])
                    req = kraft_warp_bits(k_out=1, warp_idx=w_i, alpha_warp=0.05)
                    if float(gain_va_all[j_train]) > req:
                        accepted = True; chosen_j = j_train; break

            if accepted:
                mse_te = float(np.mean((y_te_c - w_tr_all[chosen_j] * X_te[:, chosen_j]) ** 2))
            else:
                mse_te = mse_te_0
            out[m] = {
                "accepted": accepted,
                "found_true": bool(accepted and chosen_j == 0),
                "delta_test_mse": mse_te - mse_te_0,
            }
        return out

    null_agg = {m: {"fp": 0, "dmse": []} for m in modes}
    for i in range(n_nulls):
        r = _eval_one(np.random.default_rng(10000 + i), has_barrier=False)
        for m in modes:
            if r[m]["accepted"]: null_agg[m]["fp"] += 1
            null_agg[m]["dmse"].append(r[m]["delta_test_mse"])

    sig_agg = {m: {"esc": 0, "true_rec": 0, "dmse": []} for m in modes}
    for i in range(n_barriers):
        r = _eval_one(np.random.default_rng(20000 + i), has_barrier=True)
        for m in modes:
            if r[m]["accepted"]: sig_agg[m]["esc"] += 1
            if r[m]["found_true"]: sig_agg[m]["true_rec"] += 1
            sig_agg[m]["dmse"].append(r[m]["delta_test_mse"])

    res = {"null_200": {}, "weak_barrier_100": {}}
    print("=== Law 2 Vectorized Stress Test (d=200 warp candidates, W=8 warps) ===")
    for m in modes:
        res["null_200"][m] = {
            "fwer": round(null_agg[m]["fp"] / float(n_nulls), 4),
            "mean_test_mse_penalty": round(float(np.mean(null_agg[m]["dmse"])), 5),
        }
        res["weak_barrier_100"][m] = {
            "true_barrier_recovery": round(sig_agg[m]["true_rec"] / float(n_barriers), 4),
            "any_accept_rate": round(sig_agg[m]["esc"] / float(n_barriers), 4),
            "mean_test_mse_gain": round(float(-np.mean(sig_agg[m]["dmse"])), 5),
        }
        print(
            f"  [{m:24s}] 200-Null FWER={100*res['null_200'][m]['fwer']:5.1f}% (MSE pen={res['null_200'][m]['mean_test_mse_penalty']:+.5f}) "
            f"| 100-Barrier TrueRec={100*res['weak_barrier_100'][m]['true_barrier_recovery']:5.1f}% (MSE gain={res['weak_barrier_100'][m]['mean_test_mse_gain']:+.5f})"
        )
    return res


if __name__ == "__main__":
    r2 = run_law2_stress_test()
    with open(OUT_JSON, "r", encoding="utf-8") as f:
        d = json.load(f)
    d["track_2c_law2_vectorized_stress"] = r2
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2)
    print(f"Updated {OUT_JSON}")
