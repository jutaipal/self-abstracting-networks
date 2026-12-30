#!/usr/bin/env python3
"""Direct Theory Verification & Counterexample Test for Pulsed Activation-Variance Contraction.

Tests the exact mechanistic deduction from the 240-run Wormhole bakeoff (PR #7):
  Hypothesis: The 11.6x decoy-trap escape speedup (t_85 = 210 vs 2450) was driven by
  PURE UNSUPERVISED pulsed hidden-activation variance contraction:
      L_var(t) = (beta(t) / (2 * N * H)) * sum_i ||h_i - h_bar||_2^2  ~  tr(W1 Sigma_X W1^T)
  with ZERO label information and ZERO off-diagonal covariance penalty.

  Transfer-Check Counterexample (reasoning_helper/AGENTS.md):
  Because L_var weights each input direction by its variance Sigma_X, it MUST:
    - Case 1 (Standard decoy regime, sigma_decoy=1.25 > sigma_core=1.0):
        Accelerate wormhole escape strongly (~10x faster than plain_adamw, beating constant push).
    - Case 2 (Variance-inverted counterexample, sigma_core=1.60 > sigma_decoy=0.55):
        LOSE its advantage or hurt core abstraction relative to plain_adamw, because high-variance
        contraction now attacks the true core features instead of the low-variance decoys!
"""

from __future__ import annotations

import ctypes
import json
import math
import multiprocessing as mp
import os
import random
import time

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PI = math.pi

import sys
sys.path.insert(0, THIS_DIR)
from run_wormhole_bakeoff import (
    ensure_compiled,
    load_lib,
    to_d,
    to_i32,
    init_seqtrap_lists,
    make_memorized_seqtrap,
    aggregate,
)

THEORY_ARMS = [
    "plain_adamw",
    "enc_fast_static_ratio",
    "actvar_const",           # Constant unsupervised hidden-variance contraction (beta_pull with 1 group!)
    "actvar_wave_only",       # Pulsed unsupervised hidden-variance contraction (constant LR, zero Push!)
    "actvar_wave_enc_fast",   # Pulsed unsupervised hidden-variance contraction + enc_fast ratio!
    "dropout_03",
]


def make_seqtrap_regime(Din: int, n_tr: int, n_te: int, seed: int,
                        core_scale: float, decoy_scale: float) -> dict:
    rng = random.Random(seed)
    def gen(n: int, noise_std: float):
        X = []; Y = []
        for _ in range(n):
            core_bin = [rng.choice([-1.0, 1.0]) for _ in range(4)]
            y = 1.2 * core_bin[0] * core_bin[1] + 1.0 * core_bin[2] * core_bin[3] + 0.6 * core_bin[0] * core_bin[2]
            y_obs = y + (rng.gauss(0.0, noise_std) if noise_std > 0.0 else 0.0)
            core_x = [c * core_scale for c in core_bin]
            flanks = []
            for j in range(Din - 4):
                if j < 4:
                    flanks.append(0.35 * core_bin[j] * decoy_scale + rng.gauss(0.0, decoy_scale))
                else:
                    flanks.append(rng.gauss(0.0, decoy_scale))
            X.extend(core_x + flanks)
            Y.append(y_obs)
        return X, Y

    tr_X, tr_Y = gen(n_tr, 0.05)
    te_X, te_Y = gen(n_te, 0.0)
    # Single group [0, 0, ..., 0] => add_push_pull_grad computes PURE UNSUPERVISED ||h_i - h_bar||^2!
    grp_one = [0] * n_tr
    mu_tr = sum(tr_Y) / n_tr; var_tr = sum((y - mu_tr) ** 2 for y in tr_Y) / n_tr
    mu_te = sum(te_Y) / n_te; var_te = sum((y - mu_te) ** 2 for y in te_Y) / n_te
    return {
        "n_tr": n_tr, "tr_X": tr_X, "tr_Y": tr_Y, "grp": grp_one, "var_tr": var_tr,
        "n_te": n_te, "te_X": te_X, "te_Y": te_Y, "var_te": var_te,
    }


def worker_theory(task):
    arm, regime_name, init_lists, data_d, Din, H, steps, base_lr, base_wd, seed = task
    lib = load_lib()
    w = {k: to_d(v) for k, v in init_lists.items()}
    g = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    m = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    v = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    null_ema = ctypes.cast(0, ctypes.POINTER(ctypes.c_double))
    tr_X, tr_Y, grp = to_d(data_d["tr_X"]), to_d(data_d["tr_Y"]), to_i32(data_d["grp"])
    te_X, te_Y = to_d(data_d["te_X"]), to_d(data_d["te_Y"])
    n_tr, n_te = data_d["n_tr"], data_d["n_te"]
    var_tr, var_te = data_d["var_tr"], data_d["var_te"]

    mse_tr = ctypes.c_double(0.0); mse_te = ctypes.c_double(0.0); gb2 = ctypes.c_double(0.0)
    best_r2 = -99.0; t_r2_85 = None; final_tr = 0.0; final_te = 0.0

    for t in range(1, steps + 1):
        frac = (t - 1) / max(1.0, float(steps - 1))
        sober = frac >= 0.78
        w_phase = (frac / 0.78) * 5.0 * PI if not sober else 0.0
        s2 = math.sin(w_phase) ** 2 if not sober else 0.0
        env = max(0.0, 1.0 - (frac / 0.78) ** 2) if not sober else 0.0

        lre = base_lr; lrd = base_lr
        wde = base_wd; wdd = base_wd
        p_drop = 0.0; beta_var = 0.0

        if arm == "dropout_03":
            p_drop = 0.30
        elif arm == "enc_fast_static_ratio":
            lre = base_lr * 1.65; lrd = base_lr * 0.35
            wde = base_wd / 1.65; wdd = base_wd / 0.35
        elif arm == "actvar_const":
            beta_var = 0.50
        elif arm == "actvar_wave_only":
            beta_var = 1.10 * env * s2
        elif arm == "actvar_wave_enc_fast":
            lre = base_lr * 1.65; lrd = base_lr * 0.35
            wde = base_wd / 1.65; wdd = base_wd / 0.35
            beta_var = 1.10 * env * s2

        lib.seqtrap_forward_backward(
            n_tr, Din, H, tr_X, tr_Y, grp, 1,
            w["W1"], w["b1"], w["W2"], w["b2"][0],
            p_drop, (seed * 1000003 + t) & 0xFFFFFFFFFFFFFFFF,
            beta_var, 0.0, 1,
            ctypes.byref(mse_tr), g["W1"], g["b1"], g["W2"], ctypes.byref(gb2),
        )
        g["b2"][0] = gb2.value
        lib.adamw_grokfast_step(len(w["W1"]), w["W1"], g["W1"], m["W1"], v["W1"], null_ema, lre, wde, 0.9, 0.98, 1e-8, t, 0.0, 0.0)
        lib.adamw_grokfast_step(len(w["b1"]), w["b1"], g["b1"], m["b1"], v["b1"], null_ema, lre, 0.0, 0.9, 0.98, 1e-8, t, 0.0, 0.0)
        lib.adamw_grokfast_step(len(w["W2"]), w["W2"], g["W2"], m["W2"], v["W2"], null_ema, lrd, wdd, 0.9, 0.98, 1e-8, t, 0.0, 0.0)
        lib.adamw_grokfast_step(1, w["b2"], g["b2"], m["b2"], v["b2"], null_ema, lrd, 0.0, 0.9, 0.98, 1e-8, t, 0.0, 0.0)

        if t % 40 == 0 or t == steps:
            lib.seqtrap_forward_backward(
                n_te, Din, H, te_X, te_Y, grp, 1,
                w["W1"], w["b1"], w["W2"], w["b2"][0],
                0.0, 1, 0.0, 0.0, 0, ctypes.byref(mse_te), g["W1"], g["b1"], g["W2"], ctypes.byref(gb2),
            )
            r2 = 1.0 - mse_te.value / var_te
            if r2 > best_r2: best_r2 = r2
            if t_r2_85 is None and r2 >= 0.85: t_r2_85 = t
            if t == steps:
                lib.seqtrap_forward_backward(
                    n_tr, Din, H, tr_X, tr_Y, grp, 1,
                    w["W1"], w["b1"], w["W2"], w["b2"][0],
                    0.0, 1, 0.0, 0.0, 0, ctypes.byref(mse_tr), g["W1"], g["b1"], g["W2"], ctypes.byref(gb2),
                )
                final_tr = 1.0 - mse_tr.value / var_tr; final_te = r2

    core_sq = 0.0; tot_sq = 1e-12; W1 = w["W1"]
    for k in range(H):
        for d in range(Din):
            val = W1[k * Din + d] ** 2
            tot_sq += val
            if d < 4: core_sq += val
    return (regime_name, arm, {
        "final_train_r2": round(final_tr, 4),
        "final_test_r2": round(final_te, 4),
        "best_test_r2": round(best_r2, 4),
        "abstracted_85": 1 if (t_r2_85 is not None) else 0,
        "t_r2_85": t_r2_85 if t_r2_85 is not None else steps,
        "core_weight_frac": round(core_sq / tot_sq, 4),
    })


def main():
    ensure_compiled()
    lib = load_lib()
    t0 = time.time()
    Din, H, n_tr, n_te, steps, seeds = 24, 64, 200, 400, 2400, 5

    regimes = [
        ("high_var_decoys_escape", 1.0, 1.25),   # Standard regime: sigma_decoy > sigma_core
        ("high_var_core_counterex", 1.60, 0.55), # Counterexample: sigma_core > sigma_decoy
    ]
    tasks = []
    traps = {r[0]: [] for r in regimes}
    results = {r[0]: {a: [] for a in THEORY_ARMS} for r in regimes}

    for rname, c_sc, d_sc in regimes:
        for s_idx in range(seeds):
            seed = 3000 + s_idx * 101
            dt = make_seqtrap_regime(Din, n_tr, n_te, seed, c_sc, d_sc)
            w0 = init_seqtrap_lists(Din, H, seed + 17)
            wt, tr0, te0 = make_memorized_seqtrap(lib, w0, dt, Din, H, pre_steps=300)
            traps[rname].append({"train_r2": round(tr0, 4), "test_r2": round(te0, 4)})
            for arm in THEORY_ARMS:
                tasks.append((arm, rname, wt, dt, Din, H, steps, 3.0e-3, 0.45, seed + 200))

    with mp.Pool(processes=4) as pool:
        for rname, arm, res in pool.imap_unordered(worker_theory, tasks):
            results[rname][arm].append(res)

    keys = ["final_train_r2", "final_test_r2", "best_test_r2", "abstracted_85", "t_r2_85", "core_weight_frac"]
    summaries = {r[0]: aggregate(results[r[0]], keys) for r in regimes}

    for rname, c_sc, d_sc in regimes:
        print(f"\n=== {rname} (sigma_core={c_sc}, sigma_decoy={d_sc}) | trap test_R2={[x['test_r2'] for x in traps[rname]]} ===")
        print(f"{'Arm':24s} | {'TrainR2':>7s} | {'TestR2':>13s} | {'BestR2':>6s} | {'Abs85':>5s} | {'t_85':>6s} | {'CoreFrac':>8s}")
        print("-" * 84)
        for a in THEORY_ARMS:
            s = summaries[rname][a]
            print(f"{a:24s} | {s['final_train_r2']['mean']:7.4f} | {s['final_test_r2']['mean']:+6.4f}±{s['final_test_r2']['std']:5.3f} | "
                  f"{s['best_test_r2']['mean']:+6.4f} | {s['abstracted_85']['mean']:5.2f} | {s['t_r2_85']['mean']:6.0f} | {s['core_weight_frac']['mean']:8.4f}")

    out_path = os.path.join(THIS_DIR, "actvar_theory_results.json")
    with open(out_path, "w") as f:
        json.dump({"elapsed_s": round(time.time() - t0, 1), "traps": traps, "summaries": summaries, "per_seed": results}, f, indent=2)
    print(f"\nSaved theory verification to {out_path} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
