#!/usr/bin/env python3
"""Sharp Graph-Theoretic Ablation: Complete Graph (K_H) vs. Random Expander vs. Functional G_+ vs. Small-World G_SW.

Directly resolves the striking discovery from run_graph_wave_relax_study.py:
  - Functional Graph-Laplacian relaxation (G_+) beat plain_adamw and dropout_wave on S1 (+0.914),
    S2 (+0.995), and S3 equal-variance 36-decoy trap (+0.366; +0.404 with enc_fast!).
  - Yet random-graph Laplacian (sparse d=4 expander) beat G_+ on M2 ModAdd Escape (0.945 vs 0.883)
    and S1 (+0.933 vs +0.914)!

Critical Confound Controls (testing whether graph topology genuinely matters!):
  1. matched_wd_pulse:   Pull W1 toward ZERO (empty graph L = I) with the EXACT same gamma(t) wave!
                         Rules out generic norm shrinkage.
  2. complete_K_H_pull:  Complete graph K_H (pull every neuron toward global mean w_bar, L = I - (1/H)11^T)
                         with the exact same gamma(t) wave! Rules out trivial mean-field contraction.
  3. sparse_expander:    Sparse d=4 random expander graph Laplacian (re-wired periodically).
  4. functional_G_pos:   Sparse functional co-activity graph G_+ (high clustering, preserves separate mechanisms).
  5. small_world_G_sw:   Watts-Strogatz Small-World graph (0.75 * G_+ + 0.25 * sparse_expander) —
                         combines local community pooling (G_+) with guaranteed spectral gap (expander)!
  6. enc_fast + each of {complete_K_H, sparse_expander, functional_G_pos, small_world_G_sw}!
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time
from typing import List

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PI = math.pi
sys.path.insert(0, THIS_DIR)

from run_flowvar_and_phase_study import (
    to_d,
    to_i32,
    make_seqtrap_regime,
    init_seqtrap,
    make_memorized_seqtrap,
    make_modadd_split,
    init_modadd,
    make_memorized_modadd,
    ensure_compiled as ensure_flowvar_compiled,
    load_lib as load_flowvar_lib,
    agg,
)
from run_graph_wave_relax_study import ensure_compiled as ensure_gw_compiled, load_gw_lib

ARMS = [
    "plain_adamw",
    "matched_wd_pulse",          # Pull toward 0 with exact same gamma(t) wave (null 1: pure shrinkage)
    "complete_K_H_pull",         # Pull toward global mean w_bar with exact same gamma(t) (null 2: K_H)
    "sparse_expander_lap",       # Sparse d=4 random expander graph Laplacian
    "functional_G_pos_lap",      # Functional co-activity graph G_+ Laplacian
    "small_world_G_sw_lap",      # Watts-Strogatz Small-World (0.75 G_+ + 0.25 sparse expander)
    "enc_fast_complete_K_H",     # enc_fast + K_H mean-field pull
    "enc_fast_expander_lap",     # enc_fast + sparse expander
    "enc_fast_G_pos_lap",        # enc_fast + functional G_+
    "enc_fast_small_world_lap",  # enc_fast + Small-World G_sw
]


def make_sparse_expander_adj(H: int, deg: int, rng: random.Random) -> List[float]:
    A = [0.0] * (H * H)
    for k in range(H):
        nbrs = rng.sample([j for j in range(H) if j != k], min(deg, H - 1))
        for l in nbrs:
            A[k * H + l] = 1.0
            A[l * H + k] = 1.0
    return A


def apply_relax(lib, arm: str, H: int, D_row: int, A_pos, A_exp, gamma: float, W1, b1):
    if gamma <= 0.0:
        return
    if arm == "matched_wd_pulse":
        # Shrink toward 0 by (1 - gamma)
        s = 1.0 - gamma
        for i in range(H * D_row):
            W1[i] *= s
        for i in range(H):
            b1[i] *= s
    elif arm in ("complete_K_H_pull", "enc_fast_complete_K_H"):
        # Complete graph K_H: pull every row toward global mean w_bar
        w_bar = [0.0] * D_row
        b_bar = 0.0
        inv_H = 1.0 / float(H)
        for k in range(H):
            b_bar += b1[k]
            off = k * D_row
            for d in range(D_row):
                w_bar[d] += W1[off + d]
        b_bar *= inv_H
        for d in range(D_row):
            w_bar[d] *= inv_H
        for k in range(H):
            b1[k] = (1.0 - gamma) * b1[k] + gamma * b_bar
            off = k * D_row
            for d in range(D_row):
                W1[off + d] = (1.0 - gamma) * W1[off + d] + gamma * w_bar[d]
    elif arm in ("sparse_expander_lap", "enc_fast_expander_lap"):
        lib.graph_laplacian_relax_weights(H, D_row, A_exp, gamma, W1, b1)
    elif arm in ("functional_G_pos_lap", "enc_fast_G_pos_lap"):
        lib.graph_laplacian_relax_weights(H, D_row, A_pos, gamma, W1, b1)
    elif arm in ("small_world_G_sw_lap", "enc_fast_small_world_lap"):
        # Watts-Strogatz convex blend of row-normalized local G_+ (75%) and expander (25%)
        # Implemented cleanly via two fractional steps: 0.75*gamma along G_+ + 0.25*gamma along expander
        lib.graph_laplacian_relax_weights(H, D_row, A_pos, 0.75 * gamma, W1, b1)
        lib.graph_laplacian_relax_weights(H, D_row, A_exp, 0.25 * gamma, W1, b1)


def worker_seq(task):
    arm, regime, init_lists, data_d, Din, H, steps, base_lr, base_wd, seed = task
    lib = load_gw_lib()
    w = {k: to_d(v) for k, v in init_lists.items()}
    g = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    m = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    v = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    tr_X, tr_Y = to_d(data_d["tr_X"]), to_d(data_d["tr_Y"])
    te_X, te_Y = to_d(data_d["te_X"]), to_d(data_d["te_Y"])
    n_tr, n_te = data_d["n_tr"], data_d["n_te"]
    var_tr, var_te = data_d["var_tr"], data_d["var_te"]

    use_enc_fast = arm.startswith("enc_fast_")
    lre, lrd = (base_lr * 1.65, base_lr * 0.35) if use_enc_fast else (base_lr, base_lr)
    wde, wdd = (base_wd / 1.65, base_wd / 0.35) if use_enc_fast else (base_wd, base_wd)

    need_pos = arm in ("functional_G_pos_lap", "small_world_G_sw_lap", "enc_fast_G_pos_lap", "enc_fast_small_world_lap")
    need_exp = arm in ("sparse_expander_lap", "small_world_G_sw_lap", "enc_fast_expander_lap", "enc_fast_small_world_lap")
    do_relax = arm != "plain_adamw"

    null_d = ctypes.cast(0, ctypes.POINTER(ctypes.c_double))
    h_buf = (ctypes.c_double * (n_tr * H))()
    A_pos = (ctypes.c_double * (H * H))()
    A_neg = (ctypes.c_double * (H * H))()
    A_exp = (ctypes.c_double * (H * H))()
    rng_g = random.Random(seed + 4242)

    mse_tr = ctypes.c_double(0.0); mse_te = ctypes.c_double(0.0); gb2 = ctypes.c_double(0.0)
    best_r2 = -99.0; t_85 = None; final_tr = 0.0; final_te = 0.0

    for t in range(1, steps + 1):
        frac = (t - 1) / max(1.0, float(steps - 1))
        sober = frac >= 0.78
        w_phase = (frac / 0.78) * 5.0 * PI if not sober else 0.0
        s2 = math.sin(w_phase) ** 2 if not sober else 0.0
        env = max(0.0, 1.0 - (frac / 0.78) ** 2) if not sober else 0.0
        lap_wave = (env * s2) if not sober else 0.0

        upd_g = (t == 1 or t % 20 == 0)
        lib.seqtrap_gw_fb(
            n_tr, Din, H, tr_X, tr_Y, w["W1"], w["b1"], w["W2"], w["b2"][0],
            0.0, 1, null_d, 1, ctypes.byref(mse_tr), h_buf if (need_pos and upd_g) else null_d,
            g["W1"], g["b1"], g["W2"], ctypes.byref(gb2)
        )
        g["b2"][0] = gb2.value

        if upd_g:
            if need_pos:
                lib.build_signed_graph(n_tr, H, 1, h_buf, w["W2"], 0.45, 0.22, 4, 0, A_pos, A_neg)
            if need_exp:
                A_exp = to_d(make_sparse_expander_adj(H, 4, rng_g))

        for k in ("W1", "b1"):
            lib.adamw_gw_step(len(w[k]), w[k], g[k], m[k], v[k], lre, wde if k == "W1" else 0.0, 0.9, 0.98, 1e-8, t)
        for k in ("W2", "b2"):
            lib.adamw_gw_step(len(w[k]), w[k], g[k], m[k], v[k], lrd, wdd if k == "W2" else 0.0, 0.9, 0.98, 1e-8, t)

        if do_relax and lap_wave > 0.0 and (t % 5 == 0):
            apply_relax(lib, arm, H, Din, A_pos, A_exp, 0.045 * lap_wave, w["W1"], w["b1"])

        if t % 40 == 0 or t == steps:
            lib.seqtrap_gw_fb(
                n_te, Din, H, te_X, te_Y, w["W1"], w["b1"], w["W2"], w["b2"][0],
                0.0, 1, null_d, 0, ctypes.byref(mse_te), null_d, g["W1"], g["b1"], g["W2"], ctypes.byref(gb2)
            )
            r2_te = 1.0 - mse_te.value / var_te
            if r2_te > best_r2: best_r2 = r2_te
            if t_85 is None and r2_te >= 0.85: t_85 = t
            if t == steps:
                lib.seqtrap_gw_fb(
                    n_tr, Din, H, tr_X, tr_Y, w["W1"], w["b1"], w["W2"], w["b2"][0],
                    0.0, 1, null_d, 0, ctypes.byref(mse_tr), null_d, g["W1"], g["b1"], g["W2"], ctypes.byref(gb2)
                )
                final_tr = 1.0 - mse_tr.value / var_tr
                final_te = r2_te

    w1_list = list(w["W1"])
    core_sq = sum(w1_list[k * Din + d] ** 2 for k in range(H) for d in range(4))
    tot_sq = sum(x * x for x in w1_list) + 1e-12
    return ("seq", regime, arm, seed, {
        "final_train_r2": round(final_tr, 4),
        "final_test_r2": round(final_te, 4),
        "best_test_r2": round(best_r2, 4),
        "abs_85": 1 if best_r2 >= 0.85 else 0,
        "t_85": t_85 if t_85 is not None else steps,
        "core_weight_frac": round(core_sq / tot_sq, 4),
    })


def worker_mod(task):
    arm, suite, init_lists, split_d, p, D, H, steps, base_lr, base_wd, seed = task
    lib = load_gw_lib()
    w = {k: to_d(v) for k, v in init_lists.items()}
    g = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    m = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    v = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    tr_a, tr_b, tr_y = to_i32(split_d["tr_a"]), to_i32(split_d["tr_b"]), to_i32(split_d["tr_y"])
    te_a, te_b, te_y = to_i32(split_d["te_a"]), to_i32(split_d["te_b"]), to_i32(split_d["te_y"])
    n_tr, n_te = split_d["n_tr"], split_d["n_te"]

    use_enc_fast = arm.startswith("enc_fast_")
    lre, lrd = (base_lr * 1.65, base_lr * 0.35) if use_enc_fast else (base_lr, base_lr)
    wde, wdd = (base_wd / 1.65, base_wd / 0.35) if use_enc_fast else (base_wd, base_wd)

    need_pos = arm in ("functional_G_pos_lap", "small_world_G_sw_lap", "enc_fast_G_pos_lap", "enc_fast_small_world_lap")
    need_exp = arm in ("sparse_expander_lap", "small_world_G_sw_lap", "enc_fast_expander_lap", "enc_fast_small_world_lap")
    do_relax = arm != "plain_adamw"

    null_d = ctypes.cast(0, ctypes.POINTER(ctypes.c_double))
    h_buf = (ctypes.c_double * (n_tr * H))()
    A_pos = (ctypes.c_double * (H * H))()
    A_neg = (ctypes.c_double * (H * H))()
    A_exp = (ctypes.c_double * (H * H))()
    rng_g = random.Random(seed + 4242)

    acc_tr = ctypes.c_double(0.0); acc_te = ctypes.c_double(0.0)
    best_te = 0.0; t_grok = None; final_tr = 0.0; final_te = 0.0

    for t in range(1, steps + 1):
        frac = (t - 1) / max(1.0, float(steps - 1))
        sober = frac >= 0.78
        w_phase = (frac / 0.78) * 5.0 * PI if not sober else 0.0
        s2 = math.sin(w_phase) ** 2 if not sober else 0.0
        env = max(0.0, 1.0 - (frac / 0.78) ** 2) if not sober else 0.0
        lap_wave = (env * s2) if not sober else 0.0

        upd_g = (t == 1 or t % 30 == 0)
        lib.modadd_gw_fb(
            n_tr, p, D, H, tr_a, tr_b, tr_y, w["E"], w["W1"], w["b1"], w["W2"], w["b2"],
            0.0, 1, null_d, 1, ctypes.byref(acc_tr), h_buf if (need_pos and upd_g) else null_d,
            g["E"], g["W1"], g["b1"], g["W2"], g["b2"]
        )
        if upd_g:
            if need_pos:
                lib.build_signed_graph(n_tr, H, p, h_buf, w["W2"], 0.45, 0.15, 4, 0, A_pos, A_neg)
            if need_exp:
                A_exp = to_d(make_sparse_expander_adj(H, 4, rng_g))

        for k in ("E", "W1", "b1"):
            lib.adamw_gw_step(len(w[k]), w[k], g[k], m[k], v[k], lre, wde if k != "b1" else 0.0, 0.9, 0.98, 1e-8, t)
        for k in ("W2", "b2"):
            lib.adamw_gw_step(len(w[k]), w[k], g[k], m[k], v[k], lrd, wdd if k != "b2" else 0.0, 0.9, 0.98, 1e-8, t)

        if do_relax and lap_wave > 0.0 and (t % 5 == 0):
            apply_relax(lib, arm, H, 2 * D, A_pos, A_exp, 0.045 * lap_wave, w["W1"], w["b1"])

        if t % 60 == 0 or t == steps:
            lib.modadd_gw_fb(
                n_te, p, D, H, te_a, te_b, te_y, w["E"], w["W1"], w["b1"], w["W2"], w["b2"],
                0.0, 1, null_d, 0, ctypes.byref(acc_te), null_d, g["E"], g["W1"], g["b1"], g["W2"], g["b2"]
            )
            if acc_te.value > best_te: best_te = acc_te.value
            if t_grok is None and acc_te.value >= 0.90: t_grok = t
            if t == steps:
                lib.modadd_gw_fb(
                    n_tr, p, D, H, tr_a, tr_b, tr_y, w["E"], w["W1"], w["b1"], w["W2"], w["b2"],
                    0.0, 1, null_d, 0, ctypes.byref(acc_tr), null_d, g["E"], g["W1"], g["b1"], g["W2"], g["b2"]
                )
                final_tr = acc_tr.value
                final_te = acc_te.value

    w_norm = math.sqrt(sum(sum(x * x for x in w[k]) for k in ("E", "W1", "W2")))
    return ("mod", suite, arm, seed, {
        "final_train_acc": round(final_tr, 4),
        "final_test_acc": round(final_te, 4),
        "best_test_acc": round(best_te, 4),
        "grokked_90": 1 if best_te >= 0.90 else 0,
        "t_grok_90": t_grok if t_grok is not None else steps,
        "w_norm": round(w_norm, 2),
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", default=os.path.join(THIS_DIR, "small_world_lap_results.json"))
    args = ap.parse_args()

    t0 = time.time()
    ensure_gw_compiled()
    ensure_flowvar_compiled()
    fl_lib = load_flowvar_lib()

    seq_regimes = [
        ("S1_high_var_decoys_escape", 24, 200, 1.0, 1.25, 0.35, 300),
        ("S2_high_var_core_counterex", 24, 200, 1.60, 0.55, 0.35, 300),
        ("S3_equal_var_hard_escape", 40, 180, 1.0, 1.0, 0.35, 350),
    ]
    seq_tasks, mod_tasks = [], []
    for rname, Din, n_tr, cs, ds, corr, pre_steps in seq_regimes:
        for s in range(args.seeds):
            data_d = make_seqtrap_regime(Din, n_tr, 400, 3000 + s, cs, ds, corr)
            init_l = init_seqtrap(Din, 64, 4000 + s)
            trap_l, _, _ = make_memorized_seqtrap(fl_lib, init_l, data_d, Din, 64, pre_steps=pre_steps)
            for arm in ARMS:
                seq_tasks.append((arm, rname, trap_l, data_d, Din, 64, 2600, 3e-3, 0.45, s))

    p, D, H = 23, 12, 64
    for s in range(args.seeds):
        sp = make_modadd_split(p, 0.60, 1000 + s)
        init_l = init_modadd(p, D, H, 2000 + s)
        trap_l, _, _ = make_memorized_modadd(fl_lib, init_l, sp, p, D, H, pre_steps=350)
        for arm in ARMS:
            mod_tasks.append((arm, "M2_modadd_escape", trap_l, sp, p, D, H, 3600, 4e-3, 2.0, s))

    print(f"Launching {len(seq_tasks)} SeqTrap + {len(mod_tasks)} ModAdd Small-World vs K_H vs WD runs (jobs={args.jobs})...", flush=True)
    with mp.Pool(processes=args.jobs) as pool:
        seq_res = pool.map(worker_seq, seq_tasks)
        mod_res = pool.map(worker_mod, mod_tasks)

    out = {"seq": {}, "mod": {}}
    for _, reg, arm, seed, rec in seq_res:
        out["seq"].setdefault(reg, {}).setdefault(arm, []).append({"seed": seed, **rec})
    for _, suite, arm, seed, rec in mod_res:
        out["mod"].setdefault(suite, {}).setdefault(arm, []).append({"seed": seed, **rec})

    for rname, *_ in seq_regimes:
        print(f"\n=== {rname} ===")
        print(f"{'Arm':<26} {'TestR2':>16} {'BestR2':>8} {'Abs85':>6} {'t_85':>6} {'CoreFrac':>9}")
        for arm in ARMS:
            rows = out["seq"][rname][arm]
            m_te, s_te = agg(rows, "final_test_r2")
            m_be, _ = agg(rows, "best_test_r2")
            a85 = sum(r["abs_85"] for r in rows)
            mt, _ = agg(rows, "t_85")
            mc, _ = agg(rows, "core_weight_frac")
            print(f"{arm:<26} {m_te:+.4f} +/- {s_te:.3f} {m_be:+.4f} {a85:>3}/{len(rows)} {mt:6.0f} {mc:9.4f}")

    print("\n=== M2_modadd_escape ===")
    print(f"{'Arm':<26} {'TestAcc':>16} {'BestAcc':>8} {'Grok90':>6} {'t_grok':>6} {'Wnorm':>7}")
    for arm in ARMS:
        rows = out["mod"]["M2_modadd_escape"][arm]
        m_te, s_te = agg(rows, "final_test_acc")
        m_be, _ = agg(rows, "best_test_acc")
        g90 = sum(r["grokked_90"] for r in rows)
        mt, _ = agg(rows, "t_grok_90")
        mw, _ = agg(rows, "w_norm")
        print(f"{arm:<26} {m_te:.4f} +/- {s_te:.3f} {m_be:.4f} {g90:>3}/{len(rows)} {mt:6.0f} {mw:7.1f}")

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {args.out} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
