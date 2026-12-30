#!/usr/bin/env python3
"""Track-1 Discrete 2-Hit Percolation & Zero-Bias Proximal Physarum Study.

Tests two genuinely discrete (non-continuum) mechanisms inspired by complex contagion /
bootstrap percolation and biological spiking coincidence detection alongside our theoretical
union (Zero-Bias Proximal Physarum) and recorded best performers:

  1. Zero-Bias Proximal Physarum (exact union of L1 dead-zone + scale-free Physarum):
       w_{kd} <- sign(w_{kd}) * max(0, |w_{kd}| - lam(t) * (1 - g_{kd}))
       where g_{kd} = (|w_{kd}| / max_{d'} |w_{kd'}|)^p
     Gives exact 0.0000 edge deletion on weak decoys (g -> 0) AND zero bias on strong core
     edges (g -> 1), protecting small-scale features and dense Fourier circuits.

  2. Discrete Mechanism A — 2-Hit Graph Bootstrap Percolation (r=2 Complex Contagion):
     Constructs discrete binary edge votes B_{kd} = 1(|W1_{kd}| > tau_k). An edge (k, d)
     receives 2-hit confirmation iff neuron k AND at least one peer l in its functional
     neighborhood G_+ both discretely vote for feature d. 2-hit confirmed edges are IMMUNE
     (threshold = 0); unconfirmed 1-hit singleton edges undergo exact proximal deletion!

  3. Discrete Mechanism B — Two-Pass 2-Hit Coincidence Detection (Exact Discrete Pass Split):
     Splits the training set into two independent passes (Pass A, Pass B) on each step and
     computes g^(A), g^(B). Only weights where sign(g^(A)) == sign(g^(B)) (2 independent
     passes confirm the hypothesis!) receive the full gradient update; conflicting 1-hit
     updates are suppressed (discrete coincidence gate) and their unconfirmed edges undergo
     targeted proximal retraction!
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
from run_small_world_lap_study import make_sparse_expander_adj
from run_graph_kitchen_sink import (
    ensure_ops_compiled,
    load_ops_lib,
    compute_diagnostics,
    make_p_sched,
)

ARMS = [
    "plain_adamw",
    "sw_plus_physarum",             # Prior zero-dropout champion (M2 5/5, S2 +0.996)
    "sw_plus_l1",                   # Prior Track-1 S1/S2/S3 champion (+0.993/+0.997/+0.896)
    "sw_l1_drop",                   # Prior Track-1 S3 champion (+0.903, t_85=416)
    "prox_physarum_solo",           # Theoretical union: zero-bias proximal Physarum solo
    "sw_plus_prox_physarum",        # Annealed SW Min-Cut + zero-bias proximal Physarum
    "bootstrap_2hit_graph",         # Discrete A: 2-hit graph bootstrap percolation + SW Lap
    "twopass_2hit_coincidence",     # Discrete B: Two-pass 2-hit gradient coincidence detection
    "twopass_2hit_sw_prox",         # Unified: Two-pass 2-hit + Annealed SW + Prox-Physarum
    "twopass_2hit_sw_prox_drop",    # Unified + Waved Dropout
]


def apply_l1(W1, H: int, D: int, lam: float):
    if lam <= 0.0:
        return
    for i in range(H * D):
        v = W1[i]
        W1[i] = math.copysign(max(0.0, abs(v) - lam), v)


def apply_prox_physarum(W1, H: int, D: int, lam: float, power: float = 1.5):
    """Zero-bias Proximal Physarum: w <- sign(w) * max(0, |w| - lam * (1 - (|w|/max)^p))."""
    if lam <= 0.0:
        return
    for k in range(H):
        off = k * D
        mx = 0.0
        for d in range(D):
            a = abs(W1[off + d])
            if a > mx:
                mx = a
        if mx < 1e-9:
            continue
        inv_m = 1.0 / mx
        for d in range(D):
            v = W1[off + d]
            g = (abs(v) * inv_m) ** power
            thr = lam * (1.0 - g)
            W1[off + d] = math.copysign(max(0.0, abs(v) - thr), v)


def apply_bootstrap_2hit_percolation(W1, A_pos, H: int, D: int, lam: float, power: float = 1.5):
    """Discrete 2-Hit Graph Bootstrap Percolation (r=2 complex contagion):
       Binary vote B[k, d] = 1 iff |W1[k, d]| >= 0.35 * max_{d'} |W1[k, d']|.
       Edge (k, d) is 2-hit confirmed iff B[k, d] == 1 AND at least 1 neighbor l in G_+
       also votes B[l, d] == 1 (with same sign!).
       - 2-hit confirmed edges: IMMUNE (threshold = 0, locked in!)
       - Unconfirmed 1-hit edges: exact proximal edge deletion at lam * (1 - 0.5*g)!
    """
    if lam <= 0.0:
        return
    # Compute discrete signed binary votes per neuron
    votes = [[0] * D for _ in range(H)]
    max_row = [0.0] * H
    for k in range(H):
        off = k * D
        mx = max(abs(W1[off + d]) for d in range(D))
        max_row[k] = mx
        if mx < 1e-9:
            continue
        cut = 0.35 * mx
        for d in range(D):
            v = W1[off + d]
            if abs(v) >= cut:
                votes[k][d] = 1 if v > 0.0 else -1

    # Check 2-hit neighborhood confirmation on G_+
    for k in range(H):
        off = k * D
        mx = max_row[k]
        if mx < 1e-9:
            continue
        nbrs = [l for l in range(H) if l != k and A_pos[k * H + l] > 0.0]
        inv_m = 1.0 / mx
        for d in range(D):
            v = W1[off + d]
            vk = votes[k][d]
            confirmed_2hit = False
            if vk != 0 and nbrs:
                for l in nbrs:
                    if votes[l][d] == vk:
                        confirmed_2hit = True
                        break
            if confirmed_2hit:
                # 2-hit confirmed edge: ZERO shrinkage!
                continue
            # Unconfirmed 1-hit edge: proximal deletion (stronger on low-conductance edges)
            g = (abs(v) * inv_m) ** power
            thr = lam * (1.25 - 0.50 * g) if nbrs else lam * (1.0 - g)
            W1[off + d] = math.copysign(max(0.0, abs(v) - thr), v)


def split_two_pass_seq(data_d: dict, Din: int, rng: random.Random):
    n = data_d["n_tr"]
    idx = list(range(n))
    rng.shuffle(idx)
    mid = n // 2
    ia, ib = idx[:mid], idx[mid:]
    Xa, Ya, Xb, Yb = [], [], [], []
    trX, trY = data_d["tr_X"], data_d["tr_Y"]
    for i in ia:
        Xa.extend(trX[i * Din:(i + 1) * Din]); Ya.append(trY[i])
    for i in ib:
        Xb.extend(trX[i * Din:(i + 1) * Din]); Yb.append(trY[i])
    return len(ia), to_d(Xa), to_d(Ya), len(ib), to_d(Xb), to_d(Yb)


def split_two_pass_mod(sp_d: dict, rng: random.Random):
    n = sp_d["n_tr"]
    idx = list(range(n))
    rng.shuffle(idx)
    mid = n // 2
    ia, ib = idx[:mid], idx[mid:]
    return (
        len(ia), to_i32([sp_d["tr_a"][i] for i in ia]), to_i32([sp_d["tr_b"][i] for i in ia]), to_i32([sp_d["tr_y"][i] for i in ia]),
        len(ib), to_i32([sp_d["tr_a"][i] for i in ib]), to_i32([sp_d["tr_b"][i] for i in ib]), to_i32([sp_d["tr_y"][i] for i in ib]),
    )


def merge_twopass_grads(g_out, gA, gB, W_arr, n_len: int, conflict_shrink: float, is_W1: bool):
    """Discrete 2-Hit Gradient Coincidence Detection:
       - If sign(gA[i]) == sign(gB[i]) (2 independent passes confirm direction!):
           g_out[i] = 0.5 * (gA[i] + gB[i])  (full confirmed update)
       - If sign(gA[i]) != sign(gB[i]) (1-hit noise / pass disagreement!):
           g_out[i] = 0.0                    (discrete suppression of unconfirmed update)
           and if is_W1 and conflict_shrink > 0: mild proximal retraction toward 0!
    """
    for i in range(n_len):
        a = gA[i]; b = gB[i]
        if a * b > 0.0:
            # 2-hit confirmed! Use conservative geometric/average magnitude with confirmed sign
            g_out[i] = 0.5 * (a + b)
        else:
            g_out[i] = 0.0
            if is_W1 and conflict_shrink > 0.0:
                v = W_arr[i]
                W_arr[i] = math.copysign(max(0.0, abs(v) - conflict_shrink), v)


def worker_seq(task):
    arm, reg, init_l, data_d, Din, H, steps, base_lr, base_wd, seed = task
    gw = load_gw_lib(); ops = load_ops_lib()
    w = {k: to_d(v) for k, v in init_l.items()}
    g = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    gA = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    gB = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    m = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    v = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    tr_X, tr_Y = to_d(data_d["tr_X"]), to_d(data_d["tr_Y"])
    te_X, te_Y = to_d(data_d["te_X"]), to_d(data_d["te_Y"])
    n_tr, n_te, var_tr, var_te = data_d["n_tr"], data_d["n_te"], data_d["var_tr"], data_d["var_te"]

    use_enc_fast = (arm != "plain_adamw")
    lre, lrd = (base_lr * 1.65, base_lr * 0.35) if use_enc_fast else (base_lr, base_lr)
    wde, wdd = (base_wd / 1.65, base_wd / 0.35) if use_enc_fast else (base_wd, base_wd)

    use_drop = arm in ("sw_l1_drop", "twopass_2hit_sw_prox_drop")
    use_sw = arm in ("sw_plus_physarum", "sw_plus_l1", "sw_l1_drop", "sw_plus_prox_physarum",
                     "bootstrap_2hit_graph", "twopass_2hit_sw_prox", "twopass_2hit_sw_prox_drop")
    anneal_mincut = arm in ("sw_plus_prox_physarum", "twopass_2hit_sw_prox", "twopass_2hit_sw_prox_drop")
    use_twopass = arm in ("twopass_2hit_coincidence", "twopass_2hit_sw_prox", "twopass_2hit_sw_prox_drop")

    p_sched = make_p_sched(steps, use_drop)
    null_d = ctypes.cast(0, ctypes.POINTER(ctypes.c_double))
    h_buf = (ctypes.c_double * (n_tr * H))()
    A_pos = (ctypes.c_double * (H * H))(); A_neg = (ctypes.c_double * (H * H))(); A_exp = (ctypes.c_double * (H * H))()
    v2_buf = (ctypes.c_double * H)()
    rng_g = random.Random(seed + 4242)
    rng_tp = random.Random(seed + 9191)

    mse_tr = ctypes.c_double(0.0); mse_te = ctypes.c_double(0.0)
    gb2 = ctypes.c_double(0.0); gb2A = ctypes.c_double(0.0); gb2B = ctypes.c_double(0.0)
    best_r2 = -99.0; t_85 = None; final_te = 0.0

    # Pre-split two passes and re-shuffle every 10 steps for speed + fresh independent splits
    na, Xa, Ya, nb, Xb, Yb = split_two_pass_seq(data_d, Din, rng_tp)

    for t in range(1, steps + 1):
        frac = (t - 1) / max(1.0, float(steps - 1))
        sober = frac >= 0.78
        wave = (max(0.0, 1.0 - (frac / 0.78) ** 2) * (math.sin((frac / 0.78) * 5.0 * PI) ** 2)) if not sober else 0.0
        upd_g = (t == 1 or t % 20 == 0)

        if use_twopass and (not sober):
            if t % 10 == 1:
                na, Xa, Ya, nb, Xb, Yb = split_two_pass_seq(data_d, Din, rng_tp)
            seed_a = (seed + 1) * 100003 + t * 17
            seed_b = (seed + 1) * 100003 + t * 17 + 7
            gw.seqtrap_gw_fb(na, Din, H, Xa, Ya, w["W1"], w["b1"], w["W2"], w["b2"][0],
                             p_sched[t - 1], seed_a, null_d, 1, ctypes.byref(mse_tr), null_d,
                             gA["W1"], gA["b1"], gA["W2"], ctypes.byref(gb2A))
            gw.seqtrap_gw_fb(nb, Din, H, Xb, Yb, w["W1"], w["b1"], w["W2"], w["b2"][0],
                             p_sched[t - 1], seed_b, null_d, 1, ctypes.byref(mse_tr), null_d,
                             gB["W1"], gB["b1"], gB["W2"], ctypes.byref(gb2B))
            gA["b2"][0] = gb2A.value; gB["b2"][0] = gb2B.value
            # Mild proximal retraction ONLY on 1-hit conflicting W1 edges during Sleep waves!
            c_sh = 0.0012 * wave if arm == "twopass_2hit_coincidence" else 0.0006 * wave
            for k in w:
                merge_twopass_grads(g[k], gA[k], gB[k], w[k], len(w[k]), c_sh, is_W1=(k == "W1"))
            if use_sw and upd_g:
                gw.seqtrap_gw_fb(n_tr, Din, H, tr_X, tr_Y, w["W1"], w["b1"], w["W2"], w["b2"][0],
                                 0.0, 1, null_d, 0, ctypes.byref(mse_tr), h_buf,
                                 gA["W1"], gA["b1"], gA["W2"], ctypes.byref(gb2A))
        else:
            gw.seqtrap_gw_fb(n_tr, Din, H, tr_X, tr_Y, w["W1"], w["b1"], w["W2"], w["b2"][0],
                             p_sched[t - 1], (seed + 1) * 100003 + t * 17, null_d, 1,
                             ctypes.byref(mse_tr), h_buf if (use_sw and upd_g) else null_d,
                             g["W1"], g["b1"], g["W2"], ctypes.byref(gb2))
            g["b2"][0] = gb2.value

        if upd_g and use_sw:
            gw.build_signed_graph(n_tr, H, 1, h_buf, w["W2"], 0.45, 0.22, 4, 0, A_pos, A_neg)
            if anneal_mincut:
                ops.compute_fiedler_and_prune_mincut(H, A_pos, 0.25, v2_buf)
            A_exp = to_d(make_sparse_expander_adj(H, 4, rng_g))

        for k in ("W1", "b1"):
            gw.adamw_gw_step(len(w[k]), w[k], g[k], m[k], v[k], lre, wde if k == "W1" else 0.0, 0.9, 0.98, 1e-8, t)
        for k in ("W2", "b2"):
            gw.adamw_gw_step(len(w[k]), w[k], g[k], m[k], v[k], lrd, wdd if k == "W2" else 0.0, 0.9, 0.98, 1e-8, t)

        if wave > 0.0 and (t % 5 == 0):
            gam = 0.045 * wave
            if use_sw:
                eps_e = (0.55 * (1.0 - frac / 0.78) + 0.05) if anneal_mincut else 0.25
                gw.graph_laplacian_relax_weights(H, Din, A_pos, (1.0 - eps_e) * gam, w["W1"], w["b1"])
                gw.graph_laplacian_relax_weights(H, Din, A_exp, eps_e * gam, w["W1"], w["b1"])
            if arm == "sw_plus_physarum":
                ops.physarum_edge_relax(H, Din, 0.045 * wave, 1.5, w["W1"])
            elif arm in ("sw_plus_l1", "sw_l1_drop"):
                apply_l1(w["W1"], H, Din, 0.0085 * wave)
            elif arm in ("prox_physarum_solo", "sw_plus_prox_physarum", "twopass_2hit_sw_prox", "twopass_2hit_sw_prox_drop"):
                apply_prox_physarum(w["W1"], H, Din, 0.011 * wave, power=1.5)
            elif arm == "bootstrap_2hit_graph":
                apply_bootstrap_2hit_percolation(w["W1"], A_pos, H, Din, 0.011 * wave, power=1.5)

        if t % 40 == 0 or t == steps:
            gw.seqtrap_gw_fb(n_te, Din, H, te_X, te_Y, w["W1"], w["b1"], w["W2"], w["b2"][0],
                             0.0, 1, null_d, 0, ctypes.byref(mse_te), null_d, g["W1"], g["b1"], g["W2"], ctypes.byref(gb2))
            r2 = 1.0 - mse_te.value / var_te
            if r2 > best_r2: best_r2 = r2
            if t_85 is None and r2 >= 0.85: t_85 = t
            if t == steps: final_te = r2

    w1l = list(w["W1"])
    csq = sum(w1l[k * Din + d] ** 2 for k in range(H) for d in range(4))
    tsq = sum(x * x for x in w1l) + 1e-12
    sp, er = compute_diagnostics(w1l, H, Din)
    return ("seq", reg, arm, seed, {
        "final_test_r2": round(final_te, 4),
        "best_test_r2": round(best_r2, 4),
        "abs_85": int(best_r2 >= 0.85),
        "t_85": t_85 or steps,
        "core_weight_frac": round(csq / tsq, 4),
        "edge_sparsity": sp,
        "eff_rank": er,
    })


def worker_mod(task):
    arm, suite, init_l, sp_d, p, D, H, steps, base_lr, base_wd, seed = task
    gw = load_gw_lib(); ops = load_ops_lib()
    w = {k: to_d(v) for k, v in init_l.items()}
    g = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    gA = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    gB = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    m = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    v = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    tr_a, tr_b, tr_y = to_i32(sp_d["tr_a"]), to_i32(sp_d["tr_b"]), to_i32(sp_d["tr_y"])
    te_a, te_b, te_y = to_i32(sp_d["te_a"]), to_i32(sp_d["te_b"]), to_i32(sp_d["te_y"])
    n_tr, n_te = sp_d["n_tr"], sp_d["n_te"]

    use_enc_fast = (arm != "plain_adamw")
    lre, lrd = (base_lr * 1.65, base_lr * 0.35) if use_enc_fast else (base_lr, base_lr)
    wde, wdd = (base_wd / 1.65, base_wd / 0.35) if use_enc_fast else (base_wd, base_wd)

    use_drop = arm in ("sw_l1_drop", "twopass_2hit_sw_prox_drop")
    use_sw = arm in ("sw_plus_physarum", "sw_plus_l1", "sw_l1_drop", "sw_plus_prox_physarum",
                     "bootstrap_2hit_graph", "twopass_2hit_sw_prox", "twopass_2hit_sw_prox_drop")
    anneal_mincut = arm in ("sw_plus_prox_physarum", "twopass_2hit_sw_prox", "twopass_2hit_sw_prox_drop")
    use_twopass = arm in ("twopass_2hit_coincidence", "twopass_2hit_sw_prox", "twopass_2hit_sw_prox_drop")

    p_sched = make_p_sched(steps, use_drop)
    null_d = ctypes.cast(0, ctypes.POINTER(ctypes.c_double))
    h_buf = (ctypes.c_double * (n_tr * H))()
    A_pos = (ctypes.c_double * (H * H))(); A_neg = (ctypes.c_double * (H * H))(); A_exp = (ctypes.c_double * (H * H))()
    v2_buf = (ctypes.c_double * H)()
    rng_g = random.Random(seed + 4242)
    rng_tp = random.Random(seed + 9191)

    acc_tr = ctypes.c_double(0.0); acc_te = ctypes.c_double(0.0)
    best_te = 0.0; t_grok = None; final_te = 0.0
    na, aa, ba, ya, nb, ab, bb, yb = split_two_pass_mod(sp_d, rng_tp)

    for t in range(1, steps + 1):
        frac = (t - 1) / max(1.0, float(steps - 1))
        sober = frac >= 0.78
        wave = (max(0.0, 1.0 - (frac / 0.78) ** 2) * (math.sin((frac / 0.78) * 5.0 * PI) ** 2)) if not sober else 0.0
        upd_g = (t == 1 or t % 30 == 0)

        if use_twopass and (not sober):
            if t % 10 == 1:
                na, aa, ba, ya, nb, ab, bb, yb = split_two_pass_mod(sp_d, rng_tp)
            seed_a = (seed + 1) * 100003 + t * 17
            seed_b = (seed + 1) * 100003 + t * 17 + 7
            gw.modadd_gw_fb(na, p, D, H, aa, ba, ya, w["E"], w["W1"], w["b1"], w["W2"], w["b2"],
                            p_sched[t - 1], seed_a, null_d, 1, ctypes.byref(acc_tr), null_d,
                            gA["E"], gA["W1"], gA["b1"], gA["W2"], gA["b2"])
            gw.modadd_gw_fb(nb, p, D, H, ab, bb, yb, w["E"], w["W1"], w["b1"], w["W2"], w["b2"],
                            p_sched[t - 1], seed_b, null_d, 1, ctypes.byref(acc_tr), null_d,
                            gB["E"], gB["W1"], gB["b1"], gB["W2"], gB["b2"])
            c_sh = 0.0012 * wave if arm == "twopass_2hit_coincidence" else 0.0006 * wave
            for k in w:
                merge_twopass_grads(g[k], gA[k], gB[k], w[k], len(w[k]), c_sh, is_W1=(k == "W1"))
            if use_sw and upd_g:
                gw.modadd_gw_fb(n_tr, p, D, H, tr_a, tr_b, tr_y, w["E"], w["W1"], w["b1"], w["W2"], w["b2"],
                                0.0, 1, null_d, 0, ctypes.byref(acc_tr), h_buf,
                                gA["E"], gA["W1"], gA["b1"], gA["W2"], gA["b2"])
        else:
            gw.modadd_gw_fb(n_tr, p, D, H, tr_a, tr_b, tr_y, w["E"], w["W1"], w["b1"], w["W2"], w["b2"],
                            p_sched[t - 1], (seed + 1) * 100003 + t * 17, null_d, 1,
                            ctypes.byref(acc_tr), h_buf if (use_sw and upd_g) else null_d,
                            g["E"], g["W1"], g["b1"], g["W2"], g["b2"])

        if upd_g and use_sw:
            gw.build_signed_graph(n_tr, H, p, h_buf, w["W2"], 0.45, 0.15, 4, 0, A_pos, A_neg)
            if anneal_mincut:
                ops.compute_fiedler_and_prune_mincut(H, A_pos, 0.25, v2_buf)
            A_exp = to_d(make_sparse_expander_adj(H, 4, rng_g))

        for k in ("E", "W1", "b1"):
            gw.adamw_gw_step(len(w[k]), w[k], g[k], m[k], v[k], lre, wde if k != "b1" else 0.0, 0.9, 0.98, 1e-8, t)
        for k in ("W2", "b2"):
            gw.adamw_gw_step(len(w[k]), w[k], g[k], m[k], v[k], lrd, wdd if k != "b2" else 0.0, 0.9, 0.98, 1e-8, t)

        if wave > 0.0 and (t % 5 == 0):
            gam = 0.045 * wave
            if use_sw:
                eps_e = (0.55 * (1.0 - frac / 0.78) + 0.05) if anneal_mincut else 0.25
                gw.graph_laplacian_relax_weights(H, 2 * D, A_pos, (1.0 - eps_e) * gam, w["W1"], w["b1"])
                gw.graph_laplacian_relax_weights(H, 2 * D, A_exp, eps_e * gam, w["W1"], w["b1"])
            if arm == "sw_plus_physarum":
                ops.physarum_edge_relax(H, 2 * D, 0.045 * wave, 1.5, w["W1"])
            elif arm in ("sw_plus_l1", "sw_l1_drop"):
                apply_l1(w["W1"], H, 2 * D, 0.0085 * wave)
            elif arm in ("prox_physarum_solo", "sw_plus_prox_physarum", "twopass_2hit_sw_prox", "twopass_2hit_sw_prox_drop"):
                apply_prox_physarum(w["W1"], H, 2 * D, 0.011 * wave, power=1.5)
            elif arm == "bootstrap_2hit_graph":
                apply_bootstrap_2hit_percolation(w["W1"], A_pos, H, 2 * D, 0.011 * wave, power=1.5)

        if t % 60 == 0 or t == steps:
            gw.modadd_gw_fb(n_te, p, D, H, te_a, te_b, te_y, w["E"], w["W1"], w["b1"], w["W2"], w["b2"],
                            0.0, 1, null_d, 0, ctypes.byref(acc_te), null_d, g["E"], g["W1"], g["b1"], g["W2"], g["b2"])
            if acc_te.value > best_te: best_te = acc_te.value
            if t_grok is None and acc_te.value >= 0.90: t_grok = t
            if t == steps: final_te = acc_te.value

    sp, er = compute_diagnostics(list(w["W1"]), H, 2 * D)
    return ("mod", suite, arm, seed, {
        "final_test_acc": round(final_te, 4),
        "best_test_acc": round(best_te, 4),
        "grokked_90": int(best_te >= 0.90),
        "t_grok_90": t_grok or steps,
        "edge_sparsity": sp,
        "eff_rank": er,
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", default=os.path.join(THIS_DIR, "discrete_2hit_results.json"))
    args = ap.parse_args()

    t0 = time.time()
    ensure_ops_compiled()
    ensure_gw_compiled()
    ensure_flowvar_compiled()
    fl = load_flowvar_lib()

    seq_regimes = [
        ("S1_high_var_decoys_escape", 24, 200, 1.0, 1.25, 0.35, 300),
        ("S2_high_var_core_counterex", 24, 200, 1.60, 0.55, 0.35, 300),
        ("S3_equal_var_hard_escape", 40, 180, 1.0, 1.0, 0.35, 350),
    ]
    st, mt = [], []
    for rname, Din, n_tr, cs, ds, corr, pre in seq_regimes:
        for s in range(args.seeds):
            dd = make_seqtrap_regime(Din, n_tr, 400, 3000 + s, cs, ds, corr)
            il = init_seqtrap(Din, 64, 4000 + s)
            tl, _, _ = make_memorized_seqtrap(fl, il, dd, Din, 64, pre_steps=pre)
            for arm in ARMS:
                st.append((arm, rname, tl, dd, Din, 64, 2600, 3e-3, 0.45, s))
    for s in range(args.seeds):
        spd = make_modadd_split(23, 0.60, 1000 + s)
        il = init_modadd(23, 12, 64, 2000 + s)
        tl, _, _ = make_memorized_modadd(fl, il, spd, 23, 12, 64, pre_steps=350)
        for arm in ARMS:
            mt.append((arm, "M2_modadd_escape", tl, spd, 23, 12, 64, 3600, 4e-3, 2.0, s))

    print(f"Launching {len(st)} SeqTrap + {len(mt)} ModAdd Discrete 2-Hit & Proximal-Physarum runs (jobs={args.jobs})...", flush=True)
    with mp.Pool(processes=args.jobs) as pool:
        sr = pool.map(worker_seq, st)
        mr = pool.map(worker_mod, mt)

    out = {"seq": {}, "mod": {}}
    for _, r, a, s, rec in sr: out["seq"].setdefault(r, {}).setdefault(a, []).append({"seed": s, **rec})
    for _, r, a, s, rec in mr: out["mod"].setdefault(r, {}).setdefault(a, []).append({"seed": s, **rec})

    for rname, *_ in seq_regimes:
        print(f"\n=== {rname} ===")
        print(f"{'Arm':<28} {'TestR2':>16} {'Abs85':>6} {'t_85':>6} {'CoreFrac':>9} {'Spars':>7} {'EffRk':>6}")
        for arm in ARMS:
            rows = out["seq"][rname][arm]
            mte, ste = agg(rows, "final_test_r2"); a85 = sum(x["abs_85"] for x in rows)
            mt8, _ = agg(rows, "t_85"); mc, _ = agg(rows, "core_weight_frac")
            msp, _ = agg(rows, "edge_sparsity"); mer, _ = agg(rows, "eff_rank")
            print(f"{arm:<28} {mte:+.4f} +/- {ste:.3f} {a85:>3}/{len(rows)} {mt8:6.0f} {mc:9.4f} {msp:7.4f} {mer:6.2f}")

    print("\n=== M2_modadd_escape ===")
    print(f"{'Arm':<28} {'TestAcc':>16} {'BestAcc':>8} {'Grok90':>6} {'t_grok':>6} {'Spars':>7} {'EffRk':>6}")
    for arm in ARMS:
        rows = out["mod"]["M2_modadd_escape"][arm]
        mte, ste = agg(rows, "final_test_acc"); mbe, _ = agg(rows, "best_test_acc")
        g90 = sum(x["grokked_90"] for x in rows); mtg, _ = agg(rows, "t_grok_90")
        msp, _ = agg(rows, "edge_sparsity"); mer, _ = agg(rows, "eff_rank")
        print(f"{arm:<28} {mte:.4f} +/- {ste:.3f} {mbe:.4f} {g90:>3}/{len(rows)} {mtg:6.0f} {msp:7.4f} {mer:6.2f}")

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {args.out} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
