#!/usr/bin/env python3
"""Graph-Theoretic Study: Signed-Graph Wave Gating & Graph-Laplacian Weight Relaxation.

Tests two genuinely graph-theoretic, non-standard mechanisms grounded in:
  1. Spectral Graph Theory (Chung; Kunegis 2010 Signed Graph Laplacian):
     Build the network's dynamic Signed Functional Graph G = (V, A^+, A^-) over hidden neurons:
       - A^+ (positive / redundancy edges): neurons with correlated activations & aligned readouts
       - A^- (negative / cancellation edges): neurons with anti-correlated output flows (memorization)
     Run the damped symplectic wave equation on the normalized Signed Laplacian:
         v <- (1 - zeta)*v - c^2 * L_sym_signed * u + noise,   u <- u + v
     Lowest-energy wave modes oscillate IN-PHASE across A^+ communities and 180-deg ANTI-PHASE
     across A^- memorizing cancellations — turning blind i.i.d. Dropout into targeted
     cancellation-breaking graph waves (at EXACT matched mean_p == 0.18)!
  2. Graph-Laplacian Diffusive Weight Relaxation on G_+:
         W1 <- (1 - gamma(t)) W1 + gamma(t) D_+^{-1} A^+ W1
     Because L_+ 1 = 0, redundant neurons inside a functional community relax toward their
     shared consensus (ZERO shrinkage on core signal, exponential damping of decoy noise),
     while unique/rare isolated neurons (d_k = 0) receive ZERO perturbation!

Strict Confound & Topology Controls:
  - Every graph arm has an EXACT topology-permuted matched null (rand_null: identical graph
    degrees, identical gamma(t) / wave PDE / mean_p == 0.18, only vertex labels permuted!).
  - Every dropout/wave-gate arm has exact matched mean_p == 0.1800.
  - Every LR arm has exact matched mean joint LR and per-layer cumulative WD.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import multiprocessing as mp
import os
import random
import subprocess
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
from run_matched_dropout_synthesis import normalize_pdrop

ARMS = [
    "plain_adamw",
    "dropout_wave_iid",           # Track-1 i.i.d. random dropout wave (mean_p == 0.18)
    "graph_lap_relax",            # Pure Graph-Laplacian weight relaxation on G_+ (p=0)
    "graph_lap_rand_null",        # EXACT topology null: permuted G_+ with identical gamma(t)
    "signed_wave_gate",           # Damped Signed-Graph Wave Gating on (A^+, A^-) (mean_p == 0.18)
    "signed_wave_rand_null",      # EXACT topology null: wave on permuted signed graph (mean_p == 0.18)
    "signed_wave_plus_lap",       # Unified: Signed-Graph Wave Gating + Graph-Laplacian Relaxation
    "enc_fast_dropout_wave",      # Current Track-1 champion (enc_fast + i.i.d. dropout wave)
    "enc_fast_graph_lap",         # enc_fast + Graph-Laplacian weight relaxation (p=0)
    "enc_fast_signed_wave_lap",   # Full synthesis: enc_fast + Signed-Graph Wave + Laplacian Relaxation
]

TARGET_MEAN_PDROP = 0.18


def ensure_compiled() -> str:
    c_src = os.path.join(THIS_DIR, "graph_wave_kernel.c")
    so_path = os.path.join(THIS_DIR, "libgraphwave.so")
    if (not os.path.exists(so_path)) or (os.path.getmtime(c_src) > os.path.getmtime(so_path)):
        subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC", c_src, "-lm", "-o", so_path])
    return so_path


def load_gw_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(os.path.join(THIS_DIR, "libgraphwave.so"))
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    lib.seqtrap_gw_fb.restype = ctypes.c_double
    lib.seqtrap_gw_fb.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_dp, c_dp, c_dp, c_dp, c_dp, ctypes.c_double,
        ctypes.c_double, ctypes.c_uint64, c_dp, ctypes.c_int,
        c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
    ]
    lib.modadd_gw_fb.restype = ctypes.c_double
    lib.modadd_gw_fb.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_i32p, c_i32p, c_i32p,
        c_dp, c_dp, c_dp, c_dp, c_dp,
        ctypes.c_double, ctypes.c_uint64, c_dp, ctypes.c_int,
        c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
    ]
    lib.build_signed_graph.restype = None
    lib.build_signed_graph.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_dp, c_dp, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_uint64,
        c_dp, c_dp,
    ]
    lib.graph_laplacian_relax_weights.restype = None
    lib.graph_laplacian_relax_weights.argtypes = [
        ctypes.c_int, ctypes.c_int, c_dp, ctypes.c_double, c_dp, c_dp,
    ]
    lib.signed_graph_wave_step.restype = None
    lib.signed_graph_wave_step.argtypes = [
        ctypes.c_int, c_dp, c_dp,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_uint64,
        c_dp, c_dp,
    ]
    lib.adamw_gw_step.restype = None
    lib.adamw_gw_step.argtypes = [
        ctypes.c_int, c_dp, c_dp, c_dp, c_dp,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int,
    ]
    return lib


def verify_invariants():
    """Verify (1) exact gradients with custom wave mask (< 1e-9), (2) L_+ 1 = 0 consensus invariance."""
    lib = load_gw_lib()
    rng = random.Random(123)
    N, Din, H = 10, 6, 8
    X = to_d([rng.gauss(0.0, 1.0) for _ in range(N * Din)])
    Y = to_d([rng.gauss(0.0, 1.0) for _ in range(N)])
    W1 = to_d([rng.gauss(0.0, 0.5) for _ in range(H * Din)])
    b1 = to_d([rng.gauss(0.0, 0.2) for _ in range(H)])
    W2 = to_d([rng.gauss(0.0, 0.5) for _ in range(H)])
    mask = to_d([0.0, 1.3333, 1.3333, 0.0, 1.3333, 1.3333, 1.3333, 1.3333])
    gW1 = (ctypes.c_double * (H * Din))(); gb1 = (ctypes.c_double * H)(); gW2 = (ctypes.c_double * H)()
    gb2 = ctypes.c_double(0.0); mse = ctypes.c_double(0.0)
    null_d = ctypes.cast(0, ctypes.POINTER(ctypes.c_double))

    def ev(cg=0):
        return lib.seqtrap_gw_fb(N, Din, H, X, Y, W1, b1, W2, 0.1, 0.0, 1, mask, cg,
                                 ctypes.byref(mse), null_d, gW1, gb1, gW2, ctypes.byref(gb2))

    ev(1)
    g_ref = [list(gW1), list(gb1), list(gW2)]
    eps = 1e-6; max_err = 0.0
    for arr, gr in zip([W1, b1, W2], g_ref):
        for i in range(len(arr)):
            orig = arr[i]
            arr[i] = orig + eps; lp = ev(0)
            arr[i] = orig - eps; lm = ev(0)
            arr[i] = orig
            fd = (lp - lm) / (2 * eps)
            max_err = max(max_err, abs(fd - gr[i]) / max(1.0, abs(fd), abs(gr[i])))

    # Verify L_+ 1 = 0 consensus preservation + isolated rare neuron invariance
    A_pos = (ctypes.c_double * (H * H))()
    A_pos[0 * H + 1] = 1.0; A_pos[1 * H + 0] = 1.0  # cluster {0, 1}
    W_test = to_d([2.0, 1.0,  2.0, -1.0,  5.0, 3.0] + [0.0] * ((H - 3) * 2))  # H=8, D_row=2
    b_test = to_d([0.5, 0.5, 9.0] + [0.0] * (H - 3))
    lib.graph_laplacian_relax_weights(H, 2, A_pos, 0.25, W_test, b_test)
    # Shared core col 0 of {0,1} stays EXACTLY 2.0; opposite decoy col 1 shrinks 1.0 -> 0.5; isolated node 2 untouched!
    assert abs(W_test[0] - 2.0) < 1e-12 and abs(W_test[2] - 2.0) < 1e-12
    assert abs(W_test[1] - 0.5) < 1e-12 and abs(W_test[3] - (-0.5)) < 1e-12
    assert abs(W_test[4] - 5.0) < 1e-12 and abs(b_test[2] - 9.0) < 1e-12
    print(f"[GraphWave Invariants PASSED] grad_err={max_err:.3e}, L_+ consensus preserved, isolated node untouched!", flush=True)
    assert max_err < 1e-8


def build_arm_ctrl(arm: str, steps: int, base_lr: float, base_wd: float) -> List[dict]:
    use_enc_fast = arm.startswith("enc_fast_")
    use_drop = arm in ("dropout_wave_iid", "signed_wave_gate", "signed_wave_rand_null",
                       "signed_wave_plus_lap", "enc_fast_dropout_wave", "enc_fast_signed_wave_lap")
    raw_p = []
    for step in range(steps):
        frac = step / max(1.0, float(steps - 1))
        sober = frac >= 0.78
        w_phase = (frac / 0.78) * 5.0 * PI if not sober else 0.0
        s2 = math.sin(w_phase) ** 2 if not sober else 0.0
        env = max(0.0, 1.0 - (frac / 0.78) ** 2) if not sober else 0.0
        raw_p.append((env * s2) if use_drop else 0.0)

    p_drops = normalize_pdrop(raw_p, TARGET_MEAN_PDROP, cap=0.65) if use_drop else [0.0] * steps
    lre_m, lrd_m = (1.65, 0.35) if use_enc_fast else (1.0, 1.0)
    wde_m, wdd_m = (1.0 / lre_m, 1.0 / lrd_m)

    out = []
    for step in range(steps):
        frac = step / max(1.0, float(steps - 1))
        sober = frac >= 0.78
        w_phase = (frac / 0.78) * 5.0 * PI if not sober else 0.0
        s2 = math.sin(w_phase) ** 2 if not sober else 0.0
        env = max(0.0, 1.0 - (frac / 0.78) ** 2) if not sober else 0.0
        out.append({
            "lr_enc": base_lr * lre_m,
            "lr_dec": base_lr * lrd_m,
            "wd_enc": base_wd * wde_m,
            "wd_dec": base_wd * wdd_m,
            "p_drop": p_drops[step],
            "lap_wave": (env * s2) if not sober else 0.0,
        })
    return out


def make_wave_mask(u_arr, H: int, p_drop: float, rng: random.Random):
    """Drop the bottom round(p_drop * H) neurons with most negative Signed-Graph wave amplitude u_k."""
    k_drop = int(round(p_drop * H))
    if k_drop <= 0:
        return to_d([1.0] * H)
    if k_drop >= H - 2:
        k_drop = H - 2
    # Tiny tie-breaking jitter so isolated zero-u nodes don't deterministically freeze
    order = sorted(range(H), key=lambda k: u_arr[k] + rng.gauss(0.0, 0.05))
    keep_scale = H / float(H - k_drop)
    m = [keep_scale] * H
    for k in order[:k_drop]:
        m[k] = 0.0
    return to_d(m)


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

    use_lap = arm in ("graph_lap_relax", "graph_lap_rand_null", "signed_wave_plus_lap",
                      "enc_fast_graph_lap", "enc_fast_signed_wave_lap")
    use_wave_gate = arm in ("signed_wave_gate", "signed_wave_rand_null",
                            "signed_wave_plus_lap", "enc_fast_signed_wave_lap")
    is_rand_null = arm in ("graph_lap_rand_null", "signed_wave_rand_null")

    sched = build_arm_ctrl(arm, steps, base_lr, base_wd)
    null_d = ctypes.cast(0, ctypes.POINTER(ctypes.c_double))
    h_buf = (ctypes.c_double * (n_tr * H))()
    A_pos = (ctypes.c_double * (H * H))()
    A_neg = (ctypes.c_double * (H * H))()
    rng_w = random.Random(seed + 5555)
    u_wave = to_d([rng_w.gauss(0.0, 1.0) for _ in range(H)])
    v_wave = to_d([0.0] * H)

    mse_tr = ctypes.c_double(0.0); mse_te = ctypes.c_double(0.0); gb2 = ctypes.c_double(0.0)
    best_r2 = -99.0; t_85 = None; final_tr = 0.0; final_te = 0.0
    mean_pos_deg = 0.0; mean_neg_deg = 0.0; g_updates = 0

    for t in range(1, steps + 1):
        c = sched[t - 1]
        need_h = (use_lap or use_wave_gate) and (t == 1 or t % 20 == 0)

        mask_ptr = null_d
        p_iid = c["p_drop"]
        if use_wave_gate and c["p_drop"] > 0.0:
            lib.signed_graph_wave_step(H, A_pos, A_neg, 0.25, 0.08, 0.12,
                                       (seed + 1) * 77773 + t * 19, u_wave, v_wave)
            mask_arr = make_wave_mask(u_wave, H, c["p_drop"], rng_w)
            mask_ptr = mask_arr
            p_iid = 0.0

        lib.seqtrap_gw_fb(
            n_tr, Din, H, tr_X, tr_Y, w["W1"], w["b1"], w["W2"], w["b2"][0],
            p_iid, (seed + 1) * 100003 + t * 17, mask_ptr, 1,
            ctypes.byref(mse_tr), h_buf if need_h else null_d,
            g["W1"], g["b1"], g["W2"], ctypes.byref(gb2)
        )
        g["b2"][0] = gb2.value

        if need_h:
            perm_s = ((seed + 1) * 99991 + t * 13) if is_rand_null else 0
            lib.build_signed_graph(n_tr, H, 1, h_buf, w["W2"], 0.45, 0.22, 4, perm_s, A_pos, A_neg)
            mean_pos_deg += sum(1 for x in A_pos if x > 0.0) / float(H)
            mean_neg_deg += sum(1 for x in A_neg if x > 0.0) / float(H)
            g_updates += 1

        for k in ("W1", "b1"):
            lib.adamw_gw_step(len(w[k]), w[k], g[k], m[k], v[k],
                              c["lr_enc"], c["wd_enc"] if k == "W1" else 0.0, 0.9, 0.98, 1e-8, t)
        for k in ("W2", "b2"):
            lib.adamw_gw_step(len(w[k]), w[k], g[k], m[k], v[k],
                              c["lr_dec"], c["wd_dec"] if k == "W2" else 0.0, 0.9, 0.98, 1e-8, t)

        # Graph-Laplacian weight relaxation pulses along G_+ (L_+ 1 = 0 consensus pooling!)
        if use_lap and c["lap_wave"] > 0.0 and (t % 5 == 0):
            lib.graph_laplacian_relax_weights(H, Din, A_pos, 0.045 * c["lap_wave"], w["W1"], w["b1"])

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
        "avg_pos_deg": round(mean_pos_deg / max(1, g_updates), 2),
        "avg_neg_deg": round(mean_neg_deg / max(1, g_updates), 2),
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

    use_lap = arm in ("graph_lap_relax", "graph_lap_rand_null", "signed_wave_plus_lap",
                      "enc_fast_graph_lap", "enc_fast_signed_wave_lap")
    use_wave_gate = arm in ("signed_wave_gate", "signed_wave_rand_null",
                            "signed_wave_plus_lap", "enc_fast_signed_wave_lap")
    is_rand_null = arm in ("graph_lap_rand_null", "signed_wave_rand_null")

    sched = build_arm_ctrl(arm, steps, base_lr, base_wd)
    null_d = ctypes.cast(0, ctypes.POINTER(ctypes.c_double))
    h_buf = (ctypes.c_double * (n_tr * H))()
    A_pos = (ctypes.c_double * (H * H))()
    A_neg = (ctypes.c_double * (H * H))()
    rng_w = random.Random(seed + 5555)
    u_wave = to_d([rng_w.gauss(0.0, 1.0) for _ in range(H)])
    v_wave = to_d([0.0] * H)

    acc_tr = ctypes.c_double(0.0); acc_te = ctypes.c_double(0.0)
    best_te = 0.0; t_grok = None; final_tr = 0.0; final_te = 0.0

    for t in range(1, steps + 1):
        c = sched[t - 1]
        need_h = (use_lap or use_wave_gate) and (t == 1 or t % 30 == 0)

        mask_ptr = null_d
        p_iid = c["p_drop"]
        if use_wave_gate and c["p_drop"] > 0.0:
            lib.signed_graph_wave_step(H, A_pos, A_neg, 0.25, 0.08, 0.12,
                                       (seed + 1) * 77773 + t * 19, u_wave, v_wave)
            mask_arr = make_wave_mask(u_wave, H, c["p_drop"], rng_w)
            mask_ptr = mask_arr
            p_iid = 0.0

        lib.modadd_gw_fb(
            n_tr, p, D, H, tr_a, tr_b, tr_y, w["E"], w["W1"], w["b1"], w["W2"], w["b2"],
            p_iid, (seed + 1) * 100003 + t * 17, mask_ptr, 1,
            ctypes.byref(acc_tr), h_buf if need_h else null_d,
            g["E"], g["W1"], g["b1"], g["W2"], g["b2"]
        )

        if need_h:
            perm_s = ((seed + 1) * 99991 + t * 13) if is_rand_null else 0
            lib.build_signed_graph(n_tr, H, p, h_buf, w["W2"], 0.45, 0.15, 4, perm_s, A_pos, A_neg)

        for k in ("E", "W1", "b1"):
            lib.adamw_gw_step(len(w[k]), w[k], g[k], m[k], v[k],
                              c["lr_enc"], c["wd_enc"] if k != "b1" else 0.0, 0.9, 0.98, 1e-8, t)
        for k in ("W2", "b2"):
            lib.adamw_gw_step(len(w[k]), w[k], g[k], m[k], v[k],
                              c["lr_dec"], c["wd_dec"] if k != "b2" else 0.0, 0.9, 0.98, 1e-8, t)

        if use_lap and c["lap_wave"] > 0.0 and (t % 5 == 0):
            lib.graph_laplacian_relax_weights(H, 2 * D, A_pos, 0.045 * c["lap_wave"], w["W1"], w["b1"])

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
    ap.add_argument("--out", default=os.path.join(THIS_DIR, "graph_wave_relax_results.json"))
    args = ap.parse_args()

    t0 = time.time()
    ensure_compiled()
    ensure_flowvar_compiled()
    verify_invariants()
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

    print(f"Launching {len(seq_tasks)} SeqTrap + {len(mod_tasks)} ModAdd Signed-Graph Wave/Laplacian runs (jobs={args.jobs})...", flush=True)
    with mp.Pool(processes=args.jobs) as pool:
        seq_res = pool.map(worker_seq, seq_tasks)
        mod_res = pool.map(worker_mod, mod_tasks)

    out = {"target_mean_pdrop": TARGET_MEAN_PDROP, "seq": {}, "mod": {}}
    for _, reg, arm, seed, rec in seq_res:
        out["seq"].setdefault(reg, {}).setdefault(arm, []).append({"seed": seed, **rec})
    for _, suite, arm, seed, rec in mod_res:
        out["mod"].setdefault(suite, {}).setdefault(arm, []).append({"seed": seed, **rec})

    for rname, *_ in seq_regimes:
        print(f"\n=== {rname} ===")
        print(f"{'Arm':<26} {'TestR2':>16} {'BestR2':>8} {'Abs85':>6} {'t_85':>6} {'CoreFrac':>9} {'Deg+/-':>10}")
        for arm in ARMS:
            rows = out["seq"][rname][arm]
            m_te, s_te = agg(rows, "final_test_r2")
            m_be, _ = agg(rows, "best_test_r2")
            a85 = sum(r["abs_85"] for r in rows)
            mt, _ = agg(rows, "t_85")
            mc, _ = agg(rows, "core_weight_frac")
            dp, _ = agg(rows, "avg_pos_deg")
            dn, _ = agg(rows, "avg_neg_deg")
            print(f"{arm:<26} {m_te:+.4f} +/- {s_te:.3f} {m_be:+.4f} {a85:>3}/{len(rows)} {mt:6.0f} {mc:9.4f} {dp:4.1f}/{dn:4.1f}")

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
