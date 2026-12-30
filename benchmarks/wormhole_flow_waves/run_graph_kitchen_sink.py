#!/usr/bin/env python3
"""Track-1 Graph-Theory & Network-Flow Kitchen-Sink + Mechanistic Orthogonality Study.

Tests 14 arms across all 4 regimes (S1 high-var decoys, S2 high-var core counterexample,
S3 equal-var 36-decoy hard trap, M2 ModAdd-23 escape; 5 seeds = 280 runs):
  - Baselines & prior champions (plain_adamw, enc_fast_dropout_wave, enc_fast_small_world_lap)
  - 6 elementary graph / flow operations tested SOLO (all on enc_fast for apples-to-apples):
      1. mincut_curv_lap        (Triangle-Curvature + Fiedler Min-Cut Bridge Pruning on G_+)
      2. annealed_sw_lap        (Percolation-Annealed Small-World: expander eps 0.60 -> 0.05)
      3. physarum_flow_relax    (Physarum/Kirchhoff Edge-Conductance Flow Relaxation on W1)
      4. flow_congestion_reroute (Max-Flow Residual-Graph Congestion Throttling, mean_p=0.18)
      5. vertex_contract_rebirth (Function-Preserving Twin Contraction + Orthogonal Rebirth)
      6. fiedler_mincut_repel   (Small-World Laplacian + Fiedler Min-Cut Centroid Repulsion)
  - 5 principled combinations testing whether distinct winners STACK or duplicate each other:
      7. sw_plus_dropout_wave   (Small-World Laplacian + Waved Stochastic Dropout)
      8. sw_plus_physarum       (Small-World Laplacian + Physarum Edge-Conductance Flow!)
      9. annealed_sw_mincut     (Annealed Small-World + Triangle/Fiedler Min-Cut Pruning!)
     10. sw_physarum_drop       (Annealed Small-World + Physarum Flow + Waved Dropout!)
     11. kitchen_sink_all       (Annealed Small-World Min-Cut + Physarum + Contraction + Waved Dropout!)

Also logs latent mechanistic diagnostics (CoreFrac, EdgeSparsity Gini, Participation-Ratio Effective Rank
of W1) to distinguish whether winning approaches operate via the SAME or ORTHOGONAL mechanisms!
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
from run_graph_wave_relax_study import ensure_compiled as ensure_gw_compiled, load_gw_lib
from run_small_world_lap_study import make_sparse_expander_adj

ARMS = [
    "plain_adamw",
    "enc_fast_dropout_wave",
    "enc_fast_small_world_lap",
    # Solo elementary graph/flow operations (all with enc_fast)
    "mincut_curv_lap",
    "annealed_sw_lap",
    "physarum_flow_relax",
    "flow_congestion_reroute",
    "vertex_contract_rebirth",
    "fiedler_mincut_repel",
    # Combinations (testing orthogonality vs redundancy!)
    "sw_plus_dropout_wave",
    "sw_plus_physarum",
    "annealed_sw_mincut",
    "sw_physarum_drop",
    "kitchen_sink_all",
]

TARGET_MEAN_PDROP = 0.18


def ensure_ops_compiled() -> str:
    c_src = os.path.join(THIS_DIR, "graph_ops_kernel.c")
    so_path = os.path.join(THIS_DIR, "libgraphops.so")
    if (not os.path.exists(so_path)) or (os.path.getmtime(c_src) > os.path.getmtime(so_path)):
        subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC", c_src, "-lm", "-o", so_path])
    return so_path


def load_ops_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(os.path.join(THIS_DIR, "libgraphops.so"))
    c_dp = ctypes.POINTER(ctypes.c_double)
    lib.compute_fiedler_and_prune_mincut.restype = None
    lib.compute_fiedler_and_prune_mincut.argtypes = [ctypes.c_int, c_dp, ctypes.c_double, c_dp]
    lib.fiedler_mincut_repel.restype = None
    lib.fiedler_mincut_repel.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, ctypes.c_double, c_dp]
    lib.physarum_edge_relax.restype = None
    lib.physarum_edge_relax.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, c_dp]
    lib.build_flow_congestion_mask.restype = None
    lib.build_flow_congestion_mask.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_dp, ctypes.c_double, ctypes.c_uint64, c_dp,
    ]
    lib.vertex_contract_and_rebirth.restype = ctypes.c_int
    lib.vertex_contract_and_rebirth.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_double,
        ctypes.c_uint64, c_dp, c_dp, c_dp,
    ]
    return lib


def compute_diagnostics(w1_list: List[float], H: int, D_row: int):
    """Compute edge sparsity (L2/L1 normalized Hoyer sparsity in [0,1]) and approximate effective rank."""
    # Hoyer sparsity averaged across rows of W1
    sp_sum = 0.0
    sqrt_d = math.sqrt(D_row)
    for k in range(H):
        row = w1_list[k * D_row:(k + 1) * D_row]
        l1 = sum(abs(x) for x in row)
        l2 = math.sqrt(sum(x * x for x in row)) + 1e-12
        hoyer = (sqrt_d - (l1 / l2)) / (sqrt_d - 1.0)
        sp_sum += max(0.0, min(1.0, hoyer))
    edge_sparsity = sp_sum / H

    # Effective rank (participation ratio of Gram matrix G = W1^T W1: (tr G)^2 / tr(G^2))
    # Exact O(H * D^2) — tiny for D<=40!
    G = [0.0] * (D_row * D_row)
    for k in range(H):
        off = k * D_row
        for i in range(D_row):
            wi = w1_list[off + i]
            for j in range(D_row):
                G[i * D_row + j] += wi * w1_list[off + j]
    tr_g = sum(G[i * D_row + i] for i in range(D_row))
    tr_g2 = sum(x * x for x in G) + 1e-18
    eff_rank = (tr_g * tr_g) / tr_g2
    return round(edge_sparsity, 4), round(eff_rank, 2)


def get_arm_flags(arm: str) -> dict:
    return {
        "enc_fast": arm != "plain_adamw",
        "drop_iid": arm in ("enc_fast_dropout_wave", "sw_plus_dropout_wave", "sw_physarum_drop", "kitchen_sink_all"),
        "flow_reroute": arm == "flow_congestion_reroute",
        "lap_pos": arm in ("enc_fast_small_world_lap", "mincut_curv_lap", "annealed_sw_lap", "fiedler_mincut_repel",
                           "sw_plus_dropout_wave", "sw_plus_physarum", "annealed_sw_mincut", "sw_physarum_drop",
                           "kitchen_sink_all"),
        "lap_exp": arm in ("enc_fast_small_world_lap", "annealed_sw_lap", "fiedler_mincut_repel",
                           "sw_plus_dropout_wave", "sw_plus_physarum", "annealed_sw_mincut", "sw_physarum_drop",
                           "kitchen_sink_all"),
        "anneal_eps": arm in ("annealed_sw_lap", "annealed_sw_mincut", "sw_physarum_drop", "kitchen_sink_all"),
        "mincut_prune": arm in ("mincut_curv_lap", "annealed_sw_mincut", "kitchen_sink_all"),
        "mincut_repel": arm == "fiedler_mincut_repel",
        "physarum": arm in ("physarum_flow_relax", "sw_plus_physarum", "sw_physarum_drop", "kitchen_sink_all"),
        "contract": arm in ("vertex_contract_rebirth", "kitchen_sink_all"),
    }


def make_p_sched(steps: int, active: bool) -> List[float]:
    if not active:
        return [0.0] * steps
    raw = []
    for step in range(steps):
        frac = step / max(1.0, float(steps - 1))
        sober = frac >= 0.78
        w_phase = (frac / 0.78) * 5.0 * PI if not sober else 0.0
        raw.append((max(0.0, 1.0 - (frac / 0.78) ** 2) * (math.sin(w_phase) ** 2)) if not sober else 0.0)
    return normalize_pdrop(raw, TARGET_MEAN_PDROP, cap=0.65)


def worker_seq(task):
    arm, regime, init_lists, data_d, Din, H, steps, base_lr, base_wd, seed = task
    gw = load_gw_lib()
    ops = load_ops_lib()
    fl = get_arm_flags(arm)

    w = {k: to_d(v) for k, v in init_lists.items()}
    g = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    m = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    v = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    tr_X, tr_Y = to_d(data_d["tr_X"]), to_d(data_d["tr_Y"])
    te_X, te_Y = to_d(data_d["te_X"]), to_d(data_d["te_Y"])
    n_tr, n_te = data_d["n_tr"], data_d["n_te"]
    var_tr, var_te = data_d["var_tr"], data_d["var_te"]

    lre, lrd = (base_lr * 1.65, base_lr * 0.35) if fl["enc_fast"] else (base_lr, base_lr)
    wde, wdd = (base_wd / 1.65, base_wd / 0.35) if fl["enc_fast"] else (base_wd, base_wd)
    p_sched = make_p_sched(steps, fl["drop_iid"] or fl["flow_reroute"])

    null_d = ctypes.cast(0, ctypes.POINTER(ctypes.c_double))
    h_buf = (ctypes.c_double * (n_tr * H))()
    A_pos = (ctypes.c_double * (H * H))()
    A_neg = (ctypes.c_double * (H * H))()
    A_exp = (ctypes.c_double * (H * H))()
    v2_buf = (ctypes.c_double * H)()
    mask_buf = (ctypes.c_double * H)()
    rng_g = random.Random(seed + 4242)

    mse_tr = ctypes.c_double(0.0); mse_te = ctypes.c_double(0.0); gb2 = ctypes.c_double(0.0)
    best_r2 = -99.0; t_85 = None; final_tr = 0.0; final_te = 0.0
    total_merges = 0
    s_init = math.sqrt(2.0 / Din)

    for t in range(1, steps + 1):
        frac = (t - 1) / max(1.0, float(steps - 1))
        sober = frac >= 0.78
        w_phase = (frac / 0.78) * 5.0 * PI if not sober else 0.0
        s2 = math.sin(w_phase) ** 2 if not sober else 0.0
        env = max(0.0, 1.0 - (frac / 0.78) ** 2) if not sober else 0.0
        wave = (env * s2) if not sober else 0.0

        upd_g = (t == 1 or t % 20 == 0)
        need_h = (fl["lap_pos"] or fl["flow_reroute"]) and (upd_g or (fl["flow_reroute"] and t % 10 == 0))

        mask_ptr = null_d
        p_iid = p_sched[t - 1] if fl["drop_iid"] else 0.0
        if fl["flow_reroute"] and p_sched[t - 1] > 0.0 and t > 1:
            ops.build_flow_congestion_mask(n_tr, H, 1, h_buf, w["W2"], p_sched[t - 1],
                                           (seed + 1) * 55553 + t * 23, mask_buf)
            mask_ptr = mask_buf

        gw.seqtrap_gw_fb(
            n_tr, Din, H, tr_X, tr_Y, w["W1"], w["b1"], w["W2"], w["b2"][0],
            p_iid, (seed + 1) * 100003 + t * 17, mask_ptr, 1,
            ctypes.byref(mse_tr), h_buf if need_h else null_d,
            g["W1"], g["b1"], g["W2"], ctypes.byref(gb2)
        )
        g["b2"][0] = gb2.value

        if upd_g:
            if fl["lap_pos"]:
                gw.build_signed_graph(n_tr, H, 1, h_buf, w["W2"], 0.45, 0.22, 4, 0, A_pos, A_neg)
                if fl["mincut_prune"] or fl["mincut_repel"]:
                    ops.compute_fiedler_and_prune_mincut(H, A_pos, 0.25 if fl["mincut_prune"] else 0.0, v2_buf)
            if fl["lap_exp"]:
                A_exp = to_d(make_sparse_expander_adj(H, 4, rng_g))

        for k in ("W1", "b1"):
            gw.adamw_gw_step(len(w[k]), w[k], g[k], m[k], v[k], lre, wde if k == "W1" else 0.0, 0.9, 0.98, 1e-8, t)
        for k in ("W2", "b2"):
            gw.adamw_gw_step(len(w[k]), w[k], g[k], m[k], v[k], lrd, wdd if k == "W2" else 0.0, 0.9, 0.98, 1e-8, t)

        if wave > 0.0 and (t % 5 == 0):
            gam = 0.045 * wave
            if fl["lap_pos"] and fl["lap_exp"]:
                eps_exp = (0.55 * (1.0 - frac / 0.78) + 0.05) if fl["anneal_eps"] else 0.25
                gw.graph_laplacian_relax_weights(H, Din, A_pos, (1.0 - eps_exp) * gam, w["W1"], w["b1"])
                gw.graph_laplacian_relax_weights(H, Din, A_exp, eps_exp * gam, w["W1"], w["b1"])
            elif fl["lap_pos"]:
                gw.graph_laplacian_relax_weights(H, Din, A_pos, gam, w["W1"], w["b1"])
            if fl["mincut_repel"]:
                ops.fiedler_mincut_repel(H, Din, v2_buf, 0.015 * wave, w["W1"])
            if fl["physarum"]:
                ops.physarum_edge_relax(H, Din, 0.045 * wave, 1.5, w["W1"])

        if fl["contract"] and (not sober) and t > 100 and (t % 120 == 0):
            total_merges += ops.vertex_contract_and_rebirth(
                H, Din, 1, 0.92, 3, s_init, (seed + 1) * 88883 + t * 11, w["W1"], w["b1"], w["W2"]
            )

        if t % 40 == 0 or t == steps:
            gw.seqtrap_gw_fb(
                n_te, Din, H, te_X, te_Y, w["W1"], w["b1"], w["W2"], w["b2"][0],
                0.0, 1, null_d, 0, ctypes.byref(mse_te), null_d, g["W1"], g["b1"], g["W2"], ctypes.byref(gb2)
            )
            r2_te = 1.0 - mse_te.value / var_te
            if r2_te > best_r2: best_r2 = r2_te
            if t_85 is None and r2_te >= 0.85: t_85 = t
            if t == steps:
                gw.seqtrap_gw_fb(
                    n_tr, Din, H, tr_X, tr_Y, w["W1"], w["b1"], w["W2"], w["b2"][0],
                    0.0, 1, null_d, 0, ctypes.byref(mse_tr), null_d, g["W1"], g["b1"], g["W2"], ctypes.byref(gb2)
                )
                final_tr = 1.0 - mse_tr.value / var_tr
                final_te = r2_te

    w1_list = list(w["W1"])
    core_sq = sum(w1_list[k * Din + d] ** 2 for k in range(H) for d in range(4))
    tot_sq = sum(x * x for x in w1_list) + 1e-12
    sp, er = compute_diagnostics(w1_list, H, Din)
    return ("seq", regime, arm, seed, {
        "final_train_r2": round(final_tr, 4),
        "final_test_r2": round(final_te, 4),
        "best_test_r2": round(best_r2, 4),
        "abs_85": 1 if best_r2 >= 0.85 else 0,
        "t_85": t_85 if t_85 is not None else steps,
        "core_weight_frac": round(core_sq / tot_sq, 4),
        "edge_sparsity": sp,
        "eff_rank": er,
        "merges": total_merges,
    })


def worker_mod(task):
    arm, suite, init_lists, split_d, p, D, H, steps, base_lr, base_wd, seed = task
    gw = load_gw_lib()
    ops = load_ops_lib()
    fl = get_arm_flags(arm)

    w = {k: to_d(v) for k, v in init_lists.items()}
    g = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    m = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    v = {k: (ctypes.c_double * len(v))() for k, v in w.items()}
    tr_a, tr_b, tr_y = to_i32(split_d["tr_a"]), to_i32(split_d["tr_b"]), to_i32(split_d["tr_y"])
    te_a, te_b, te_y = to_i32(split_d["te_a"]), to_i32(split_d["te_b"]), to_i32(split_d["te_y"])
    n_tr, n_te = split_d["n_tr"], split_d["n_te"]

    lre, lrd = (base_lr * 1.65, base_lr * 0.35) if fl["enc_fast"] else (base_lr, base_lr)
    wde, wdd = (base_wd / 1.65, base_wd / 0.35) if fl["enc_fast"] else (base_wd, base_wd)
    p_sched = make_p_sched(steps, fl["drop_iid"] or fl["flow_reroute"])

    null_d = ctypes.cast(0, ctypes.POINTER(ctypes.c_double))
    h_buf = (ctypes.c_double * (n_tr * H))()
    A_pos = (ctypes.c_double * (H * H))()
    A_neg = (ctypes.c_double * (H * H))()
    A_exp = (ctypes.c_double * (H * H))()
    v2_buf = (ctypes.c_double * H)()
    mask_buf = (ctypes.c_double * H)()
    rng_g = random.Random(seed + 4242)

    acc_tr = ctypes.c_double(0.0); acc_te = ctypes.c_double(0.0)
    best_te = 0.0; t_grok = None; final_tr = 0.0; final_te = 0.0
    s_init = math.sqrt(2.0 / (2 * D))

    for t in range(1, steps + 1):
        frac = (t - 1) / max(1.0, float(steps - 1))
        sober = frac >= 0.78
        w_phase = (frac / 0.78) * 5.0 * PI if not sober else 0.0
        s2 = math.sin(w_phase) ** 2 if not sober else 0.0
        env = max(0.0, 1.0 - (frac / 0.78) ** 2) if not sober else 0.0
        wave = (env * s2) if not sober else 0.0

        upd_g = (t == 1 or t % 30 == 0)
        need_h = (fl["lap_pos"] or fl["flow_reroute"]) and (upd_g or (fl["flow_reroute"] and t % 15 == 0))

        mask_ptr = null_d
        p_iid = p_sched[t - 1] if fl["drop_iid"] else 0.0
        if fl["flow_reroute"] and p_sched[t - 1] > 0.0 and t > 1:
            ops.build_flow_congestion_mask(n_tr, H, p, h_buf, w["W2"], p_sched[t - 1],
                                           (seed + 1) * 55553 + t * 23, mask_buf)
            mask_ptr = mask_buf

        gw.modadd_gw_fb(
            n_tr, p, D, H, tr_a, tr_b, tr_y, w["E"], w["W1"], w["b1"], w["W2"], w["b2"],
            p_iid, (seed + 1) * 100003 + t * 17, mask_ptr, 1,
            ctypes.byref(acc_tr), h_buf if need_h else null_d,
            g["E"], g["W1"], g["b1"], g["W2"], g["b2"]
        )
        if upd_g:
            if fl["lap_pos"]:
                gw.build_signed_graph(n_tr, H, p, h_buf, w["W2"], 0.45, 0.15, 4, 0, A_pos, A_neg)
                if fl["mincut_prune"] or fl["mincut_repel"]:
                    ops.compute_fiedler_and_prune_mincut(H, A_pos, 0.25 if fl["mincut_prune"] else 0.0, v2_buf)
            if fl["lap_exp"]:
                A_exp = to_d(make_sparse_expander_adj(H, 4, rng_g))

        for k in ("E", "W1", "b1"):
            gw.adamw_gw_step(len(w[k]), w[k], g[k], m[k], v[k], lre, wde if k != "b1" else 0.0, 0.9, 0.98, 1e-8, t)
        for k in ("W2", "b2"):
            gw.adamw_gw_step(len(w[k]), w[k], g[k], m[k], v[k], lrd, wdd if k != "b2" else 0.0, 0.9, 0.98, 1e-8, t)

        if wave > 0.0 and (t % 5 == 0):
            gam = 0.045 * wave
            if fl["lap_pos"] and fl["lap_exp"]:
                eps_exp = (0.55 * (1.0 - frac / 0.78) + 0.05) if fl["anneal_eps"] else 0.25
                gw.graph_laplacian_relax_weights(H, 2 * D, A_pos, (1.0 - eps_exp) * gam, w["W1"], w["b1"])
                gw.graph_laplacian_relax_weights(H, 2 * D, A_exp, eps_exp * gam, w["W1"], w["b1"])
            elif fl["lap_pos"]:
                gw.graph_laplacian_relax_weights(H, 2 * D, A_pos, gam, w["W1"], w["b1"])
            if fl["mincut_repel"]:
                ops.fiedler_mincut_repel(H, 2 * D, v2_buf, 0.015 * wave, w["W1"])
            if fl["physarum"]:
                ops.physarum_edge_relax(H, 2 * D, 0.045 * wave, 1.5, w["W1"])

        if fl["contract"] and (not sober) and t > 150 and (t % 180 == 0):
            ops.vertex_contract_and_rebirth(H, 2 * D, p, 0.92, 3, s_init, (seed + 1) * 88883 + t * 11,
                                            w["W1"], w["b1"], w["W2"])

        if t % 60 == 0 or t == steps:
            gw.modadd_gw_fb(
                n_te, p, D, H, te_a, te_b, te_y, w["E"], w["W1"], w["b1"], w["W2"], w["b2"],
                0.0, 1, null_d, 0, ctypes.byref(acc_te), null_d, g["E"], g["W1"], g["b1"], g["W2"], g["b2"]
            )
            if acc_te.value > best_te: best_te = acc_te.value
            if t_grok is None and acc_te.value >= 0.90: t_grok = t
            if t == steps:
                gw.modadd_gw_fb(
                    n_tr, p, D, H, tr_a, tr_b, tr_y, w["E"], w["W1"], w["b1"], w["W2"], w["b2"],
                    0.0, 1, null_d, 0, ctypes.byref(acc_tr), null_d, g["E"], g["W1"], g["b1"], g["W2"], g["b2"]
                )
                final_tr = acc_tr.value
                final_te = acc_te.value

    sp, er = compute_diagnostics(list(w["W1"]), H, 2 * D)
    return ("mod", suite, arm, seed, {
        "final_train_acc": round(final_tr, 4),
        "final_test_acc": round(final_te, 4),
        "best_test_acc": round(best_te, 4),
        "grokked_90": 1 if best_te >= 0.90 else 0,
        "t_grok_90": t_grok if t_grok is not None else steps,
        "edge_sparsity": sp,
        "eff_rank": er,
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", default=os.path.join(THIS_DIR, "graph_kitchen_sink_results.json"))
    args = ap.parse_args()

    t0 = time.time()
    ensure_ops_compiled()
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

    print(f"Launching {len(seq_tasks)} SeqTrap + {len(mod_tasks)} ModAdd Kitchen-Sink runs (jobs={args.jobs})...", flush=True)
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
        print(f"{'Arm':<26} {'TestR2':>16} {'Abs85':>6} {'t_85':>6} {'CoreFrac':>9} {'Spars':>7} {'EffRk':>6}")
        for arm in ARMS:
            rows = out["seq"][rname][arm]
            m_te, s_te = agg(rows, "final_test_r2")
            a85 = sum(r["abs_85"] for r in rows)
            mt, _ = agg(rows, "t_85")
            mc, _ = agg(rows, "core_weight_frac")
            msp, _ = agg(rows, "edge_sparsity")
            mer, _ = agg(rows, "eff_rank")
            print(f"{arm:<26} {m_te:+.4f} +/- {s_te:.3f} {a85:>3}/{len(rows)} {mt:6.0f} {mc:9.4f} {msp:7.4f} {mer:6.2f}")

    print("\n=== M2_modadd_escape ===")
    print(f"{'Arm':<26} {'TestAcc':>16} {'BestAcc':>8} {'Grok90':>6} {'t_grok':>6} {'Spars':>7} {'EffRk':>6}")
    for arm in ARMS:
        rows = out["mod"]["M2_modadd_escape"][arm]
        m_te, s_te = agg(rows, "final_test_acc")
        m_be, _ = agg(rows, "best_test_acc")
        g90 = sum(r["grokked_90"] for r in rows)
        mt, _ = agg(rows, "t_grok_90")
        msp, _ = agg(rows, "edge_sparsity")
        mer, _ = agg(rows, "eff_rank")
        print(f"{arm:<26} {m_te:.4f} +/- {s_te:.3f} {m_be:.4f} {g90:>3}/{len(rows)} {mt:6.0f} {msp:7.4f} {mer:6.2f}")

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {args.out} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
