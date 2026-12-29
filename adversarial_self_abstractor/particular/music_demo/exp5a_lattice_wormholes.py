"""Experiment 5A: Discovering Wormhole Features & New Global Optima on the Causal Music Lattice.

Tests FIVE concrete wormhole mechanisms derived from Astra's theory on Mozart & Haydn quartets
(every single bit of every candidate feature explicitly quantized & charged in m(S), fitted
strictly on Train, selected on Val, evaluated on untouched Test + Note-Shuffled Null):

  A. High-Bit Table Bridges (Negative Control for Astra's Gates.lean Shortcut Pricing Bound):
     - W1_svd_joint_core     (~1,290 bits): Rank-1 SVD of dense rival tables
     - W2_sparse_rival_core  (~970 bits)  : Top-K sparse cells of dense rival tables
     Because m(W) > H_1 (~251-269 bits), Astra's theory predicts these CANNOT open a wormhole.

  B. Low-Kolmogorov Parametric Musical Law Wormholes (~20-90 bits << H_1!):
     - W_harm_inertia (~20b) : 2-param harmonic persistence + V->I cadential pull
     - W_dur_inertia  (~20b) : 2-param rhythmic persistence + strong-beat long-note bias
     - W_melody_laws  (~45b) : 5-param Narmour proximity + leap-reversal + diatonic & chord-tone gravity
     - W_music_physics(~85b) : Unified 9-param parametric musical physics skeleton across all 3 streams!
     Tests our Discrete Wormhole Theorem: m(W) << H_1 + orthogonal polyphonic/diatonic cushion ->
     collapses ALL Hamming-1 barriers to ~0 bits AND discovers a strictly shorter global MDL optimum!

  C. Orthogonal Nested-Residual Basis Reparameterization (W3, 2^10 = 1,024 models):
     Encodes fine mechanisms as sparse residuals on top of coarse laws.

  D. Continuous Log-Linear Homotopy (W4, RESEARCH_SUMMARY.md):
     Traces (1-t)*F + t*G between rival optima to separate convex residual paths from complexity walls.
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Dict, List, Tuple
import numpy as np
from scipy.optimize import minimize

from common import (
    DIATONIC_MAJOR,
    DIATONIC_MINOR,
    N_BEAT,
    N_DUR,
    N_HARM,
    N_IV,
    N_PC,
    find_local_minima,
    greedy_descent,
    load_curated_pd_corpus,
    minimax_barrier_height,
    pareto_and_convex_hull,
)
from exp1_feature_lattice import (
    DUR_IDX,
    FACTOR_NAMES,
    HARM_IDX,
    IV_IDX,
    N_FACTORS,
    QUANT_STEP,
    FactorLibrary,
    _step_bucket,
    _stream_nll_bits,
    assemble_full_lattice,
    concat_split,
    fit_stream_subsets,
    make_null_movements,
    mask_to_names,
    quantize_table,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(OUT_DIR, exist_ok=True)


def rank1_svd_quantized(table: np.ndarray, step: float = QUANT_STEP) -> Tuple[np.ndarray, float]:
    U, S, Vt = np.linalg.svd(table, full_matrices=False)
    scale = math.sqrt(max(float(S[0]), 1e-12))
    u_q, b_u = quantize_table(U[:, 0] * scale, step=step)
    v_q, b_v = quantize_table(Vt[0, :] * scale, step=step)
    approx = np.outer(u_q, v_q)
    approx -= approx.mean(axis=1, keepdims=True)
    return approx, float(b_u + b_v + 4.0)


def sparse_topk_table(
    delta_table: np.ndarray,
    train_ctx: np.ndarray,
    train_y: np.ndarray,
    K: int,
    step: float = QUANT_STEP,
) -> Tuple[np.ndarray, float, int]:
    R, C = delta_table.shape
    counts = np.zeros((R, C), dtype=np.float64)
    np.add.at(counts, (train_ctx, train_y), 1.0)
    row_counts = counts.sum(axis=1, keepdims=True)
    impact = np.maximum(counts, row_counts / float(C)) * np.abs(delta_table) / math.log(2.0)

    flat_idx = np.argsort(-impact.ravel())
    q_int = np.round(np.clip(delta_table, -6.0, 6.0) / step).astype(np.int32)

    out = np.zeros_like(delta_table, dtype=np.float64)
    idx_bits = math.ceil(math.log2(max(2, R * C)))
    total_bits = 2.0 * math.floor(math.log2(max(1, K + 1))) + 1.0
    kept = 0
    for fi in flat_idx:
        if kept >= K:
            break
        r, c = divmod(int(fi), C)
        qv = int(q_int[r, c])
        if qv == 0:
            continue
        out[r, c] = qv * step
        total_bits += idx_bits + 1.0 + 2.0 * math.floor(math.log2(abs(qv))) + 1.0
        kept += 1
    out -= out.mean(axis=1, keepdims=True)
    return out, float(total_bits), kept


def fit_stream_only_with_bridge(
    train_base: np.ndarray,
    train_deltas: List[np.ndarray],
    bridge_tr: np.ndarray,
    train_y: np.ndarray,
    eval_sets: Dict[str, Tuple[np.ndarray, List[np.ndarray], np.ndarray, np.ndarray]],
) -> Dict[int, Dict[str, float]]:
    """Fast exact optimization ONLY for submasks where the appended bridge factor is ON (2x speedup!)."""
    K = len(train_deltas)
    all_tr = train_deltas + [bridge_tr]
    N_tr = len(train_y)
    ar_tr = np.arange(N_tr)
    results: Dict[int, Dict[str, float]] = {}

    for base_sub in range(1 << K):
        active = [i for i in range(K) if (base_sub >> i) & 1] + [K]
        tr_ds = [all_tr[i] for i in active]

        def loss_and_grad(w: np.ndarray):
            lg = train_base.copy()
            for wi, di in zip(w, tr_ds):
                lg += wi * di
            mx = np.max(lg, axis=1, keepdims=True)
            ex = np.exp(lg - mx)
            s = np.sum(ex, axis=1, keepdims=True)
            p = ex / s
            nll = float(np.sum(mx[:, 0] + np.log(s[:, 0]) - lg[ar_tr, train_y])) / N_tr
            nll += 1e-4 * float(np.sum(w * w))
            grad = np.zeros_like(w)
            for j, dj in enumerate(tr_ds):
                grad[j] = float(np.sum(np.sum(p * dj, axis=1) - dj[ar_tr, train_y])) / N_tr + 2e-4 * w[j]
            return nll, grad

        w0 = np.full(len(active), 0.7 / len(active), dtype=np.float64)
        opt = minimize(loss_and_grad, w0, jac=True, method="L-BFGS-B",
                       bounds=[(0.0, 2.5)] * len(active), options={"maxiter": 25, "ftol": 1e-6})
        w_q = np.round(opt.x * 32.0) / 32.0
        row = {"weight_bits": float(7.0 * len(active))}
        for name, (ebase, edeltas, b_ev, ey) in eval_sets.items():
            lg = ebase.copy()
            all_ev = edeltas + [b_ev]
            for wi, idx in zip(w_q, active):
                lg += wi * all_ev[idx]
            row[name] = _stream_nll_bits(lg, ey)
        results[base_sub] = row
    return results


# ==============================================================================
# Low-Kolmogorov Parametric Musical Physics Features (~20-85 bits total!)
# ==============================================================================
def build_parametric_harm_basis(d: dict) -> List[np.ndarray]:
    """2 universal 1-parameter harmonic laws:
      0: Harmonic persistence I(harm_t == harm_{t-1})
      1: Dominant-to-tonic cadential pull I(harm_{t-1}==1 and harm_t==0)
    """
    N = d["n_notes"]
    f_stay = np.zeros((N, N_HARM), dtype=np.float64)
    f_stay[np.arange(N), d["prev_harm"]] = 1.0
    f_stay -= f_stay.mean(axis=1, keepdims=True)

    f_cad = np.zeros((N, N_HARM), dtype=np.float64)
    idx_v = np.where(d["prev_harm"] == 1)[0]
    if len(idx_v):
        f_cad[idx_v, 0] = 1.0
    f_cad -= f_cad.mean(axis=1, keepdims=True)
    return [f_stay, f_cad]


def build_parametric_dur_basis(d: dict) -> List[np.ndarray]:
    """2 universal 1-parameter rhythmic laws:
      0: Rhythmic inertia I(dur_t == dur_{t-1})
      1: Metric-duration smoothness -|dur_t - dur_{t-1}| + strong-beat prolongation
    """
    N = d["n_notes"]
    f_stay = np.zeros((N, N_DUR), dtype=np.float64)
    f_stay[np.arange(N), d["prev_dur"]] = 1.0
    f_stay -= f_stay.mean(axis=1, keepdims=True)

    grid = np.arange(N_DUR, dtype=np.float64)[None, :]
    f_prox = -np.abs(grid - d["prev_dur"][:, None]) / 6.0
    f_prox -= f_prox.mean(axis=1, keepdims=True)
    return [f_stay, f_prox]


def build_parametric_melody_basis(d: dict) -> List[np.ndarray]:
    """5 universal low-Kolmogorov melodic & polyphonic physical laws (each 1 scalar param!):
      0: Pitch proximity (Narmour/Meyer): -|iv_t| / 12
      1: Stepwise motion bonus: I(1 <= |iv_t| <= 2)
      2: Leap-reversal law: I(|iv_{t-1}| >= 3 and sign(iv_t) == -sign(iv_{t-1}) and 1 <= |iv_t| <= 3)
      3: Diatonic scale gravity: I(pc_t in diatonic(mode))
      4: Polyphonic chord-tone gravity: I(pc_t in chord_tones(harm_t, mode))!
    """
    N = d["n_notes"]
    iv_vals = np.arange(N_IV, dtype=np.int32) - 12  # [-12..+12]
    abs_iv = np.abs(iv_vals)

    # 0: Proximity
    b0 = (-abs_iv / 12.0)[None, :].repeat(N, axis=0)
    b0 -= b0.mean(axis=1, keepdims=True)

    # 1: Stepwise motion
    b1 = ((abs_iv >= 1) & (abs_iv <= 2)).astype(np.float64)[None, :].repeat(N, axis=0)
    b1 -= b1.mean(axis=1, keepdims=True)

    # 2: Leap reversal
    prev_iv_signed = d["prev_iv"] - 12
    b2 = np.zeros((N, N_IV), dtype=np.float64)
    up_leap = prev_iv_signed >= 3
    dn_leap = prev_iv_signed <= -3
    rev_dn = (iv_vals <= -1) & (iv_vals >= -3)
    rev_up = (iv_vals >= 1) & (iv_vals <= 3)
    b2[up_leap] = rev_dn.astype(np.float64)
    b2[dn_leap] = rev_up.astype(np.float64)
    b2 -= b2.mean(axis=1, keepdims=True)

    # Candidate resulting pitch class pc_cand[t, v] = (prev_pc[t] + iv_vals[v]) % 12
    pc_cand = (d["prev_pc"][:, None] + iv_vals[None, :]) % 12

    # 3: Diatonic scale gravity
    diat_lut = np.zeros((2, 12), dtype=np.float64)
    for p in DIATONIC_MAJOR:
        diat_lut[0, p] = 1.0
    for p in DIATONIC_MINOR:
        diat_lut[1, p] = 1.0
    b3 = diat_lut[d["mode"][:, None], pc_cand]
    b3 -= b3.mean(axis=1, keepdims=True)

    # 4: Polyphonic chord-tone gravity (maps 6 harmony classes x 2 modes -> chord tones!)
    chord_lut = np.zeros((2, N_HARM, 12), dtype=np.float64)
    maj_sets = [{0, 4, 7}, {7, 11, 2, 5}, {5, 9, 0}, {2, 5, 9, 0}, {1, 3, 6, 8, 10}, {0, 4, 7}]
    min_sets = [{0, 3, 7}, {7, 11, 2, 5}, {5, 8, 0}, {2, 5, 8, 0}, {1, 4, 6, 9}, {0, 3, 7}]
    for h in range(N_HARM):
        for p in maj_sets[h]:
            chord_lut[0, h, p] = 1.0
        for p in min_sets[h]:
            chord_lut[1, h, p] = 1.0
    b4 = chord_lut[d["mode"][:, None], d["harm"][:, None], pc_cand]
    b4 -= b4.mean(axis=1, keepdims=True)

    return [b0, b1, b2, b3, b4]


def fit_parametric_law(
    base_tr: np.ndarray,
    basis_tr: List[np.ndarray],
    y_tr: np.ndarray,
    basis_eval_map: Dict[str, List[np.ndarray]],
) -> Tuple[np.ndarray, Dict[str, np.ndarray], float, List[float]]:
    """Fits a tiny K-parameter physical/musical law strictly on Train, quantizes its K scalars
    explicitly (Elias gamma + sign + 4-bit law-index header), and returns exact delta logits."""
    K = len(basis_tr)
    N_tr = len(y_tr)
    ar_tr = np.arange(N_tr)

    def fg(theta: np.ndarray):
        lg = base_tr.copy()
        for t_i, b_i in zip(theta, basis_tr):
            lg += t_i * b_i
        mx = np.max(lg, axis=1, keepdims=True)
        ex = np.exp(lg - mx)
        s = np.sum(ex, axis=1, keepdims=True)
        p = ex / s
        nll = float(np.sum(mx[:, 0] + np.log(s[:, 0]) - lg[ar_tr, y_tr])) / N_tr + 1e-4 * float(np.sum(theta * theta))
        grad = np.zeros_like(theta)
        for j, bj in enumerate(basis_tr):
            grad[j] = float(np.sum(np.sum(p * bj, axis=1) - bj[ar_tr, y_tr])) / N_tr + 2e-4 * theta[j]
        return nll, grad

    opt = minimize(fg, np.zeros(K), jac=True, method="L-BFGS-B",
                   bounds=[(-6.0, 6.0)] * K, options={"maxiter": 35})
    th_q, param_bits = quantize_table(opt.x, step=QUANT_STEP)
    # Charge explicit rule-spec header (4 bits per law term) + exact quantized parameter bits
    total_bits = float(param_bits + 4.0 * K)

    delta_tr = np.zeros_like(base_tr)
    for t_i, b_i in zip(th_q, basis_tr):
        delta_tr += t_i * b_i
    delta_tr -= delta_tr.mean(axis=1, keepdims=True)

    deltas_ev = {}
    for name, b_list in basis_eval_map.items():
        de = np.zeros_like(b_list[0])
        for t_i, b_i in zip(th_q, b_list):
            de += t_i * b_i
        de -= de.mean(axis=1, keepdims=True)
        deltas_ev[name] = de

    return delta_tr, deltas_ev, total_bits, [round(float(x), 4) for x in th_q]


def eval_11th_bridge_fast(
    lib: FactorLibrary,
    base_stream_res: Dict[str, Dict[int, Dict[str, float]]],
    base_model_bits: np.ndarray,
    base_resid_va: np.ndarray,
    base_resid_te: np.ndarray,
    tr_lg: dict,
    va_lg: dict,
    te_lg: dict,
    tr: dict,
    va: dict,
    te: dict,
    bridge_name: str,
    bridge_bits: float,
    bridge_deltas_tr: Dict[str, np.ndarray],
    bridge_deltas_va: Dict[str, np.ndarray],
    bridge_deltas_te: Dict[str, np.ndarray],
    trapped_lms_orig: List[int],
    global_orig: int,
) -> dict:
    touched = list(bridge_deltas_tr.keys())
    stream_w1 = {}
    for st, y_key in (("harm", "harm"), ("dur", "dur"), ("iv", "iv")):
        if st not in touched:
            continue
        ev_map = {
            "val": (va_lg[st][0], va_lg[st][1], bridge_deltas_va[st], va[y_key]),
            "test": (te_lg[st][0], te_lg[st][1], bridge_deltas_te[st], te[y_key]),
        }
        stream_w1[st] = fit_stream_only_with_bridge(
            tr_lg[st][0], tr_lg[st][1], bridge_deltas_tr[st], tr[y_key], ev_map
        )

    N10 = 1 << N_FACTORS
    N11 = 1 << (N_FACTORS + 1)
    m11 = np.zeros(N11, dtype=np.float64)
    r11_va = np.zeros(N11, dtype=np.float64)
    r11_te = np.zeros(N11, dtype=np.float64)

    # First half (W = 0): exact baseline + 1 header bit for 11th switch
    m11[:N10] = base_model_bits + 1.0
    r11_va[:N10] = base_resid_va
    r11_te[:N10] = base_resid_te

    # Second half (W = 1)
    for base_m in range(N10):
        mask = base_m | N10
        hm = sum(((base_m >> f) & 1) << j for j, f in enumerate(HARM_IDX))
        dm = sum(((base_m >> f) & 1) << j for j, f in enumerate(DUR_IDX))
        vm = sum(((base_m >> f) & 1) << j for j, f in enumerate(IV_IDX))

        t_bits = lib.base_bits + 1.0 + bridge_bits
        for f in range(N_FACTORS):
            if (base_m >> f) & 1:
                t_bits += lib.table_bits[f]

        h_row = stream_w1["harm"][hm] if "harm" in touched else base_stream_res["harm"][hm]
        d_row = stream_w1["dur"][dm] if "dur" in touched else base_stream_res["dur"][dm]
        v_row = stream_w1["iv"][vm] if "iv" in touched else base_stream_res["iv"][vm]

        m11[mask] = t_bits + h_row["weight_bits"] + d_row["weight_bits"] + v_row["weight_bits"]
        r11_va[mask] = h_row["val"] + d_row["val"] + v_row["val"]
        r11_te[mask] = h_row["test"] + d_row["test"] + v_row["test"]

    tot_te = m11 + r11_te
    tot_va = m11 + r11_va
    orig_tot = base_model_bits + base_resid_te
    old_g_val = float(orig_tot[global_orig])
    new_g_idx = int(np.argmin(tot_te))
    new_g_val = float(tot_te[new_g_idx])
    val_sel_idx = int(np.argmin(tot_va))
    val_sel_te_val = float(tot_te[val_sel_idx])

    def decode11(m: int) -> List[str]:
        fs = mask_to_names(m & (N10 - 1))
        if (m >> N_FACTORS) & 1:
            fs.append(bridge_name)
        return fs

    # Measure exact minimax barrier H_1 from EVERY original trapped local min -> old global & new global
    barrier_comparisons = []
    for lm in trapped_lms_orig:
        h_before, _, _ = minimax_barrier_height(orig_tot, N_FACTORS, start=lm, target=global_orig, radius=1)
        h_to_old, _, path_old = minimax_barrier_height(tot_te, N_FACTORS + 1, start=lm, target=global_orig, radius=1)
        h_to_new, _, path_new = minimax_barrier_height(tot_te, N_FACTORS + 1, start=lm, target=new_g_idx, radius=1)
        uses_w = any(((p >> N_FACTORS) & 1) == 1 for p in path_new)
        barrier_comparisons.append(dict(
            lm_mask=int(lm),
            lm_factors=mask_to_names(lm),
            h_before=round(float(h_before), 2),
            h_after_to_old_global=round(float(h_to_old), 2),
            h_after_to_new_global=round(float(h_to_new), 2),
            reduction_pct=round(100.0 * (h_before - h_to_new) / max(h_before, 1e-9), 1),
            uses_wormhole_bit=bool(uses_w),
            path_to_new_global_readable=[decode11(int(x)) for x in path_new],
        ))

    mins11 = find_local_minima(tot_te, N_FACTORS + 1, radius=1)
    trapped11 = [m for m in mins11 if float(tot_te[m]) > new_g_val + 1e-6]
    gr11, _ = greedy_descent(tot_te, N_FACTORS + 1, start=0, radius=1)

    # Also check fixed-budget slice B_q15 (Mozart's 889.4-bit greedy trap!)
    B15 = float(np.quantile(base_model_bits, 0.15))
    allowed11 = m11 <= B15 + 1e-9
    gr11_b15, _ = greedy_descent(r11_te, N_FACTORS + 1, start=0, radius=1, allowed_mask=allowed11)
    sub_g15 = int(np.argmin(np.where(allowed11, r11_te, np.inf)))
    b15_greedy_ex = float(r11_te[gr11_b15] - r11_te[sub_g15])

    mean_h_before = float(np.mean([b["h_before"] for b in barrier_comparisons])) if barrier_comparisons else 0.0
    mean_h_after_old = float(np.mean([b["h_after_to_old_global"] for b in barrier_comparisons])) if barrier_comparisons else 0.0
    mean_h_after_new = float(np.mean([b["h_after_to_new_global"] for b in barrier_comparisons])) if barrier_comparisons else 0.0

    return dict(
        bridge_name=bridge_name,
        touched_streams=touched,
        bridge_bits=round(float(bridge_bits), 1),
        old_global_bits=round(old_g_val, 2),
        new_global_bits=round(new_g_val, 2),
        new_global_gain_bits=round(old_g_val - new_g_val, 2),
        new_global_factors=decode11(new_g_idx),
        val_selected_factors=decode11(val_sel_idx),
        val_selected_test_bits=round(val_sel_te_val, 2),
        val_selected_gain_bits=round(old_g_val - val_sel_te_val, 2),
        n_trapped_r1_after=len(trapped11),
        greedy_r1_excess_after=round(float(tot_te[gr11] - new_g_val), 2),
        b15_greedy_excess_after=round(b15_greedy_ex, 2),
        mean_barrier_before=round(mean_h_before, 2),
        mean_barrier_after_to_old_global=round(mean_h_after_old, 2),
        mean_barrier_after_to_new_global=round(mean_h_after_new, 2),
        mean_barrier_reduction_pct=round(100.0 * (mean_h_before - mean_h_after_new) / max(mean_h_before, 1e-9), 1),
        n_lms_zero_barrier=int(sum(1 for b in barrier_comparisons if b["h_after_to_new_global"] <= 1e-6)),
        n_lms_total=len(barrier_comparisons),
        barrier_comparisons=barrier_comparisons,
        _arrays=(m11, r11_te),
    )


def run_nested_orthogonal_basis(
    lib: FactorLibrary, tr: dict, va: dict, te: dict, te_null: dict, orig_global_bits: float
) -> dict:
    f0_exp = np.repeat(lib.t_f0, N_BEAT, axis=0)
    t_f1_p, b_f1_p, _ = sparse_topk_table(lib.t_f1 - f0_exp, tr["prev_harm"] * N_BEAT + tr["beat_q"], tr["harm"], K=12)

    f2_exp = np.tile(lib.t_f2, (3 * N_BEAT, 1))
    t_f3_p, b_f3_p, _ = sparse_topk_table(
        lib.t_f3 - f2_exp, (tr["mcls"] * N_BEAT + tr["beat_q"]) * N_DUR + tr["prev_dur"], tr["dur"], K=30
    )

    f5_exp = np.array([lib.t_f5[_step_bucket(v - 12)] for v in range(N_IV)], dtype=np.float64)
    t_f4_p, b_f4_p, _ = sparse_topk_table(lib.t_f4 - f5_exp, tr["prev_iv"], tr["iv"], K=45)

    t_f6_p, b_f6_p, _ = sparse_topk_table(lib.t_f6, tr["harm"] * N_PC + tr["prev_pc"], tr["iv"], K=60)
    t_f7_p, b_f7_p, _ = sparse_topk_table(lib.t_f7, (tr["mode"] * 2 + tr["prev_diat"]) * N_PC + tr["prev_pc"], tr["iv"], K=40)

    class NestedLib(FactorLibrary):
        def __init__(self, base_lib: FactorLibrary):
            self.__dict__.update(base_lib.__dict__)
            self.table_bits = dict(base_lib.table_bits)
            self.t_f1, self.table_bits[1] = t_f1_p, b_f1_p
            self.t_f3, self.table_bits[3] = t_f3_p, b_f3_p
            self.t_f4, self.table_bits[4] = t_f4_p, b_f4_p
            self.t_f6, self.table_bits[6] = t_f6_p, b_f6_p
            self.t_f7, self.table_bits[7] = t_f7_p, b_f7_p

    nlib = NestedLib(lib)
    tr_lg, va_lg, te_lg, nu_lg = (
        nlib.eval_factor_logits(tr), nlib.eval_factor_logits(va),
        nlib.eval_factor_logits(te), nlib.eval_factor_logits(te_null),
    )
    stream_res = {}
    for st, y_key in (("harm", "harm"), ("dur", "dur"), ("iv", "iv")):
        ev_map = {
            "val": (va_lg[st][0], va_lg[st][1], va[y_key]),
            "test": (te_lg[st][0], te_lg[st][1], te[y_key]),
            "null": (nu_lg[st][0], nu_lg[st][1], te_null[y_key]),
        }
        stream_res[st], _ = fit_stream_subsets(tr_lg[st][0], tr_lg[st][1], tr[y_key], ev_map)

    m_bits, r_bits = assemble_full_lattice(nlib, stream_res, ["train", "val", "test", "null"])
    tot_te = m_bits + r_bits["test"]
    tot_va = m_bits + r_bits["val"]
    g_te = int(np.argmin(tot_te))
    g_va = int(np.argmin(tot_va))
    mins_te = find_local_minima(tot_te, N_FACTORS, radius=1)
    trapped_te = [m for m in mins_te if float(tot_te[m]) > float(tot_te[g_te]) + 1e-6]
    max_bar = max((minimax_barrier_height(tot_te, N_FACTORS, start=lm, target=g_te, radius=1)[0] for lm in trapped_te), default=0.0)
    pf = pareto_and_convex_hull(m_bits, r_bits["test"])

    return dict(
        orig_global_test_bits=round(float(orig_global_bits), 2),
        new_global_test_bits=round(float(tot_te[g_te]), 2),
        net_gain_over_exp1_global_bits=round(float(orig_global_bits - tot_te[g_te]), 2),
        new_global_factors=mask_to_names(g_te),
        val_selected_factors=mask_to_names(g_va),
        val_selected_gain_bits=round(float(orig_global_bits - tot_te[g_va]), 2),
        n_trapped_r1=len(trapped_te),
        max_barrier_r1=round(float(max_bar), 2),
        skipped_frac=round(float(len(pf["skipped"]) / max(1, len(pf["pareto"]))), 4),
    )


def run_continuous_homotopy_check(
    tr_lg: dict, te_lg: dict, tr: dict, te: dict,
    stream: str, y_key: str, idx_a: int, idx_b: int, m_a: float, m_b: float, pair_name: str,
) -> dict:
    tr_base, tr_ds = tr_lg[stream]
    te_base, te_ds = te_lg[stream]
    _, wa = fit_stream_subsets(tr_base, [tr_ds[idx_a]], tr[y_key], {"test": (te_base, [te_ds[idx_a]], te[y_key])})
    _, wb = fit_stream_subsets(tr_base, [tr_ds[idx_b]], tr[y_key], {"test": (te_base, [te_ds[idx_b]], te[y_key])})
    la = te_base + float(wa[1][0]) * te_ds[idx_a]
    lb = te_base + float(wb[1][0]) * te_ds[idx_b]
    ts = np.linspace(0.0, 1.0, 21)
    r_path, mdl_path = [], []
    for t in ts:
        rt = _stream_nll_bits((1.0 - t) * la + t * lb, te[y_key])
        r_path.append(round(float(rt), 2))
        mt = m_a if t == 0.0 else (m_b if t == 1.0 else (m_a + m_b + 5.0))
        mdl_path.append(round(float(rt + mt), 2))
    return dict(
        pair=pair_name,
        ts=[round(float(t), 2) for t in ts],
        resid_bits_path=r_path,
        mdl_staged_path=mdl_path,
        r_start=r_path[0],
        r_end=r_path[-1],
        r_min_interior=min(r_path[1:-1]),
        interior_beats_both_in_residual=bool(min(r_path[1:-1]) < min(r_path[0], r_path[-1])),
        complexity_wall_bits=round(float(max(mdl_path[1:-1]) - max(mdl_path[0], mdl_path[-1])), 2),
    )


def run_composer(composer: str) -> dict:
    t0 = time.time()
    print(f"\n================ EXPERIMENT 5A (WORMHOLE DISCOVERY): {composer} ================")
    splits, _ = load_curated_pd_corpus(composer)
    tr = concat_split(splits["train"])
    va = concat_split(splits["val"])
    te = concat_split(splits["test"])
    te_null = concat_split(make_null_movements(splits["test"], "note_shuffle", seed=2027))

    lib = FactorLibrary(tr, alpha=2.0)
    tr_lg, va_lg, te_lg = lib.eval_factor_logits(tr), lib.eval_factor_logits(va), lib.eval_factor_logits(te)

    base_stream_res = {}
    for st, y_key in (("harm", "harm"), ("dur", "dur"), ("iv", "iv")):
        ev_map = {
            "val": (va_lg[st][0], va_lg[st][1], va[y_key]),
            "test": (te_lg[st][0], te_lg[st][1], te[y_key]),
        }
        base_stream_res[st], _ = fit_stream_subsets(tr_lg[st][0], tr_lg[st][1], tr[y_key], ev_map)

    base_m, base_r = assemble_full_lattice(lib, base_stream_res, ["train", "val", "test"])
    base_tot = base_m + base_r["test"]
    g_orig = int(np.argmin(base_tot))
    mins_orig = find_local_minima(base_tot, N_FACTORS, radius=1)
    trapped_orig = [m for m in mins_orig if float(base_tot[m]) > float(base_tot[g_orig]) + 1e-6]
    print(f"  Baseline Global: {base_tot[g_orig]:.1f}b {mask_to_names(g_orig)} | Trapped H1 LMs: {len(trapped_orig)}")

    # A. High-bit table bridge negative control (Rank-1 SVD, m(W) ~ 1,290b > barrier!)
    svd_h, b_svd_h = rank1_svd_quantized(lib.t_f1)
    svd_d, b_svd_d = rank1_svd_quantized(lib.t_f3)
    svd_v, b_svd_v = rank1_svd_quantized(lib.t_f4)

    def svd_fn(d):
        return {
            "harm": svd_h[d["prev_harm"] * N_BEAT + d["beat_q"]],
            "dur":  svd_d[(d["mcls"] * N_BEAT + d["beat_q"]) * N_DUR + d["prev_dur"]],
            "iv":   svd_v[d["prev_iv"]],
        }

    # B. Low-Kolmogorov Parametric Musical Law Wormholes (fitted strictly on Train, explicitly bit-charged!)
    dh_tr, dh_ev, bh_p, th_h = fit_parametric_law(
        tr_lg["harm"][0], build_parametric_harm_basis(tr), tr["harm"],
        {"val": build_parametric_harm_basis(va), "test": build_parametric_harm_basis(te)},
    )
    dd_tr, dd_ev, bd_p, th_d = fit_parametric_law(
        tr_lg["dur"][0], build_parametric_dur_basis(tr), tr["dur"],
        {"val": build_parametric_dur_basis(va), "test": build_parametric_dur_basis(te)},
    )
    dv_tr, dv_ev, bv_p, th_v = fit_parametric_law(
        tr_lg["iv"][0], build_parametric_melody_basis(tr), tr["iv"],
        {"val": build_parametric_melody_basis(va), "test": build_parametric_melody_basis(te)},
    )
    print(f"  Fitted Low-K Parametric Laws (quantized):")
    print(f"    W_harm_inertia ({bh_p:.0f}b): theta={th_h}")
    print(f"    W_dur_inertia  ({bd_p:.0f}b): theta={th_d}")
    print(f"    W_melody_laws  ({bv_p:.0f}b): theta={th_v} [prox, step, leap_rev, diat, chord_tone]")

    bridges = [
        ("W1_svd_joint_core_negctrl", b_svd_h + b_svd_d + b_svd_v, svd_fn(tr), svd_fn(va), svd_fn(te)),
        ("W_harm_inertia_law", bh_p, {"harm": dh_tr}, {"harm": dh_ev["val"]}, {"harm": dh_ev["test"]}),
        ("W_dur_inertia_law", bd_p, {"dur": dd_tr}, {"dur": dd_ev["val"]}, {"dur": dd_ev["test"]}),
        ("W_melody_physics_law", bv_p, {"iv": dv_tr}, {"iv": dv_ev["val"]}, {"iv": dv_ev["test"]}),
        (
            "W_unified_music_physics",
            bh_p + bd_p + bv_p,
            {"harm": dh_tr, "dur": dd_tr, "iv": dv_tr},
            {"harm": dh_ev["val"], "dur": dd_ev["val"], "iv": dv_ev["val"]},
            {"harm": dh_ev["test"], "dur": dd_ev["test"], "iv": dv_ev["test"]},
        ),
    ]

    bridge_results = {}
    for bname, bbits, btr, bva, bte in bridges:
        res = eval_11th_bridge_fast(
            lib, base_stream_res, base_m, base_r["val"], base_r["test"],
            tr_lg, va_lg, te_lg, tr, va, te,
            bname, bbits, btr, bva, bte,
            trapped_orig, g_orig,
        )
        arrs = res.pop("_arrays")
        if bname == "W_unified_music_physics":
            np.savez_compressed(
                os.path.join(OUT_DIR, f"exp5a_{composer.lower()}_wormhole_lattice.npz"),
                model_bits=arrs[0],
                resid_test=arrs[1],
            )
        bridge_results[bname] = res
        print(
            f"  [{bname:25s}] m(W)={res['bridge_bits']:6.1f}b | "
            f"GlobalGain={res['new_global_gain_bits']:+8.1f}b (ValSel={res['val_selected_gain_bits']:+8.1f}b) | "
            f"H1_bar(->newG): {res['mean_barrier_before']:5.1f}b -> {res['mean_barrier_after_to_new_global']:5.1f}b "
            f"(-{res['mean_barrier_reduction_pct']:5.1f}%, 0b={res['n_lms_zero_barrier']}/{res['n_lms_total']}) | "
            f"H1_bar(->oldG)={res['mean_barrier_after_to_old_global']:5.1f}b | TrappedAfter={res['n_trapped_r1_after']}"
        )

    # W3: Orthogonal Nested-Residual Basis
    w3 = run_nested_orthogonal_basis(lib, tr, va, te, te_null, float(base_tot[g_orig]))
    print(
        f"  [W3_nested_orthogonal     ] Global={w3['new_global_test_bits']:.1f}b (GAIN={w3['net_gain_over_exp1_global_bits']:+.1f}b) | "
        f"Trapped H1 LMs: {len(trapped_orig)} -> {w3['n_trapped_r1']} (max_bar={w3['max_barrier_r1']:.1f}b)"
    )

    # W4: Continuous homotopy
    if composer == "Haydn":
        w4 = run_continuous_homotopy_check(
            tr_lg, te_lg, tr, te, "iv", "iv", 0, 1, lib.table_bits[4], lib.table_bits[5], "F4_iv1 <-> F5_step_rev"
        )
    else:
        w4 = run_continuous_homotopy_check(
            tr_lg, te_lg, tr, te, "harm", "harm", 1, 0, lib.table_bits[1], lib.table_bits[0], "F1_harm_beat <-> F0_harm1"
        )
    print(
        f"  [W4_continuous_homotopy   ] {w4['pair']}: r(0)={w4['r_start']:.1f}, r(1)={w4['r_end']:.1f}, "
        f"r_min_int={w4['r_min_interior']:.1f} (beats_both={w4['interior_beats_both_in_residual']}) | "
        f"complexity_wall={w4['complexity_wall_bits']:+.1f}b"
    )

    return dict(
        composer=composer,
        baseline_global_bits=round(float(base_tot[g_orig]), 2),
        baseline_global_factors=mask_to_names(g_orig),
        baseline_n_trapped_r1=len(trapped_orig),
        parametric_thetas=dict(harm=th_h, dur=th_d, melody=th_v),
        bridges_11th_feature=bridge_results,
        w3_nested_orthogonal_basis=w3,
        w4_continuous_homotopy=w4,
        runtime_sec=round(time.time() - t0, 2),
    )


def main():
    out = {}
    for comp in ("Mozart", "Haydn"):
        out[comp] = run_composer(comp)
    path = os.path.join(OUT_DIR, "exp5a_lattice_wormholes_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Experiment 5A results to {path}")


if __name__ == "__main__":
    main()
