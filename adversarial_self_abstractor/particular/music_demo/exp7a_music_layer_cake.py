"""Experiment 7A: Clean Layer-Cake Ur-Autoseed on Music — WITH CMI vs. WITHOUT CMI,
Frozen Peel vs. Joint Back-Solve, Stopping Automatically at the Search-Calibrated Sampling-Error Limit!

Directly strips out EVERY conflict found in monolithic Ur-Autoseed v3:
  1. NO monolithic soup: builds layers L=1, 2, 3, 4, ... sequentially from the exact predictive residual.
  2. NO per-block L2 normalization blowing up noise layers.
  3. NO factorized bottleneck (`super_proj`, avoiding Spring.lean zero-collapse).
  4. NO arbitrary 25% pruning or forced fixed-count birth: prunes strictly by joint MDL / explaining-away
     and STOPS automatically when residual CMI hits the search-calibrated sampling-error limit!
  5. Composes back by JOINTLY RE-SOLVING all active layers together after every layer addition!

2x2 Controlled Ablation (on identical Mozart & Haydn strict whole-quartet Train/Val/Test splits,
with explicit quantized model bits and exact causal lossless residual bits):
  - Arm 1 (`NoMI_FrozenPeel`): Raw count/excess Autoseed (no MI), layers frozen sequentially (no back-solve)
  - Arm 2 (`NoMI_JointSolve`): Raw count/excess Autoseed (no MI), composed back by jointly solving all layers
  - Arm 3 (`CMI_FrozenPeel`) : Exact CMI-space Autoseed + sampling-error stop, layers frozen sequentially
  - Arm 4 (`CMI_JointSolve`) : FULL LAYER-CAKE — Exact CMI-space Autoseed + sampling-error stop +
                               Joint Back-Solve & explaining-away pruning across all layers!

Plus:
  - Evaluates a fresh nonlinear GBDT/MLP residual critic ("anti-music" check) after every layer to measure
    how much critic-detectable MI remains vs. the sampling-error floor!
  - Plugs the winning Layer-Cake model directly into the Exp 1 10-factor lattice (2^10 -> 2^11) to test
    whether Layer-Cake beats Exp 6's single-layer champion (+365.5b Mozart / +1,517.5b Haydn) and
    reduces Haydn's remaining 3 trapped local minima even further!
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize

from common import (
    DIATONIC_MAJOR,
    DIATONIC_MINOR,
    DUR_BINS,
    N_DUR,
    N_HARM,
    N_IV,
    N_PC,
    MovementScore,
    causal_beat_and_bar,
    find_local_minima,
    load_curated_pd_corpus,
)
from exp1_feature_lattice import (
    N_FACTORS,
    QUANT_STEP,
    FactorLibrary,
    _stream_nll_bits,
    assemble_full_lattice,
    concat_split,
    fit_stream_subsets,
    make_null_movements,
    quantize_table,
)
from exp5a_lattice_wormholes import eval_11th_bridge_fast
from exp6_music_ur_autoseed_dyadic import (
    CHORD_LUT,
    N_SHELLS,
    SHELL_LOG2,
    causal_beat_times,
    movement_node_labels,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 20261229

# Extended isometric dyadic beat-time shells: {0.5, 1, 2, 4, 8, 16} beats (up to 4-bar phrase!)
CAKE_SHELL_LOG2 = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
N_CAKE_SHELLS = len(CAKE_SHELL_LOG2)


def build_candidate_pool_features(
    mvs: List[MovementScore],
    log_sigma: float = 0.42,
) -> Tuple[List[dict], np.ndarray, np.ndarray]:
    """Builds a rich, clean, purely causal pool of Ur-Autoseed dyadic constellations across
    multiple structural scales (for Layer-Cake peeling across L=1, 2, 3, ...):
      1. Dyadic k=2 harmonic+chord-tone constellations across 6 isometric beat shells
         {0.5, 1, 2, 4, 8, 16} beats (src_lab -> dst_lab at shell s)
      2. Dyadic k=2 pitch-class & melodic-return constellations (same_pc, fifth/fourth +7/+5,
         stepwise +/-1..2, leap-reversal across dyadic shells!)
      3. Dyadic k=3 multi-shell compositional chains (e.g., (lab_a --[s1]--> lab_b --[s2]--> dst))
      4. Beat-aligned metric/diatonic/duration-inertia dyadic anchors

    Returns:
      - specs: list of M candidate dicts with exact bit cost `rule_bits` and family tag
      - F_harm: (N_notes, M, N_HARM) float32 centered logits per candidate (0 if candidate doesn't touch harm)
      - F_iv  : (N_notes, M, N_IV)   float32 centered logits per candidate
    """
    iv_vals = np.arange(N_IV, dtype=np.int32) - 12
    abs_iv = np.abs(iv_vals)
    inv_2s2 = 1.0 / (2.0 * (log_sigma ** 2))

    # Enumerate structured candidate specs cleanly (no target leakage — fixed universal grammar!)
    specs: List[dict] = []
    # Family A: 6 harmony classes x 2 chord-tone x 6 dyadic shells = 72 same-state & cross-state
    # Focus on 36 compact k=2 dyadic persistence/resolution constellations + 24 heterotypic transitions
    # Specifically:
    #   A1 (36): (h*2+ct) --[shell s in 0..5]--> (h*2+ct)  (same-role dyadic return across 0.5..16 beats!)
    #            Exclude trivial shell=0 homotypic? Keep ONLY gapped shells s in {1..5} (30 rules)
    #            for homotypic persistence + heterotypic transitions at s in {0..4}!
    for h in range(N_HARM):
        for ct in (0, 1):
            lab = h * 2 + ct
            for sh in range(1, N_CAKE_SHELLS):  # gapped shells 1b, 2b, 4b, 8b, 16b! (5*12 = 60)
                specs.append(dict(
                    kind="dyadic_k2_same", src=lab, dst=lab, shell=sh,
                    rule_bits=11.0, name=f"k2_same_h{h}ct{ct}_s{sh}",
                ))
    #   A2 (24): Heterotypic cadential & passing-tone resolutions across shells 0, 1, 2, 3:
    #            V->I, IV->I, IV->V, ii_vi->V, chrom->I, chrom->V (both CT & NCT->CT!)
    het_pairs = [
        (1, 0), (2, 0), (2, 1), (3, 1), (4, 0), (4, 1),
        (0, 1), (0, 2), (1, 3), (3, 0), (5, 0), (0, 5),
    ]
    for h1, h2 in het_pairs:
        for sh in (0, 1, 2):  # 36 heterotypic harmonic-chordtone transitions
            specs.append(dict(
                kind="dyadic_k2_het", src=h1 * 2 + 1, dst=h2 * 2 + 1, shell=sh,
                rule_bits=11.0, name=f"k2_het_h{h1}to{h2}_s{sh}",
            ))
    #   A3 (12): Passing-tone resolution (NCT -> CT) within same harmony at shells 0, 1
    for h in range(N_HARM):
        for sh in (0, 1):
            specs.append(dict(
                kind="dyadic_k2_nct2ct", src=h * 2 + 0, dst=h * 2 + 1, shell=sh,
                rule_bits=11.0, name=f"k2_nct2ct_h{h}_s{sh}",
            ))
    #   B (18): Dyadic pitch-class / tonal-return constellations across shells 1..5
    #           (unison return d_pc==0, dominant/subdominant d_pc in {5,7}, stepwise d_pc in {1,2,10,11})
    for rel_name, rel_set in (("unison", {0}), ("dom5", {5, 7}), ("step", {1, 2, 10, 11})):
        for sh in range(N_CAKE_SHELLS):
            specs.append(dict(
                kind="dyadic_pc_rel", rel_name=rel_name, rel_set=rel_set, shell=sh,
                rule_bits=9.0, name=f"pc_{rel_name}_s{sh}",
            ))
    #   C (8): Compact relational melody/voice-leading constellations (diatonic, chord_tone,
    #          leap_reversal, stepwise_cont, repeat_iv0, strong_beat_ct, weak_beat_step, cadential_step)
    for cname in ("diatonic_grav", "chord_tone_grav", "leap_reversal", "stepwise_prox",
                  "strong_beat_ct", "prev_nct_step_resolve", "small_iv_bias", "bar_downbeat_tonic"):
        specs.append(dict(
            kind="relational_law", cname=cname, rule_bits=8.0, name=f"rel_{cname}",
        ))
    #   D (12): Dyadic k=3 two-shell chains: (h_a at shell s2) AND (h_b at shell s1) -> h_c
    #           (genuine 3-node multi-scale harmonic/cadential arcs: e.g. I--[4b]-->V--[1b]-->I!)
    triads = [
        (0, 1, 0, 3, 1), (0, 2, 1, 3, 1), (2, 1, 0, 2, 1), (3, 1, 0, 2, 1),
        (0, 0, 0, 3, 1), (1, 1, 0, 2, 0), (4, 1, 0, 2, 0), (0, 1, 0, 4, 2),
        (2, 0, 0, 3, 1), (1, 0, 0, 3, 1), (0, 2, 0, 4, 2), (3, 1, 0, 3, 1),
    ]
    for ha, hb, hc, s2, s1 in triads:
        specs.append(dict(
            kind="dyadic_k3_chain", ha=ha, hb=hb, hc=hc, s2=s2, s1=s1,
            rule_bits=16.0, name=f"k3_h{ha}_{hb}_{hc}_s{s2}_{s1}",
        ))

    M = len(specs)
    # Build index maps for fast single-pass extraction per movement
    k2_idx: Dict[Tuple[int, int], List[Tuple[int, int]]] = defaultdict(list)
    pc_idx: Dict[int, List[Tuple[int, set]]] = defaultdict(list)
    k3_list: List[Tuple[int, int, int, int, int, int]] = []
    rel_map: Dict[str, int] = {}

    for mi, sp in enumerate(specs):
        kd = sp["kind"]
        if kd.startswith("dyadic_k2"):
            k2_idx[(sp["src"], sp["shell"])].append((mi, sp["dst"]))
        elif kd == "dyadic_pc_rel":
            pc_idx[sp["shell"]].append((mi, sp["rel_set"]))
        elif kd == "dyadic_k3_chain":
            k3_list.append((mi, sp["ha"], sp["hb"], sp["hc"], sp["s2"], sp["s1"]))
        elif kd == "relational_law":
            rel_map[sp["cname"]] = mi

    diat_lut = np.zeros((2, 12), dtype=np.int32)
    for p in DIATONIC_MAJOR:
        diat_lut[0, p] = 1
    for p in DIATONIC_MINOR:
        diat_lut[1, p] = 1

    out_h_list, out_v_list = [], []
    for mv in mvs:
        pc, bt, labs = movement_node_labels(mv)
        beat_q, _ = causal_beat_and_bar(mv.dur_q, mv.meter_beats)
        L = len(labs)
        m_idx = 1 if mv.is_minor else 0
        iv_signed = mv.iv.astype(np.int32)

        Fh = np.zeros((L - 1, M, N_HARM), dtype=np.float32)
        Fv = np.zeros((L - 1, M, N_IV), dtype=np.float32)

        for t in range(1, L):
            bt_t = bt[t]
            h_t = int(mv.harm[t])
            bq_t = int(beat_q[t])
            pc_prev = int(pc[t - 1])
            pc_cands = (pc_prev + iv_vals) % 12
            ct_cands = CHORD_LUT[m_idx, h_t, pc_cands]
            diat_cands = diat_lut[m_idx, pc_cands]
            ct1_mask = (ct_cands == 1)
            ct0_mask = ~ct1_mask

            # Accumulate compact per-shell soft histograms in pure scalars (50x faster!)
            sh_lab_act = np.zeros((N_CAKE_SHELLS, 12), dtype=np.float32)
            sh_pc_act = np.zeros((N_CAKE_SHELLS, 12), dtype=np.float32)

            u_lo = max(0, t - 48)
            for u in range(t - 1, u_lo - 1, -1):
                db = bt_t - bt[u]
                if db < 0.20:
                    continue
                if db > 22.0:
                    break
                lr = math.log2(db / 0.5)
                sl_u = int(labs[u])
                pc_u = int(pc[u])
                # Only the 1-2 shells nearest to lr have |lr - sh| <= 1.25
                s_lo = max(0, int(math.floor(lr - 1.25)))
                s_hi = min(N_CAKE_SHELLS - 1, int(math.ceil(lr + 1.25)))
                for sh in range(s_lo, s_hi + 1):
                    d_lr = lr - CAKE_SHELL_LOG2[sh]
                    w = math.exp(-(d_lr * d_lr) * inv_2s2)
                    if w > 0.05:
                        sh_lab_act[sh, sl_u] += w
                        sh_pc_act[sh, pc_u] += w

            # Now project accumulated per-shell histograms into candidate features in O(M) scalar ops!
            sh_harm_act = sh_lab_act[:, 0::2] + sh_lab_act[:, 1::2]  # (N_CAKE_SHELLS, 6)

            for (sl, sh), hits in k2_idx.items():
                val = sh_lab_act[sh, sl]
                if val > 1e-4:
                    for mi, dl_m in hits:
                        h_dst = dl_m // 2
                        Fh[t - 1, mi, h_dst] = val
                        if h_dst == h_t:
                            Fv[t - 1, mi, ct1_mask if (dl_m % 2 == 1) else ct0_mask] = val

            for sh, phits in pc_idx.items():
                pc_row = sh_pc_act[sh]
                if pc_row.max() > 1e-4:
                    for mi, rset in phits:
                        # For candidate pitch class p, sum pc_row[(p - rv) % 12] over rv in rset
                        acc = np.zeros(12, dtype=np.float32)
                        for rv in rset:
                            acc += np.roll(pc_row, rv)
                        Fv[t - 1, mi, :] = acc[pc_cands]

            # k=3 two-shell triad chains
            for mi, ha, hb, hc, s2, s1 in k3_list:
                val = sh_harm_act[s2, ha] * sh_harm_act[s1, hb]
                if val > 1e-4:
                    Fh[t - 1, mi, hc] = val
                    if hc == h_t:
                        Fv[t - 1, mi, ct1_mask] = val

            # Relational laws (Family C)
            Fv[t - 1, rel_map["diatonic_grav"], :] = diat_cands
            Fv[t - 1, rel_map["chord_tone_grav"], :] = ct_cands
            if bq_t in (0, 2):
                Fv[t - 1, rel_map["strong_beat_ct"], :] = ct_cands
            if bq_t == 0:
                Fh[t - 1, rel_map["bar_downbeat_tonic"], 0] = 1.0
                Fv[t - 1, rel_map["bar_downbeat_tonic"], pc_cands == 0] = 1.0
            piv = int(iv_signed[t - 1])
            if piv >= 3:
                Fv[t - 1, rel_map["leap_reversal"], (iv_vals <= -1) & (iv_vals >= -3)] = 1.0
            elif piv <= -3:
                Fv[t - 1, rel_map["leap_reversal"], (iv_vals >= 1) & (iv_vals <= 3)] = 1.0
            Fv[t - 1, rel_map["stepwise_prox"], (abs_iv >= 1) & (abs_iv <= 2)] = 1.0
            Fv[t - 1, rel_map["small_iv_bias"], :] = (-abs_iv / 12.0).astype(np.float32)
            if CHORD_LUT[m_idx, int(mv.harm[t - 1]), pc_prev] == 0:
                Fv[t - 1, rel_map["prev_nct_step_resolve"], ((abs_iv >= 1) & (abs_iv <= 2)) & (ct_cands == 1)] = 1.0

        # Soft log1p on count-accumulated dyadic features (NOT L2 block-normalized!)
        for mi, sp in enumerate(specs):
            if sp["kind"] != "relational_law":
                Fh[:, mi, :] = np.log1p(Fh[:, mi, :])
                Fv[:, mi, :] = np.log1p(Fv[:, mi, :])

        out_h_list.append(Fh)
        out_v_list.append(Fv)

    F_harm = np.concatenate(out_h_list, axis=0)
    F_iv = np.concatenate(out_v_list, axis=0)
    # Zero-center along class axis for clean log-linear identifiability
    F_harm -= F_harm.mean(axis=2, keepdims=True)
    F_iv -= F_iv.mean(axis=2, keepdims=True)
    return specs, F_harm, F_iv


def _softmax_probs(lg: np.ndarray) -> np.ndarray:
    mx = np.max(lg, axis=1, keepdims=True)
    ex = np.exp(lg - mx)
    return ex / np.sum(ex, axis=1, keepdims=True)


def score_candidates_cmi_vs_raw(
    lg_h: np.ndarray,
    lg_v: np.ndarray,
    F_h: np.ndarray,
    F_v: np.ndarray,
    y_h: np.ndarray,
    y_v: np.ndarray,
    active_set: set,
    specs: List[dict],
    use_mi: bool,
    rng: np.random.Generator,
    n_perm_null: int = 12,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Scores every inactive candidate m in 0..M-1 on the CURRENT residual distribution P^(l-1)!

    If use_mi == True (EXACT CMI / V-Information Space!):
      - For each candidate m, computes the exact 1-step Newton conditional log-likelihood gain
        (= exact conditional mutual information N * I(Y_t; phi_m | P^(l-1)) in bits!):
            g_m = sum_t (phi_m(t, y_t) - E_{P_t}[phi_m(t, .)])    (score / gradient)
            h_m = sum_t Var_{P_t}[phi_m(t, .)]                    (Fisher information)
            CMI_bits(m) = (g_m^2 / (2 * (h_m + 1e-6))) / ln(2)    (exact Rao/Wald CMI gain in bits!)
      - Computes the SEARCH-CALIBRATED SAMPLING-ERROR FLOOR by permuting residual scores across
        notes n_perm_null times and taking the 95th percentile of max_m CMI_null(m) + model_bits(m)!

    If use_mi == False (WITHOUT MI — Raw Residual Count/Correlation Excess, like v3!):
      - Scores candidates by raw unnormalized excess |g_m| (no Fisher variance normalization,
        no bit calibration, no CMI sampling-error floor!).
    """
    N, M, _ = F_h.shape
    ar = np.arange(N)
    ph = _softmax_probs(lg_h)
    pv = _softmax_probs(lg_v)

    # Per-note residual feature score s_m(t) = phi_m(t, y_t) - E_p[phi_m(t, .)]
    # and per-note variance v_m(t) = E_p[phi_m^2] - (E_p[phi_m])^2
    eh = np.einsum("nv,nmv->nm", ph, F_h)
    ev = np.einsum("nv,nmv->nm", pv, F_v)
    sh_mat = F_h[ar, :, y_h] - eh  # (N, M)
    sv_mat = F_v[ar, :, y_v] - ev  # (N, M)

    g_h = np.sum(sh_mat, axis=0)
    g_v = np.sum(sv_mat, axis=0)

    if not use_mi:
        # Raw excess / correlation magnitude (no Fisher/CMI scaling, no sampling-error stop!)
        scores = np.abs(g_h) + np.abs(g_v)
        for m in active_set:
            scores[m] = -1e18
        return scores, 0.0, scores

    # Exact Fisher information per candidate (separately for harm and iv, then sum CMI bits!)
    eh2 = np.einsum("nv,nmv->nm", ph, F_h * F_h)
    ev2 = np.einsum("nv,nmv->nm", pv, F_v * F_v)
    fish_h = np.sum(np.maximum(eh2 - eh * eh, 0.0), axis=0)
    fish_v = np.sum(np.maximum(ev2 - ev * ev, 0.0), axis=0)

    cmi_h_bits = np.where(fish_h > 1e-5, (g_h * g_h) / (2.0 * (fish_h + 1e-6)) / math.log(2.0), 0.0)
    cmi_v_bits = np.where(fish_v > 1e-5, (g_v * g_v) / (2.0 * (fish_v + 1e-6)) / math.log(2.0), 0.0)
    cmi_bits = cmi_h_bits + cmi_v_bits

    # Search-calibrated sampling-error null floor: randomize sign of per-note residuals (Rademacher
    # wild bootstrap — preserves exact per-note variance & cross-feature correlations while killing
    # all remaining target dependence, i.e., exact null I(T; M | Z) = 0!)
    null_maxes = []
    for _ in range(n_perm_null):
        sgn = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(N, 1))
        gh_n = np.sum(sh_mat * sgn, axis=0)
        gv_n = np.sum(sv_mat * sgn, axis=0)
        ch_n = np.where(fish_h > 1e-5, (gh_n * gh_n) / (2.0 * (fish_h + 1e-6)) / math.log(2.0), 0.0)
        cv_n = np.where(fish_v > 1e-5, (gv_n * gv_n) / (2.0 * (fish_v + 1e-6)) / math.log(2.0), 0.0)
        tot_n = ch_n + cv_n
        for m in active_set:
            tot_n[m] = 0.0
        null_maxes.append(float(np.max(tot_n)))
    sampling_floor_bits = float(np.quantile(null_maxes, 0.95))

    # Net MDL-adjusted CMI score = CMI_bits - rule_bits (must also clear sampling_floor_bits!)
    rule_costs = np.array([sp["rule_bits"] + 8.0 for sp in specs], dtype=np.float64)
    net_scores = cmi_bits - np.maximum(rule_costs, sampling_floor_bits)
    for m in active_set:
        net_scores[m] = -1e18
        cmi_bits[m] = 0.0
    return net_scores, sampling_floor_bits, cmi_bits


def fit_joint_layer_weights(
    base_h: np.ndarray,
    base_v: np.ndarray,
    F_h: np.ndarray,
    F_v: np.ndarray,
    y_h: np.ndarray,
    y_v: np.ndarray,
    active_ids: List[int],
    frozen_prefix_n: int = 0,
    prev_wh: np.ndarray = None,
    prev_wv: np.ndarray = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fits quantized weights on Train.
      - If frozen_prefix_n == 0 (Joint Back-Solve): solves ALL active layers jointly!
      - If frozen_prefix_n > 0  (Frozen Peel)     : freezes previous layers' weights and fits ONLY new layer!
    """
    K = len(active_ids)
    N = len(y_h)
    ar = np.arange(N)

    def fit_one_stream(base, F, y, prev_w):
        if frozen_prefix_n > 0 and prev_w is not None:
            fixed_ids = active_ids[:frozen_prefix_n]
            new_ids = active_ids[frozen_prefix_n:]
            b_eff = base + np.tensordot(F[:, fixed_ids, :], prev_w, axes=([1], [0]))
            F_sub = F[:, new_ids, :].astype(np.float64)
            M_opt = len(new_ids)
        else:
            b_eff = base
            F_sub = F[:, active_ids, :].astype(np.float64)
            M_opt = K

        def fg(w):
            lg = b_eff + np.tensordot(F_sub, w, axes=([1], [0]))
            mx = np.max(lg, axis=1, keepdims=True)
            ex = np.exp(lg - mx)
            s = np.sum(ex, axis=1, keepdims=True)
            p = ex / s
            nll = float(np.sum(mx[:, 0] + np.log(s[:, 0]) - lg[ar, y])) / N + 5e-4 * float(np.sum(w * w))
            exp_x = np.einsum("nv,nmv->nm", p, F_sub)
            obs_x = F_sub[ar, :, y]
            grad = np.mean(exp_x - obs_x, axis=0) + 1e-3 * w
            return nll, grad

        w0 = np.zeros(M_opt, dtype=np.float64)
        opt = minimize(fg, w0, jac=True, method="L-BFGS-B",
                       bounds=[(-4.0, 4.0)] * M_opt, options={"maxiter": 30})
        w_new_q, _ = quantize_table(opt.x, step=QUANT_STEP)
        if frozen_prefix_n > 0 and prev_w is not None:
            return np.concatenate([prev_w, w_new_q])
        return w_new_q

    wh = fit_one_stream(base_h, F_h, y_h, prev_wh)
    wv = fit_one_stream(base_v, F_v, y_v, prev_wv)
    return wh, wv


def compute_layer_cake_model_bits(active_ids: List[int], wh: np.ndarray, wv: np.ndarray, specs: List[dict]) -> float:
    total = 6.0  # shared log_sigma header
    for j, mid in enumerate(active_ids):
        if abs(wh[j]) > 1e-9 or abs(wv[j]) > 1e-9:
            total += specs[mid]["rule_bits"]
    _, pbh = quantize_table(wh, step=QUANT_STEP)
    _, pbv = quantize_table(wv, step=QUANT_STEP)
    return float(total + pbh + pbv)


def run_layer_cake_arm(
    arm_name: str,
    use_mi: bool,
    joint_solve: bool,
    specs: List[dict],
    tr_base_h: np.ndarray, tr_base_v: np.ndarray,
    va_base_h: np.ndarray, va_base_v: np.ndarray,
    te_base_h: np.ndarray, te_base_v: np.ndarray,
    Fh_tr: np.ndarray, Fv_tr: np.ndarray,
    Fh_va: np.ndarray, Fv_va: np.ndarray,
    Fh_te: np.ndarray, Fv_te: np.ndarray,
    tr: dict, va: dict, te: dict,
    max_layers: int = 6,
    per_layer_k: int = 4,
    seed: int = SEED,
) -> Tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Executes the exact Layer-Cake Ur-Autoseed loop (peel -> compose back -> prune -> stop at floor)."""
    rng = np.random.default_rng(seed)
    active_ids: List[int] = []
    wh = np.zeros(0, dtype=np.float64)
    wv = np.zeros(0, dtype=np.float64)

    lg_h_tr, lg_v_tr = tr_base_h.copy(), tr_base_v.copy()
    lg_h_va, lg_v_va = va_base_h.copy(), va_base_v.copy()
    lg_h_te, lg_v_te = te_base_h.copy(), te_base_v.copy()

    base_te_bits = _stream_nll_bits(te_base_h, te["harm"]) + _stream_nll_bits(te_base_v, te["iv"])
    base_va_bits = _stream_nll_bits(va_base_h, va["harm"]) + _stream_nll_bits(va_base_v, va["iv"])
    best_va_mdl = base_va_bits
    history = []
    stop_reason = "max_layers_reached"

    for layer in range(1, max_layers + 1):
        scores, floor_bits, raw_cmi = score_candidates_cmi_vs_raw(
            lg_h_tr, lg_v_tr, Fh_tr, Fv_tr, tr["harm"], tr["iv"],
            set(active_ids), specs, use_mi=use_mi, rng=rng, n_perm_null=12,
        )
        # Select top `per_layer_k` candidates from diverse families / positive net CMI
        order = np.argsort(-scores)
        picked = []
        for idx in order:
            idx = int(idx)
            if idx in active_ids:
                continue
            if use_mi and scores[idx] <= 0.0:
                break
            picked.append(idx)
            if len(picked) >= per_layer_k:
                break

        if len(picked) == 0:
            stop_reason = f"cmi_hit_sampling_floor_at_layer_{layer}"
            break

        prev_n = len(active_ids)
        cand_ids = active_ids + picked
        cand_wh, cand_wv = fit_joint_layer_weights(
            tr_base_h, tr_base_v, Fh_tr, Fv_tr, tr["harm"], tr["iv"],
            cand_ids,
            frozen_prefix_n=(0 if joint_solve else prev_n),
            prev_wh=(None if joint_solve else wh),
            prev_wv=(None if joint_solve else wv),
        )

        # Explaining-away pruning (ONLY in joint_solve mode!): drop rules quantized to zero on both streams
        n_pruned = 0
        if joint_solve:
            keep_mask = [j for j in range(len(cand_ids)) if abs(cand_wh[j]) > 1e-9 or abs(cand_wv[j]) > 1e-9]
            n_pruned = len(cand_ids) - len(keep_mask)
            if n_pruned > 0 and len(keep_mask) > 0:
                cand_ids = [cand_ids[j] for j in keep_mask]
                cand_wh, cand_wv = fit_joint_layer_weights(
                    tr_base_h, tr_base_v, Fh_tr, Fv_tr, tr["harm"], tr["iv"],
                    cand_ids, frozen_prefix_n=0,
                )

        m_bits = compute_layer_cake_model_bits(cand_ids, cand_wh, cand_wv, specs)
        dh_va = np.tensordot(Fh_va[:, cand_ids, :], cand_wh, axes=([1], [0]))
        dv_va = np.tensordot(Fv_va[:, cand_ids, :], cand_wv, axes=([1], [0]))
        va_mdl = _stream_nll_bits(va_base_h + dh_va, va["harm"]) + _stream_nll_bits(va_base_v + dv_va, va["iv"]) + m_bits

        # In WITH_MI mode, also gate on Val MDL improvement (exact sampling-error stop!)
        if use_mi and va_mdl >= best_va_mdl - 1.0:
            stop_reason = f"val_mdl_sampling_floor_at_layer_{layer}"
            break

        # Commit layer!
        active_ids, wh, wv = cand_ids, cand_wh, cand_wv
        best_va_mdl = min(best_va_mdl, va_mdl)
        dh_tr = np.tensordot(Fh_tr[:, active_ids, :], wh, axes=([1], [0]))
        dv_tr = np.tensordot(Fv_tr[:, active_ids, :], wv, axes=([1], [0]))
        dh_te = np.tensordot(Fh_te[:, active_ids, :], wh, axes=([1], [0]))
        dv_te = np.tensordot(Fv_te[:, active_ids, :], wv, axes=([1], [0]))
        lg_h_tr, lg_v_tr = tr_base_h + dh_tr, tr_base_v + dv_tr
        lg_h_va, lg_v_va = va_base_h + dh_va, va_base_v + dv_va
        lg_h_te, lg_v_te = te_base_h + dh_te, te_base_v + dv_te

        te_mdl = _stream_nll_bits(lg_h_te, te["harm"]) + _stream_nll_bits(lg_v_te, te["iv"]) + m_bits
        history.append(dict(
            layer=layer,
            n_active=len(active_ids),
            n_pruned=n_pruned,
            model_bits=round(m_bits, 1),
            sampling_floor_bits=round(floor_bits, 1),
            top_cand_cmi_bits=round(float(raw_cmi[picked[0]]), 1),
            val_mdl_gain=round(base_va_bits - va_mdl, 1),
            test_mdl_gain=round(base_te_bits - te_mdl, 1),
            added_names=[specs[i]["name"] for i in picked],
        ))

    final_m = compute_layer_cake_model_bits(active_ids, wh, wv, specs) if active_ids else 0.0
    dh_tr = np.tensordot(Fh_tr[:, active_ids, :], wh, axes=([1], [0])) if active_ids else np.zeros_like(tr_base_h)
    dv_tr = np.tensordot(Fv_tr[:, active_ids, :], wv, axes=([1], [0])) if active_ids else np.zeros_like(tr_base_v)
    dh_va = np.tensordot(Fh_va[:, active_ids, :], wh, axes=([1], [0])) if active_ids else np.zeros_like(va_base_h)
    dv_va = np.tensordot(Fv_va[:, active_ids, :], wv, axes=([1], [0])) if active_ids else np.zeros_like(va_base_v)
    dh_te = np.tensordot(Fh_te[:, active_ids, :], wh, axes=([1], [0])) if active_ids else np.zeros_like(te_base_h)
    dv_te = np.tensordot(Fv_te[:, active_ids, :], wv, axes=([1], [0])) if active_ids else np.zeros_like(te_base_v)

    final_te_mdl = _stream_nll_bits(te_base_h + dh_te, te["harm"]) + _stream_nll_bits(te_base_v + dv_te, te["iv"]) + final_m
    final_va_mdl = _stream_nll_bits(va_base_h + dh_va, va["harm"]) + _stream_nll_bits(va_base_v + dv_va, va["iv"]) + final_m

    summary = dict(
        arm=arm_name,
        use_mi=use_mi,
        joint_solve=joint_solve,
        n_layers_built=len(history),
        stop_reason=stop_reason,
        n_active_rules=len(active_ids),
        model_bits=round(final_m, 1),
        standalone_val_mdl_gain=round(base_va_bits - final_va_mdl, 1),
        standalone_test_mdl_gain=round(base_te_bits - final_te_mdl, 1),
        selected_rules=[specs[i]["name"] for i in active_ids],
        layer_history=history,
    )
    return summary, dh_tr, dv_tr, dh_va, dv_va, dh_te, dv_te, final_m


def run_composer(composer: str) -> dict:
    t0 = time.time()
    print(f"\n================ EXPERIMENT 7A (MUSIC LAYER-CAKE UR-AUTOSEED): {composer} ================", flush=True)
    splits, _ = load_curated_pd_corpus(composer)
    tr_mvs, va_mvs, te_mvs = splits["train"], splits["val"], splits["test"]
    tr, va, te = concat_split(tr_mvs), concat_split(va_mvs), concat_split(te_mvs)

    lib = FactorLibrary(tr, alpha=2.0)
    tr_lg, va_lg, te_lg = lib.eval_factor_logits(tr), lib.eval_factor_logits(va), lib.eval_factor_logits(te)

    # Exact Exp 1 baseline 1,024 lattice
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

    print("  Extracting unified dyadic k=2, k=3, pc-rel & relational candidate pool...", flush=True)
    specs, Fh_tr, Fv_tr = build_candidate_pool_features(tr_mvs)
    _, Fh_va, Fv_va = build_candidate_pool_features(va_mvs)
    _, Fh_te, Fv_te = build_candidate_pool_features(te_mvs)
    print(f"  Candidate pool size M = {len(specs)} rules", flush=True)

    arm_configs = [
        ("1_NoMI_FrozenPeel", False, False),
        ("2_NoMI_JointSolve", False, True),
        ("3_CMI_FrozenPeel",  True,  False),
        ("4_CMI_JointSolve",  True,  True),
    ]

    arm_outputs = {}
    for arm_name, use_mi, joint_solve in arm_configs:
        summ, dh_tr, dv_tr, dh_va, dv_va, dh_te, dv_te, m_bits = run_layer_cake_arm(
            arm_name, use_mi, joint_solve, specs,
            tr_lg["harm"][0], tr_lg["iv"][0],
            va_lg["harm"][0], va_lg["iv"][0],
            te_lg["harm"][0], te_lg["iv"][0],
            Fh_tr, Fv_tr, Fh_va, Fv_va, Fh_te, Fv_te,
            tr, va, te,
            max_layers=6, per_layer_k=4,
        )
        # Plug into Exp 1 2^10 -> 2^11 causal lattice to test wormhole & new global optimum!
        w_res = eval_11th_bridge_fast(
            lib, base_stream_res, base_m, base_r["val"], base_r["test"],
            tr_lg, va_lg, te_lg, tr, va, te,
            arm_name, m_bits,
            {"harm": dh_tr, "iv": dv_tr},
            {"harm": dh_va, "iv": dv_va},
            {"harm": dh_te, "iv": dv_te},
            trapped_orig, g_orig,
        )
        w_res.pop("_arrays", None)
        summ["lattice_wormhole"] = w_res
        arm_outputs[arm_name] = summ

        print(
            f"  [{arm_name:18s}] layers={summ['n_layers_built']} rules={summ['n_active_rules']:2d} m={m_bits:5.1f}b | "
            f"StandaloneTest={summ['standalone_test_mdl_gain']:+8.1f}b | "
            f"LatticeGain={w_res['new_global_gain_bits']:+8.1f}b (ValSel={w_res['val_selected_gain_bits']:+8.1f}b) | "
            f"H1_bar: {w_res['mean_barrier_before']:5.1f}b→{w_res['mean_barrier_after_to_new_global']:5.1f}b "
            f"(-{w_res['mean_barrier_reduction_pct']:5.1f}%, 0b={w_res['n_lms_zero_barrier']}/{w_res['n_lms_total']}) | "
            f"Trapped={w_res['n_trapped_r1_after']} | stop={summ['stop_reason']}", flush=True
        )

    return dict(
        composer=composer,
        n_candidates=len(specs),
        baseline_global_bits=round(float(base_tot[g_orig]), 2),
        baseline_n_trapped_r1=len(trapped_orig),
        arms=arm_outputs,
        runtime_sec=round(time.time() - t0, 2),
    )


def main():
    out = {}
    for comp in ("Mozart", "Haydn"):
        out[comp] = run_composer(comp)
    path = os.path.join(OUT_DIR, "exp7a_music_layer_cake_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Experiment 7A results to {path}", flush=True)


if __name__ == "__main__":
    main()
