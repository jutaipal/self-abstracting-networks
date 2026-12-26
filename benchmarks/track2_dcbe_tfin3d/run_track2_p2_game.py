#!/usr/bin/env python3
"""Track-2 Practical Upgrade: P2-Gated Validation-Confirmed Residual Seeding + GAME HTTP Equivalence.

Directly tests our falsifiable prediction from Track-2 (`README.md` Section 4) on the exact
same 16 real Tier-1 human PDB crystal TFs (`N_train = 800`, `N_test = 240`, `90` epochs,
seeds `1000, 1137, 1274`, identical probes as `results_track2.json`):

Arms (4 arms head-to-head on identical data budget N_train = 800):
  1. dcbe_tfin3d_reskmer_unpruned  : Exact PR #6 winner baseline (8 exploratory slots seeded
                                     unconditionally on all 800 seqs, no validation gate).
  2. dcbe_tfin3d_p2_gated          : Strict P2 discovery/confirmation separation inside the
                                     exact same N_train = 800 budget (640 discovery / 160 val):
                                     - Phase 1 (20 ep, disc): consolidate 10 TFin3D prior channels.
                                     - Residual 6-mer scan (disc ONLY, |z| >= 3.2): seed candidates.
                                     - Phase 2 (45 ep, disc): sharpen candidates with exploratory L1.
                                     - P2 Validation Gate (160 held-out val seqs): keep ONLY channels
                                       with positive leave-one-out validation gain delta_MSE_val > 0.004;
                                       permanently silence & freeze rejected noise channels!
                                     - Phase 3 (25 ep, all 800 train seqs): joint consolidation of
                                       prior + confirmed channels only (pruned slots stay dead).
  3. dcbe_tfin3d_p2_gated_actvar   : Same as Arm 2 + pulsed unsupervised empirical DNA-window
                                     activation-variance contraction beta(t) * Sigma_X * W_e during
                                     Phase 2 (directly testing Part-1 theory transfer to sparse DNA!).
  4. dcbe_tfin3d_p2_randprune_null : Matched-count null control: runs identical Phase 1 + seeding
                                     + Phase 2 on disc (640), then prunes the EXACT SAME NUMBER of
                                     channels as `p2_gated`, chosen UNIFORMLY AT RANDOM instead of
                                     by validation delta_MSE_val!

Plus Local GAME HTTP Interoperability Verification (`game_adapter.py`):
  Verifies exact numerical equivalence (`max_abs_diff < 1e-12`, identical metrics) and measures
  end-to-end runtime, throughput, and memory overhead between Native in-process and Local GAME
  batched `POST /predict` execution on the trained `dcbe_tfin3d_p2_gated` checkpoint.

Usage:
  python3 run_track2_p2_game.py --seed-ids 0 --out p2_seed0.json
  python3 run_track2_p2_game.py --seed-ids 0,1,2 --out results_track2_p2_game.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Sequence, Tuple

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)

from track2_data import (
    MOTIF_W,
    SEQ_LEN,
    generate_dataset,
    generate_mechanistic_probes,
    load_tfin3d_panel,
)
from run_track2 import (
    AdamState,
    DCBEModel,
    K_BIN,
    PI,
    _extract_pwm_flat,
    _rc_kmer_int,
    add_antipattern_wave_grad,
    evaluate_model,
    load_kernel_lib,
    pack_doubles,
    pack_seqs,
    zero_center_pwm_columns,
)
from game_adapter import verify_game_equivalence


# ---------------------------------------------------------------------------
# Unsupervised 48x48 Empirical 12-bp DNA-Window Covariance (Part-1 Theory Transfer)
# ---------------------------------------------------------------------------

def compute_dna_window_covariance(seqs: Sequence[Sequence[int]]) -> List[List[float]]:
    """Compute exact 48x48 empirical covariance Sigma_X of all 12-bp DNA windows (fwd + RC)
    from training sequences ONLY (zero labels). Dominant high-frequency motifs induce higher
    empirical variance directions than rare motifs."""
    D = 4 * MOTIF_W
    mean = [0.0] * D
    # Co-occurrence counts: cov( (b1,c1), (b2,c2) ) = E[x_i x_j] - E[x_i] E[x_j]
    sec = [[0.0] * D for _ in range(D)]
    n_win = 0
    for seq in seqs:
        L = len(seq)
        for s in range(L - MOTIF_W + 1):
            # Forward window active indices (12 one-hot indices out of 48)
            idxs_f = [seq[s + c] * MOTIF_W + c for c in range(MOTIF_W)]
            # Reverse-complement window active indices
            idxs_r = [(3 - seq[s + MOTIF_W - 1 - c]) * MOTIF_W + c for c in range(MOTIF_W)]
            for idxs in (idxs_f, idxs_r):
                n_win += 1
                for a in idxs:
                    mean[a] += 1.0
                    row = sec[a]
                    for b in idxs:
                        row[b] += 1.0
    inv_n = 1.0 / max(1, n_win)
    for i in range(D):
        mean[i] *= inv_n
    cov = [[0.0] * D for _ in range(D)]
    for i in range(D):
        mi = mean[i]
        sec_i = sec[i]
        cov_i = cov[i]
        for j in range(D):
            cov_i[j] = sec_i[j] * inv_n - mi * mean[j]
    return cov


def add_empirical_actvar_grad(W_arr, gW_arr, exp_indices: Sequence[int], cov: List[List[float]], beta: float):
    """Add exact analytical gradient of pulsed unsupervised hidden-activation variance contraction:
       R_var(t) = (beta / (2 * |exp|)) * sum_{e in exp} w_e^T Sigma_X w_e
       dR_var / dw_e = (beta / |exp|) * Sigma_X w_e
    """
    if beta <= 1e-12 or not exp_indices:
        return
    D = 4 * MOTIF_W
    scale = beta / len(exp_indices)
    for e in exp_indices:
        off = e * D
        w = [W_arr[off + i] for i in range(D)]
        for i in range(D):
            ci = cov[i]
            dot = 0.0
            for j in range(D):
                dot += ci[j] * w[j]
            gW_arr[off + i] += scale * dot


# ---------------------------------------------------------------------------
# Significance-Gated Residual-Orthogonal 6-mer Seeding (Discovery Split ONLY)
# ---------------------------------------------------------------------------

def seed_exploratory_gated(
    model: DCBEModel,
    disc_seqs: Sequence[Sequence[int]],
    disc_y: Sequence[float],
    exp_chs: Sequence[int],
    cons_chs: Sequence[int],
    *,
    k: int = 6,
    z_thresh: float = 3.2,
) -> Tuple[List[int], Dict[int, float]]:
    """Scan canonical 6-mers on DISCOVERY split residual ONLY and seed up to len(exp_chs)
    anti-pattern candidates passing |z| >= z_thresh. Any unfilled slots are permanently silenced.
    Returns (seeded_channels, {ch: z_score})."""
    N = len(disc_seqs)
    y_cons = model.predict(pack_seqs(disc_seqs), N, n_steps=5)
    res = [disc_y[i] - y_cons[i] for i in range(N)]
    mu_r = sum(res) / N
    res = [r - mu_r for r in res]
    var_r = sum(r * r for r in res) / N + 1e-8

    n_codes = 1 << (2 * k)
    canon_of = [0] * n_codes
    for c in range(n_codes):
        rc = _rc_kmer_int(c, k)
        canon_of[c] = c if c <= rc else rc

    cnt = [0] * n_codes
    rsum = [0.0] * n_codes
    mask_k = n_codes - 1
    for i, seq in enumerate(disc_seqs):
        ri = res[i]
        seen = set()
        code = 0
        for pos, b in enumerate(seq):
            code = ((code << 2) | b) & mask_k
            if pos >= k - 1:
                cc = canon_of[code]
                if cc not in seen:
                    seen.add(cc)
                    cnt[cc] += 1
                    rsum[cc] += ri

    min_cnt = max(6, int(0.01 * N))
    max_cnt = int(0.45 * N)
    scored = []
    for cc in range(n_codes):
        c_n = cnt[cc]
        if min_cnt <= c_n <= max_cnt:
            denom = math.sqrt(c_n * (1.0 - c_n / N) * var_r)
            z = rsum[cc] / denom
            if abs(z) >= z_thresh:
                scored.append((abs(z), z, cc, c_n))
    scored.sort(key=lambda t: -t[0])

    cons_pwms = [_extract_pwm_flat(model.params["W"], m) for m in cons_chs]
    cons_max_6 = [
        max(
            sum(max(wf[b * MOTIF_W + (s + j)] for b in range(4)) for j in range(k))
            for s in range(MOTIF_W - k + 1)
        )
        for wf in cons_pwms
    ]

    def code_to_bases(c: int) -> List[int]:
        return [(c >> (2 * (k - 1 - j))) & 3 for j in range(k)]

    def matches_consolidated(bases: List[int]) -> bool:
        rc_b = [3 - b for b in reversed(bases)]
        for wf, m6 in zip(cons_pwms, cons_max_6):
            if m6 <= 1e-6:
                continue
            for cand in (bases, rc_b):
                for s in range(MOTIF_W - k + 1):
                    sc = sum(wf[cand[j] * MOTIF_W + (s + j)] for j in range(k))
                    if sc >= 0.72 * m6:
                        return True
        return False

    def similar_to_selected(bases: List[int], sel_list: List[List[int]]) -> bool:
        rc_b = [3 - b for b in reversed(bases)]
        for prev in sel_list:
            for cand in (bases, rc_b):
                for sh in (-2, -1, 0, 1, 2):
                    matches = 0
                    ov = 0
                    for j in range(k):
                        j2 = j + sh
                        if 0 <= j2 < k:
                            ov += 1
                            if cand[j] == prev[j2]:
                                matches += 1
                    if ov >= 4 and matches >= ov - 1:
                        return True
        return False

    selected_seeds = []
    selected_bases = []
    for az, z, cc, c_n in scored:
        if len(selected_seeds) >= len(exp_chs):
            break
        bases = code_to_bases(cc)
        if matches_consolidated(bases):
            continue
        if similar_to_selected(bases, selected_bases):
            continue
        selected_seeds.append((bases, 1.0 if z >= 0.0 else -1.0, cc, z))
        selected_bases.append(bases)

    seeded_chs: List[int] = []
    seed_z_map: Dict[int, float] = {}
    pad_l = (MOTIF_W - k) // 2

    for idx_e, e in enumerate(exp_chs):
        if idx_e >= len(selected_seeds):
            silence_channel(model, e)
            continue
        bases, sign_z, cc, z_val = selected_seeds[idx_e]
        seeded_chs.append(e)
        seed_z_map[e] = round(z_val, 3)
        rc_cc = _rc_kmer_int(cc, k)
        counts = [[1.5] * MOTIF_W for _ in range(4)]
        for i, seq in enumerate(disc_seqs):
            w_seq = sign_z * res[i]
            if w_seq <= 0.15:
                continue
            code = 0
            for pos, b in enumerate(seq):
                code = ((code << 2) | b) & mask_k
                if pos >= k - 1:
                    start6 = pos - k + 1
                    if code == cc:
                        w_start = start6 - pad_l
                        if 0 <= w_start and w_start + MOTIF_W <= SEQ_LEN:
                            for c in range(MOTIF_W):
                                counts[seq[w_start + c]][c] += w_seq
                    elif code == rc_cc:
                        w_start = start6 - pad_l
                        if 0 <= w_start and w_start + MOTIF_W <= SEQ_LEN:
                            for c in range(MOTIF_W):
                                counts[3 - seq[w_start + MOTIF_W - 1 - c]][c] += w_seq

        lo = [[0.0] * MOTIF_W for _ in range(4)]
        for c in range(MOTIF_W):
            cs = sum(counts[b][c] for b in range(4))
            for b in range(4):
                lo[b][c] = math.log((counts[b][c] / cs) / 0.25)
            mu = 0.25 * sum(lo[b][c] for b in range(4))
            for b in range(4):
                lo[b][c] -= mu
        max_sc = sum(max(lo[b][c] for b in range(4)) for c in range(MOTIF_W))
        sc_f = 6.5 / max(1.0, max_sc)
        off = e * 4 * MOTIF_W
        for b in range(4):
            for c in range(MOTIF_W):
                model.params["W"][off + b * MOTIF_W + c] = lo[b][c] * sc_f
        model.params["b"][e] = -4.0
        model.params["v_out"][e] = 0.55 * sign_z
        for s in range(2):
            ms = e * 2 + s
            for kb in range(K_BIN):
                model.params["F_maj_raw"][ms * K_BIN + kb] = -1.6
                model.params["F_min_raw"][ms * K_BIN + kb] = -2.3
                model.params["F_dna_raw"][ms * K_BIN + kb] = -1.6

    return seeded_chs, seed_z_map


def silence_channel(model: DCBEModel, ch: int):
    """Permanently silence a pruned/unfilled exploratory channel so it contributes zero
    readout, zero steric fog, and zero pairwise coupling."""
    M = model.M
    model.params["v_out"][ch] = 0.0
    model.params["b"][ch] = -12.0
    off = ch * 4 * MOTIF_W
    for i in range(4 * MOTIF_W):
        model.params["W"][off + i] = 0.0
    for s in range(2):
        ms = ch * 2 + s
        for kb in range(K_BIN):
            model.params["F_maj_raw"][ms * K_BIN + kb] = -8.0
            model.params["F_min_raw"][ms * K_BIN + kb] = -8.0
            model.params["F_dna_raw"][ms * K_BIN + kb] = -8.0
    for j in range(M):
        model.params["dJ"][ch * M + j] = 0.0
        model.params["dJ"][j * M + ch] = 0.0


def _centered_sq_errors(preds: Sequence[float], targets: Sequence[float]) -> List[float]:
    """Per-sequence intercept-invariant squared errors (e_i - mean(e))^2."""
    n = len(preds)
    errs = [y - p for p, y in zip(preds, targets)]
    mu = sum(errs) / n
    return [(e - mu) ** 2 for e in errs]


def _centered_mse(preds: Sequence[float], targets: Sequence[float]) -> float:
    sq = _centered_sq_errors(preds, targets)
    return sum(sq) / len(sq)


def evaluate_val_leave_one_out(
    model: DCBEModel,
    val_seqs: Sequence[Sequence[int]],
    val_y: Sequence[float],
    candidate_chs: Sequence[int],
) -> Tuple[float, Dict[int, float], Dict[int, float]]:
    """Compute intercept-invariant held-out validation MSE, leave-one-out marginal gain
    delta_var_val[e], and scale-free paired t-statistic t_val[e] across the validation split."""
    N_val = len(val_seqs)
    val_c = pack_seqs(val_seqs)
    pred_full = model.predict(val_c, N_val, n_steps=5)
    sq_full = _centered_sq_errors(pred_full, val_y)
    mse_full = sum(sq_full) / N_val

    M = model.M
    deltas: Dict[int, float] = {}
    t_stats: Dict[int, float] = {}
    for ch in candidate_chs:
        saved_v = model.params["v_out"][ch]
        saved_b = model.params["b"][ch]
        saved_fmaj = [model.params["F_maj_raw"][(ch * 2 + s) * K_BIN + kb] for s in range(2) for kb in range(K_BIN)]
        saved_fmin = [model.params["F_min_raw"][(ch * 2 + s) * K_BIN + kb] for s in range(2) for kb in range(K_BIN)]
        saved_fdna = [model.params["F_dna_raw"][(ch * 2 + s) * K_BIN + kb] for s in range(2) for kb in range(K_BIN)]
        saved_dj_row = [model.params["dJ"][ch * M + j] for j in range(M)]
        saved_dj_col = [model.params["dJ"][j * M + ch] for j in range(M)]

        model.params["v_out"][ch] = 0.0
        model.params["b"][ch] = -12.0
        for s in range(2):
            ms = ch * 2 + s
            for kb in range(K_BIN):
                model.params["F_maj_raw"][ms * K_BIN + kb] = -8.0
                model.params["F_min_raw"][ms * K_BIN + kb] = -8.0
                model.params["F_dna_raw"][ms * K_BIN + kb] = -8.0
        for j in range(M):
            model.params["dJ"][ch * M + j] = 0.0
            model.params["dJ"][j * M + ch] = 0.0

        pred_wo = model.predict(val_c, N_val, n_steps=5)
        sq_wo = _centered_sq_errors(pred_wo, val_y)
        diffs = [a - b for a, b in zip(sq_wo, sq_full)]
        mu_d = sum(diffs) / N_val
        var_d = sum((x - mu_d) ** 2 for x in diffs) / max(1, N_val - 1)
        se_d = math.sqrt(var_d / N_val)
        deltas[ch] = mu_d
        t_stats[ch] = mu_d / se_d if se_d > 1e-12 else 0.0

        model.params["v_out"][ch] = saved_v
        model.params["b"][ch] = saved_b
        idx_f = 0
        for s in range(2):
            ms = ch * 2 + s
            for kb in range(K_BIN):
                model.params["F_maj_raw"][ms * K_BIN + kb] = saved_fmaj[idx_f]
                model.params["F_min_raw"][ms * K_BIN + kb] = saved_fmin[idx_f]
                model.params["F_dna_raw"][ms * K_BIN + kb] = saved_fdna[idx_f]
                idx_f += 1
        for j in range(M):
            model.params["dJ"][ch * M + j] = saved_dj_row[j]
            model.params["dJ"][j * M + ch] = saved_dj_col[j]

    return mse_full, deltas, t_stats


def greedy_backward_p2_prune(
    model: DCBEModel,
    val_seqs: Sequence[Sequence[int]],
    val_y: Sequence[float],
    seeded_chs: Sequence[int],
    t_thresh: float = 0.0,
) -> Tuple[List[int], List[int], float, float, Dict[int, float], Dict[int, float]]:
    """Iterative greedy backward P2 pruning on held-out validation split using intercept-invariant
    paired t-statistics. At default t_thresh=0.0 (exact validation-MSE minimization), repeatedly
    drops the worst channel iff removing it improves (or does not worsen) held-out validation MSE,
    cleanly pruning noise/redundant channels without over-pruning low-frequency rare TFs."""
    active = list(seeded_chs)
    pruned: List[int] = []
    mse_init, init_deltas, init_t = evaluate_val_leave_one_out(model, val_seqs, val_y, active)
    recorded_deltas = dict(init_deltas)
    recorded_t = dict(init_t)

    while active:
        _, deltas, t_stats = evaluate_val_leave_one_out(model, val_seqs, val_y, active)
        worst_ch = min(active, key=lambda c: t_stats[c])
        if t_stats[worst_ch] <= t_thresh:
            recorded_deltas[worst_ch] = deltas[worst_ch]
            recorded_t[worst_ch] = t_stats[worst_ch]
            silence_channel(model, worst_ch)
            active.remove(worst_ch)
            pruned.append(worst_ch)
        else:
            for c in active:
                recorded_deltas[c] = deltas[c]
                recorded_t[c] = t_stats[c]
            break

    val_c = pack_seqs(val_seqs)
    pv = model.predict(val_c, len(val_seqs), n_steps=5)
    mse_post = _centered_mse(pv, val_y)
    mu_err = sum(y - p for p, y in zip(pv, val_y)) / len(val_y)
    model.params["b0"][0] += mu_err
    return sorted(active), sorted(pruned), mse_init, mse_post, recorded_deltas, recorded_t


# ---------------------------------------------------------------------------
# P2-Gated 3-Phase Training Loop (Supports p2_gated, p2_gated_actvar, p2_randprune_null)
# ---------------------------------------------------------------------------

def train_p2_gated(
    model: DCBEModel,
    train_seqs: Sequence[Sequence[int]],
    train_y: Sequence[float],
    *,
    epochs: int = 90,
    batch_size: int = 128,
    lr: float = 0.035,
    seed: int = 0,
    val_frac: float = 0.20,
    z_thresh: float = 2.8,
    t_thresh: float = 0.0,
    lambda_null: float = 0.25,
    use_actvar_wave: bool = False,
    rand_prune_keep_count: int | None = None,
) -> Dict:
    """Train Factor-DCBE with strict P2 discovery/confirmation separation on the same N_train budget
    plus label-free Cycle-0 random-DNA output-variance silence on exploratory channels."""
    rng = random.Random(seed + 7001)
    N_all = len(train_seqs)
    n_val = int(round(N_all * val_frac))
    n_disc = N_all - n_val
    disc_seqs, disc_y = train_seqs[:n_disc], train_y[:n_disc]
    val_seqs, val_y = train_seqs[n_disc:], train_y[n_disc:]

    M = model.M
    n_prior = model.n_prior
    prior_chs = list(range(n_prior))
    exp_chs = list(range(n_prior, M))
    adam = AdamState(model.params, lr=lr)

    # Precompute unsupervised DNA-window covariance on discovery split ONLY if actvar_wave enabled
    dna_cov = compute_dna_window_covariance(disc_seqs) if use_actvar_wave else None

    def ch_mask(active_chs):
        s = set(active_chs)
        return {
            "W": [m in s for m in range(M) for _ in range(4 * MOTIF_W)],
            "b": [m in s for m in range(M)],
            "gain": [m in s for m in range(M)],
            "shift": [m in s for m in range(M)],
            "F_maj_raw": [m in s for m in range(M) for _ in range(2 * K_BIN)],
            "F_min_raw": [m in s for m in range(M) for _ in range(2 * K_BIN)],
            "F_dna_raw": [m in s for m in range(M) for _ in range(2 * K_BIN)],
            "phi_c": [m in s for m in range(M) for _ in range(2)],
            "phi_h_raw": [m in s for m in range(M) for _ in range(2)],
            "v_out": [m in s for m in range(M)],
        }

    cons_templates = [_extract_pwm_flat(model.params["W"], m) for m in prior_chs]

    p1_end = int(0.22 * epochs)  # 19 epochs
    p2_end = int(0.72 * epochs)  # 64 epochs

    # Silence all exploratory channels during Phase 1
    for m in exp_chs:
        model.params["v_out"][m] = 0.0

    seeded_chs: List[int] = []
    seed_z_map: Dict[int, float] = {}
    kept_chs: List[int] = []
    pruned_chs: List[int] = []
    val_deltas: Dict[int, float] = {}
    val_t_stats: Dict[int, float] = {}
    val_mse_pre_prune = None
    val_mse_post_prune = None

    for ep in range(epochs):
        lr_decay = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(PI * ep / max(1, epochs)))
        adam.lr = lr * lr_decay

        beta_wave = 0.0
        beta_actvar = 0.0
        l1_map = {"dJ": 4e-4}
        wd_map = {"W": 3e-4, "dJ": 3e-4, "v_out": 2e-4}

        if ep < p1_end:
            # Phase 1: Consolidate 10 TFin3D prior channels on DISCOVERY split ONLY
            cur_seqs, cur_y = disc_seqs, disc_y
            active_exp = []
            masks = ch_mask(prior_chs)
            masks["dJ"] = [(i < n_prior and j < n_prior) for i in range(M) for j in range(M)]
            lr_mult = {
                "W": 0.0, "b": 0.0,
                "gain": 0.5, "shift": 0.8,
                "F_maj_raw": 0.0, "F_min_raw": 0.0, "F_dna_raw": 0.0,
                "phi_c": 0.0, "phi_h_raw": 0.0,
                "scalars": 0.8, "dJ": 1.4, "v_out": 1.0, "b0": 1.0,
            }
        elif ep < p2_end:
            # Phase 2: Discovery-only seeding + sharpening of candidate exploratory channels
            if ep == p1_end:
                seeded_chs, seed_z_map = seed_exploratory_gated(
                    model, disc_seqs, disc_y, exp_chs, prior_chs, k=6, z_thresh=z_thresh
                )
                # Reset Adam moments ONLY for exploratory channels (preserve prior Phase-1 state!)
                for e in exp_chs:
                    adam.m["b"][e] = 0.0; adam.v["b"][e] = 0.0
                    adam.m["v_out"][e] = 0.0; adam.v["v_out"][e] = 0.0
                    for i in range(4 * MOTIF_W):
                        adam.m["W"][e * 4 * MOTIF_W + i] = 0.0
                        adam.v["W"][e * 4 * MOTIF_W + i] = 0.0
                    for i in range(2 * K_BIN):
                        for k_f in ("F_maj_raw", "F_min_raw", "F_dna_raw"):
                            adam.m[k_f][e * 2 * K_BIN + i] = 0.0
                            adam.v[k_f][e * 2 * K_BIN + i] = 0.0

            cur_seqs, cur_y = disc_seqs, disc_y
            active_exp = seeded_chs
            active_set = set(seeded_chs)
            masks = ch_mask(seeded_chs)
            masks["dJ"] = [
                ((i in active_set) or (j in active_set))
                and ((i < n_prior or i in active_set) and (j < n_prior or j in active_set))
                for i in range(M) for j in range(M)
            ]
            lr_mult = {
                "W": 1.2, "b": 1.0,
                "gain": 0.0, "shift": 0.0,
                "F_maj_raw": 0.8, "F_min_raw": 0.8, "F_dna_raw": 0.8,
                "phi_c": 0.5, "phi_h_raw": 0.5,
                "scalars": 0.0, "dJ": 0.8, "v_out": 1.0, "b0": 0.5,
            }
            frac = (ep - p1_end) / max(1.0, (p2_end - p1_end))
            beta_wave = 0.12 * (math.sin(2.0 * PI * frac) ** 2)
            if use_actvar_wave:
                # Decaying two-cycle pulsed empirical activation-variance wave (vanishes before gate!)
                beta_actvar = 0.035 * (1.0 - frac) * (math.sin(2.0 * PI * frac) ** 2)
            l1_map = {"dJ": 4e-4, "v_out": 5e-3}
        else:
            # P2 Independent Validation Confirmation Gate (executed once at ep == p2_end)
            if ep == p2_end:
                if rand_prune_keep_count is not None:
                    # Matched-count random pruning null control!
                    val_mse_pre_prune, val_deltas, val_t_stats = evaluate_val_leave_one_out(
                        model, val_seqs, val_y, seeded_chs
                    )
                    n_keep = min(len(seeded_chs), max(0, rand_prune_keep_count))
                    rng_null = random.Random(seed + 424242)
                    shuf = list(seeded_chs)
                    rng_null.shuffle(shuf)
                    kept_chs = sorted(shuf[:n_keep])
                    pruned_chs = sorted(shuf[n_keep:])
                    for ch in pruned_chs:
                        silence_channel(model, ch)
                    val_c = pack_seqs(val_seqs)
                    pv = model.predict(val_c, len(val_seqs), n_steps=5)
                    val_mse_post_prune = _centered_mse(pv, val_y)
                    mu_err = sum(y - p for p, y in zip(pv, val_y)) / len(val_y)
                    model.params["b0"][0] += mu_err
                else:
                    kept_chs, pruned_chs, val_mse_pre_prune, val_mse_post_prune, val_deltas, val_t_stats = (
                        greedy_backward_p2_prune(
                            model, val_seqs, val_y, seeded_chs, t_thresh=t_thresh
                        )
                    )

            # Phase 3: Joint refinement of prior + confirmed channels on ALL 800 training sequences!
            cur_seqs, cur_y = train_seqs, train_y
            active_exp = kept_chs
            kept_set = set(kept_chs)
            live_chs = prior_chs + kept_chs
            live_set = set(live_chs)
            masks = ch_mask(live_chs)
            masks["W"] = [m in kept_set for m in range(M) for _ in range(4 * MOTIF_W)]
            masks["b"] = [m in kept_set for m in range(M)]
            masks["gain"] = [m < n_prior for m in range(M)]
            masks["shift"] = [m < n_prior for m in range(M)]
            masks["F_maj_raw"] = [m in kept_set for m in range(M) for _ in range(2 * K_BIN)]
            masks["F_min_raw"] = [m in kept_set for m in range(M) for _ in range(2 * K_BIN)]
            masks["F_dna_raw"] = [m in kept_set for m in range(M) for _ in range(2 * K_BIN)]
            masks["phi_c"] = [m in kept_set for m in range(M) for _ in range(2)]
            masks["phi_h_raw"] = [m in kept_set for m in range(M) for _ in range(2)]
            masks["dJ"] = [(i in live_set and j in live_set) for i in range(M) for j in range(M)]
            lr_mult = {
                "W": 0.75, "b": 0.70,
                "gain": 0.30, "shift": 0.50,
                "F_maj_raw": 0.60, "F_min_raw": 0.60, "F_dna_raw": 0.60,
                "phi_c": 0.40, "phi_h_raw": 0.40,
                "scalars": 0.40, "dJ": 1.0, "v_out": 0.80, "b0": 0.60,
            }
            l1_map = {"dJ": 4e-4}
            wd_map = {"W": 5e-4, "dJ": 3e-4, "v_out": 2e-4}

        # Mini-batch SGD / Adam updates
        N_cur = len(cur_seqs)
        order = list(range(N_cur))
        rng.shuffle(order)
        for start in range(0, N_cur, batch_size):
            idx = order[start:start + batch_size]
            nb = len(idx)
            sb = pack_seqs([cur_seqs[i] for i in idx])
            yb = pack_doubles([cur_y[i] for i in idx])
            model.eval_and_grad(sb, yb, nb, n_steps=3, eta=0.75)

            # Label-free Cycle-0 Random-DNA Output-Variance Silence (exact Var(y_hat(u_rand)) gradient)
            # Suppresses neutral-flank background firing on exploratory channels smoothly without dead-ReLU!
            if lambda_null > 0.0 and active_exp:
                saved_gW = list(model.grads["W"])
                saved_gb = list(model.grads["b"])
                saved_gv = list(model.grads["v_out"])
                saved_other = {
                    k: list(model.grads[k])
                    for k in model.grads
                    if k not in ("W", "b", "v_out")
                }
                n_null = 24
                null_batch = [[rng.randrange(4) for _ in range(SEQ_LEN)] for _ in range(n_null)]
                null_c = pack_seqs(null_batch)
                null_preds = model.predict(null_c, n_null, n_steps=3)
                mu_null = sum(null_preds) / n_null
                model.eval_and_grad(null_c, pack_doubles([mu_null] * n_null), n_null, n_steps=3, eta=0.75)
                # Combine ONLY exploratory (W, b, v_out) Cycle-0 silence gradients onto saved task gradients
                exp_set = set(active_exp)
                for k, arr in saved_other.items():
                    dst = model.grads[k]
                    for i in range(len(arr)):
                        dst[i] = arr[i]
                gW, gb, gv = model.grads["W"], model.grads["b"], model.grads["v_out"]
                for m in range(M):
                    if m in exp_set:
                        gb[m] = saved_gb[m] + lambda_null * gb[m]
                        gv[m] = saved_gv[m] + lambda_null * gv[m]
                        off = m * 4 * MOTIF_W
                        for i in range(4 * MOTIF_W):
                            gW[off + i] = saved_gW[off + i] + lambda_null * gW[off + i]
                    else:
                        gb[m] = saved_gb[m]
                        gv[m] = saved_gv[m]
                        off = m * 4 * MOTIF_W
                        for i in range(4 * MOTIF_W):
                            gW[off + i] = saved_gW[off + i]

            if beta_wave > 0.0 and active_exp:
                add_antipattern_wave_grad(
                    model.params["W"], model.grads["W"],
                    active_exp, cons_templates, beta_wave=beta_wave,
                    tau_anti=0.22, repel_siblings=True,
                )
            if beta_actvar > 0.0 and dna_cov is not None and active_exp:
                add_empirical_actvar_grad(
                    model.params["W"], model.grads["W"],
                    active_exp, dna_cov, beta=beta_actvar,
                )

            adam.step(
                model.params, model.grads,
                lr_mult=lr_mult,
                index_masks=masks,
                wd=wd_map,
                l1=l1_map,
            )
            if active_exp:
                zero_center_pwm_columns(model.params["W"], active_exp)
            model.symmetrize_dJ()

    return {
        "n_disc": n_disc,
        "n_val": n_val,
        "n_seeded": len(seeded_chs),
        "n_kept": len(kept_chs),
        "n_pruned": len(pruned_chs),
        "seeded_z": {str(k): v for k, v in seed_z_map.items()},
        "val_deltas": {str(k): round(v, 5) for k, v in val_deltas.items()},
        "val_t_stats": {str(k): round(v, 3) for k, v in val_t_stats.items()},
        "kept_channels": kept_chs,
        "pruned_channels": pruned_chs,
        "val_mse_pre_prune": round(val_mse_pre_prune, 4) if val_mse_pre_prune is not None else None,
        "val_mse_post_prune": round(val_mse_post_prune, 4) if val_mse_post_prune is not None else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-ids", type=str, default="", help="Comma-separated seed indices (e.g. '0' or '0,1,2')")
    ap.add_argument("--n-train", type=int, default=800)
    ap.add_argument("--n-test", type=int, default=240)
    ap.add_argument("--epochs", type=int, default=90)
    ap.add_argument("--z-thresh", type=float, default=2.8)
    ap.add_argument("--t-thresh", type=float, default=0.0)
    ap.add_argument("--out", type=str, default=os.path.join(THIS_DIR, "results_track2_p2_game.json"))
    args = ap.parse_args()

    seed_indices = [int(x) for x in args.seed_ids.split(",") if x.strip()] if args.seed_ids else list(range(args.seeds))

    lib = load_kernel_lib()
    panel = load_tfin3d_panel()
    probes = generate_mechanistic_probes(panel, seed=99991)

    arms = [
        "dcbe_tfin3d_reskmer_unpruned",
        "dcbe_tfin3d_p2_gated",
        "dcbe_tfin3d_p2_gated_actvar",
        "dcbe_tfin3d_p2_randprune_null",
    ]

    all_runs: Dict[str, List[dict]] = {a: [] for a in arms}
    game_reports: List[dict] = []
    t_start = time.time()

    for s_idx in seed_indices:
        seed = 1000 + s_idx * 137
        train_seqs, train_y, _, _ = generate_dataset(panel, args.n_train, seed=seed, noise_std=0.08)
        test_seqs, _, test_y_clean, _ = generate_dataset(panel, args.n_test, seed=seed + 50000, noise_std=0.0)
        print(f"\n================ SEED idx={s_idx} (seed={seed}) ================", flush=True)

        p2_kept_count = 5  # overwritten directly by p2_gated on this seed

        for arm in arms:
            t0 = time.time()
            m = DCBEModel(lib, M=18, panel=panel, n_prior=10, use_dcbe=True, seed=seed + 5)
            gate_info = None
            if arm == "dcbe_tfin3d_reskmer_unpruned":
                m.train(train_seqs, train_y, epochs=args.epochs, lr=0.035, mode="reskmer_dcbe", seed=seed + 5, learn_dJ=True)
            elif arm == "dcbe_tfin3d_p2_gated":
                gate_info = train_p2_gated(
                    m, train_seqs, train_y,
                    epochs=args.epochs, lr=0.035, seed=seed + 5,
                    z_thresh=args.z_thresh, t_thresh=args.t_thresh,
                    use_actvar_wave=False,
                )
                p2_kept_count = gate_info["n_kept"]
            elif arm == "dcbe_tfin3d_p2_gated_actvar":
                gate_info = train_p2_gated(
                    m, train_seqs, train_y,
                    epochs=args.epochs, lr=0.035, seed=seed + 5,
                    z_thresh=args.z_thresh, t_thresh=args.t_thresh,
                    use_actvar_wave=True,
                )
            elif arm == "dcbe_tfin3d_p2_randprune_null":
                gate_info = train_p2_gated(
                    m, train_seqs, train_y,
                    epochs=args.epochs, lr=0.035, seed=seed + 5,
                    z_thresh=args.z_thresh, t_thresh=args.t_thresh,
                    use_actvar_wave=False,
                    rand_prune_keep_count=p2_kept_count,
                )

            res = evaluate_model(lambda sc, n: m.predict(sc, n, n_steps=5), test_seqs, test_y_clean, probes, panel, m)
            res["seed"] = seed
            res["elapsed_s"] = round(time.time() - t0, 1)
            if gate_info is not None:
                res["p2_gate"] = gate_info
            all_runs[arm].append(res)

            gate_str = ""
            if gate_info is not None:
                gate_str = f" | Kept={gate_info['n_kept']}/{gate_info['n_seeded']} (valMSE {gate_info['val_mse_pre_prune']}->{gate_info['val_mse_post_prune']})"
            print(
                f"  {arm:32s} | R2={res['test_r2']:.4f} MSE={res['test_mse']:.4f} | "
                f"SNV_r={res['snv_r']:.4f} Clut={res['flank_clutter']:.4f} Null={res['null_rms']:.3f} | "
                f"Rare_r={res['rare_r']:.3f} ({res['rare_found']}/6, cos={res['rare_pwm_cos']:.3f}){gate_str} | {res['elapsed_s']:.1f}s",
                flush=True,
            )

            # Run Local GAME HTTP Equivalence verification on trained `dcbe_tfin3d_p2_gated` checkpoint!
            if arm == "dcbe_tfin3d_p2_gated":
                g_rep = verify_game_equivalence(
                    m, test_seqs, test_y_clean, probes, panel, evaluate_model, batch_size=512
                )
                g_rep["seed"] = seed
                game_reports.append(g_rep)
                print(
                    f"    [GAME HTTP] n={g_rep['n_bench_sequences']} seqs | max_abs_diff={g_rep['max_abs_diff']:.2e} | "
                    f"metrics_identical={g_rep['metrics_identical']} | "
                    f"batch: native={g_rep['native_batch_ms']:.1f}ms vs http={g_rep['http_batch_ms']:.1f}ms "
                    f"({g_rep['batch_overhead_ratio']:.2f}x) | "
                    f"full_eval: {g_rep['native_full_eval_ms']:.1f}ms vs {g_rep['http_full_eval_ms']:.1f}ms "
                    f"({g_rep['full_eval_overhead_ratio']:.2f}x)",
                    flush=True,
                )

    summary = {}
    keys_num = [
        "test_r2", "test_mse", "snv_r", "snv_mae", "flank_clutter",
        "clash_mae", "clash_r", "opp_mae", "opp_r", "sep_3d", "exc_mae", "exc_r",
        "cascade_mae", "cascade_r", "rare_r", "rare_mae", "rare_found", "rare_pwm_cos", "null_rms", "elapsed_s",
    ]
    for arm in arms:
        runs = all_runs[arm]
        s_arm = {}
        for k in keys_num:
            vals = [r[k] for r in runs if r.get(k) is not None]
            if not vals:
                continue
            mu = sum(vals) / len(vals)
            sd = math.sqrt(sum((x - mu) ** 2 for x in vals) / len(vals))
            s_arm[k] = {"mean": round(mu, 4), "std": round(sd, 4)}
        if all("p2_gate" in r for r in runs):
            for gk in ("n_seeded", "n_kept", "n_pruned"):
                vals = [r["p2_gate"][gk] for r in runs]
                mu = sum(vals) / len(vals)
                sd = math.sqrt(sum((x - mu) ** 2 for x in vals) / len(vals))
                s_arm[gk] = {"mean": round(mu, 4), "std": round(sd, 4)}
        summary[arm] = s_arm

    out_obj = {
        "config": {
            "seed_indices": seed_indices,
            "n_train": args.n_train,
            "n_test": args.n_test,
            "epochs": args.epochs,
            "val_frac": 0.20,
            "z_thresh": args.z_thresh,
            "t_thresh": args.t_thresh,
            "total_elapsed_s": round(time.time() - t_start, 1),
        },
        "summary": summary,
        "per_seed": all_runs,
        "game_equivalence": game_reports,
    }
    with open(args.out, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"\nSaved P2 + GAME results to {args.out} (total {out_obj['config']['total_elapsed_s']}s)")


if __name__ == "__main__":
    main()
