#!/usr/bin/env python3
"""
Experiment 2 — Rung 2: Full 3-Way Mix (Top-Down + Bottom-Up + Middle-Ground Bridge).

Tests all three directions together across a co-active masking ladder M_bg in {0, 4, 16, 40}:
  - Top-down priors: M_sup supplied PWMs with additive Gaussian perturbation (SD=0.45).
  - Middle-ground exception (*ick*): 2 supplied general motifs hide a supported flanking
    particular (3' adjacent base flips the effect sign from +2.0 to -2.0).
  - Bottom-up withheld rare targets: 6 rare motifs (p=0.08, beta=+-2.0) absent from priors.
  - 4 null control motifs (beta=0.0).

Compares 5 arms on identical splits and held-out matched-pair interventions:
  1. oracle_full_truth  (true PWMs + true exception indicators)
  2. top_down_only      (frozen perturbed supplied PWMs + ridge)
  3. top_down_refined   (joint differentiable refinement of supplied PWMs only)
  4. bottom_up_only     (interleaved discrete peel + joint refine + consolidate, zero priors)
  5. mixed_3way_bridge  (top-down refine -> middle-ground flank-split bridge -> bottom-up peel + consolidate)

Usage:
  /home/antigravity/.venv/bin/python benchmarks/algo_eval_ic50/test_rung2_3way_mix.py
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_ic50 import (
    RC_IDX,
    calibrate_thresholds,
    compute_m50,
    compute_occupancies,
    fit_oracle_ridge,
    onehot_from_ints,
    sample_distinct_pwms,
    sample_motif_instance,
    scan_pwms_torch,
    set_seed,
    _encode_canonical_kmers,
    _kmer_id_to_pwm,
)
from enumerate_algos import polish_pwm_from_residual, score_kmers
from test_joint_refine import joint_refine_bank
from test_rung1_consolidate import consolidate_bank, fit_interleaved_consolidated


def best_site_with_flanks(
    seqs_int: np.ndarray, lo_pwms: np.ndarray, taus: np.ndarray, beta_temp: float = 2.5
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    For each sequence and motif, return:
      occ:       [N, M] sigmoid occupancy at best RC-invariant site
      flank_5p:  [N, M] int8 base (0..3, or -1 if at boundary) immediately 5' of best site (strand-aligned)
      flank_3p:  [N, M] int8 base (0..3, or -1 if at boundary) immediately 3' of best site (strand-aligned)
    """
    n, seq_len = seqs_int.shape
    m, _, w = lo_pwms.shape
    x_oh = torch.from_numpy(onehot_from_ints(seqs_int))
    p_t = torch.from_numpy(lo_pwms.astype(np.float32))
    rc_t = torch.flip(p_t[:, [3, 2, 1, 0], :], dims=[-1])
    with torch.no_grad():
        fwd = F.conv1d(x_oh, p_t)   # [N, M, L-W+1]
        rev = F.conv1d(x_oh, rc_t)
        f_max, f_pos = fwd.max(dim=-1)
        r_max, r_pos = rev.max(dim=-1)
        use_rev = r_max > f_max
        best_sc = torch.where(use_rev, r_max, f_max)
        best_pos = torch.where(use_rev, r_pos, f_pos).numpy()
        use_rev_np = use_rev.numpy()
        occ = torch.sigmoid(beta_temp * (best_sc - torch.from_numpy(taus)[None, :])).numpy()

    flank_5p = np.full((n, m), -1, dtype=np.int8)
    flank_3p = np.full((n, m), -1, dtype=np.int8)
    # Vectorized flank extraction
    n_idx = np.arange(n)[:, None]
    # Forward strand: 5' is pos-1, 3' is pos+W
    p5_f = best_pos - 1
    p3_f = best_pos + w
    # Reverse strand: 5' of motif on rev strand is pos+W (complemented), 3' is pos-1 (complemented)
    valid_left = best_pos > 0
    valid_right = (best_pos + w) < seq_len

    left_base = np.where(valid_left, seqs_int[n_idx, np.clip(best_pos - 1, 0, seq_len - 1)], -1)
    right_base = np.where(valid_right, seqs_int[n_idx, np.clip(best_pos + w, 0, seq_len - 1)], -1)

    rc_left = np.where(left_base >= 0, 3 - left_base, -1)
    rc_right = np.where(right_base >= 0, 3 - right_base, -1)

    flank_5p = np.where(use_rev_np, rc_right, left_base).astype(np.int8)
    flank_3p = np.where(use_rev_np, rc_left, right_base).astype(np.int8)
    return occ.astype(np.float32), flank_5p, flank_3p


def make_rung2_problem(
    m_bg: int, seed: int, n_train: int = 2400, n_val: int = 500, n_test: int = 500
) -> dict:
    run_seed = 2000 + m_bg * 10 + seed
    set_seed(run_seed)
    rng = np.random.default_rng(run_seed)

    n_rare = 6
    n_null = 4
    n_exc_hosts = 2
    n_sup_core = 4 + m_bg  # supplied motifs (first 2 are exception hosts)
    m_total = n_rare + n_null + n_sup_core
    seq_len, width = 80, 7

    probs, lo_pwms = sample_distinct_pwms(m_total, width, rng)
    tau = calibrate_thresholds(lo_pwms, width, seq_len, rng)

    # Index layout:
    #   0 .. n_rare-1                      : withheld rare targets
    #   n_rare .. n_rare+n_null-1          : null controls
    #   n_rare+n_null .. m_total-1         : supplied top-down motifs (first 2 host flanking exceptions!)
    rare_ids = list(range(n_rare))
    null_ids = list(range(n_rare, n_rare + n_null))
    sup_ids = list(range(n_rare + n_null, m_total))
    exc_host_ids = sup_ids[:n_exc_hosts]
    exc_flank_bases = [2, 1]  # G for host 0, C for host 1 (on 3' flank in motif strand orientation)
    exc_delta = -4.0          # flips +2.0 -> -2.0 when 3' flank matches!

    plant_probs = np.empty(m_total, dtype=np.float32)
    betas = np.empty(m_total, dtype=np.float32)
    for k in rare_ids:
        plant_probs[k] = 0.08
        betas[k] = 2.0 if (k % 2 == 0) else -2.0
    for k in null_ids:
        plant_probs[k] = 0.10
        betas[k] = 0.0
    for idx, k in enumerate(sup_ids):
        plant_probs[k] = 0.25
        if k in exc_host_ids:
            betas[k] = 2.0
        else:
            betas[k] = 2.5 if (idx % 2 == 0) else -2.5

    def _gen_split(n_seq: int, noise_sd: float):
        seqs = rng.integers(0, 4, size=(n_seq, seq_len), dtype=np.int8)
        for k in range(m_total):
            mask = rng.random(n_seq) < plant_probs[k]
            idxs = np.flatnonzero(mask)
            if len(idxs) == 0:
                continue
            starts = rng.integers(1, seq_len - width - 1, size=len(idxs))
            is_host = k in exc_host_ids
            host_pos = exc_host_ids.index(k) if is_host else -1
            for seq_i, pos in zip(idxs, starts):
                inst = sample_motif_instance(probs[k], rng)
                # Track orientation if host so we plant the 3' exception flank cleanly in 40% of sites
                if is_host:
                    # Sample forward-oriented instance, optionally flip to RC
                    w_inst = np.array([rng.choice(4, p=probs[k][:, j] / probs[k][:, j].sum()) for j in range(width)], dtype=np.int8)
                    is_rc = rng.random() < 0.5
                    make_exc = rng.random() < 0.40
                    fb = exc_flank_bases[host_pos]
                    if not is_rc:
                        seqs[seq_i, pos : pos + width] = w_inst
                        if make_exc:
                            seqs[seq_i, pos + width] = fb
                        elif seqs[seq_i, pos + width] == fb:
                            seqs[seq_i, pos + width] = (fb + 1) % 4
                    else:
                        seqs[seq_i, pos : pos + width] = RC_IDX[w_inst[::-1]]
                        if make_exc:
                            seqs[seq_i, pos - 1] = 3 - fb
                        elif seqs[seq_i, pos - 1] == (3 - fb):
                            seqs[seq_i, pos - 1] = (3 - fb + 1) % 4
                else:
                    seqs[seq_i, pos : pos + width] = inst

        occ, _, f3 = best_site_with_flanks(seqs, lo_pwms, tau)
        exc_feats = np.column_stack([
            occ[:, hid] * (f3[:, hid] == fb).astype(np.float32)
            for hid, fb in zip(exc_host_ids, exc_flank_bases)
        ])
        y_clean = occ @ betas + exc_feats @ np.full(n_exc_hosts, exc_delta, dtype=np.float32)
        y = y_clean + (rng.normal(0.0, noise_sd, size=n_seq).astype(np.float32) if noise_sd > 0 else 0.0)
        return seqs, y.astype(np.float32), occ, exc_feats

    seqs_tr, y_tr, occ_tr, exc_tr = _gen_split(n_train, 0.5)
    seqs_va, y_va, occ_va, exc_va = _gen_split(n_val, 0.5)
    seqs_te, y_te, occ_te, exc_te = _gen_split(n_test, 0.5)

    # Perturbed top-down priors (SD=0.45 on centered log-odds)
    sup_pwms_pert = lo_pwms[sup_ids] + rng.normal(0.0, 0.45, size=lo_pwms[sup_ids].shape).astype(np.float32)
    sup_pwms_pert = sup_pwms_pert - sup_pwms_pert.mean(axis=1, keepdims=True)
    sup_taus_pert = calibrate_thresholds(sup_pwms_pert, width, seq_len, rng)

    # Build matched-pair interventions for: (1) rare withheld, (2) null, (3) supplied general (non-host), (4) 2 exceptions
    def _true_fn(s: np.ndarray) -> np.ndarray:
        o, _, f3 = best_site_with_flanks(s, lo_pwms, tau)
        ef = np.column_stack([
            o[:, hid] * (f3[:, hid] == fb).astype(np.float32)
            for hid, fb in zip(exc_host_ids, exc_flank_bases)
        ])
        return (o @ betas + ef @ np.full(n_exc_hosts, exc_delta, dtype=np.float32)).astype(np.float32)

    interventions: Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray, float]]] = {
        "rare": {}, "null": {}, "supplied": {}, "exception": {}
    }
    n_pairs = 100
    base_ctx, _, _, _ = _gen_split(n_pairs, 0.0)

    # Rare, null, and first 4 non-host supplied motifs
    eval_sup_ids = sup_ids[n_exc_hosts : n_exc_hosts + 4]
    for group_name, id_list in [("rare", rare_ids), ("null", null_ids), ("supplied", eval_sup_ids)]:
        for k in id_list:
            pos_s = base_ctx.copy()
            neg_s = base_ctx.copy()
            starts = rng.integers(1, seq_len - width - 1, size=n_pairs)
            for i, pos in enumerate(starts):
                inst = sample_motif_instance(probs[k], rng)
                shuf = inst.copy()
                rng.shuffle(shuf)
                pos_s[i, pos : pos + width] = inst
                neg_s[i, pos : pos + width] = shuf
            td = float(np.mean(_true_fn(pos_s) - _true_fn(neg_s)))
            interventions[group_name][k] = (pos_s, neg_s, td)

    # Exception interventions: SAME host motif planted, ONLY the 3' flank base toggled (exc_base vs non-exc_base)!
    for host_idx, (hid, fb) in enumerate(zip(exc_host_ids, exc_flank_bases)):
        pos_s = base_ctx.copy()
        neg_s = base_ctx.copy()
        starts = rng.integers(1, seq_len - width - 1, size=n_pairs)
        for i, pos in enumerate(starts):
            w_inst = np.array([rng.choice(4, p=probs[hid][:, j] / probs[hid][:, j].sum()) for j in range(width)], dtype=np.int8)
            pos_s[i, pos : pos + width] = w_inst
            neg_s[i, pos : pos + width] = w_inst
            pos_s[i, pos + width] = fb
            neg_s[i, pos + width] = (fb + 1) % 4
        td = float(np.mean(_true_fn(pos_s) - _true_fn(neg_s)))
        interventions["exception"][host_idx] = (pos_s, neg_s, td)

    # Precomputed tensors for fast bottom-up peeling
    x_tr_oh = torch.from_numpy(onehot_from_ints(seqs_tr))
    x_va_oh = torch.from_numpy(onehot_from_ints(seqs_va))
    bg_ints = rng.integers(0, 4, size=(256, seq_len), dtype=np.int8)
    bg_oh = torch.from_numpy(onehot_from_ints(bg_ints))
    kmers_tr = _encode_canonical_kmers(seqs_tr, 6)
    pres = np.zeros((n_train, 4 ** 6), dtype=np.float32)
    row_idx = np.broadcast_to(np.arange(n_train)[:, None], kmers_tr.shape)
    pres[row_idx, kmers_tr] = 1.0
    counts = pres.sum(axis=0)
    valid_mask = counts >= 12.0

    return {
        "m_total": m_total, "width": width, "seq_len": seq_len,
        "lo_pwms": lo_pwms, "tau": tau,
        "sup_ids": sup_ids, "rare_ids": rare_ids, "null_ids": null_ids,
        "exc_host_ids": exc_host_ids, "exc_flank_bases": exc_flank_bases,
        "sup_pwms_pert": sup_pwms_pert, "sup_taus_pert": sup_taus_pert,
        "seqs_tr": seqs_tr, "y_tr": y_tr, "occ_tr": occ_tr, "exc_tr": exc_tr,
        "seqs_va": seqs_va, "y_va": y_va, "occ_va": occ_va, "exc_va": exc_va,
        "seqs_te": seqs_te, "y_te": y_te, "occ_te": occ_te, "exc_te": exc_te,
        "interventions": interventions,
        "x_tr_oh": x_tr_oh, "x_va_oh": x_va_oh, "bg_oh": bg_oh,
        "pres": pres, "counts": counts, "valid_mask": valid_mask,
    }


class Mixed3WayModel:
    """Combines top-down refined PWMs + middle-ground flank-split exceptions + bottom-up peeled PWMs."""

    def __init__(
        self,
        pwms: np.ndarray,
        taus: np.ndarray,
        split_specs: List[Tuple[int, str, int]],  # (motif_idx, '5p'|'3p', base_int)
        w_ridge: np.ndarray,
    ):
        self.pwms = pwms
        self.taus = taus
        self.split_specs = split_specs
        self.w_ridge = w_ridge

    def _design(self, seqs: np.ndarray) -> np.ndarray:
        if len(self.pwms) == 0:
            return np.ones((len(seqs), 1), dtype=np.float32)
        if self.split_specs:
            occ, f5, f3 = best_site_with_flanks(seqs, self.pwms, self.taus)
            cols = [occ]
            for midx, side, b in self.split_specs:
                fl = f5[:, midx] if side == "5p" else f3[:, midx]
                cols.append((occ[:, midx] * (fl == b).astype(np.float32))[:, None])
            cols.append(np.ones((len(seqs), 1), dtype=np.float32))
            return np.hstack(cols).astype(np.float32)
        occ = compute_occupancies(seqs, self.pwms, self.taus)
        return np.hstack([occ, np.ones((len(seqs), 1), dtype=np.float32)]).astype(np.float32)

    def predict(self, seqs: np.ndarray) -> np.ndarray:
        return (self._design(seqs) @ self.w_ridge).astype(np.float32)


def fit_mixed_3way_bridge(prob: dict) -> Tuple[Mixed3WayModel, dict]:
    """
    Full 3-way mix:
      1. Top-down: initialize from perturbed supplied PWMs + joint differentiable refinement.
      2. Middle-ground split bridge: inspect active-site residuals on each top-down motif for
         5' or 3' flanking exceptions passing twin-half agreement + validation MSE drop.
      3. Bottom-up + consolidation: peel withheld rare motifs off the remaining residual using
         tail-enriched discrete proposer + twin-half gate + interleaved refinement & pruning.
    """
    seqs_tr, y_tr = prob["seqs_tr"], prob["y_tr"]
    seqs_va, y_va = prob["seqs_va"], prob["y_va"]
    x_tr_oh, x_va_oh, bg_oh = prob["x_tr_oh"], prob["x_va_oh"], prob["bg_oh"]
    pres, counts, valid_mask = prob["pres"], prob["counts"], prob["valid_mask"]
    width = prob["width"]
    n_tr = len(seqs_tr)
    half = n_tr // 2

    # --- 1. Top-down initialization & joint continuous refinement ---
    pwms_td = prob["sup_pwms_pert"].copy()
    taus_td = prob["sup_taus_pert"].copy()
    occ_tr_td = compute_occupancies(seqs_tr, pwms_td, taus_td)
    occ_va_td = compute_occupancies(seqs_va, pwms_td, taus_td)
    w_td, _ = fit_oracle_ridge(occ_tr_td, y_tr, occ_va_td, y_va)
    pwms_td, taus_td, w_td, _ = joint_refine_bank(
        pwms_td, taus_td, w_td, x_tr_oh, y_tr, x_va_oh, y_va, steps=35, lr=0.07, seed=101
    )

    # --- 2. Middle-ground split bridge (detect *ick* flanking exceptions inside top-down motifs) ---
    occ_tr_td, f5_tr, f3_tr = best_site_with_flanks(seqs_tr, pwms_td, taus_td)
    occ_va_td, f5_va, f3_va = best_site_with_flanks(seqs_va, pwms_td, taus_td)
    w_cur, best_va = fit_oracle_ridge(occ_tr_td, y_tr, occ_va_td, y_va)
    resid = y_tr - (np.hstack([occ_tr_td, np.ones((n_tr, 1), dtype=np.float32)]) @ w_cur)

    split_specs: List[Tuple[int, str, int]] = []
    exc_tr_cols: List[np.ndarray] = []
    exc_va_cols: List[np.ndarray] = []

    for midx in range(len(pwms_td)):
        active = occ_tr_td[:, midx] > 0.35
        if int(np.sum(active)) < 40:
            continue
        best_cand = None
        best_t = 0.0
        for side, fl_tr, fl_va in [("5p", f5_tr[:, midx], f5_va[:, midx]), ("3p", f3_tr[:, midx], f3_va[:, midx])]:
            for b in range(4):
                feat_tr = (occ_tr_td[:, midx] * (fl_tr == b).astype(np.float32))
                # Twin-half agreement test on active-site residual
                o1, r1 = feat_tr[:half], resid[:half]
                o2, r2 = feat_tr[half:], resid[half:]
                o1c, r1c = o1 - o1.mean(), r1 - r1.mean()
                o2c, r2c = o2 - o2.mean(), r2 - r2.mean()
                c1 = float(np.sum(o1c * r1c)) / (float(np.sqrt(np.sum(o1c * o1c) * np.sum(r1c * r1c))) + 1e-8)
                c2 = float(np.sum(o2c * r2c)) / (float(np.sqrt(np.sum(o2c * o2c) * np.sum(r2c * r2c))) + 1e-8)
                t1, t2 = c1 * np.sqrt(half), c2 * np.sqrt(n_tr - half)
                if (t1 * t2 > 0.0) and min(abs(t1), abs(t2)) >= 2.8:
                    t_min = min(abs(t1), abs(t2))
                    if t_min > best_t:
                        best_t = t_min
                        feat_va = (occ_va_td[:, midx] * (fl_va == b).astype(np.float32))
                        best_cand = (midx, side, b, feat_tr, feat_va)
        if best_cand is not None:
            mid, side, b, f_tr_c, f_va_c = best_cand
            mat_tr_try = np.column_stack([occ_tr_td] + exc_tr_cols + [f_tr_c])
            mat_va_try = np.column_stack([occ_va_td] + exc_va_cols + [f_va_c])
            w_try, va_try = fit_oracle_ridge(mat_tr_try, y_tr, mat_va_try, y_va)
            if va_try < best_va - 0.01:
                split_specs.append((mid, side, b))
                exc_tr_cols.append(f_tr_c)
                exc_va_cols.append(f_va_c)
                w_cur, best_va = w_try, va_try
                resid = y_tr - (np.hstack([mat_tr_try, np.ones((n_tr, 1), dtype=np.float32)]) @ w_cur)

    # --- 3. Bottom-up residual peeling for withheld rare motifs ---
    bu_pwms: List[np.ndarray] = []
    bu_taus: List[float] = []
    bu_tr_cols: List[np.ndarray] = []
    bu_va_cols: List[np.ndarray] = []
    used_kmers: List[int] = []

    max_bu = 14
    consec_rej = 0
    for _step in range(20):
        if len(bu_pwms) >= max_bu:
            break
        scores = score_kmers(pres, counts, valid_mask, resid, "kmer6_tail_enrich")
        for u in used_kmers:
            scores[u] = -1.0
        top_cands = np.argsort(scores)[-6:][::-1]
        accepted = 0
        for cid in top_cands:
            if accepted >= 3 or len(bu_pwms) >= max_bu or scores[cid] <= 0:
                break
            used_kmers.append(int(cid))
            pwm = polish_pwm_from_residual(_kmer_id_to_pwm(int(cid), 6, width), x_tr_oh, resid, width)
            with torch.no_grad():
                p_t = torch.from_numpy(pwm[None, :, :])
                sc_bg = scan_pwms_torch(bg_oh, p_t).numpy()[:, 0]
                p99 = float(np.percentile(sc_bg, 99.0))
                max_s = float(np.sum(pwm.max(axis=0)))
                tau_c = p99 + 0.22 * max(max_s - p99, 1.0)
                o_tr = torch.sigmoid(2.5 * (scan_pwms_torch(x_tr_oh, p_t)[:, 0] - tau_c)).numpy()
                o_va = torch.sigmoid(2.5 * (scan_pwms_torch(x_va_oh, p_t)[:, 0] - tau_c)).numpy()

            # Check correlation against ALL existing columns (top-down + bottom-up)
            existing_tr = np.column_stack([occ_tr_td] + bu_tr_cols) if bu_tr_cols else occ_tr_td
            o_c = o_tr - o_tr.mean()
            e_c = existing_tr - existing_tr.mean(axis=0, keepdims=True)
            corrs = np.abs(e_c.T @ o_c) / (np.sqrt(np.sum(e_c * e_c, axis=0) * np.sum(o_c * o_c)) + 1e-8)
            if float(np.max(corrs)) > 0.65:
                continue

            # Twin-half gate + validation MSE check
            o1, r1 = o_tr[:half], resid[:half]
            o2, r2 = o_tr[half:], resid[half:]
            o1c, r1c = o1 - o1.mean(), r1 - r1.mean()
            o2c, r2c = o2 - o2.mean(), r2 - r2.mean()
            c1 = float(np.sum(o1c * r1c)) / (float(np.sqrt(np.sum(o1c * o1c) * np.sum(r1c * r1c))) + 1e-8)
            c2 = float(np.sum(o2c * r2c)) / (float(np.sqrt(np.sum(o2c * o2c) * np.sum(r2c * r2c))) + 1e-8)
            t1, t2 = c1 * np.sqrt(half), c2 * np.sqrt(n_tr - half)
            if not ((t1 * t2 > 0.0) and min(abs(t1), abs(t2)) >= 2.2):
                continue

            mat_tr_try = np.column_stack([occ_tr_td] + bu_tr_cols + [o_tr] + exc_tr_cols)
            mat_va_try = np.column_stack([occ_va_td] + bu_va_cols + [o_va] + exc_va_cols)
            w_try, va_try = fit_oracle_ridge(mat_tr_try, y_tr, mat_va_try, y_va)
            if va_try < best_va - 2e-3:
                bu_pwms.append(pwm)
                bu_taus.append(tau_c)
                bu_tr_cols.append(o_tr)
                bu_va_cols.append(o_va)
                w_cur, best_va = w_try, va_try
                accepted += 1

        if accepted > 0:
            consec_rej = 0
            mat_tr_all = np.column_stack([occ_tr_td] + bu_tr_cols + exc_tr_cols)
            resid = y_tr - (np.hstack([mat_tr_all, np.ones((n_tr, 1), dtype=np.float32)]) @ w_cur)
        else:
            consec_rej += 1
            if consec_rej >= 2:
                break

    # Final joint continuous refinement of bottom-up PWMs while holding top-down + exceptions fixed
    if bu_pwms:
        # Target for bottom-up bank is y minus top-down+exception fixed contribution? Even cleaner: refine ALL PWMs jointly!
        all_pwms = np.concatenate([pwms_td, np.stack(bu_pwms, axis=0)], axis=0)
        all_taus = np.concatenate([taus_td, np.array(bu_taus, dtype=np.float32)], axis=0)
        # Subtract fixed exception contributions during PWM bank polish, then refit full joint ridge
        if exc_tr_cols:
            n_mot = len(all_pwms)
            w_exc = w_cur[n_mot:-1]
            y_tr_noexc = y_tr - (np.column_stack(exc_tr_cols) @ w_exc)
            y_va_noexc = y_va - (np.column_stack(exc_va_cols) @ w_exc)
            w_init = np.append(w_cur[:n_mot], w_cur[-1]).astype(np.float32)
        else:
            y_tr_noexc, y_va_noexc, w_init = y_tr, y_va, w_cur
        all_pwms, all_taus, _, _ = joint_refine_bank(
            all_pwms, all_taus, w_init, x_tr_oh, y_tr_noexc, x_va_oh, y_va_noexc,
            steps=25, lr=0.05, seed=777
        )
    else:
        all_pwms, all_taus = pwms_td, taus_td

    # Final joint ridge over (all PWMs + split exception columns)
    dummy = Mixed3WayModel(all_pwms, all_taus, split_specs, np.zeros(1, dtype=np.float32))
    d_tr = dummy._design(seqs_tr)[:, :-1]
    d_va = dummy._design(seqs_va)[:, :-1]
    w_final, _ = fit_oracle_ridge(d_tr, y_tr, d_va, y_va)
    return Mixed3WayModel(all_pwms, all_taus, split_specs, w_final), {
        "n_splits": len(split_specs),
        "n_bu_added": len(bu_pwms),
        "n_total_pwms": len(all_pwms),
    }


def eval_rung2(predict_fn, prob: dict, train_sec: float) -> dict:
    pred_te = predict_fn(prob["seqs_te"])
    y_te = prob["y_te"]
    r2 = 1.0 - float(np.sum((y_te - pred_te) ** 2)) / (float(np.sum((y_te - y_te.mean()) ** 2)) + 1e-12)

    null_deltas = [float(np.mean(predict_fn(p) - predict_fn(n))) for p, n, _ in prob["interventions"]["null"].values()]
    null_rms = float(np.sqrt(np.mean(np.square(null_deltas))))

    def _score_group(gname: str) -> Tuple[float, float]:
        rec, ratios = 0, []
        items = prob["interventions"][gname].values()
        for pos_s, neg_s, td in items:
            pd = float(np.mean(predict_fn(pos_s) - predict_fn(neg_s)))
            rat = pd / td if abs(td) > 1e-6 else 0.0
            ratios.append(float(np.clip(rat, -0.5, 1.5)))
            if 0.5 <= rat <= 1.5 and abs(pd) > max(3.0 * null_rms, 0.15):
                rec += 1
        return rec / max(len(ratios), 1), float(np.mean(ratios))

    sup_rec, sup_r = _score_group("supplied")
    exc_rec, exc_r = _score_group("exception")
    rare_rec, rare_r = _score_group("rare")
    return {
        "sup_rec": round(sup_rec, 4), "sup_r": round(sup_r, 4),
        "exc_rec": round(exc_rec, 4), "exc_r": round(exc_r, 4),
        "rare_rec": round(rare_rec, 4), "rare_r": round(rare_r, 4),
        "null_rms": round(null_rms, 4), "test_r2": round(r2, 4),
        "train_sec": round(train_sec, 2),
    }


def main() -> None:
    out_dir = "benchmarks/algo_eval_ic50/results"
    os.makedirs(out_dir, exist_ok=True)
    m_bg_list = [0, 4, 16, 40]
    seeds = [20, 21]
    methods = [
        "oracle_full_truth",
        "mixed_3way_bridge",
        "bottom_up_only",
        "top_down_refined",
        "top_down_only",
    ]
    rows = []

    print("=== EXPERIMENT 2 (RUNG 2): Full 3-Way Mix (Top-Down + Bottom-Up + Middle-Ground Bridge) ===", flush=True)
    for m_bg in m_bg_list:
        for seed in seeds:
            prob = make_rung2_problem(m_bg=m_bg, seed=seed)

            # 1. Oracle full truth
            t0 = time.perf_counter()
            x_tr_o = np.hstack([prob["occ_tr"], prob["exc_tr"]])
            x_va_o = np.hstack([prob["occ_va"], prob["exc_va"]])
            w_o, _ = fit_oracle_ridge(x_tr_o, prob["y_tr"], x_va_o, prob["y_va"])
            dt_o = time.perf_counter() - t0
            def pred_o(s, p=prob, ww=w_o):
                o, _, f3 = best_site_with_flanks(s, p["lo_pwms"], p["tau"])
                ef = np.column_stack([o[:, hid] * (f3[:, hid] == fb).astype(np.float32) for hid, fb in zip(p["exc_host_ids"], p["exc_flank_bases"])])
                return (np.hstack([o, ef, np.ones((len(s), 1), dtype=np.float32)]) @ ww).astype(np.float32)
            r_o = eval_rung2(pred_o, prob, dt_o)

            # 2. Top-down frozen only
            t0 = time.perf_counter()
            o_tr_td = compute_occupancies(prob["seqs_tr"], prob["sup_pwms_pert"], prob["sup_taus_pert"])
            o_va_td = compute_occupancies(prob["seqs_va"], prob["sup_pwms_pert"], prob["sup_taus_pert"])
            w_td, _ = fit_oracle_ridge(o_tr_td, prob["y_tr"], o_va_td, prob["y_va"])
            dt_td = time.perf_counter() - t0
            mod_td = Mixed3WayModel(prob["sup_pwms_pert"], prob["sup_taus_pert"], [], w_td)
            r_td = eval_rung2(mod_td.predict, prob, dt_td)

            # 3. Top-down refined only
            t0 = time.perf_counter()
            p_ref, t_ref, w_ref, _ = joint_refine_bank(
                prob["sup_pwms_pert"], prob["sup_taus_pert"], w_td,
                prob["x_tr_oh"], prob["y_tr"], prob["x_va_oh"], prob["y_va"],
                steps=35, lr=0.07, seed=101
            )
            dt_tdr = time.perf_counter() - t0
            mod_tdr = Mixed3WayModel(p_ref, t_ref, [], w_ref)
            r_tdr = eval_rung2(mod_tdr.predict, prob, dt_tdr)

            # 4. Bottom-up only (zero priors)
            t0 = time.perf_counter()
            mod_bu, _ = fit_interleaved_consolidated(prob, proposer="kmer6_tail_enrich", gate="twin_half", batch_size=4)
            dt_bu = time.perf_counter() - t0
            r_bu = eval_rung2(mod_bu.predict, prob, dt_bu)

            # 5. Mixed 3-way bridge
            t0 = time.perf_counter()
            mod_3w, st_3w = fit_mixed_3way_bridge(prob)
            dt_3w = time.perf_counter() - t0
            r_3w = eval_rung2(mod_3w.predict, prob, dt_3w)

            for name, res in [
                ("oracle_full_truth", r_o),
                ("mixed_3way_bridge", r_3w),
                ("bottom_up_only", r_bu),
                ("top_down_refined", r_tdr),
                ("top_down_only", r_td),
            ]:
                rows.append({"m_bg": m_bg, "seed": seed, "method": name, **res})

            print(
                f"M_bg={m_bg:2d} s={seed} | "
                f"3way: sup={r_3w['sup_rec']:.2f} exc={r_3w['exc_rec']:.2f}(r={r_3w['exc_r']:.2f}) rare={r_3w['rare_rec']:.2f}(r={r_3w['rare_r']:.2f}) R2={r_3w['test_r2']:.3f} [sp={st_3w['n_splits']},bu={st_3w['n_bu_added']}] | "
                f"BU: rare={r_bu['rare_rec']:.2f} exc={r_bu['exc_rec']:.2f} R2={r_bu['test_r2']:.3f} | "
                f"TDr: sup={r_tdr['sup_rec']:.2f} exc={r_tdr['exc_rec']:.2f} rare={r_tdr['rare_rec']:.2f} R2={r_tdr['test_r2']:.3f}",
                flush=True,
            )

    with open(os.path.join(out_dir, "rung2_3way_results.tsv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    summary = {}
    print("\n=== EXPERIMENT 2 (RUNG 2) SUMMARY ===")
    for name in methods:
        rare_rec_c, rare_r_c, by_m = [], [], {}
        for m_bg in m_bg_list:
            sub = [r for r in rows if r["method"] == name and r["m_bg"] == m_bg]
            agg = {k: round(float(np.mean([r[k] for r in sub])), 4) for k in ["sup_rec", "exc_rec", "exc_r", "rare_rec", "rare_r", "null_rms", "test_r2", "train_sec"]}
            rare_rec_c.append(agg["rare_rec"])
            rare_r_c.append(agg["rare_r"])
            by_m[str(m_bg)] = agg
        m50_rec = compute_m50(m_bg_list, rare_rec_c, 0.50)
        m50_r = compute_m50(m_bg_list, rare_r_c, 0.50)
        mean_exc = float(np.mean([by_m[str(m)]["exc_rec"] for m in m_bg_list]))
        mean_sup = float(np.mean([by_m[str(m)]["sup_rec"] for m in m_bg_list]))
        mean_r2 = float(np.mean([by_m[str(m)]["test_r2"] for m in m_bg_list]))
        summary[name] = {
            "M50_rare_rec": m50_rec, "M50_rare_r": m50_r,
            "mean_sup_rec": round(mean_sup, 3), "mean_exc_rec": round(mean_exc, 3),
            "mean_test_r2": round(mean_r2, 3), "by_m_bg": by_m,
        }
        print(
            f"{name:18s} | M50_rare={m50_rec:>5s} (r:{m50_r:>5s}) | "
            f"sup={mean_sup:.2f} | exc={mean_exc:.2f} | mean_R2={mean_r2:.3f}"
        )

    with open(os.path.join(out_dir, "rung2_3way_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
