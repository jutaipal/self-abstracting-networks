#!/usr/bin/env python3
"""
Mini-Wolfram Factored Algorithm Enumerator + Fast-Rejection Funnel on Rung 1 (M50).

Enumerates a 5-slot DSL of 72 distinct learning/search algorithms:
  proposer      in {kmer6_corr, kmer6_ttest, kmer6_tail_enrich}
  residual_mode in {one_pass, greedy_peel, batch_peel}
  refinement    in {none_raw, pwm_polish_1}
  gate          in {val_mse, twin_half}
  calibrator    in {ridge_varpro, floor_ridge}

Stage 1 (Fast Micro-Screen):
  Runs all 72 algorithms on a single diagnostic problem (M_bg=16, seed=0) in ~1s each,
  rapidly killing do-nothing or noisy algorithms.

Stage 2 (Held-out M50 Ladder Verification):
  Promotes top survivors + known reference baselines + Oracle to fresh held-out seeds
  (seeds 10, 11) across M_bg in {0, 4, 16, 48} to measure true M50 and scaling slope.

Usage:
  /home/antigravity/.venv/bin/python benchmarks/algo_eval_ic50/enumerate_algos.py
"""

from __future__ import annotations

import csv
import itertools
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
    evaluate_predictor,
    paired_summary,
    fit_oracle_ridge,
    generate_dataset,
    generate_interventions,
    onehot_from_ints,
    pwm_to_logodds,
    sample_distinct_pwms,
    scan_pwms_torch,
    set_seed,
    _encode_canonical_kmers,
    _kmer_id_to_pwm,
)


@dataclass(frozen=True)
class AlgoSpec:
    proposer: str       # kmer6_corr | kmer6_ttest | kmer6_tail_enrich
    residual_mode: str  # one_pass | greedy_peel | batch_peel
    refinement: str     # none_raw | pwm_polish_1
    gate: str           # val_mse | twin_half
    calibrator: str     # ridge_varpro | floor_ridge

    @property
    def name(self) -> str:
        return f"{self.proposer}|{self.residual_mode}|{self.refinement}|{self.gate}|{self.calibrator}"


class DSLModel:
    def __init__(
        self,
        pwms: np.ndarray,
        taus: np.ndarray,
        w_ridge: np.ndarray,
        floor_thresh: float = 0.0,
        beta_temp: float = 2.5,
    ):
        self.pwms = pwms
        self.taus = taus
        self.w_ridge = w_ridge
        self.floor_thresh = floor_thresh
        self.beta_temp = beta_temp

    def predict(self, seqs: np.ndarray) -> np.ndarray:
        if len(self.pwms) == 0:
            return np.full(len(seqs), self.w_ridge[-1], dtype=np.float32)
        occ = compute_occupancies(seqs, self.pwms, self.taus, beta_temp=self.beta_temp)
        if self.floor_thresh > 0.0:
            occ = np.where(occ >= self.floor_thresh, occ, 0.0).astype(np.float32)
        x = np.hstack([occ, np.ones((len(occ), 1), dtype=np.float32)])
        return (x @ self.w_ridge).astype(np.float32)


def polish_pwm_from_residual(
    cand_pwm: np.ndarray,
    x_tr_oh: torch.Tensor,
    resid: np.ndarray,
    width: int,
) -> np.ndarray:
    """1-step weighted PWM polish over top-scoring aligned W-bp windows."""
    p_t = torch.from_numpy(cand_pwm[None, :, :])
    rc_t = torch.flip(p_t[:, [3, 2, 1, 0], :], dims=[-1])
    with torch.no_grad():
        fwd = F.conv1d(x_tr_oh, p_t)[:, 0, :]  # [N, L-W+1]
        rev = F.conv1d(x_tr_oh, rc_t)[:, 0, :]
        fwd_max, fwd_pos = fwd.max(dim=-1)
        rev_max, rev_pos = rev.max(dim=-1)
        use_rev = rev_max > fwd_max
        best_sc = torch.where(use_rev, rev_max, fwd_max).numpy()
        best_pos = torch.where(use_rev, rev_pos, fwd_pos).numpy()
        use_rev_np = use_rev.numpy()

    # Take top 5% highest-scoring sequences weighted by |resid|
    thresh = np.percentile(best_sc, 94.0)
    idx = np.flatnonzero(best_sc >= thresh)
    if len(idx) < 10:
        return cand_pwm
    # Use sign of correlation between indicator and resid so we weight aligned-sign residuals
    sgn = 1.0 if float(np.mean(resid[idx])) >= float(np.mean(resid)) else -1.0
    weights = np.clip(sgn * (resid[idx] - resid.mean()), 0.0, None) + 0.1
    counts = np.full((4, width), 0.5, dtype=np.float64)
    x_np = x_tr_oh.numpy()
    for i_seq, w_i in zip(idx, weights):
        pos = int(best_pos[i_seq])
        patch = x_np[i_seq, :, pos : pos + width]
        if use_rev_np[i_seq]:
            patch = patch[RC_IDX, ::-1]
        counts += float(w_i) * patch
    probs = (counts / counts.sum(axis=0, keepdims=True)).astype(np.float32)
    return pwm_to_logodds(probs)


def score_kmers(
    pres: np.ndarray,
    counts: np.ndarray,
    valid_mask: np.ndarray,
    resid: np.ndarray,
    proposer: str,
) -> np.ndarray:
    n_tr = pres.shape[0]
    r_c = resid - resid.mean()
    if proposer == "kmer6_corr":
        dots = pres.T @ r_c
        scores = np.abs(dots) / max(n_tr, 1)
    elif proposer == "kmer6_ttest":
        dots = pres.T @ r_c
        denom = np.sqrt(np.maximum(counts * (1.0 - counts / n_tr), 1.0))
        scores = np.abs(dots) / denom
    elif proposer == "kmer6_tail_enrich":
        # Focus on extreme residual tails (|r_c| > 1.25 * std) to resist moderate masking noise
        sd = float(np.std(r_c)) + 1e-6
        tail_r = np.where(np.abs(r_c) >= 1.25 * sd, np.sign(r_c), 0.0).astype(np.float32)
        tail_r = tail_r - tail_r.mean()
        dots = pres.T @ tail_r
        denom = np.sqrt(np.maximum(counts * (1.0 - counts / n_tr), 1.0))
        scores = np.abs(dots) / denom
    else:
        raise ValueError(proposer)
    scores[~valid_mask] = -1.0
    return scores


def fit_dsl_algo(
    spec: AlgoSpec,
    seqs_tr: np.ndarray,
    y_tr: np.ndarray,
    seqs_va: np.ndarray,
    y_va: np.ndarray,
    x_tr_oh: torch.Tensor,
    x_va_oh: torch.Tensor,
    bg_oh: torch.Tensor,
    pres: np.ndarray,
    counts: np.ndarray,
    valid_mask: np.ndarray,
    width: int,
    max_features: int,
    kmer_k: int = 6,
) -> DSLModel:
    n_tr = len(seqs_tr)
    half = n_tr // 2
    floor_thresh = 0.15 if spec.calibrator == "floor_ridge" else 0.0

    def _apply_floor(o: np.ndarray) -> np.ndarray:
        if floor_thresh > 0.0:
            return np.where(o >= floor_thresh, o, 0.0).astype(np.float32)
        return o

    def _build_cand(cand_id: int, resid: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        pwm = _kmer_id_to_pwm(cand_id, kmer_k, width)
        if spec.refinement == "pwm_polish_1":
            pwm = polish_pwm_from_residual(pwm, x_tr_oh, resid, width)
        with torch.no_grad():
            p_t = torch.from_numpy(pwm[None, :, :])
            sc_bg = scan_pwms_torch(bg_oh, p_t).numpy()[:, 0]
            p99 = float(np.percentile(sc_bg, 99.0))
            max_s = float(np.sum(pwm.max(axis=0)))
            tau = p99 + 0.22 * max(max_s - p99, 1.0)
            occ_tr_c = torch.sigmoid(2.5 * (scan_pwms_torch(x_tr_oh, p_t)[:, 0] - tau)).numpy()
            occ_va_c = torch.sigmoid(2.5 * (scan_pwms_torch(x_va_oh, p_t)[:, 0] - tau)).numpy()
        return pwm, tau, _apply_floor(occ_tr_c), _apply_floor(occ_va_c)

    def _passes_twin_gate(occ_tr_c: np.ndarray, resid: np.ndarray) -> bool:
        # Disjoint half-split t-stat sign & magnitude agreement
        o1, r1 = occ_tr_c[:half], resid[:half]
        o2, r2 = occ_tr_c[half:], resid[half:]
        o1c, r1c = o1 - o1.mean(), r1 - r1.mean()
        o2c, r2c = o2 - o2.mean(), r2 - r2.mean()
        d1 = float(np.sqrt(np.sum(o1c * o1c) * np.sum(r1c * r1c))) + 1e-8
        d2 = float(np.sqrt(np.sum(o2c * o2c) * np.sum(r2c * r2c))) + 1e-8
        c1 = float(np.sum(o1c * r1c)) / d1
        c2 = float(np.sum(o2c * r2c)) / d2
        t1 = c1 * np.sqrt(half)
        t2 = c2 * np.sqrt(n_tr - half)
        return (t1 * t2 > 0.0) and (min(abs(t1), abs(t2)) >= 2.2)

    selected_kmers: List[int] = []
    selected_pwms: List[np.ndarray] = []
    selected_taus: List[float] = []
    occ_tr_cols: List[np.ndarray] = []
    occ_va_cols: List[np.ndarray] = []

    best_va_mse = float(np.mean((y_va - y_tr.mean()) ** 2))
    best_w = np.array([y_tr.mean()], dtype=np.float32)
    resid = (y_tr - y_tr.mean()).astype(np.float32)

    if spec.residual_mode == "one_pass":
        scores = score_kmers(pres, counts, valid_mask, resid, spec.proposer)
        top_ids = np.argsort(scores)[-max_features:][::-1]
        for cid in top_ids:
            if scores[cid] <= 0:
                break
            pwm, tau, o_tr, o_va = _build_cand(int(cid), resid)
            if spec.gate == "twin_half":
                if not _passes_twin_gate(o_tr, resid):
                    continue
                selected_pwms.append(pwm)
                selected_taus.append(tau)
                occ_tr_cols.append(o_tr)
                occ_va_cols.append(o_va)
            else:
                cand_tr = np.column_stack(occ_tr_cols + [o_tr]) if occ_tr_cols else o_tr[:, None]
                cand_va = np.column_stack(occ_va_cols + [o_va]) if occ_va_cols else o_va[:, None]
                w_new, va_new = fit_oracle_ridge(cand_tr, y_tr, cand_va, y_va)
                if va_new < best_va_mse - 1e-3:
                    selected_pwms.append(pwm)
                    selected_taus.append(tau)
                    occ_tr_cols.append(o_tr)
                    occ_va_cols.append(o_va)
                    best_va_mse = va_new
                    best_w = w_new
        if occ_tr_cols:
            best_w, _ = fit_oracle_ridge(
                np.column_stack(occ_tr_cols), y_tr, np.column_stack(occ_va_cols), y_va
            )
    else:
        batch_size = 4 if spec.residual_mode == "batch_peel" else 1
        consec_rejects = 0
        steps = 0
        while len(selected_pwms) < max_features and steps < max_features + 12:
            steps += 1
            scores = score_kmers(pres, counts, valid_mask, resid, spec.proposer)
            for used in selected_kmers:
                scores[used] = -1.0
            n_try = max(batch_size * 2, 3)
            top_cands = np.argsort(scores)[-n_try:][::-1]

            accepted_in_round = 0
            for cid in top_cands:
                if accepted_in_round >= batch_size or len(selected_pwms) >= max_features:
                    break
                if scores[cid] <= 0:
                    continue
                selected_kmers.append(int(cid))
                pwm, tau, o_tr, o_va = _build_cand(int(cid), resid)

                # Skip near-duplicate occupancy column (corr > 0.75 with an already accepted col)
                if occ_tr_cols:
                    prev_mat = np.column_stack(occ_tr_cols)
                    o_c = o_tr - o_tr.mean()
                    p_c = prev_mat - prev_mat.mean(axis=0, keepdims=True)
                    corrs = np.abs(p_c.T @ o_c) / (
                        np.sqrt(np.sum(p_c * p_c, axis=0) * np.sum(o_c * o_c)) + 1e-8
                    )
                    if float(np.max(corrs)) > 0.75:
                        continue

                if spec.gate == "twin_half":
                    if _passes_twin_gate(o_tr, resid):
                        selected_pwms.append(pwm)
                        selected_taus.append(tau)
                        occ_tr_cols.append(o_tr)
                        occ_va_cols.append(o_va)
                        accepted_in_round += 1
                else:
                    cand_tr = np.column_stack(occ_tr_cols + [o_tr]) if occ_tr_cols else o_tr[:, None]
                    cand_va = np.column_stack(occ_va_cols + [o_va]) if occ_va_cols else o_va[:, None]
                    w_new, va_new = fit_oracle_ridge(cand_tr, y_tr, cand_va, y_va)
                    if va_new < best_va_mse - 1e-3:
                        selected_pwms.append(pwm)
                        selected_taus.append(tau)
                        occ_tr_cols.append(o_tr)
                        occ_va_cols.append(o_va)
                        best_va_mse = va_new
                        best_w = w_new
                        accepted_in_round += 1

            if accepted_in_round > 0:
                consec_rejects = 0
                mat_tr = np.column_stack(occ_tr_cols)
                mat_va = np.column_stack(occ_va_cols)
                best_w, best_va_mse = fit_oracle_ridge(mat_tr, y_tr, mat_va, y_va)
                x_full = np.hstack([mat_tr, np.ones((n_tr, 1), dtype=np.float32)])
                resid = y_tr - (x_full @ best_w)
            else:
                consec_rejects += 1
                if consec_rejects >= 3:
                    break

    pwms_arr = np.stack(selected_pwms, axis=0) if selected_pwms else np.zeros((0, 4, width), dtype=np.float32)
    taus_arr = np.array(selected_taus, dtype=np.float32)
    return DSLModel(pwms_arr, taus_arr, best_w, floor_thresh=floor_thresh)


def make_problem(m_bg: int, seed: int, n_train: int = 2400, n_val: int = 500, n_test: int = 500):
    run_seed = 1000 + m_bg * 10 + seed
    set_seed(run_seed)
    rng = np.random.default_rng(run_seed)
    n_rare, n_null, seq_len, width = 6, 4, 80, 7
    m_total = n_rare + n_null + m_bg
    probs, lo_pwms = sample_distinct_pwms(m_total, width, rng)
    tau = calibrate_thresholds(lo_pwms, width, seq_len, rng)

    plant_probs = np.empty(m_total, dtype=np.float32)
    betas = np.empty(m_total, dtype=np.float32)
    for k in range(n_rare):
        plant_probs[k] = 0.08
        betas[k] = 2.0 if (k % 2 == 0) else -2.0
    for k in range(n_rare, n_rare + n_null):
        plant_probs[k] = 0.10
        betas[k] = 0.0
    for idx, k in enumerate(range(n_rare + n_null, m_total)):
        plant_probs[k] = 0.25
        betas[k] = 2.5 if (idx % 2 == 0) else -2.5

    seqs_tr, y_tr, occ_tr = generate_dataset(n_train, seq_len, probs, lo_pwms, tau, plant_probs, betas, 0.5, rng)
    seqs_va, y_va, occ_va = generate_dataset(n_val, seq_len, probs, lo_pwms, tau, plant_probs, betas, 0.5, rng)
    seqs_te, y_te, _ = generate_dataset(n_test, seq_len, probs, lo_pwms, tau, plant_probs, betas, 0.5, rng)
    rare_ids = list(range(n_rare))
    null_ids = list(range(n_rare, n_rare + n_null))
    interventions = generate_interventions(
        100, seq_len, probs, lo_pwms, tau, plant_probs, betas, rare_ids + null_ids, rng
    )
    # Precompute shared tensors & k-mer presence matrix once per problem (huge speedup!)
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
        "m_total": m_total,
        "width": width,
        "probs": probs,
        "lo_pwms": lo_pwms,
        "tau": tau,
        "seqs_tr": seqs_tr,
        "y_tr": y_tr,
        "occ_tr": occ_tr,
        "seqs_va": seqs_va,
        "y_va": y_va,
        "occ_va": occ_va,
        "seqs_te": seqs_te,
        "y_te": y_te,
        "rare_ids": rare_ids,
        "null_ids": null_ids,
        "interventions": interventions,
        "x_tr_oh": x_tr_oh,
        "x_va_oh": x_va_oh,
        "bg_oh": bg_oh,
        "pres": pres,
        "counts": counts,
        "valid_mask": valid_mask,
    }


def main() -> None:
    out_dir = "benchmarks/algo_eval_ic50/results/paired_v2"
    os.makedirs(out_dir, exist_ok=True)

    all_specs = [
        AlgoSpec(*tup)
        for tup in itertools.product(
            ["kmer6_corr", "kmer6_ttest", "kmer6_tail_enrich"],
            ["one_pass", "greedy_peel", "batch_peel"],
            ["none_raw", "pwm_polish_1"],
            ["val_mse", "twin_half"],
            ["ridge_varpro", "floor_ridge"],
        )
    ]
    print(f"=== STAGE 1: Fast Micro-Screen of {len(all_specs)} DSL Algorithms at M_bg=16 (seed=0) ===", flush=True)
    prob16 = make_problem(m_bg=16, seed=0)

    # Oracle on Stage 1
    w_ora, _ = fit_oracle_ridge(prob16["occ_tr"], prob16["y_tr"], prob16["occ_va"], prob16["y_va"])
    def pred_ora16(s):
        o = compute_occupancies(s, prob16["lo_pwms"], prob16["tau"])
        return (np.hstack([o, np.ones((len(o), 1), dtype=np.float32)]) @ w_ora).astype(np.float32)
    m_ora16 = evaluate_predictor(
        pred_ora16, prob16["interventions"], prob16["rare_ids"], prob16["null_ids"],
        prob16["seqs_te"], prob16["y_te"], 0.0
    )
    print(f"Oracle @ M_bg=16: rec={m_ora16.rare_rec_frac:.2f} ratio={m_ora16.rare_mean_ratio:.2f} r2={m_ora16.test_r2:.3f}", flush=True)

    screen_rows = []
    t_s1 = time.perf_counter()
    for idx, spec in enumerate(all_specs):
        t0 = time.perf_counter()
        model = fit_dsl_algo(
            spec,
            prob16["seqs_tr"], prob16["y_tr"], prob16["seqs_va"], prob16["y_va"],
            prob16["x_tr_oh"], prob16["x_va_oh"], prob16["bg_oh"],
            prob16["pres"], prob16["counts"], prob16["valid_mask"],
            prob16["width"], max_features=prob16["m_total"] + 12,
        )
        dt = time.perf_counter() - t0
        met = evaluate_predictor(
            model.predict, prob16["interventions"], prob16["rare_ids"], prob16["null_ids"],
            prob16["seqs_te"], prob16["y_te"], dt
        )
        screen_rows.append({
            "spec": spec,
            "name": spec.name,
            "n_feat": len(model.pwms),
            **met.paired_fields(),
            "rare_rec_frac": met.rare_rec_frac,
            "rare_mean_ratio": round(met.rare_mean_ratio, 4),
            "null_rms": round(met.null_rms, 4),
            "test_r2": round(met.test_r2, 4),
            "train_sec": round(dt, 3),
        })
        if (idx + 1) % 18 == 0:
            print(f"  screened {idx + 1}/{len(all_specs)} ({time.perf_counter() - t_s1:.1f}s elapsed)", flush=True)

    # Sort by (rare_rec_frac, rare_mean_ratio, test_r2, -null_error_rms)
    screen_rows.sort(
        key=lambda r: (r["rare_rec_frac"], r["rare_mean_ratio"], r["test_r2"], -r["null_error_rms"]),
        reverse=True,
    )
    n_killed = sum(1 for r in screen_rows if r["rare_rec_frac"] < 0.50 or r["null_error_rms"] > 0.10)
    print(f"Stage 1 finished in {time.perf_counter() - t_s1:.1f}s. Killed {n_killed}/{len(all_specs)} weak/noisy algos.", flush=True)
    print("\nTop 10 Stage-1 Survivors:")
    for r in screen_rows[:10]:
        print(
            f"  rec={r['rare_rec_frac']:.2f} r={r['rare_mean_ratio']:.2f} R2={r['test_r2']:.3f} "
            f"null_error={r['null_error_rms']:.3f} k={r['n_feat']:2d} t={r['train_sec']:.2f}s | {r['name']}"
        )
    print("\nBottom 5 Stage-1 (do-nothing / failed):")
    for r in screen_rows[-5:]:
        print(
            f"  rec={r['rare_rec_frac']:.2f} r={r['rare_mean_ratio']:.2f} R2={r['test_r2']:.3f} "
            f"null_error={r['null_error_rms']:.3f} k={r['n_feat']:2d} t={r['train_sec']:.2f}s | {r['name']}"
        )

    # Save Stage 1 screen TSV
    with open(os.path.join(out_dir, "dsl_stage1_screen.tsv"), "w", newline="") as f:
        cols = ["name", "n_feat", "rare_rec_frac", "legacy_rare_rec_frac", "null_error_rms", "relative_errors", "rare_mean_ratio", "null_rms", "test_r2", "train_sec"]
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t")
        w.writeheader()
        for r in screen_rows:
            w.writerow({c: r[c] for c in cols})

    # Stage 2: Promote Top 4 survivors + 2 known reference baselines to FRESH held-out seeds (10, 11)
    ref_one_pass = AlgoSpec("kmer6_corr", "one_pass", "none_raw", "val_mse", "ridge_varpro")
    ref_discrete_peel = AlgoSpec("kmer6_ttest", "greedy_peel", "none_raw", "val_mse", "ridge_varpro")
    promoted: List[AlgoSpec] = []
    for r in screen_rows[:4]:
        if r["spec"] not in promoted:
            promoted.append(r["spec"])
    for ref in (ref_discrete_peel, ref_one_pass):
        if ref not in promoted:
            promoted.append(ref)

    m_bg_list = [0, 4, 16, 48]
    heldout_seeds = [10, 11]
    print(f"\n=== STAGE 2: Held-out M50 Ladder ({m_bg_list}, fresh seeds {heldout_seeds}) for {len(promoted)} algorithms + Oracle ===", flush=True)

    s2_rows = []
    for m_bg in m_bg_list:
        for seed in heldout_seeds:
            prob = make_problem(m_bg=m_bg, seed=seed)
            # Oracle
            t0 = time.perf_counter()
            w_o, _ = fit_oracle_ridge(prob["occ_tr"], prob["y_tr"], prob["occ_va"], prob["y_va"])
            dt_o = time.perf_counter() - t0
            def pred_o(s, lo=prob["lo_pwms"], ta=prob["tau"], ww=w_o):
                o = compute_occupancies(s, lo, ta)
                return (np.hstack([o, np.ones((len(o), 1), dtype=np.float32)]) @ ww).astype(np.float32)
            mo = evaluate_predictor(
                pred_o, prob["interventions"], prob["rare_ids"], prob["null_ids"],
                prob["seqs_te"], prob["y_te"], dt_o
            )
            s2_rows.append({
                "m_bg": m_bg, "seed": seed, "method": "oracle_true_pwms",
                **mo.paired_fields(),
                "rare_rec_frac": mo.rare_rec_frac, "rare_mean_ratio": round(mo.rare_mean_ratio, 4),
                "null_rms": round(mo.null_rms, 4), "test_r2": round(mo.test_r2, 4), "train_sec": round(dt_o, 3),
            })

            for spec in promoted:
                t0 = time.perf_counter()
                mod = fit_dsl_algo(
                    spec,
                    prob["seqs_tr"], prob["y_tr"], prob["seqs_va"], prob["y_va"],
                    prob["x_tr_oh"], prob["x_va_oh"], prob["bg_oh"],
                    prob["pres"], prob["counts"], prob["valid_mask"],
                    prob["width"], max_features=prob["m_total"] + 12,
                )
                dt = time.perf_counter() - t0
                met = evaluate_predictor(
                    mod.predict, prob["interventions"], prob["rare_ids"], prob["null_ids"],
                    prob["seqs_te"], prob["y_te"], dt
                )
                s2_rows.append({
                    "m_bg": m_bg, "seed": seed, "method": spec.name,
                    **met.paired_fields(),
                    "rare_rec_frac": met.rare_rec_frac, "rare_mean_ratio": round(met.rare_mean_ratio, 4),
                    "null_rms": round(met.null_rms, 4), "test_r2": round(met.test_r2, 4), "train_sec": round(dt, 3),
                })

    with open(os.path.join(out_dir, "dsl_stage2_m50.tsv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(s2_rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(s2_rows)

    all_methods = ["oracle_true_pwms"] + [sp.name for sp in promoted]
    s2_summary = {}
    print("\n=== STAGE 2 HELD-OUT M50 SUMMARY ===")
    for name in all_methods:
        rec_c, rat_c, by_m = [], [], {}
        for m_bg in m_bg_list:
            sub = [r for r in s2_rows if r["method"] == name and r["m_bg"] == m_bg]
            rm = float(np.mean([r["rare_rec_frac"] for r in sub]))
            ratm = float(np.mean([r["rare_mean_ratio"] for r in sub]))
            nrms = float(np.mean([r["null_rms"] for r in sub]))
            r2m = float(np.mean([r["test_r2"] for r in sub]))
            sm = float(np.mean([r["train_sec"] for r in sub]))
            rec_c.append(rm)
            rat_c.append(ratm)
            by_m[str(m_bg)] = {
                **paired_summary(sub),
                "rare_rec_frac": round(rm, 4), "rare_mean_ratio": round(ratm, 4),
                "null_rms": round(nrms, 4), "test_r2": round(r2m, 4), "train_sec": round(sm, 2),
            }
        m50_rec = compute_m50(m_bg_list, rec_c, 0.50)
        m50_rat = compute_m50(m_bg_list, rat_c, 0.50)
        s2_summary[name] = {
            "metric": "paired_v2", "M50_rec": m50_rec, "M50_ratio": m50_rat,
            "legacy_M50_rec": compute_m50(m_bg_list, [by_m[str(m)]["legacy_rare_rec_frac"] for m in m_bg_list]),
            "by_m_bg": by_m,
        }
        cstr = "  ".join(f"M{m}:{by_m[str(m)]['rare_rec_frac']:.2f}(r={by_m[str(m)]['rare_mean_ratio']:.2f})" for m in m_bg_list)
        print(f"M50_rec={m50_rec:>5s} | M50_r={m50_rat:>5s} | {cstr} | {name}")

    with open(os.path.join(out_dir, "dsl_stage2_summary.json"), "w") as f:
        json.dump(s2_summary, f, indent=2)


if __name__ == "__main__":
    main()
