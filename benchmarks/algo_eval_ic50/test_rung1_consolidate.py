#!/usr/bin/env python3
"""
Experiment 1: Middle-Ground Bank Consolidation (Merge + Prune) on Rung 1 M50 Ladder.

Tests whether adding a middle-ground graph consolidation step (merging correlated/shifted
duplicate filters and pruning near-zero/unsupported filters after each joint refinement round)
pushes `interleaved_peel_joint_refine` (M50_ratio=31.3) further toward the Oracle (>48) on
the exact same held-out Stage 2 seeds (10, 11) across M_bg in {0, 4, 16, 48}.

Usage:
  /home/antigravity/.venv/bin/python benchmarks/algo_eval_ic50/test_rung1_consolidate.py
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_ic50 import (
    compute_m50,
    compute_occupancies,
    evaluate_predictor,
    paired_summary,
    fit_oracle_ridge,
    scan_pwms_torch,
    _kmer_id_to_pwm,
)
from enumerate_algos import (
    DSLModel,
    make_problem,
    polish_pwm_from_residual,
    score_kmers,
)
from test_joint_refine import (
    fit_interleaved_peel_refine,
    joint_refine_bank,
)


def consolidate_bank(
    pwms: np.ndarray,
    taus: np.ndarray,
    w_ridge: np.ndarray,
    mat_tr: np.ndarray,
    y_tr: np.ndarray,
    mat_va: np.ndarray,
    y_va: np.ndarray,
    merge_corr: float = 0.65,
    prune_contrib: float = 0.12,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int, int]:
    """
    Middle-ground consolidation over the live PWM bank:
      1. Merge duplicate/shifted filters with |corr(o_i, o_j)| > merge_corr (keep higher-|w|).
      2. Prune dead/spurious filters with |w_i| * std(o_i) < prune_contrib whose removal
         does not worsen validation MSE by more than 1e-3.
      3. Refit joint ridge weights on the consolidated bank.
    """
    k = len(pwms)
    if k <= 1:
        va_mse = float(np.mean((y_va - (mat_va @ w_ridge[:-1] + w_ridge[-1])) ** 2)) if k == 1 else float(np.mean((y_va - w_ridge[-1]) ** 2))
        return pwms, taus, w_ridge, mat_tr, mat_va, va_mse, 0, 0

    weights = w_ridge[:-1]
    keep = np.ones(k, dtype=bool)
    n_merged = 0
    n_pruned = 0

    # 1. Merge highly correlated pairs (greedy by descending |weight| so stronger filter survives)
    order = np.argsort(-np.abs(weights))
    # Precompute normalized centered occupancy columns
    c_tr = mat_tr - mat_tr.mean(axis=0, keepdims=True)
    norms = np.sqrt(np.sum(c_tr * c_tr, axis=0)) + 1e-8
    for idx_pos in range(k):
        i = order[idx_pos]
        if not keep[i]:
            continue
        for j_pos in range(idx_pos + 1, k):
            j = order[j_pos]
            if not keep[j]:
                continue
            corr = abs(float(np.dot(c_tr[:, i], c_tr[:, j]) / (norms[i] * norms[j])))
            if corr > merge_corr:
                keep[j] = False
                n_merged += 1

    # 2. Prune low-contribution filters if removing them does not hurt validation MSE
    kept_idx = np.flatnonzero(keep)
    if len(kept_idx) > 1:
        w_cur, base_va = fit_oracle_ridge(mat_tr[:, kept_idx], y_tr, mat_va[:, kept_idx], y_va)
        stds = mat_tr[:, kept_idx].std(axis=0)
        contribs = np.abs(w_cur[:-1]) * stds
        weak_order = np.argsort(contribs)
        final_keep = list(kept_idx)
        for pos in weak_order:
            if contribs[pos] >= prune_contrib or len(final_keep) <= 1:
                break
            cand_id = kept_idx[pos]
            trial = [idx for idx in final_keep if idx != cand_id]
            _, trial_va = fit_oracle_ridge(mat_tr[:, trial], y_tr, mat_va[:, trial], y_va)
            if trial_va <= base_va + 1e-3:
                final_keep = trial
                base_va = trial_va
                n_pruned += 1
        kept_idx = np.array(final_keep, dtype=np.int64)

    pwms_out = pwms[kept_idx]
    taus_out = taus[kept_idx]
    mat_tr_out = mat_tr[:, kept_idx]
    mat_va_out = mat_va[:, kept_idx]
    w_out, va_out = fit_oracle_ridge(mat_tr_out, y_tr, mat_va_out, y_va)
    return pwms_out, taus_out, w_out, mat_tr_out, mat_va_out, va_out, n_merged, n_pruned


def fit_interleaved_consolidated(
    prob: dict,
    proposer: str = "kmer6_tail_enrich",
    gate: str = "twin_half",
    refine_every: int = 8,
    refine_steps: int = 24,
    batch_size: int = 4,
    kmer_k: int = 6,
) -> Tuple[DSLModel, dict]:
    """
    Three-operator closed loop:
      1. Bottom-up discrete residual proposer + twin-half fast rejection
      2. Joint continuous differentiable bank refinement (AdamW on PWMs + taus + weights)
      3. Middle-ground bank consolidation (merge shifted duplicates + prune weak filters)
         which frees capacity and sharpens residuals for rare-motif peeling.
    """
    seqs_tr, y_tr = prob["seqs_tr"], prob["y_tr"]
    seqs_va, y_va = prob["seqs_va"], prob["y_va"]
    x_tr_oh, x_va_oh, bg_oh = prob["x_tr_oh"], prob["x_va_oh"], prob["bg_oh"]
    pres, counts, valid_mask = prob["pres"], prob["counts"], prob["valid_mask"]
    width = prob["width"]
    max_features = prob["m_total"] + 16

    n_tr = len(seqs_tr)
    half = n_tr // 2

    def _build_cand(cand_id: int, resid: np.ndarray):
        pwm = _kmer_id_to_pwm(cand_id, kmer_k, width)
        pwm = polish_pwm_from_residual(pwm, x_tr_oh, resid, width)
        with torch.no_grad():
            p_t = torch.from_numpy(pwm[None, :, :])
            sc_bg = scan_pwms_torch(bg_oh, p_t).numpy()[:, 0]
            p99 = float(np.percentile(sc_bg, 99.0))
            max_s = float(np.sum(pwm.max(axis=0)))
            tau = p99 + 0.22 * max(max_s - p99, 1.0)
            occ_tr_c = torch.sigmoid(2.5 * (scan_pwms_torch(x_tr_oh, p_t)[:, 0] - tau)).numpy()
            occ_va_c = torch.sigmoid(2.5 * (scan_pwms_torch(x_va_oh, p_t)[:, 0] - tau)).numpy()
        return pwm, tau, occ_tr_c, occ_va_c

    def _passes_twin(o: np.ndarray, r: np.ndarray) -> bool:
        o1, r1 = o[:half], r[:half]
        o2, r2 = o[half:], r[half:]
        o1c, r1c = o1 - o1.mean(), r1 - r1.mean()
        o2c, r2c = o2 - o2.mean(), r2 - r2.mean()
        c1 = float(np.sum(o1c * r1c)) / (float(np.sqrt(np.sum(o1c * o1c) * np.sum(r1c * r1c))) + 1e-8)
        c2 = float(np.sum(o2c * r2c)) / (float(np.sqrt(np.sum(o2c * o2c) * np.sum(r2c * r2c))) + 1e-8)
        t1, t2 = c1 * np.sqrt(half), c2 * np.sqrt(n_tr - half)
        return (t1 * t2 > 0.0) and (min(abs(t1), abs(t2)) >= 2.2)

    selected_kmers: List[int] = []
    selected_pwms: List[np.ndarray] = []
    selected_taus: List[float] = []
    occ_tr_cols: List[np.ndarray] = []
    occ_va_cols: List[np.ndarray] = []

    best_va_mse = float(np.mean((y_va - y_tr.mean()) ** 2))
    best_w = np.array([y_tr.mean()], dtype=np.float32)
    resid = (y_tr - y_tr.mean()).astype(np.float32)

    since_refine = 0
    total_merged = 0
    total_pruned = 0
    consec_rejects = 0
    refine_cycles = 0
    steps = 0

    def _refine_and_consolidate(seed_offset: int) -> None:
        nonlocal selected_pwms, selected_taus, occ_tr_cols, occ_va_cols, best_w, best_va_mse
        nonlocal resid, since_refine, total_merged, total_pruned, selected_kmers, refine_cycles
        pwms_arr = np.stack(selected_pwms, axis=0)
        taus_arr = np.array(selected_taus, dtype=np.float32)
        pwms_ref, taus_ref, w_ref, _ = joint_refine_bank(
            pwms_arr, taus_arr, best_w, x_tr_oh, y_tr, x_va_oh, y_va,
            steps=refine_steps, lr=0.08, seed=seed_offset
        )
        with torch.no_grad():
            p_all = torch.from_numpy(pwms_ref)
            t_all = torch.from_numpy(taus_ref)[None, :]
            mat_tr = torch.sigmoid(2.5 * (scan_pwms_torch(x_tr_oh, p_all) - t_all)).numpy()
            mat_va = torch.sigmoid(2.5 * (scan_pwms_torch(x_va_oh, p_all) - t_all)).numpy()
        pwms_c, taus_c, w_c, mat_tr_c, mat_va_c, va_c, nm, np_ = consolidate_bank(
            pwms_ref, taus_ref, w_ref, mat_tr, y_tr, mat_va, y_va
        )
        total_merged += nm
        total_pruned += np_
        selected_pwms = [pwms_c[i] for i in range(len(pwms_c))]
        selected_taus = [float(taus_c[i]) for i in range(len(taus_c))]
        occ_tr_cols = [mat_tr_c[:, i] for i in range(mat_tr_c.shape[1])]
        occ_va_cols = [mat_va_c[:, i] for i in range(mat_va_c.shape[1])]
        best_w = w_c
        best_va_mse = va_c
        x_full = np.hstack([mat_tr_c, np.ones((n_tr, 1), dtype=np.float32)])
        resid = y_tr - (x_full @ best_w)
        since_refine = 0
        refine_cycles += 1
        # Re-open k-mer search on the cleaner consolidated residual!
        selected_kmers = []

    while len(selected_pwms) < max_features and steps < max_features + 24:
        steps += 1
        scores = score_kmers(pres, counts, valid_mask, resid, proposer)
        for used in selected_kmers:
            scores[used] = -1.0
        top_cands = np.argsort(scores)[-(batch_size * 2) :][::-1]

        accepted_in_round = 0
        for cid in top_cands:
            if accepted_in_round >= batch_size or len(selected_pwms) >= max_features:
                break
            if scores[cid] <= 0:
                continue
            selected_kmers.append(int(cid))
            pwm, tau, o_tr, o_va = _build_cand(int(cid), resid)

            if occ_tr_cols:
                prev_mat = np.column_stack(occ_tr_cols)
                o_c = o_tr - o_tr.mean()
                p_c = prev_mat - prev_mat.mean(axis=0, keepdims=True)
                corrs = np.abs(p_c.T @ o_c) / (
                    np.sqrt(np.sum(p_c * p_c, axis=0) * np.sum(o_c * o_c)) + 1e-8
                )
                if float(np.max(corrs)) > 0.70:
                    continue

            if gate == "twin_half":
                ok = _passes_twin(o_tr, resid)
            else:
                cand_tr = np.column_stack(occ_tr_cols + [o_tr]) if occ_tr_cols else o_tr[:, None]
                cand_va = np.column_stack(occ_va_cols + [o_va]) if occ_va_cols else o_va[:, None]
                _, va_new = fit_oracle_ridge(cand_tr, y_tr, cand_va, y_va)
                ok = va_new < best_va_mse - 1e-3

            if ok:
                selected_pwms.append(pwm)
                selected_taus.append(tau)
                occ_tr_cols.append(o_tr)
                occ_va_cols.append(o_va)
                accepted_in_round += 1
                since_refine += 1

        if accepted_in_round > 0:
            consec_rejects = 0
            mat_tr = np.column_stack(occ_tr_cols)
            mat_va = np.column_stack(occ_va_cols)
            best_w, best_va_mse = fit_oracle_ridge(mat_tr, y_tr, mat_va, y_va)
            if since_refine >= refine_every:
                _refine_and_consolidate(100 + refine_cycles)
            else:
                x_full = np.hstack([mat_tr, np.ones((n_tr, 1), dtype=np.float32)])
                resid = y_tr - (x_full @ best_w)
        else:
            if since_refine > 0 and len(selected_pwms) > 0:
                _refine_and_consolidate(500 + refine_cycles)
                continue
            consec_rejects += 1
            if consec_rejects >= 2:
                break

    pwms_arr = np.stack(selected_pwms, axis=0) if selected_pwms else np.zeros((0, 4, width), dtype=np.float32)
    taus_arr = np.array(selected_taus, dtype=np.float32)
    if len(pwms_arr) > 0:
        pwms_arr, taus_arr, best_w, _ = joint_refine_bank(
            pwms_arr, taus_arr, best_w, x_tr_oh, y_tr, x_va_oh, y_va,
            steps=40, lr=0.06, seed=4242
        )

    stats = {
        "n_final": len(pwms_arr),
        "n_merged": total_merged,
        "n_pruned": total_pruned,
        "refine_cycles": refine_cycles,
    }
    return DSLModel(pwms_arr, taus_arr, best_w), stats


def main() -> None:
    out_dir = "benchmarks/algo_eval_ic50/results/paired_v2"
    os.makedirs(out_dir, exist_ok=True)
    m_bg_list = [0, 4, 16, 48]
    heldout_seeds = [10, 11]
    methods = ["oracle_true_pwms", "interleaved_consolidated", "interleaved_no_consolidate"]
    rows = []

    print("=== EXPERIMENT 1: Middle-Ground Bank Consolidation on Held-Out Rung 1 (seeds 10, 11) ===", flush=True)
    for m_bg in m_bg_list:
        for seed in heldout_seeds:
            prob = make_problem(m_bg=m_bg, seed=seed)

            # 1. Oracle
            t0 = time.perf_counter()
            w_o, _ = fit_oracle_ridge(prob["occ_tr"], prob["y_tr"], prob["occ_va"], prob["y_va"])
            dt_o = time.perf_counter() - t0
            def pred_o(s, lo=prob["lo_pwms"], ta=prob["tau"], ww=w_o):
                o = compute_occupancies(s, lo, ta)
                return (np.hstack([o, np.ones((len(o), 1), dtype=np.float32)]) @ ww).astype(np.float32)
            m_o = evaluate_predictor(pred_o, prob["interventions"], prob["rare_ids"], prob["null_ids"], prob["seqs_te"], prob["y_te"], dt_o)

            # 2. Interleaved WITHOUT consolidation (previous best: M50_r = 31.3)
            t0 = time.perf_counter()
            mod_no = fit_interleaved_peel_refine(prob, proposer="kmer6_tail_enrich", gate="twin_half", refine_mode="interleaved", batch_size=4)
            dt_no = time.perf_counter() - t0
            m_no = evaluate_predictor(mod_no.predict, prob["interventions"], prob["rare_ids"], prob["null_ids"], prob["seqs_te"], prob["y_te"], dt_no)

            # 3. Interleaved WITH middle-ground consolidation (merge + prune)
            t0 = time.perf_counter()
            mod_c, st = fit_interleaved_consolidated(prob, proposer="kmer6_tail_enrich", gate="twin_half", batch_size=4)
            dt_c = time.perf_counter() - t0
            m_c = evaluate_predictor(mod_c.predict, prob["interventions"], prob["rare_ids"], prob["null_ids"], prob["seqs_te"], prob["y_te"], dt_c)

            for name, met, extra in [
                ("oracle_true_pwms", m_o, {"n_final": prob["m_total"], "n_merged": 0, "n_pruned": 0}),
                ("interleaved_consolidated", m_c, st),
                ("interleaved_no_consolidate", m_no, {"n_final": len(mod_no.pwms), "n_merged": 0, "n_pruned": 0}),
            ]:
                rows.append({
                    "m_bg": m_bg, "seed": seed, "method": name,
                    **met.paired_fields(),
                    "rare_rec_frac": met.rare_rec_frac,
                    "rare_mean_ratio": round(met.rare_mean_ratio, 4),
                    "null_rms": round(met.null_rms, 4),
                    "test_r2": round(met.test_r2, 4),
                    "n_final": extra["n_final"],
                    "n_merged": extra["n_merged"],
                    "n_pruned": extra["n_pruned"],
                    "train_sec": round(met.train_sec, 2),
                })

            print(
                f"M_bg={m_bg:2d} seed={seed} | ora={m_o.rare_rec_frac:.2f}(r={m_o.rare_mean_ratio:.2f}, R2={m_o.test_r2:.3f}) | "
                f"consol={m_c.rare_rec_frac:.2f}(r={m_c.rare_mean_ratio:.2f}, R2={m_c.test_r2:.3f}, k={st['n_final']}, m={st['n_merged']}, p={st['n_pruned']}, {dt_c:.1f}s) | "
                f"no_c={m_no.rare_rec_frac:.2f}(r={m_no.rare_mean_ratio:.2f}, R2={m_no.test_r2:.3f})",
                flush=True,
            )

    with open(os.path.join(out_dir, "rung1_consolidate_m50.tsv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    summary = {}
    print("\n=== EXPERIMENT 1 HELD-OUT M50 SUMMARY ===")
    for name in methods:
        rec_c, rat_c, by_m = [], [], {}
        for m_bg in m_bg_list:
            sub = [r for r in rows if r["method"] == name and r["m_bg"] == m_bg]
            rm = float(np.mean([r["rare_rec_frac"] for r in sub]))
            ratm = float(np.mean([r["rare_mean_ratio"] for r in sub]))
            r2m = float(np.mean([r["test_r2"] for r in sub]))
            nrms = float(np.mean([r["null_rms"] for r in sub]))
            rec_c.append(rm)
            rat_c.append(ratm)
            by_m[str(m_bg)] = {
                **paired_summary(sub),
                "rare_rec_frac": round(rm, 4), "rare_mean_ratio": round(ratm, 4),
                "test_r2": round(r2m, 4), "null_rms": round(nrms, 4),
            }
        m50_rec = compute_m50(m_bg_list, rec_c, 0.50)
        m50_rat = compute_m50(m_bg_list, rat_c, 0.50)
        summary[name] = {
            "metric": "paired_v2", "M50_rec": m50_rec, "M50_ratio": m50_rat,
            "legacy_M50_rec": compute_m50(m_bg_list, [by_m[str(m)]["legacy_rare_rec_frac"] for m in m_bg_list]),
            "by_m_bg": by_m,
        }
        cstr = "  ".join(f"M{m}:{by_m[str(m)]['rare_rec_frac']:.2f}(r={by_m[str(m)]['rare_mean_ratio']:.2f},R2={by_m[str(m)]['test_r2']:.2f})" for m in m_bg_list)
        print(f"M50_rec={m50_rec:>5s} | M50_r={m50_rat:>5s} | {cstr} | {name}")

    with open(os.path.join(out_dir, "rung1_consolidate_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
