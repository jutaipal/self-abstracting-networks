#!/usr/bin/env python3
"""
Practice #3 Challenger on Locked Rung 2 3-Way Mix Benchmark (seeds 20, 21; M_bg in {0, 4, 16, 40}):
Upgrades `mixed_3way_bridge` with:
  1. Interleaved joint continuous PWM refinement + bottom-up bank consolidation
     during Step 3 (instead of single-pass unrefined peeling), resetting `used_kmers`
     on the cleaned residual so rare masked motifs emerge.
  2. A second-pass split-bridge scan on the cleaned residual so flanking exceptions
     masked at M_bg=40 are recovered.

Directly compared apples-to-apples against `mixed_3way_bridge` (current champion):
  - mixed_3way_bridge: M50_rare=33.4 (r=29.7), sup=1.00, exc=0.81, mean_R2=0.929
  - bottom_up_only:    M50_rare=31.9 (r=35.2), sup=0.94, exc=0.69, mean_R2=0.868
  - oracle_full_truth: M50_rare=>40  (r=>40),  sup=1.00, exc=1.00, mean_R2=0.955
"""

from __future__ import annotations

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
    fit_oracle_ridge,
    scan_pwms_torch,
    _kmer_id_to_pwm,
)
from enumerate_algos import polish_pwm_from_residual, score_kmers
from test_joint_refine import joint_refine_bank
from test_rung2_3way_mix import (
    Mixed3WayModel,
    best_site_with_flanks,
    eval_rung2,
    make_rung2_problem,
)


def _scan_split_exceptions(
    occ_tr_td: np.ndarray,
    occ_va_td: np.ndarray,
    f5_tr: np.ndarray,
    f3_tr: np.ndarray,
    f5_va: np.ndarray,
    f3_va: np.ndarray,
    bu_tr_cols: List[np.ndarray],
    bu_va_cols: List[np.ndarray],
    split_specs: List[Tuple[int, str, int]],
    exc_tr_cols: List[np.ndarray],
    exc_va_cols: List[np.ndarray],
    y_tr: np.ndarray,
    y_va: np.ndarray,
    w_cur: np.ndarray,
    best_va: float,
    resid: np.ndarray,
    half: int,
    n_tr: int,
):
    existing_specs = set(split_specs)
    for midx in range(occ_tr_td.shape[1]):
        active = occ_tr_td[:, midx] > 0.35
        if int(np.sum(active)) < 40:
            continue
        best_cand = None
        best_t = 0.0
        for side, fl_tr, fl_va in [("5p", f5_tr[:, midx], f5_va[:, midx]), ("3p", f3_tr[:, midx], f3_va[:, midx])]:
            for b in range(4):
                if (midx, side, b) in existing_specs:
                    continue
                feat_tr = occ_tr_td[:, midx] * (fl_tr == b).astype(np.float32)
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
                        feat_va = occ_va_td[:, midx] * (fl_va == b).astype(np.float32)
                        best_cand = (midx, side, b, feat_tr, feat_va)
        if best_cand is not None:
            mid, side, b, f_tr_c, f_va_c = best_cand
            mat_tr_try = np.column_stack([occ_tr_td] + bu_tr_cols + exc_tr_cols + [f_tr_c])
            mat_va_try = np.column_stack([occ_va_td] + bu_va_cols + exc_va_cols + [f_va_c])
            w_try, va_try = fit_oracle_ridge(mat_tr_try, y_tr, mat_va_try, y_va)
            if va_try < best_va - 0.01:
                split_specs.append((mid, side, b))
                existing_specs.add((mid, side, b))
                exc_tr_cols.append(f_tr_c)
                exc_va_cols.append(f_va_c)
                w_cur, best_va = w_try, va_try
                resid = y_tr - (np.hstack([mat_tr_try, np.ones((n_tr, 1), dtype=np.float32)]) @ w_cur)
    return w_cur, best_va, resid


def fit_mixed_3way_interleaved(prob: dict, refine_every: int = 4) -> Tuple[Mixed3WayModel, dict]:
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
    n_td = len(pwms_td)
    occ_tr_td = compute_occupancies(seqs_tr, pwms_td, taus_td)
    occ_va_td = compute_occupancies(seqs_va, pwms_td, taus_td)
    w_td, _ = fit_oracle_ridge(occ_tr_td, y_tr, occ_va_td, y_va)
    pwms_td, taus_td, w_td, _ = joint_refine_bank(
        pwms_td, taus_td, w_td, x_tr_oh, y_tr, x_va_oh, y_va, steps=35, lr=0.07, seed=101
    )

    # --- 2. First-pass middle-ground split bridge ---
    occ_tr_td, f5_tr, f3_tr = best_site_with_flanks(seqs_tr, pwms_td, taus_td)
    occ_va_td, f5_va, f3_va = best_site_with_flanks(seqs_va, pwms_td, taus_td)
    w_cur, best_va = fit_oracle_ridge(occ_tr_td, y_tr, occ_va_td, y_va)
    resid = y_tr - (np.hstack([occ_tr_td, np.ones((n_tr, 1), dtype=np.float32)]) @ w_cur)

    split_specs: List[Tuple[int, str, int]] = []
    exc_tr_cols: List[np.ndarray] = []
    exc_va_cols: List[np.ndarray] = []
    bu_pwms: List[np.ndarray] = []
    bu_taus: List[float] = []
    bu_tr_cols: List[np.ndarray] = []
    bu_va_cols: List[np.ndarray] = []

    w_cur, best_va, resid = _scan_split_exceptions(
        occ_tr_td, occ_va_td, f5_tr, f3_tr, f5_va, f3_va,
        bu_tr_cols, bu_va_cols, split_specs, exc_tr_cols, exc_va_cols,
        y_tr, y_va, w_cur, best_va, resid, half, n_tr,
    )

    # Helper: interleaved joint continuous refinement + bottom-up pruning/dedup
    def _interleaved_refine_and_consolidate(step_seed: int):
        nonlocal pwms_td, taus_td, occ_tr_td, occ_va_td, f5_tr, f3_tr, f5_va, f3_va
        nonlocal bu_pwms, bu_taus, bu_tr_cols, bu_va_cols, exc_tr_cols, exc_va_cols
        nonlocal w_cur, best_va, resid

        if not bu_pwms:
            return
        all_pwms = np.concatenate([pwms_td, np.stack(bu_pwms, axis=0)], axis=0)
        all_taus = np.concatenate([taus_td, np.array(bu_taus, dtype=np.float32)], axis=0)
        n_mot = len(all_pwms)
        if exc_tr_cols:
            w_exc = w_cur[n_mot:-1]
            y_tr_noexc = y_tr - (np.column_stack(exc_tr_cols) @ w_exc)
            y_va_noexc = y_va - (np.column_stack(exc_va_cols) @ w_exc)
            w_init = np.append(w_cur[:n_mot], w_cur[-1]).astype(np.float32)
        else:
            y_tr_noexc, y_va_noexc, w_init = y_tr, y_va, w_cur

        all_pwms, all_taus, _, _ = joint_refine_bank(
            all_pwms, all_taus, w_init, x_tr_oh, y_tr_noexc, x_va_oh, y_va_noexc,
            steps=20, lr=0.05, seed=step_seed,
        )
        pwms_td = all_pwms[:n_td]
        taus_td = all_taus[:n_td]
        bu_pwms_cand = [all_pwms[i] for i in range(n_td, len(all_pwms))]
        bu_taus_cand = [float(all_taus[i]) for i in range(n_td, len(all_taus))]

        occ_tr_td, f5_tr, f3_tr = best_site_with_flanks(seqs_tr, pwms_td, taus_td)
        occ_va_td, f5_va, f3_va = best_site_with_flanks(seqs_va, pwms_td, taus_td)
        # Recompute exception columns on updated pwms_td
        exc_tr_cols = [
            occ_tr_td[:, mid] * ((f5_tr[:, mid] if side == "5p" else f3_tr[:, mid]) == b).astype(np.float32)
            for mid, side, b in split_specs
        ]
        exc_va_cols = [
            occ_va_td[:, mid] * ((f5_va[:, mid] if side == "5p" else f3_va[:, mid]) == b).astype(np.float32)
            for mid, side, b in split_specs
        ]

        # Consolidate bottom-up PWMs: drop post-refinement duplicates (|corr| > 0.65)
        bu_occ_tr_all = compute_occupancies(seqs_tr, np.stack(bu_pwms_cand, axis=0), np.array(bu_taus_cand, dtype=np.float32))
        bu_occ_va_all = compute_occupancies(seqs_va, np.stack(bu_pwms_cand, axis=0), np.array(bu_taus_cand, dtype=np.float32))
        keep_pwms, keep_taus, keep_tr, keep_va = [], [], [], []
        for idx in range(len(bu_pwms_cand)):
            o_tr = bu_occ_tr_all[:, idx]
            ex_tr = np.column_stack([occ_tr_td] + keep_tr) if keep_tr else occ_tr_td
            o_c = o_tr - o_tr.mean()
            e_c = ex_tr - ex_tr.mean(axis=0, keepdims=True)
            corrs = np.abs(e_c.T @ o_c) / (np.sqrt(np.sum(e_c * e_c, axis=0) * np.sum(o_c * o_c)) + 1e-8)
            if float(np.max(corrs)) > 0.65:
                continue
            keep_pwms.append(bu_pwms_cand[idx])
            keep_taus.append(bu_taus_cand[idx])
            keep_tr.append(o_tr)
            keep_va.append(bu_occ_va_all[:, idx])

        bu_pwms, bu_taus, bu_tr_cols, bu_va_cols = keep_pwms, keep_taus, keep_tr, keep_va
        mat_tr = np.column_stack([occ_tr_td] + bu_tr_cols + exc_tr_cols)
        mat_va = np.column_stack([occ_va_td] + bu_va_cols + exc_va_cols)
        w_cur, best_va = fit_oracle_ridge(mat_tr, y_tr, mat_va, y_va)
        resid = y_tr - (np.hstack([mat_tr, np.ones((n_tr, 1), dtype=np.float32)]) @ w_cur)

    # --- 3. Interleaved bottom-up residual peeling + refinement + consolidation ---
    used_kmers: List[int] = []
    max_bu = 14
    since_refine = 0
    consec_rej = 0

    for step in range(24):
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

            existing_tr = np.column_stack([occ_tr_td] + bu_tr_cols) if bu_tr_cols else occ_tr_td
            o_c = o_tr - o_tr.mean()
            e_c = existing_tr - existing_tr.mean(axis=0, keepdims=True)
            corrs = np.abs(e_c.T @ o_c) / (np.sqrt(np.sum(e_c * e_c, axis=0) * np.sum(o_c * o_c)) + 1e-8)
            if float(np.max(corrs)) > 0.65:
                continue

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
                since_refine += 1

        if accepted > 0:
            consec_rej = 0
            mat_tr_all = np.column_stack([occ_tr_td] + bu_tr_cols + exc_tr_cols)
            resid = y_tr - (np.hstack([mat_tr_all, np.ones((n_tr, 1), dtype=np.float32)]) @ w_cur)
            if since_refine >= refine_every:
                _interleaved_refine_and_consolidate(step_seed=500 + step)
                since_refine = 0
                used_kmers = []
        else:
            if since_refine > 0 and bu_pwms:
                _interleaved_refine_and_consolidate(step_seed=600 + step)
                since_refine = 0
                used_kmers = []
                continue
            consec_rej += 1
            if consec_rej >= 2:
                break

    # Final refinement + second-pass split-bridge check on the cleaned residual
    if bu_pwms:
        _interleaved_refine_and_consolidate(step_seed=777)

    w_cur, best_va, resid = _scan_split_exceptions(
        occ_tr_td, occ_va_td, f5_tr, f3_tr, f5_va, f3_va,
        bu_tr_cols, bu_va_cols, split_specs, exc_tr_cols, exc_va_cols,
        y_tr, y_va, w_cur, best_va, resid, half, n_tr,
    )

    all_pwms = np.concatenate([pwms_td, np.stack(bu_pwms, axis=0)], axis=0) if bu_pwms else pwms_td
    all_taus = np.concatenate([taus_td, np.array(bu_taus, dtype=np.float32)], axis=0) if bu_pwms else taus_td
    dummy = Mixed3WayModel(all_pwms, all_taus, split_specs, np.zeros(1, dtype=np.float32))
    d_tr = dummy._design(seqs_tr)[:, :-1]
    d_va = dummy._design(seqs_va)[:, :-1]
    w_final, _ = fit_oracle_ridge(d_tr, y_tr, d_va, y_va)
    return Mixed3WayModel(all_pwms, all_taus, split_specs, w_final), {
        "n_splits": len(split_specs),
        "n_bu_added": len(bu_pwms),
        "n_total_pwms": len(all_pwms),
    }


def main() -> None:
    seeds = [20, 21]
    m_bgs = [0, 4, 16, 40]
    by_m: Dict[str, dict] = {}
    rare_recs, rare_rs, sup_recs, exc_recs, r2s = [], [], [], [], []

    print("=" * 88)
    print("Practice #3 Challenger: mixed_3way_interleaved on Locked Rung 2 (seeds 20, 21)")
    print("=" * 88)
    for m_bg in m_bgs:
        mets = []
        for s in seeds:
            prob = make_rung2_problem(m_bg=m_bg, seed=s)
            t0 = time.perf_counter()
            mod, _ = fit_mixed_3way_interleaved(prob)
            dt = time.perf_counter() - t0
            mets.append(eval_rung2(mod.predict, prob, dt))
        avg = {k: round(float(np.mean([m[k] for m in mets])), 4) for k in mets[0]}
        by_m[str(m_bg)] = avg
        rare_recs.append(avg["rare_rec"])
        rare_rs.append(avg["rare_r"])
        sup_recs.append(avg["sup_rec"])
        exc_recs.append(avg["exc_rec"])
        r2s.append(avg["test_r2"])
        print(
            f"M_bg={m_bg:2d} | sup={avg['sup_rec']:.2f} | exc={avg['exc_rec']:.2f} | "
            f"rare={avg['rare_rec']:.2f} (r={avg['rare_r']:.2f}) | null={avg['null_rms']:.3f} | "
            f"R2={avg['test_r2']:.4f} | {avg['train_sec']:.1f}s"
        )

    m50_rec = compute_m50(m_bgs, rare_recs)
    m50_r = compute_m50(m_bgs, rare_rs)
    summary = {
        "mixed_3way_interleaved": {
            "M50_rare_rec": m50_rec,
            "M50_rare_r": m50_r,
            "mean_sup_rec": round(float(np.mean(sup_recs)), 4),
            "mean_exc_rec": round(float(np.mean(exc_recs)), 4),
            "mean_test_r2": round(float(np.mean(r2s)), 4),
            "by_m_bg": by_m,
        }
    }
    print("-" * 88)
    print(
        f"mixed_3way_interleaved: M50_rare={m50_rec} (r={m50_r}) | "
        f"sup={summary['mixed_3way_interleaved']['mean_sup_rec']:.2f} | "
        f"exc={summary['mixed_3way_interleaved']['mean_exc_rec']:.2f} | "
        f"mean_R2={summary['mixed_3way_interleaved']['mean_test_r2']:.4f}"
    )
    print("Current champion mixed_3way_bridge: M50_rare=33.4 (r=29.7) | sup=1.00 | exc=0.81 | mean_R2=0.929")
    out_path = "benchmarks/algo_eval_ic50/results/rung2_interleaved_summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
