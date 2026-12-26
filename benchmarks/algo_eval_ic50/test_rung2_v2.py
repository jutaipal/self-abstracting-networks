#!/usr/bin/env python3
"""
Rung 2 v2: Upgrade `mixed_3way_bridge` with interleaved bottom-up consolidation
(protecting top-down supplied motifs) + second-pass middle-ground *ick* split check.

Tests on the exact same Rung 2 seeds (20, 21) and M_bg in {0, 4, 16, 40} whether
`mixed_3way_v2` dominates BOTH `mixed_3way_bridge` and `bottom_up_only` on every metric
simultaneously (M50_rare_rec, M50_rare_r, sup_rec, exc_rec, mean_test_R2).

Usage:
  /home/antigravity/.venv/bin/python benchmarks/algo_eval_ic50/test_rung2_v2.py
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from typing import List, Tuple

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
from test_rung1_consolidate import consolidate_bank
from test_rung2_3way_mix import (
    Mixed3WayModel,
    best_site_with_flanks,
    eval_rung2,
    make_rung2_problem,
)


def _detect_flank_splits(
    pwms_td: np.ndarray,
    taus_td: np.ndarray,
    seqs_tr: np.ndarray,
    y_tr: np.ndarray,
    seqs_va: np.ndarray,
    y_va: np.ndarray,
    existing_splits: List[Tuple[int, str, int]],
    occ_tr_extra: List[np.ndarray],
    occ_va_extra: List[np.ndarray],
    exc_tr_cols: List[np.ndarray],
    exc_va_cols: List[np.ndarray],
    t_thresh: float = 2.6,
) -> Tuple[List[Tuple[int, str, int]], List[np.ndarray], List[np.ndarray]]:
    """Middle-ground split bridge: scan active-site residuals on top-down motifs for 5'/3' flanking exceptions."""
    n_tr = len(seqs_tr)
    half = n_tr // 2
    occ_tr_td, f5_tr, f3_tr = best_site_with_flanks(seqs_tr, pwms_td, taus_td)
    occ_va_td, f5_va, f3_va = best_site_with_flanks(seqs_va, pwms_td, taus_td)

    base_tr = np.column_stack([occ_tr_td] + occ_tr_extra + exc_tr_cols)
    base_va = np.column_stack([occ_va_td] + occ_va_extra + exc_va_cols)
    w_cur, best_va = fit_oracle_ridge(base_tr, y_tr, base_va, y_va)
    resid = y_tr - (np.hstack([base_tr, np.ones((n_tr, 1), dtype=np.float32)]) @ w_cur)

    splits = list(existing_splits)
    e_tr = list(exc_tr_cols)
    e_va = list(exc_va_cols)
    already_hosts = {s[0] for s in splits}

    for midx in range(len(pwms_td)):
        if midx in already_hosts:
            continue
        if int(np.sum(occ_tr_td[:, midx] > 0.35)) < 40:
            continue
        best_cand = None
        best_t = 0.0
        for side, fl_tr, fl_va in [("5p", f5_tr[:, midx], f5_va[:, midx]), ("3p", f3_tr[:, midx], f3_va[:, midx])]:
            for b in range(4):
                feat_tr = occ_tr_td[:, midx] * (fl_tr == b).astype(np.float32)
                o1, r1 = feat_tr[:half], resid[:half]
                o2, r2 = feat_tr[half:], resid[half:]
                o1c, r1c = o1 - o1.mean(), r1 - r1.mean()
                o2c, r2c = o2 - o2.mean(), r2 - r2.mean()
                c1 = float(np.sum(o1c * r1c)) / (float(np.sqrt(np.sum(o1c * o1c) * np.sum(r1c * r1c))) + 1e-8)
                c2 = float(np.sum(o2c * r2c)) / (float(np.sqrt(np.sum(o2c * o2c) * np.sum(r2c * r2c))) + 1e-8)
                t1, t2 = c1 * np.sqrt(half), c2 * np.sqrt(n_tr - half)
                if (t1 * t2 > 0.0) and min(abs(t1), abs(t2)) >= t_thresh:
                    t_min = min(abs(t1), abs(t2))
                    if t_min > best_t:
                        best_t = t_min
                        feat_va = occ_va_td[:, midx] * (fl_va == b).astype(np.float32)
                        best_cand = (midx, side, b, feat_tr, feat_va)
        if best_cand is not None:
            mid, side, b, f_tr_c, f_va_c = best_cand
            mat_tr_try = np.column_stack([occ_tr_td] + occ_tr_extra + e_tr + [f_tr_c])
            mat_va_try = np.column_stack([occ_va_td] + occ_va_extra + e_va + [f_va_c])
            w_try, va_try = fit_oracle_ridge(mat_tr_try, y_tr, mat_va_try, y_va)
            if va_try < best_va - 0.008:
                splits.append((mid, side, b))
                e_tr.append(f_tr_c)
                e_va.append(f_va_c)
                w_cur, best_va = w_try, va_try
                resid = y_tr - (np.hstack([mat_tr_try, np.ones((n_tr, 1), dtype=np.float32)]) @ w_cur)
                already_hosts.add(mid)
    return splits, e_tr, e_va


def fit_mixed_3way_v2(prob: dict) -> Tuple[Mixed3WayModel, dict]:
    """
    Upgraded 3-way mix:
      1. Top-down joint continuous refinement of supplied perturbed PWMs.
      2. Pass-1 middle-ground flank-split bridge (*ick* exception detection).
      3. Bottom-up interleaved residual peeling + joint continuous bank refinement +
         middle-ground merge/prune consolidation on the bottom-up bank (protecting top-down PWMs).
      4. Pass-2 middle-ground flank-split check on the much cleaner post-peeling residual.
    """
    seqs_tr, y_tr = prob["seqs_tr"], prob["y_tr"]
    seqs_va, y_va = prob["seqs_va"], prob["y_va"]
    x_tr_oh, x_va_oh, bg_oh = prob["x_tr_oh"], prob["x_va_oh"], prob["bg_oh"]
    pres, counts, valid_mask = prob["pres"], prob["counts"], prob["valid_mask"]
    width = prob["width"]
    n_tr = len(seqs_tr)
    half = n_tr // 2

    # 1. Top-down refinement
    pwms_td = prob["sup_pwms_pert"].copy()
    taus_td = prob["sup_taus_pert"].copy()
    occ_tr_td = compute_occupancies(seqs_tr, pwms_td, taus_td)
    occ_va_td = compute_occupancies(seqs_va, pwms_td, taus_td)
    w_td, _ = fit_oracle_ridge(occ_tr_td, y_tr, occ_va_td, y_va)
    pwms_td, taus_td, w_td, _ = joint_refine_bank(
        pwms_td, taus_td, w_td, x_tr_oh, y_tr, x_va_oh, y_va, steps=40, lr=0.07, seed=101
    )
    n_td = len(pwms_td)

    # 2. Pass-1 middle-ground split bridge
    split_specs, exc_tr_cols, exc_va_cols = _detect_flank_splits(
        pwms_td, taus_td, seqs_tr, y_tr, seqs_va, y_va, [], [], [], [], [], t_thresh=2.6
    )

    occ_tr_td = compute_occupancies(seqs_tr, pwms_td, taus_td)
    occ_va_td = compute_occupancies(seqs_va, pwms_td, taus_td)

    # 3. Interleaved bottom-up peeling + joint refinement + protected consolidation
    bu_pwms: List[np.ndarray] = []
    bu_taus: List[float] = []
    bu_tr_cols: List[np.ndarray] = []
    bu_va_cols: List[np.ndarray] = []
    used_kmers: List[int] = []

    def _current_resid():
        mat_tr = np.column_stack([occ_tr_td] + bu_tr_cols + exc_tr_cols)
        mat_va = np.column_stack([occ_va_td] + bu_va_cols + exc_va_cols)
        w, va = fit_oracle_ridge(mat_tr, y_tr, mat_va, y_va)
        r = y_tr - (np.hstack([mat_tr, np.ones((n_tr, 1), dtype=np.float32)]) @ w)
        return w, va, r

    w_cur, best_va, resid = _current_resid()
    since_refine = 0
    total_pruned = 0
    max_bu = 18
    consec_rej = 0

    def _refine_and_consolidate_bu(seed_off: int):
        nonlocal pwms_td, taus_td, occ_tr_td, occ_va_td
        nonlocal bu_pwms, bu_taus, bu_tr_cols, bu_va_cols
        nonlocal w_cur, best_va, resid, since_refine, total_pruned, used_kmers
        if not bu_pwms:
            return
        all_p = np.concatenate([pwms_td, np.stack(bu_pwms, axis=0)], axis=0)
        all_t = np.concatenate([taus_td, np.array(bu_taus, dtype=np.float32)], axis=0)
        n_mot = len(all_p)
        if exc_tr_cols:
            w_exc = w_cur[n_mot:-1]
            y_tr_ne = y_tr - (np.column_stack(exc_tr_cols) @ w_exc)
            y_va_ne = y_va - (np.column_stack(exc_va_cols) @ w_exc)
            w_init = np.append(w_cur[:n_mot], w_cur[-1]).astype(np.float32)
        else:
            y_tr_ne, y_va_ne, w_init = y_tr, y_va, w_cur
        all_p, all_t, _, _ = joint_refine_bank(
            all_p, all_t, w_init, x_tr_oh, y_tr_ne, x_va_oh, y_va_ne,
            steps=24, lr=0.06, seed=seed_off
        )
        pwms_td, taus_td = all_p[:n_td], all_t[:n_td]
        bu_p_arr, bu_t_arr = all_p[n_td:], all_t[n_td:]
        occ_tr_td = compute_occupancies(seqs_tr, pwms_td, taus_td)
        occ_va_td = compute_occupancies(seqs_va, pwms_td, taus_td)

        # Consolidate ONLY the bottom-up bank (protecting top-down supplied motifs)
        if len(bu_p_arr) > 0:
            bu_tr_m = compute_occupancies(seqs_tr, bu_p_arr, bu_t_arr)
            bu_va_m = compute_occupancies(seqs_va, bu_p_arr, bu_t_arr)
            # Residual target after subtracting top-down + exceptions
            td_exc_tr = np.column_stack([occ_tr_td] + exc_tr_cols)
            td_exc_va = np.column_stack([occ_va_td] + exc_va_cols)
            w_tde, _ = fit_oracle_ridge(td_exc_tr, y_tr, td_exc_va, y_va)
            r_tr_tde = y_tr - (np.hstack([td_exc_tr, np.ones((n_tr, 1), dtype=np.float32)]) @ w_tde)
            r_va_tde = y_va - (np.hstack([td_exc_va, np.ones((len(seqs_va), 1), dtype=np.float32)]) @ w_tde)
            w_bu, _ = fit_oracle_ridge(bu_tr_m, r_tr_tde, bu_va_m, r_va_tde)
            bu_p_c, bu_t_c, _, bu_tr_c, bu_va_c, _, nm, np_ = consolidate_bank(
                bu_p_arr, bu_t_arr, w_bu, bu_tr_m, r_tr_tde, bu_va_m, r_va_tde,
                merge_corr=0.65, prune_contrib=0.12
            )
            total_pruned += nm + np_
            bu_pwms = [bu_p_c[i] for i in range(len(bu_p_c))]
            bu_taus = [float(bu_t_c[i]) for i in range(len(bu_t_c))]
            bu_tr_cols = [bu_tr_c[:, i] for i in range(bu_tr_c.shape[1])]
            bu_va_cols = [bu_va_c[:, i] for i in range(bu_va_c.shape[1])]
        w_cur, best_va, resid = _current_resid()
        since_refine = 0
        used_kmers = []

    for step in range(24):
        if len(bu_pwms) >= max_bu:
            break
        scores = score_kmers(pres, counts, valid_mask, resid, "kmer6_tail_enrich")
        for u in used_kmers:
            scores[u] = -1.0
        top_cands = np.argsort(scores)[-8:][::-1]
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
            if not ((t1 * t2 > 0.0) and min(abs(t1), abs(t2)) >= 2.1):
                continue

            mat_tr_try = np.column_stack([occ_tr_td] + bu_tr_cols + [o_tr] + exc_tr_cols)
            mat_va_try = np.column_stack([occ_va_td] + bu_va_cols + [o_va] + exc_va_cols)
            w_try, va_try = fit_oracle_ridge(mat_tr_try, y_tr, mat_va_try, y_va)
            if va_try < best_va - 1.5e-3:
                bu_pwms.append(pwm)
                bu_taus.append(tau_c)
                bu_tr_cols.append(o_tr)
                bu_va_cols.append(o_va)
                w_cur, best_va = w_try, va_try
                accepted += 1
                since_refine += 1

        if accepted > 0:
            consec_rej = 0
            if since_refine >= 5:
                _refine_and_consolidate_bu(300 + step)
            else:
                w_cur, best_va, resid = _current_resid()
        else:
            if since_refine > 0:
                _refine_and_consolidate_bu(600 + step)
                continue
            consec_rej += 1
            if consec_rej >= 2:
                break

    if since_refine > 0:
        _refine_and_consolidate_bu(888)

    # 4. Pass-2 middle-ground split check on the cleaner post-peeling residual!
    split_specs, exc_tr_cols, exc_va_cols = _detect_flank_splits(
        pwms_td, taus_td, seqs_tr, y_tr, seqs_va, y_va,
        split_specs, bu_tr_cols, bu_va_cols, exc_tr_cols, exc_va_cols, t_thresh=2.4
    )

    all_pwms = np.concatenate([pwms_td, np.stack(bu_pwms, axis=0)], axis=0) if bu_pwms else pwms_td
    all_taus = np.concatenate([taus_td, np.array(bu_taus, dtype=np.float32)], axis=0) if bu_taus else taus_td

    dummy = Mixed3WayModel(all_pwms, all_taus, split_specs, np.zeros(1, dtype=np.float32))
    w_final, _ = fit_oracle_ridge(dummy._design(seqs_tr)[:, :-1], y_tr, dummy._design(seqs_va)[:, :-1], y_va)
    return Mixed3WayModel(all_pwms, all_taus, split_specs, w_final), {
        "n_splits": len(split_specs),
        "n_bu_final": len(bu_pwms),
        "n_pruned": total_pruned,
    }


def main() -> None:
    out_dir = "benchmarks/algo_eval_ic50/results"
    os.makedirs(out_dir, exist_ok=True)
    m_bg_list = [0, 4, 16, 40]
    seeds = [20, 21]
    rows = []

    print("=== RUNG 2 v2: Upgraded mixed_3way_v2 (interleaved BU consolidation + 2-pass split) ===", flush=True)
    for m_bg in m_bg_list:
        for seed in seeds:
            prob = make_rung2_problem(m_bg=m_bg, seed=seed)
            t0 = time.perf_counter()
            mod, st = fit_mixed_3way_v2(prob)
            dt = time.perf_counter() - t0
            res = eval_rung2(mod.predict, prob, dt)
            rows.append({"m_bg": m_bg, "seed": seed, "method": "mixed_3way_v2", **res, **st})
            print(
                f"M_bg={m_bg:2d} s={seed} | 3way_v2: sup={res['sup_rec']:.2f} "
                f"exc={res['exc_rec']:.2f}(r={res['exc_r']:.2f}) "
                f"rare={res['rare_rec']:.2f}(r={res['rare_r']:.2f}) "
                f"R2={res['test_r2']:.3f} null={res['null_rms']:.3f} "
                f"[sp={st['n_splits']},bu={st['n_bu_final']},pr={st['n_pruned']}, {dt:.1f}s]",
                flush=True,
            )

    with open(os.path.join(out_dir, "rung2_v2_results.tsv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    rare_rec_c, rare_r_c, by_m = [], [], {}
    for m_bg in m_bg_list:
        sub = [r for r in rows if r["m_bg"] == m_bg]
        agg = {k: round(float(np.mean([r[k] for r in sub])), 4) for k in ["sup_rec", "exc_rec", "exc_r", "rare_rec", "rare_r", "null_rms", "test_r2", "train_sec"]}
        rare_rec_c.append(agg["rare_rec"])
        rare_r_c.append(agg["rare_r"])
        by_m[str(m_bg)] = agg
    m50_rec = compute_m50(m_bg_list, rare_rec_c, 0.50)
    m50_r = compute_m50(m_bg_list, rare_r_c, 0.50)
    mean_exc = float(np.mean([by_m[str(m)]["exc_rec"] for m in m_bg_list]))
    mean_sup = float(np.mean([by_m[str(m)]["sup_rec"] for m in m_bg_list]))
    mean_r2 = float(np.mean([by_m[str(m)]["test_r2"] for m in m_bg_list]))
    summary = {
        "M50_rare_rec": m50_rec, "M50_rare_r": m50_r,
        "mean_sup_rec": round(mean_sup, 3), "mean_exc_rec": round(mean_exc, 3),
        "mean_test_r2": round(mean_r2, 3), "by_m_bg": by_m,
    }
    with open(os.path.join(out_dir, "rung2_v2_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nmixed_3way_v2      | M50_rare={m50_rec:>5s} (r:{m50_r:>5s}) | sup={mean_sup:.2f} | exc={mean_exc:.2f} | mean_R2={mean_r2:.3f}")


if __name__ == "__main__":
    main()
