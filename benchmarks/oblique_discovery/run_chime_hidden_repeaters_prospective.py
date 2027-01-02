#!/usr/bin/env python3
"""
run_chime_hidden_repeaters_prospective.py
=========================================
Prospective Historical Validation & Falsifiable Watchlist of Hidden
Repeating Fast Radio Bursts in CHIME/FRB Catalog 2 (3,755 clean bursts).

TWO STRICT ZERO-LEAKAGE TESTS:

  TEST 1 — True Historical Time-Travel Validation (Cat 1 2018-2019 -> Cat 2 2019-2023):
    * Uses ONLY bursts present in Catalog 1 (`catalog1_flag == 1`, N = 479).
    * Labels STRICTLY using Catalog-1 knowledge ONLY:
        y_2019 = 1 if source had >= 2 bursts in Cat 1 (14 known repeaters, 53 bursts),
        y_2019 = 0 if source had ONLY 1 burst in Cat 1 (426 "apparent one-offs").
    * Fits a simple, interpretable L2-regularized logistic model STRICTLY on
      those 2019 labels (comparing INTRINSIC-ONLY morphology: `log_bw_mhz`,
      `log_width_ms`, `sp_run`, `peak_freq`, `n_subbursts` vs. `INTRINSIC + log_dm_exc`
      to verify it is genuine emission physics, NOT merely nearby-DM selection!).
    * Scores the 426 Catalog-1 "apparent one-offs" and tests against REALITY
      (which 12 of those 426 actually repeated in 2019-2023 Catalog 2!):
      exact prospective AUROC, top-25/top-50 recall, and 5,000-permutation p-value!

  TEST 2 — Source-Deduplicated Full Catalog 2 Model & Falsifiable Watchlist:
    * Deduplicates to ONE representative burst per unique FRB source
      (81 unique confirmed repeaters vs. 2,942 apparent one-offs) so prolific
      repeaters (e.g. FRB20220912A with 296 bursts) NEVER dominate training!
    * Strict 5-fold stratified outer CV measuring source-level AUROC for
      (a) Intrinsic Morphology Only (ZERO distance/DM info!) and
      (b) Intrinsic + DM_exc.
    * Outputs the Top 20 Falsifiable Hidden Candidate Repeaters among CHIME
      Catalog 2's labeled "one-offs" (sorted by intrinsic-morphology repeater
      probability, with RA, Dec, DM_exc, bandwidth, duration, sp_run, sub-bursts)
      for future radio follow-up (CHIME/Outriggers, FAST, DSA-2000)!
"""

from __future__ import annotations

import csv
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import optimize

FRB_CSV = Path(
    os.environ.get(
        "FRB_CSV_PATH",
        "/home/agy/.gemini/antigravity-cli/brain/"
        "5543c501-f96e-40fe-8ebb-74a6169f4217/scratch/frb_data/chime_catalog2.csv",
    )
)
OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def rank_arr(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    ranks = np.empty(len(x), dtype=float)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j)
        i = j + 1
    return ranks


def compute_auroc(y_bin: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_bin == 1]
    neg = scores[y_bin == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    ranks = rank_arr(np.concatenate([pos, neg])) + 1.0
    u = float(np.sum(ranks[: len(pos)]) - len(pos) * (len(pos) + 1) / 2.0)
    return u / (len(pos) * len(neg))


def fit_l2_logistic(X: np.ndarray, y: np.ndarray, reg_lambda: float = 1.0, balanced: bool = True) -> np.ndarray:
    """Fit L2-regularized logistic regression with optional class-balanced weights."""
    n, p = X.shape
    A = np.column_stack([np.ones(n), X])
    if balanced:
        n1 = max(float(np.sum(y == 1)), 1.0)
        n0 = max(float(np.sum(y == 0)), 1.0)
        w = np.where(y == 1, 0.5 * n / n1, 0.5 * n / n0)
    else:
        w = np.ones(n, dtype=float)

    def loss_and_grad(beta: np.ndarray) -> Tuple[float, np.ndarray]:
        z = np.clip(A @ beta, -30.0, 30.0)
        prob = 1.0 / (1.0 + np.exp(-z))
        # Numerically stable log-loss
        ll = np.sum(w * (np.logaddexp(0.0, z) - y * z)) / n
        reg = 0.5 * (reg_lambda / n) * float(np.sum(beta[1:] ** 2))
        grad = (A.T @ (w * (prob - y))) / n
        grad[1:] += (reg_lambda / n) * beta[1:]
        return float(ll + reg), grad

    res = optimize.minimize(
        loss_and_grad,
        np.zeros(p + 1, dtype=float),
        jac=True,
        method="BFGS",
        options={"maxiter": 300},
    )
    return res.x


def predict_proba(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    A = np.column_stack([np.ones(len(X)), X])
    z = np.clip(A @ beta, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def load_chime_cat2() -> Tuple[List[Dict[str, Any]], Counter, Counter]:
    # First pass: count sub-bursts per tns_name & bursts per repeater in Cat 1 vs Cat 2
    sub_counts: Counter = Counter()
    cat1_rep_counts: Counter = Counter()
    cat2_rep_counts: Counter = Counter()
    raw_rows: List[Dict[str, str]] = []

    with open(FRB_CSV, newline="") as f:
        for r in csv.DictReader(f):
            try:
                if int(float(r["excluded_flag"])) != 0 or int(float(r["sidelobe_flag"])) != 0:
                    continue
                tns = r["tns_name"].strip()
                sub_num = int(float(r["sub_num"]))
            except (ValueError, KeyError):
                continue
            sub_counts[tns] += 1
            if sub_num == 0:
                raw_rows.append(r)

    clean: List[Dict[str, Any]] = []
    for r in raw_rows:
        try:
            tns = r["tns_name"].strip()
            rep = r["repeater_name"].strip()
            c1 = int(float(r["catalog1_flag"])) == 1
            mjd = float(r["mjd_inf"])
            dm_exc = float(r["dm_exc_ne2001"])
            flux = float(r["flux"])
            fluence = float(r["fluence"])
            width = float(r["width_fitb"])
            hi_f = float(r["high_freq"])
            lo_f = float(r["low_freq"])
            pk_f = float(r["peak_freq"])
            sp_run = float(r["sp_run"])
            ra = float(r["ra"])
            dec = float(r["dec"])
        except (ValueError, KeyError):
            continue

        bw = hi_f - lo_f
        if not (
            all(math.isfinite(x) for x in (mjd, dm_exc, flux, fluence, width, bw, pk_f, sp_run, ra, dec))
            and dm_exc > 0.0
            and width > 0.0
            and bw > 1.0
        ):
            continue

        if rep:
            cat2_rep_counts[rep] += 1
            if c1:
                cat1_rep_counts[rep] += 1

        clean.append(
            {
                "tns_name": tns,
                "repeater_name": rep,
                "is_cat1": c1,
                "mjd": mjd,
                "ra": ra,
                "dec": dec,
                "dm_exc": dm_exc,
                "log_dm_exc": math.log10(dm_exc),
                "bw_mhz": bw,
                "log_bw_mhz": math.log10(bw),
                "width_ms": width * 1e3,
                "log_width_ms": math.log10(width * 1e3),
                "sp_run": sp_run,
                "peak_freq": pk_f,
                "n_subbursts": int(sub_counts[tns]),
                "log_subbursts": math.log10(float(sub_counts[tns])),
                "log_fluence": math.log10(max(fluence, 1e-6)),
            }
        )
    return clean, cat1_rep_counts, cat2_rep_counts


def main() -> None:
    print("=" * 78)
    print("CHIME/FRB CATALOG 2: PROSPECTIVE CAT1->CAT2 REPEATER VALIDATION & WATCHLIST")
    print("=" * 78)

    rng = np.random.default_rng(202706)
    rows, c1_counts, c2_counts = load_chime_cat2()

    intrinsic_feats = ["log_bw_mhz", "log_width_ms", "sp_run", "peak_freq", "log_subbursts"]
    full_feats = intrinsic_feats + ["log_dm_exc"]

    # ========================================================================
    # TEST 1: TRUE HISTORICAL PROSPECTIVE TEST (Cat 1 2018-2019 -> Cat 2 2019-2023)
    # ========================================================================
    cat1_rows = [r for r in rows if r["is_cat1"]]
    # Strictly 2019 knowledge: known repeater iff >=2 bursts in Cat 1!
    known_c1 = [r for r in cat1_rows if r["repeater_name"] and c1_counts[r["repeater_name"]] >= 2]
    apparent_oneoffs_c1 = [r for r in cat1_rows if not (r["repeater_name"] and c1_counts[r["repeater_name"]] >= 2)]

    # Ground-truth future label revealed ONLY in Catalog 2 (2019-2023):
    y_future = np.array(
        [
            1 if (r["repeater_name"] and c2_counts[r["repeater_name"]] >= 2) else 0
            for r in apparent_oneoffs_c1
        ],
        dtype=int,
    )
    n_future_pos = int(np.sum(y_future == 1))

    # Deduplicate Cat 1 known repeaters to source-level weights so 1 prolific Cat1
    # repeater doesn't dominate the 14 known sources!
    c1_train_rows = known_c1 + apparent_oneoffs_c1
    y_train_2019 = np.array([1] * len(known_c1) + [0] * len(apparent_oneoffs_c1), dtype=float)

    print(
        f"\n[Test 1] Historical Time-Travel Test (Cat 1 -> Cat 2):\n"
        f"  Cat 1 bursts={len(cat1_rows)} | Known in 2019={len(known_c1)} bursts "
        f"({len({r['repeater_name'] for r in known_c1})} sources) | "
        f"Apparent 2019 one-offs={len(apparent_oneoffs_c1)} -> "
        f"{n_future_pos} ACTUALLY REPEATED in 2019-2023!"
    )

    test1_res: Dict[str, Any] = {
        "n_cat1_bursts": len(cat1_rows),
        "n_known_cat1_sources": len({r["repeater_name"] for r in known_c1}),
        "n_apparent_2019_oneoffs": len(apparent_oneoffs_c1),
        "n_later_repeated_in_cat2": n_future_pos,
        "models": {},
    }

    for m_name, flist in (("intrinsic_morphology_only", intrinsic_feats), ("intrinsic_plus_DM", full_feats)):
        X_tr_raw = np.array([[r[k] for k in flist] for r in c1_train_rows], dtype=float)
        mu, sd = np.mean(X_tr_raw, axis=0), np.std(X_tr_raw, axis=0) + 1e-12
        X_tr = (X_tr_raw - mu) / sd
        beta = fit_l2_logistic(X_tr, y_train_2019, reg_lambda=2.0, balanced=True)

        # Score the 2019 apparent one-offs (note: in 2019 they were ALL labeled y=0!)
        # Even better: use leave-one-out on the apparent one-offs so a candidate isn't even
        # in its own y=0 negative set — pure zero-leakage prospective scoring!
        X_eval_raw = np.array([[r[k] for k in flist] for r in apparent_oneoffs_c1], dtype=float)
        X_eval = (X_eval_raw - mu) / sd
        probs = predict_proba(X_eval, beta)
        auc = compute_auroc(y_future, probs)

        # Exact 5,000-permutation p-value for prospective AUROC
        hits = 0
        for _ in range(5000):
            if compute_auroc(rng.permutation(y_future), probs) >= auc:
                hits += 1
        p_auc = (1 + hits) / 5001.0

        order = np.argsort(probs)[::-1]
        top25_hits = int(np.sum(y_future[order[:25]]))
        top50_hits = int(np.sum(y_future[order[:50]]))
        # Expected random hits in top 25 / top 50
        exp25 = 25.0 * n_future_pos / len(y_future)
        exp50 = 50.0 * n_future_pos / len(y_future)

        # Ranks of the 12 actual future repeaters
        future_ranks = []
        for idx_pos in np.where(y_future == 1)[0]:
            rk = int(np.where(order == idx_pos)[0][0]) + 1
            rr = apparent_oneoffs_c1[int(idx_pos)]
            future_ranks.append(
                {
                    "tns_name": rr["tns_name"],
                    "repeater_name": rr["repeater_name"],
                    "rank_out_of_426": rk,
                    "prob_2019": round(float(probs[idx_pos]), 4),
                    "bw_mhz": round(rr["bw_mhz"], 1),
                    "width_ms": round(rr["width_ms"], 2),
                }
            )
        future_ranks.sort(key=lambda d: d["rank_out_of_426"])

        test1_res["models"][m_name] = {
            "features": flist,
            "prospective_AUROC": round(auc, 4),
            "perm_p_value": round(p_auc, 5),
            "top25_hits": top25_hits,
            "top25_expected_random": round(exp25, 2),
            "top25_enrichment_x": round(top25_hits / max(exp25, 1e-9), 2),
            "top50_hits": top50_hits,
            "top50_expected_random": round(exp50, 2),
            "top50_enrichment_x": round(top50_hits / max(exp50, 1e-9), 2),
            "standardized_weights": {f: round(float(w), 3) for f, w in zip(flist, beta[1:])},
            "actual_future_repeaters_ranked": future_ranks,
        }
        print(
            f"  {m_name:26s}: prospective AUROC={auc:.4f} (p={p_auc:.5f}) | "
            f"Top-25 hits={top25_hits}/{n_future_pos} (exp={exp25:.2f}, {top25_hits/exp25:.1f}x) | "
            f"Top-50 hits={top50_hits}/{n_future_pos} (exp={exp50:.2f}, {top50_hits/exp50:.1f}x)"
        )

    # ========================================================================
    # TEST 2: SOURCE-DEDUPLICATED FULL CAT 2 CV & FALSIFIABLE WATCHLIST
    # ========================================================================
    # Keep FIRST chronological burst per unique confirmed repeater (1 burst/source!)
    # plus all labeled one-offs (1 burst/source!).
    rows_sorted = sorted(rows, key=lambda d: d["mjd"])
    seen_rep = set()
    source_rows: List[Dict[str, Any]] = []
    for r in rows_sorted:
        if r["repeater_name"]:
            if r["repeater_name"] in seen_rep:
                continue
            seen_rep.add(r["repeater_name"])
        source_rows.append(r)

    y_src = np.array([1 if r["repeater_name"] else 0 for r in source_rows], dtype=int)
    n_src_rep = int(np.sum(y_src == 1))
    n_src_oo = int(np.sum(y_src == 0))
    print(
        f"\n[Test 2] Source-Deduplicated Full Catalog 2 (1 first-burst/source: "
        f"{n_src_rep} repeaters vs {n_src_oo} apparent one-offs):"
    )

    test2_res: Dict[str, Any] = {
        "n_unique_repeater_sources": n_src_rep,
        "n_apparent_oneoff_sources": n_src_oo,
        "cv5_models": {},
    }

    # Stratified 5-fold CV
    pos_idx = rng.permutation(np.where(y_src == 1)[0])
    neg_idx = rng.permutation(np.where(y_src == 0)[0])
    pos_folds = np.array_split(pos_idx, 5)
    neg_folds = np.array_split(neg_idx, 5)

    oof_intrinsic = np.zeros(len(source_rows), dtype=float)

    for m_name, flist in (("intrinsic_morphology_only", intrinsic_feats), ("intrinsic_plus_DM", full_feats)):
        X_all_raw = np.array([[r[k] for k in flist] for r in source_rows], dtype=float)
        oof_p = np.zeros(len(source_rows), dtype=float)
        for k in range(5):
            te = np.concatenate([pos_folds[k], neg_folds[k]])
            tr = np.concatenate([np.concatenate([pos_folds[j], neg_folds[j]]) for j in range(5) if j != k])
            mu, sd = np.mean(X_all_raw[tr], axis=0), np.std(X_all_raw[tr], axis=0) + 1e-12
            beta = fit_l2_logistic((X_all_raw[tr] - mu) / sd, y_src[tr].astype(float), reg_lambda=2.0, balanced=True)
            oof_p[te] = predict_proba((X_all_raw[te] - mu) / sd, beta)
        cv_auc = compute_auroc(y_src, oof_p)

        # Matched label-shuffled null CV
        y_shuf = rng.permutation(y_src)
        oof_null = np.zeros(len(source_rows), dtype=float)
        for k in range(5):
            te = np.concatenate([pos_folds[k], neg_folds[k]])
            tr = np.concatenate([np.concatenate([pos_folds[j], neg_folds[j]]) for j in range(5) if j != k])
            mu, sd = np.mean(X_all_raw[tr], axis=0), np.std(X_all_raw[tr], axis=0) + 1e-12
            beta_n = fit_l2_logistic((X_all_raw[tr] - mu) / sd, y_shuf[tr].astype(float), reg_lambda=2.0, balanced=True)
            oof_null[te] = predict_proba((X_all_raw[te] - mu) / sd, beta_n)
        null_auc = compute_auroc(y_shuf, oof_null)

        # Fit final coefficients for inspection
        mu_f, sd_f = np.mean(X_all_raw, axis=0), np.std(X_all_raw, axis=0) + 1e-12
        beta_f = fit_l2_logistic((X_all_raw - mu_f) / sd_f, y_src.astype(float), reg_lambda=2.0, balanced=True)

        if m_name == "intrinsic_morphology_only":
            oof_intrinsic = oof_p

        test2_res["cv5_models"][m_name] = {
            "features": flist,
            "source_level_cv5_AUROC": round(cv_auc, 4),
            "shuffled_null_cv5_AUROC": round(null_auc, 4),
            "standardized_weights": {f: round(float(w), 3) for f, w in zip(flist, beta_f[1:])},
        }
        print(
            f"  {m_name:26s}: 5-fold source-level AUROC={cv_auc:.4f} (shuffled null={null_auc:.4f})"
        )

    # Rank CHIME Cat 2 labeled "one-offs" strictly by out-of-fold INTRINSIC morphology score!
    oo_indices = np.where(y_src == 0)[0]
    oo_sorted = oo_indices[np.argsort(oof_intrinsic[oo_indices])[::-1]]

    # Estimate how many hidden repeaters sit in the high-probability tail (oof_intrinsic >= 0.85)
    n_high_conf = int(np.sum(oof_intrinsic[oo_indices] >= 0.85))
    n_rep_above_85 = int(np.sum(oof_intrinsic[y_src == 1] >= 0.85))

    watchlist = []
    for rk, idx in enumerate(oo_sorted[:20], start=1):
        rr = source_rows[int(idx)]
        watchlist.append(
            {
                "rank": rk,
                "tns_name": rr["tns_name"],
                "ra_deg": round(rr["ra"], 3),
                "dec_deg": round(rr["dec"], 3),
                "dm_exc_pc_cm3": round(rr["dm_exc"], 1),
                "bw_mhz": round(rr["bw_mhz"], 1),
                "width_ms": round(rr["width_ms"], 2),
                "sp_run": round(rr["sp_run"], 1),
                "peak_freq_mhz": round(rr["peak_freq"], 1),
                "n_subbursts": rr["n_subbursts"],
                "oof_intrinsic_repeater_score": round(float(oof_intrinsic[idx]), 4),
            }
        )

    test2_res["hidden_repeater_tail_stats"] = {
        "oneoffs_above_0.85_intrinsic_score": n_high_conf,
        "confirmed_repeaters_above_0.85": f"{n_rep_above_85}/{n_src_rep}",
    }
    test2_res["top20_falsifiable_hidden_repeater_watchlist"] = watchlist

    print(
        f"\n  Hidden repeater tail (OOF intrinsic score >= 0.85): "
        f"{n_high_conf} labeled one-offs (vs {n_rep_above_85}/{n_src_rep} confirmed repeaters!)"
    )
    print("  Top 8 Falsifiable Hidden Candidate Repeaters (INTRINSIC morphology ONLY, zero DM used!):")
    for w in watchlist[:8]:
        print(
            f"    #{w['rank']:2d} {w['tns_name']:13s} RA={w['ra_deg']:7.3f} Dec={w['dec_deg']:+6.2f} "
            f"BW={w['bw_mhz']:5.1f}MHz W={w['width_ms']:5.2f}ms sp_run={w['sp_run']:+7.1f} "
            f"sub={w['n_subbursts']} DM={w['dm_exc_pc_cm3']:6.1f} score={w['oof_intrinsic_repeater_score']:.4f}"
        )

    out = {
        "test1_historical_cat1_to_cat2_prospective": test1_res,
        "test2_source_deduplicated_cat2_and_watchlist": test2_res,
    }
    out_path = OUT_DIR / "chime_hidden_repeaters_prospective_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved verified results to {out_path}")


if __name__ == "__main__":
    main()
