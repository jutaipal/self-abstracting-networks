"""Track 1 v2 paired benchmark: 3-fold Huber-robust TwinFeedbackNet + Matrix Hasse Cover.

Tests across 8 scenarios (6 original + 2 rare-family Hasse scenarios) on fresh paired seeds:
  - sgd_prior_init (or sgd_random on pure_denovo)
  - frozen_prior_rrr
  - varpro_single (strong single-replica Adam+VarPro)
  - twin_v1_nosurp (best v1 2-half baseline)
  - twin_v2_3fold (3-fold overlapping replicas + Huber + full-n refit, NO Hasse)
  - twin_v2_hasse (same + reversible two-level Matrix Hasse Cover)
  - oracle
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import time
import numpy as np

from data import generate_problem
from metrics import evaluate_model
from model import (
    fit_frozen_prior_rrr,
    fit_oracle,
    fit_sgd_baseline,
    fit_twin_feedback,
    fit_twin_v2,
    fit_varpro_single,
)


V2_SCENARIOS = (
    "main_hybrid",
    "low_n_hybrid",
    "mid_prior_add",
    "pure_denovo",
    "outlier_spike",
    "whole_label_perm",
    "family_hasse_low_n",
    "family_hasse_perm",
)

V2_METHODS = (
    "sgd_prior_init",
    "frozen_prior_rrr",
    "varpro_single",
    "twin_v1_nosurp",
    "twin_v2_2h_base",
    "twin_v2_2h_hasse",
    "twin_v2_3f_hasse",
    "oracle",
)


def run_method(prob, method: str, scenario: str):
    if method == "sgd_prior_init":
        return fit_sgd_baseline(prob, use_priors=(scenario != "pure_denovo"), name=method)
    if method == "frozen_prior_rrr":
        return fit_frozen_prior_rrr(prob, name=method)
    if method == "varpro_single":
        return fit_varpro_single(prob, name=method)
    if method == "twin_v1_nosurp":
        return fit_twin_feedback(prob, name=method, use_feedback_seed=True, use_surprise=False, use_abstraction=True)
    if method == "twin_v2_2h_base":
        return fit_twin_v2(prob, name=method, n_folds=2, use_hasse=False, use_robust=True, sync_mode="direction")
    if method == "twin_v2_2h_hasse":
        return fit_twin_v2(prob, name=method, n_folds=2, use_hasse=True, use_robust=True, sync_mode="direction")
    if method == "twin_v2_3f_hasse":
        return fit_twin_v2(prob, name=method, n_folds=3, use_hasse=True, use_robust=True, sync_mode="displacement")
    if method == "oracle":
        return fit_oracle(prob, name=method)
    raise ValueError(f"Unknown method: {method}")


def _run_seed_scenario(task: tuple[str, int, int]) -> list[dict[str, object]]:
    scenario, seed, n_train = task
    if scenario == "low_n_hybrid":
        prob = generate_problem(seed=seed, scenario="main_hybrid", n_train=768)
    elif scenario == "family_hasse_low_n":
        prob = generate_problem(seed=seed, scenario="family_hasse", n_train=768)
    elif scenario == "family_hasse_perm":
        prob = generate_problem(seed=seed, scenario="family_hasse_perm", n_train=768)
    else:
        prob = generate_problem(seed=seed, scenario=scenario, n_train=n_train)
    out = []
    for method in V2_METHODS:
        fitted = run_method(prob, method, scenario)
        m = evaluate_model(prob, fitted)
        row: dict[str, object] = {"scenario": scenario, "seed": seed, "method": method}
        row.update(m)
        out.append(row)
    return out


def bootstrap_ci(diffs: np.ndarray, n_boot: int = 5000, seed: int = 20261223) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = np.mean(diffs[idx], axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--start-seed", type=int, default=63001)
    ap.add_argument("--n-train", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "results_v2")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.start_seed, args.start_seed + args.seeds))

    rows: list[dict[str, object]] = []
    t_start = time.perf_counter()

    for scenario in V2_SCENARIOS:
        tasks = [(scenario, seed, args.n_train) for seed in seeds]
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for seed_rows in ex.map(_run_seed_scenario, tasks):
                    rows.extend(seed_rows)
        else:
            for t in tasks:
                rows.extend(_run_seed_scenario(t))
        print(f"[done] scenario={scenario} ({len(seeds)} seeds, elapsed={time.perf_counter() - t_start:.1f}s)", flush=True)

    fieldnames = list(rows[0].keys())
    with (args.out_dir / "raw.tsv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    metric_keys = [k for k in fieldnames if k not in ("scenario", "seed", "method")]
    summary_rows: list[dict[str, object]] = []
    for scenario in V2_SCENARIOS:
        for method in V2_METHODS:
            sub = [r for r in rows if r["scenario"] == scenario and r["method"] == method]
            srow: dict[str, object] = {"scenario": scenario, "method": method, "n_seeds": len(sub)}
            for k in metric_keys:
                vals = np.array([float(r[k]) for r in sub])
                srow[f"{k}_mean"] = float(np.mean(vals))
                srow[f"{k}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            summary_rows.append(srow)

    with (args.out_dir / "summary.tsv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(summary_rows)

    by_key = {(r["scenario"], int(r["seed"]), r["method"]): r for r in rows}
    paired_rows = []
    pairs = [
        ("twin_v2_2h_hasse", "twin_v2_2h_base"),
        ("twin_v2_2h_hasse", "twin_v1_nosurp"),
        ("twin_v2_2h_hasse", "twin_v2_3f_hasse"),
        ("twin_v2_2h_hasse", "varpro_single"),
        ("twin_v2_2h_hasse", "sgd_prior_init"),
        ("twin_v2_2h_base", "twin_v1_nosurp"),
    ]
    p_metrics = [
        ("clean_mse", -1),
        ("total_rec", +1),
        ("imp_prior_rec", +1),
        ("rare_sens_spec95", +1),
        ("decoy_rms", -1),
        ("rare_net_skill", +1),
        ("wild_rate", -1),
    ]
    for sc in V2_SCENARIOS:
        for ma, mb in pairs:
            for met, d_sign in p_metrics:
                va = np.array([float(by_key[(sc, s, ma)][met]) for s in seeds])
                vb = np.array([float(by_key[(sc, s, mb)][met]) for s in seeds])
                diff = va - vb
                lo, hi = bootstrap_ci(diff)
                wins = int(np.sum(diff * d_sign > 1e-12))
                losses = int(np.sum(diff * d_sign < -1e-12))
                paired_rows.append({
                    "scenario": sc,
                    "method_a": ma,
                    "method_b": mb,
                    "metric": met,
                    "n_seeds": len(seeds),
                    "mean_a": float(np.mean(va)),
                    "mean_b": float(np.mean(vb)),
                    "diff_mean": float(np.mean(diff)),
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "wins": wins,
                    "ties": len(seeds) - wins - losses,
                    "losses": losses,
                })

    with (args.out_dir / "paired.tsv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(paired_rows)

    for sc in V2_SCENARIOS:
        sc_n = 768 if sc in ("low_n_hybrid", "family_hasse_low_n", "family_hasse_perm") else args.n_train
        print(f"\n=== {sc} (n_seeds={len(seeds)}, n_train={sc_n}) ===")
        hdr = (
            f"{'method':18s} | {'MSE':>7s} | {'R2':>6s} | {'tot':>5s} | {'impP':>5s} | "
            f"{'rareM':>5s} | {'r@95':>5s} | {'priv':>5s} | {'decRMS':>6s} | {'dSpec':>5s} | "
            f"{'netSk':>6s} | {'wild':>5s} | {'sec':>5s}"
        )
        print(hdr)
        print("-" * len(hdr))
        for sr in summary_rows:
            if sr["scenario"] != sc:
                continue
            print(
                f"{sr['method']:18s} | "
                f"{sr['clean_mse_mean']:7.3f} | "
                f"{sr['clean_r2_mean']:6.3f} | "
                f"{sr['total_rec_mean']:5.2f} | "
                f"{sr['imp_prior_rec_mean']:5.2f} | "
                f"{sr['rare_missing_rec_mean']:5.2f} | "
                f"{sr['rare_sens_spec95_mean']:5.2f} | "
                f"{sr['priv_rec_mean']:5.2f} | "
                f"{sr['decoy_rms_mean']:6.3f} | "
                f"{sr['decoy_spec_mean']:5.2f} | "
                f"{sr['rare_net_skill_mean']:6.2f} | "
                f"{sr['wild_rate_mean']:5.3f} | "
                f"{sr['fit_s_mean']:5.2f}"
            )


if __name__ == "__main__":
    main()
