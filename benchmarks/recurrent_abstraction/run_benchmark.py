"""Multi-seed paired Track 1 benchmark runner for TwinFeedbackNet vs baselines and ablations."""

from __future__ import annotations

import argparse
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
    fit_varpro_single,
)


ALL_SCENARIOS = (
    "main_hybrid",
    "low_n_hybrid",
    "mid_prior_add",
    "pure_denovo",
    "outlier_spike",
    "whole_label_perm",
)

ALL_METHODS = (
    "sgd_random",
    "sgd_prior_init",
    "frozen_prior_rrr",
    "varpro_single",
    "twin_no_feedback",
    "twin_no_surprise",
    "twin_no_abstraction",
    "twin_full",
    "oracle",
)


def run_method(prob, method: str):
    if method == "sgd_random":
        return fit_sgd_baseline(prob, use_priors=False, name=method)
    if method == "sgd_prior_init":
        return fit_sgd_baseline(prob, use_priors=True, name=method)
    if method == "frozen_prior_rrr":
        return fit_frozen_prior_rrr(prob, name=method)
    if method == "varpro_single":
        return fit_varpro_single(prob, name=method)
    if method == "twin_no_feedback":
        return fit_twin_feedback(prob, name=method, use_feedback_seed=False, use_surprise=False, use_abstraction=True)
    if method == "twin_no_surprise":
        return fit_twin_feedback(prob, name=method, use_feedback_seed=True, use_surprise=False, use_abstraction=True)
    if method == "twin_no_abstraction":
        return fit_twin_feedback(prob, name=method, use_feedback_seed=True, use_surprise=True, use_abstraction=False)
    if method == "twin_full":
        return fit_twin_feedback(prob, name=method, use_feedback_seed=True, use_surprise=True, use_abstraction=True)
    if method == "oracle":
        return fit_oracle(prob, name=method)
    raise ValueError(f"Unknown method: {method}")


def _run_seed_scenario(task: tuple[str, int, int]) -> list[dict[str, object]]:
    scenario, seed, n_train = task
    if scenario == "low_n_hybrid":
        prob = generate_problem(seed=seed, scenario="main_hybrid", n_train=768)
    else:
        prob = generate_problem(seed=seed, scenario=scenario, n_train=n_train)
    out = []
    for method in ALL_METHODS:
        if scenario == "pure_denovo" and method == "sgd_prior_init":
            continue
        fitted = run_method(prob, method)
        m = evaluate_model(prob, fitted)
        row: dict[str, object] = {"scenario": scenario, "seed": seed, "method": method}
        row.update(m)
        out.append(row)
    return out


def main() -> None:
    from concurrent.futures import ProcessPoolExecutor

    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=12, help="Number of paired seeds")
    ap.add_argument("--start-seed", type=int, default=61001)
    ap.add_argument("--n-train", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.start_seed, args.start_seed + args.seeds))

    rows: list[dict[str, object]] = []
    t_start = time.perf_counter()

    for scenario in ALL_SCENARIOS:
        tasks = [(scenario, seed, args.n_train) for seed in seeds]
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for seed_rows in ex.map(_run_seed_scenario, tasks):
                    rows.extend(seed_rows)
        else:
            for t in tasks:
                rows.extend(_run_seed_scenario(t))
        elapsed = time.perf_counter() - t_start
        print(f"[done] scenario={scenario} ({len(seeds)} seeds, elapsed={elapsed:.1f}s)", flush=True)

    # Save raw per-seed TSV
    fieldnames = list(rows[0].keys())
    raw_path = args.out_dir / "raw.tsv"
    with raw_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    # Compute aggregated mean +/- sd summary per (scenario, method)
    metric_keys = [k for k in fieldnames if k not in ("scenario", "seed", "method")]
    summary_rows: list[dict[str, object]] = []
    for scenario in ALL_SCENARIOS:
        for method in ALL_METHODS:
            sub = [r for r in rows if r["scenario"] == scenario and r["method"] == method]
            if not sub:
                continue
            srow: dict[str, object] = {"scenario": scenario, "method": method, "n_seeds": len(sub)}
            for k in metric_keys:
                vals = np.array([float(r[k]) for r in sub])
                srow[f"{k}_mean"] = float(np.mean(vals))
                srow[f"{k}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            summary_rows.append(srow)

    sum_path = args.out_dir / "summary.tsv"
    with sum_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(summary_rows)

    # Print concise comparison table
    for scenario in ALL_SCENARIOS:
        sc_n = 768 if scenario == "low_n_hybrid" else args.n_train
        print(f"\n=== {scenario} (n_seeds={len(seeds)}, n_train={sc_n}) ===")
        hdr = (
            f"{'method':20s} | {'MSE':>7s} | {'R2':>6s} | {'tot':>5s} | {'impP':>5s} | "
            f"{'rareM':>5s} | {'r@95':>5s} | {'priv':>5s} | {'decRMS':>6s} | {'dSpec':>5s} | "
            f"{'netSk':>6s} | {'wild':>5s} | {'sec':>5s}"
        )
        print(hdr)
        print("-" * len(hdr))
        for sr in summary_rows:
            if sr["scenario"] != scenario:
                continue
            print(
                f"{sr['method']:20s} | "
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
