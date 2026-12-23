"""Paired seed-level comparison and bootstrap 95% interval audit for Track 1 results."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import numpy as np


COMPARISONS = [
    ("twin_full", "sgd_prior_init"),
    ("twin_full", "sgd_random"),
    ("twin_full", "frozen_prior_rrr"),
    ("twin_full", "varpro_single"),
    ("twin_full", "twin_no_feedback"),
    ("twin_full", "twin_no_surprise"),
    ("twin_full", "twin_no_abstraction"),
]

METRICS = [
    ("clean_mse", -1),          # -1 means lower is better
    ("rare_missing_rec", +1),
    ("rare_sens_spec95", +1),
    ("imp_prior_rec", +1),
    ("priv_rec", +1),
    ("decoy_rms", -1),
    ("rare_net_skill", +1),
    ("wild_rate", -1),
]


def bootstrap_ci(diffs: np.ndarray, n_boot: int = 5000, seed: int = 20261223) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = np.mean(diffs[idx], axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_tsv", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    with args.raw_tsv.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    scenarios = sorted({r["scenario"] for r in rows})
    by_key = {(r["scenario"], int(r["seed"]), r["method"]): r for r in rows}

    paired_rows = []
    for sc in scenarios:
        seeds = sorted({int(r["seed"]) for r in rows if r["scenario"] == sc})
        for a, b in COMPARISONS:
            valid_seeds = [s for s in seeds if (sc, s, a) in by_key and (sc, s, b) in by_key]
            if not valid_seeds:
                continue
            for metric, direction in METRICS:
                va = np.array([float(by_key[(sc, s, a)][metric]) for s in valid_seeds])
                vb = np.array([float(by_key[(sc, s, b)][metric]) for s in valid_seeds])
                diff = va - vb
                better = diff * direction > 1e-12
                worse = diff * direction < -1e-12
                lo, hi = bootstrap_ci(diff)
                paired_rows.append({
                    "scenario": sc,
                    "method_a": a,
                    "method_b": b,
                    "metric": metric,
                    "n_seeds": len(valid_seeds),
                    "mean_a": float(np.mean(va)),
                    "mean_b": float(np.mean(vb)),
                    "diff_mean": float(np.mean(diff)),
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "wins": int(np.sum(better)),
                    "ties": int(len(valid_seeds) - np.sum(better) - np.sum(worse)),
                    "losses": int(np.sum(worse)),
                })

    out_path = args.out or args.raw_tsv.with_name("paired.tsv")
    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(paired_rows)

    print(f"Wrote {len(paired_rows)} paired contrasts to {out_path}")
    for sc in scenarios:
        print(f"\n--- Paired contrasts: {sc} (twin_full vs comparators) ---")
        for pr in paired_rows:
            if pr["scenario"] == sc and pr["metric"] in ("clean_mse", "rare_sens_spec95", "decoy_rms", "rare_net_skill"):
                print(
                    f"  vs {pr['method_b']:20s} | {pr['metric']:16s} | "
                    f"{pr['mean_a']:7.3f} vs {pr['mean_b']:7.3f} | "
                    f"diff={pr['diff_mean']:+7.3f} [{pr['ci_lo']:+7.3f}, {pr['ci_hi']:+7.3f}] | "
                    f"W/T/L={pr['wins']}/{pr['ties']}/{pr['losses']}"
                )


if __name__ == "__main__":
    main()
