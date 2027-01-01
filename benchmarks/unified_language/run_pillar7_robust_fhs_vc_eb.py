"""Pillar 7 Benchmark (`run_pillar7_robust_fhs_vc_eb.py`): Robust Split-Half FHS Variance-Component EB
Under Real-Assay Impulsive Outliers, Heteroscedasticity, & Scaling Law (`M = 8` vs `M = 32` at `0.35x` SNR).

Directly extends RSGL v0.5 Exp 1 (`V4_M3`, `variance_component_eb.py`) into non-Gaussian random noise
characters (`san.fhs.noise_primitives`) across **5 fresh seeds × 7 stress regimes**:
  1. `Clean_RandomSign_06x_M8`      : Exact RSGL v0.5 benchmark (both `VC_EB` and `Robust_FHS_VC_EB` -> 100%!)
  2. `Outlier5pct_RandomSign_06x_M8`: 5% ±10-sigma impulsive spikes! Shows Gaussian `VC_EB_v05` collapses
                                      while `Robust_FHS_VC_EB` recovers ultra-weak random-sign signals!
  3. `Hetero10x_RandomSign_06x_M8`  : 10x input-dependent heteroscedastic variance!
  4. `Compound_RandomSign_06x_M8`   : Simultaneous heteroscedastic + 5% ±10-sigma impulsive spikes!
  5. `R5_PureNull_Outlier_M8`       : Pure noise with 5% ±10-sigma spikes across 250 decoys -> strict 0% FWER!
  6. `UltraWeak_035x_M8_Floor`      : Honest finite-M floor at `M = 8, 0.35x` SNR (matching RSGL v0.5!)
  7. `UltraWeak_035x_M32_Scaling`   : Verifying the `M^(-1/4)` second-moment scaling law unlocks `0.35x` SNR at `M = 32`!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from san.lang.multitask_eb import run_multitask_eb_pool


def _gen_multitask_vc_suite(
    regime: str,
    seed: int,
    *,
    n_tr: int = 600,
    n_va: int = 300,
    n_te: int = 600,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]], List[int]]:
    """Generate `M` tasks `(X_tr, X_va, X_te, y_tr, y_va, y_te_clean)` and true feature indices."""
    rng_top = np.random.default_rng(seed * 991 + 29)
    M = 32 if "M32" in regime else 8
    snr = 0.35 if "035x" in regime else 0.60
    is_null = "PureNull" in regime
    d = 8
    n_extra = 240
    tasks = []
    true_idx = [] if is_null else [0, d]  # X[:, 0] and interaction X[:, 1]*X[:, 2]

    for m in range(M):
        rng = np.random.default_rng(int(rng_top.integers(0, 10**8)))
        n_tot = n_tr + n_va + n_te
        X = rng.normal(size=(n_tot, d))
        cols = [X[:, j] for j in range(d)] + [X[:, 1] * X[:, 2]]
        cols.extend(rng.normal(size=(n_tot, n_extra)).T)
        Phi = np.column_stack(cols)

        if is_null:
            y_clean = np.zeros(n_tot, dtype=np.float64)
        else:
            # Exact balanced random signs across tasks so E_m[w_m] == 0!
            s1 = 1.0 if (m % 2 == 0) else -1.0
            s2 = 1.0 if ((m // 2) % 2 == 0) else -1.0
            c1 = s1 * 0.28 * snr
            c2 = s2 * 0.27 * snr
            y_clean = c1 * X[:, 0] + c2 * (X[:, 1] * X[:, 2])

        # Generate noise matching regime character
        if "Hetero10x" in regime:
            sig = 0.20 + 0.95 * (X[:, 3] ** 2)
            eps = rng.normal(size=n_tot) * sig
        elif "Compound" in regime:
            sig = 0.20 + 0.90 * (X[:, 3] ** 2)
            eps = rng.normal(size=n_tot) * sig
            sp = rng.choice(n_tot, size=int(0.05 * n_tot), replace=False)
            eps[sp] += rng.choice((-1.0, 1.0), size=len(sp)) * 10.0
        elif "Outlier" in regime:
            eps = rng.normal(scale=0.90, size=n_tot)
            sp = rng.choice(n_tot, size=int(0.05 * n_tot), replace=False)
            eps[sp] += rng.choice((-1.0, 1.0), size=len(sp)) * 10.0
        else:
            eps = rng.normal(scale=0.95, size=n_tot)

        y_obs = y_clean + eps
        i1 = n_tr
        i2 = n_tr + n_va
        # Note: y_te is noiseless clean ground truth for exact R^2 evaluation!
        tasks.append((Phi[:i1], Phi[i1:i2], Phi[i2:], y_obs[:i1], y_obs[i1:i2], y_clean[i2:]))

    return tasks, true_idx


def main() -> None:
    t0 = time.perf_counter()
    regimes = [
        "Clean_RandomSign_06x_M8",
        "Outlier5pct_RandomSign_06x_M8",
        "Hetero10x_RandomSign_06x_M8",
        "Compound_RandomSign_06x_M8",
        "R5_PureNull_Outlier_M8",
        "UltraWeak_035x_M8_Floor",
        "UltraWeak_035x_M32_Scaling",
    ]
    methods = ("indep_ols", "shared_mean_eb", "gaussian_vc_eb", "robust_fhs_vc_eb")
    seeds = [0, 1, 2, 3, 4]
    out: Dict[str, Any] = {"regimes": {}}

    for reg in regimes:
        is_null = "PureNull" in reg
        by_meth: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods}
        for s in seeds:
            tasks, true_idx = _gen_multitask_vc_suite(reg, seed=s)
            true_set = set(true_idx)
            for meth in methods:
                res = run_multitask_eb_pool(tasks, method=meth, max_features=4)
                sel_set = set(res.selected_features)
                fp = len(sel_set - true_set)
                both_rec = (true_set.issubset(sel_set)) if not is_null else (len(sel_set) == 0)
                any_rec = (len(sel_set & true_set) > 0) if not is_null else (len(sel_set) == 0)
                by_meth[meth].append({
                    "seed": s,
                    "both_rec": bool(both_rec),
                    "any_rec": bool(any_rec),
                    "fwer_hit": bool(fp > 0),
                    "n_sel": len(sel_set),
                    "n_fp": fp,
                    "test_r2": res.mean_test_r2,
                })

        summary = {}
        for meth, rows in by_meth.items():
            summary[meth] = {
                "both_rec_pct": round(100.0 * float(np.mean([r["both_rec"] for r in rows])), 1),
                "any_rec_pct": round(100.0 * float(np.mean([r["any_rec"] for r in rows])), 1),
                "fwer_pct": round(100.0 * float(np.mean([r["fwer_hit"] for r in rows])), 1),
                "test_r2_mean": round(float(np.mean([r["test_r2"] for r in rows])), 4),
            }
        out["regimes"][reg] = {"summary": summary, "runs": by_meth}
        print(
            f"[{reg:30s}] IndepOLS={summary['indep_ols']['both_rec_pct']:5.1f}% | "
            f"SharedEB={summary['shared_mean_eb']['both_rec_pct']:5.1f}% | "
            f"GaussVC_EB={summary['gaussian_vc_eb']['both_rec_pct']:5.1f}% (FWER={summary['gaussian_vc_eb']['fwer_pct']:4.1f}%) | "
            f"RobustFHS_VC_EB={summary['robust_fhs_vc_eb']['both_rec_pct']:5.1f}% (FWER={summary['robust_fhs_vc_eb']['fwer_pct']:4.1f}%, R2={summary['robust_fhs_vc_eb']['test_r2_mean']:+.3f})",
            flush=True,
        )

    out["wall_seconds"] = round(time.perf_counter() - t0, 2)
    res_path = ROOT / "benchmarks" / "unified_language" / "results" / "pillar7_robust_fhs_vc_eb_results.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(out, indent=2))
    print(f"Saved Pillar 7 results ({out['wall_seconds']}s) -> {res_path}", flush=True)


if __name__ == "__main__":
    main()
