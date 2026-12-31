"""
benchmark_reasoning_blocked.py
Complete 5-seed benchmark suite for Reasoning-Error-Blocked Discoveries
(directly grounded in san/advisers/reasoning_helper.py: F46, F43, F06, F34, F44, F45, F47, F03).

Outputs:
  - results/reasoning_blocked_results.json
  - LEADERBOARD.tsv
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from challenge1_f46_background_shell import run_f46_episode
from challenge2_f06_f34_f45_fog import run_f06_f34_f45_episode
from challenge3_f44_f47_tails_bandwidth import (
    run_f44_heavy_tail_episode,
    run_f47_bandwidth_episode,
)

SEEDS = [7070, 18071, 22072, 31415, 27182]
RES_DIR = THIS_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def run_all_challenges() -> Dict[str, Any]:
    t0 = time.perf_counter()
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Running Reasoning-Blocked Discovery Suite on {dev_name} across {len(SEEDS)} fresh seeds...", flush=True)

    # --- Challenge 1: F46 Raw-Space Background Hypersphere Subtraction (d = 32..512 + F03 Null) ---
    dims = [32, 64, 128, 256, 512]
    c1_sweep = []
    for d in dims:
        ep_rows = [run_f46_episode(ambient_dim=d, seed=s + d * 13) for s in SEEDS]
        null_rows = [run_f46_episode(ambient_dim=d, seed=s + d * 97, null_signal=True) for s in SEEDS]
        c1_sweep.append({
            "ambient_dim": d,
            "bg_shell_energy_2ds2": ep_rows[0]["bg_shell_energy_2ds2"],
            "mean_est_rank": float(np.mean([r["est_rank"] for r in ep_rows])),
            "graph_auroc_raw_rbf": float(np.mean([r["graph_auroc_raw_rbf"] for r in ep_rows])),
            "graph_auroc_raw_dist": float(np.mean([r["graph_auroc_raw_dist"] for r in ep_rows])),
            "graph_auroc_f46": float(np.mean([r["graph_auroc_f46"] for r in ep_rows])),
            "energy_r2_naive": float(np.mean([r["energy_r2_naive"] for r in ep_rows])),
            "energy_r2_post_debias": float(np.mean([r["energy_r2_post_debias"] for r in ep_rows])),
            "energy_r2_mlp_raw": float(np.mean([r["energy_r2_mlp_raw"] for r in ep_rows])),
            "energy_r2_f46": float(np.mean([r["energy_r2_f46"] for r in ep_rows])),
            "energy_rmse_naive": float(np.mean([r["energy_rmse_naive"] for r in ep_rows])),
            "energy_rmse_post_debias": float(np.mean([r["energy_rmse_post_debias"] for r in ep_rows])),
            "energy_rmse_mlp_raw": float(np.mean([r["energy_rmse_mlp_raw"] for r in ep_rows])),
            "energy_rmse_f46": float(np.mean([r["energy_rmse_f46"] for r in ep_rows])),
            "f46_theta_rbf_err": float(np.mean([r["f46_theta_rbf_err"] for r in ep_rows])),
            "null_fp_of_5": int(sum(1 for r in null_rows if r["null_false_positive"])),
        })
    print("  [Ch 1 F46] Energy R^2 (Naive | PostDebias | MLP | F46):",
          [(r["ambient_dim"], round(r["energy_r2_naive"], 3), round(r["energy_r2_post_debias"], 3),
            round(r["energy_r2_mlp_raw"], 3), round(r["energy_r2_f46"], 3), f"NullFP={r['null_fp_of_5']}/5") for r in c1_sweep], flush=True)
    print("  [Ch 1 F46] Graph AUROC (RawRBF | F46):",
          [(r["ambient_dim"], round(r["graph_auroc_raw_rbf"], 3), round(r["graph_auroc_f46"], 3)) for r in c1_sweep], flush=True)

    # --- Challenge 2: F06 + F34 + F45 Formal Fog (Rare Zero-Marginal Mechanism C + F03 Null) ---
    c2_sig = [run_f06_f34_f45_episode(seed=s, has_hidden_mech_c=True) for s in SEEDS]
    c2_null = [run_f06_f34_f45_episode(seed=s + 555, has_hidden_mech_c=False) for s in SEEDS]

    def _agg_c2(rows: List[Dict[str, Any]], key: str) -> Dict[str, float]:
        return {
            "r2": float(np.mean([r[key]["r2"] for r in rows])),
            "rmse": float(np.mean([r[key]["rmse"] for r in rows])),
            "q99_err": float(np.mean([r[key]["q99_err"] for r in rows])),
            "cat_rate_gt1": float(np.mean([r[key]["cat_rate_gt1"] for r in rows])),
            "rare_rmse": float(np.mean([r[key]["rare_rmse"] for r in rows])),
            "bulk_rmse": float(np.mean([r[key]["bulk_rmse"] for r in rows])),
        }

    c2_summary = {
        "exact_mech_c_pct": 100.0 * float(np.mean([r["exact_mech_c_recovered"] for r in c2_sig])),
        "mean_max_marginal_r2": float(np.mean([r["max_marginal_corr_r2"] for r in c2_sig])),
        "mean_discovered_coef": float(np.mean([r["discovered_coef"] for r in c2_sig if r["discovered_rare"]])) if any(r["discovered_rare"] for r in c2_sig) else 0.0,
        "null_false_triggers_of_5": int(sum(1 for r in c2_null if r["discovered_rare"])),
        "global_A": _agg_c2(c2_sig, "global_A"),
        "ofat_marginal": _agg_c2(c2_sig, "ofat_marginal"),
        "global_interaction": _agg_c2(c2_sig, "global_interaction"),
        "hasa_full": _agg_c2(c2_sig, "hasa_full"),
    }
    print("  [Ch 2 F06+F34+F45] Exact Mech C:", f"{c2_summary['exact_mech_c_pct']:.0f}% | NullFP={c2_summary['null_false_triggers_of_5']}/5 |",
          "Rare RMSE:", {k: round(c2_summary[k]["rare_rmse"], 3) for k in ["global_A", "ofat_marginal", "global_interaction", "hasa_full"]},
          "| q99:", {k: round(c2_summary[k]["q99_err"], 3) for k in ["global_A", "hasa_full"]}, flush=True)

    # --- Challenge 3A: F44 Heavy-Tail Auto-Hardening vs Clean Gaussian ---
    c3a_heavy = [run_f44_heavy_tail_episode(seed=s, heavy_tail=True) for s in SEEDS]
    c3a_clean = [run_f44_heavy_tail_episode(seed=s + 333, heavy_tail=False) for s in SEEDS]
    c3a_summary = {
        "heavy_tail": {
            "f44_trigger_pct": 100.0 * float(np.mean([r["f44_triggered"] for r in c3a_heavy])),
            "mean_kurtosis": float(np.mean([r["excess_kurtosis"] for r in c3a_heavy])),
            "ols_D_rel_err": float(np.mean([r["ols_rel_err"] for r in c3a_heavy])),
            "f44_D_rel_err": float(np.mean([r["f44_rel_err"] for r in c3a_heavy])),
            "conservation_err": float(np.mean([r["conservation_err"] for r in c3a_heavy])),
        },
        "clean_gaussian": {
            "f44_trigger_pct": 100.0 * float(np.mean([r["f44_triggered"] for r in c3a_clean])),
            "ols_D_rel_err": float(np.mean([r["ols_rel_err"] for r in c3a_clean])),
            "f44_D_rel_err": float(np.mean([r["f44_rel_err"] for r in c3a_clean])),
        },
    }
    print("  [Ch 3A F44] Heavy-Tail D err (OLS vs F44):",
          round(c3a_summary["heavy_tail"]["ols_D_rel_err"], 4), "vs", round(c3a_summary["heavy_tail"]["f44_D_rel_err"], 4),
          "| Clean Gaussian F44 trigger:", f"{c3a_summary['clean_gaussian']['f44_trigger_pct']:.0f}%", flush=True)

    # --- Challenge 3B: F47 Max-Entropy 50/50 Query Bandwidth on Sparse 6% Ring ---
    budgets = (20, 40, 80)
    c3b_rows = [run_f47_bandwidth_episode(seed=s, query_budgets=budgets) for s in SEEDS]
    c3b_summary = {
        "true_support_fraction": float(np.mean([r["true_support_fraction"] for r in c3b_rows])),
        "uniform_pos_rate": float(np.mean([r["uniform_pos_rate"] for r in c3b_rows])),
        "f47_pos_rate": float(np.mean([r["f47_pos_rate"] for r in c3b_rows])),
        "uniform_bits_per_query": float(np.mean([r["uniform_bits_per_query"] for r in c3b_rows])),
        "f47_bits_per_query": float(np.mean([r["f47_bits_per_query"] for r in c3b_rows])),
        "uniform_iou_by_q": {str(q): float(np.mean([r["uniform_iou_by_q"][q] for r in c3b_rows])) for q in budgets},
        "f47_iou_by_q": {str(q): float(np.mean([r["f47_iou_by_q"][q] for r in c3b_rows])) for q in budgets},
    }
    print("  [Ch 3B F47] Bits/query (Unif vs F47):",
          round(c3b_summary["uniform_bits_per_query"], 3), "vs", round(c3b_summary["f47_bits_per_query"], 3),
          "| IoU@Q:", c3b_summary["uniform_iou_by_q"], "vs", c3b_summary["f47_iou_by_q"], flush=True)

    wall_s = time.perf_counter() - t0
    out = {
        "device": dev_name,
        "seeds": SEEDS,
        "total_wall_s": round(wall_s, 2),
        "challenge1_f46": c1_sweep,
        "challenge2_f06_f34_f45": c2_summary,
        "challenge3a_f44": c3a_summary,
        "challenge3b_f47": c3b_summary,
    }
    res_path = RES_DIR / "reasoning_blocked_results.json"
    res_path.write_text(json.dumps(out, indent=2))

    # Write LEADERBOARD.tsv
    c1_hi = c1_sweep[-1]
    lb = [
        "challenge\tarm\tprimary_metric\tsecondary_metric\tsafety_or_null",
        f"Ch1_F46_d{c1_hi['ambient_dim']}\tHASA_F46_RawShellSub\tR2={c1_hi['energy_r2_f46']:.4f}\tGraphAUROC={c1_hi['graph_auroc_f46']:.4f}\tNullFP={c1_hi['null_fp_of_5']}/5",
        f"Ch1_F46_d{c1_hi['ambient_dim']}\tNaive_NonlinearFirst\tR2={c1_hi['energy_r2_naive']:.4f}\tGraphAUROC={c1_hi['graph_auroc_raw_rbf']:.4f}\t-",
        f"Ch1_F46_d{c1_hi['ambient_dim']}\tAblate_PostTransformDebias\tR2={c1_hi['energy_r2_post_debias']:.4f}\tGraphAUROC={c1_hi['graph_auroc_raw_rbf']:.4f}\t-",
        f"Ch1_F46_d{c1_hi['ambient_dim']}\tBaseline_MLP_Raw\tR2={c1_hi['energy_r2_mlp_raw']:.4f}\t-\t-",
        f"Ch2_FormalFog\tHASA_F06_F34_F45_Full\tRareRMSE={c2_summary['hasa_full']['rare_rmse']:.4f}\tq99={c2_summary['hasa_full']['q99_err']:.4f}\tExact={c2_summary['exact_mech_c_pct']:.0f}%|NullFP={c2_summary['null_false_triggers_of_5']}/5",
        f"Ch2_FormalFog\tGlobalA_F45_Blind\tRareRMSE={c2_summary['global_A']['rare_rmse']:.4f}\tq99={c2_summary['global_A']['q99_err']:.4f}\tBulkR2={c2_summary['global_A']['r2']:.3f}",
        f"Ch2_FormalFog\tOFAT_Marginal_F34_Blind\tRareRMSE={c2_summary['ofat_marginal']['rare_rmse']:.4f}\tq99={c2_summary['ofat_marginal']['q99_err']:.4f}\tMaxMargR2={c2_summary['mean_max_marginal_r2']:.4f}",
        f"Ch2_FormalFog\tGlobalInteraction_F06_Blind\tRareRMSE={c2_summary['global_interaction']['rare_rmse']:.4f}\tq99={c2_summary['global_interaction']['q99_err']:.4f}\tBulkRMSE={c2_summary['global_interaction']['bulk_rmse']:.3f}",
        f"Ch3A_F44_HeavyTail\tHASA_F44_AutoHarden\tD_RelErr={c3a_summary['heavy_tail']['f44_D_rel_err']:.4f}\tConsErr={c3a_summary['heavy_tail']['conservation_err']:.2e}\tCleanTrigger={c3a_summary['clean_gaussian']['f44_trigger_pct']:.0f}%",
        f"Ch3A_F44_HeavyTail\tNaive_Gaussian_OLS\tD_RelErr={c3a_summary['heavy_tail']['ols_D_rel_err']:.4f}\t-\t-",
        f"Ch3B_F47_Bandwidth\tHASA_F47_50_50_Boundary\tIoU@80={c3b_summary['f47_iou_by_q']['80']:.4f}\tBits/Q={c3b_summary['f47_bits_per_query']:.3f}\tp_hit={c3b_summary['f47_pos_rate']:.3f}",
        f"Ch3B_F47_Bandwidth\tUniform_Random_Queries\tIoU@80={c3b_summary['uniform_iou_by_q']['80']:.4f}\tBits/Q={c3b_summary['uniform_bits_per_query']:.3f}\tp_hit={c3b_summary['uniform_pos_rate']:.3f}",
    ]
    (THIS_DIR / "LEADERBOARD.tsv").write_text("\n".join(lb) + "\n")
    print(f"Done in {wall_s:.2f}s -> {res_path}", flush=True)
    return out


if __name__ == "__main__":
    run_all_challenges()
