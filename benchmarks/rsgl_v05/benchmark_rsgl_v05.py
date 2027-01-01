"""
benchmark_rsgl_v05.py
Master Reproducible Benchmark Runner for RSGL v0.5 (`rsgl-v05-theory-and-real-graphs`).

Runs ALL five experiments (Part A: Option 2 deeper theory across 5 fresh seeds; Part B: Option 1
deployment onto TWO real published scientific graph benchmarks with strict zero-leakage guardrails):
  - Exp 1 (V4_M3): Variance-Component Second-Moment EB vs. IndepOLS & SharedMean_EB on 0.6x & 0.35x SNR
  - Exp 2 (V4_M4a): Nonlinear Newton-IFT Equilibrium Adjoint (`NL1..NL3`, 5 seeds, Newton vs Picard speedup)
  - Exp 3 (V4_M1): Template-Free Universal Matrix-Contraction Discovery (3-cycle, 4-cycle square, 2-hop, null; 5 seeds)
  - Exp 4 (Real Domain 1): Rocklin MegaScale 3D Protein Residue Contact Graphs (strictly cluster-disjoint zero-shot)
  - Exp 5 (Real Domain 2): Published ISCAS-85 Digital Logic Circuit DAGs (zero-shot to 2,448-node `c6288`!)

Outputs:
  - `results/rsgl_v05_results.json`
  - `LEADERBOARD_RSGL_V05.tsv`
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from variance_component_eb import run_variance_component_trial
from nonlinear_ift_adjoint import run_nonlinear_ift_benchmark, verify_nonlinear_ift_vs_finite_diff
from template_free_discovery import run_template_free_discovery_experiment
from real_scientific_graphs import run_real_iscas85_circuit_benchmark, run_real_protein_megascale_benchmark

SEEDS = [7070, 18071, 22072, 31415, 27182]
RES_DIR = THIS_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def run_exp1_vc_eb() -> Dict[str, Any]:
    out: Dict[str, Any] = {"snr_0_6": {}, "snr_0_35_floor": {}}
    for mode in ("RandomSign_ZeroMean_CEx", "SharedSign_Correlated", "R5_PureNull"):
        out["snr_0_6"][mode] = {}
        for arm in ("IndepOLS_v03", "SharedMean_EB_v04", "VarianceComponent_EB_v05"):
            rs = [run_variance_component_trial(mode, arm, s, M_tasks=8, snr_scale=0.6) for s in SEEDS]
            out["snr_0_6"][mode][arm] = {
                "both_rate": float(np.mean([1.0 if x["both_recovered"] else 0.0 for x in rs])),
                "any_rate": float(np.mean([1.0 if x["any_recovered"] else 0.0 for x in rs])),
                "fwer": float(np.mean([1.0 if x["fwer"] else 0.0 for x in rs])),
                "r2_mean": float(np.mean([x["test_r2"] for x in rs])),
            }
    rs35 = [run_variance_component_trial("RandomSign_ZeroMean_CEx", "VarianceComponent_EB_v05", s, M_tasks=8, snr_scale=0.35) for s in SEEDS]
    out["snr_0_35_floor"]["VarianceComponent_EB_v05"] = {
        "both_rate": float(np.mean([1.0 if x["both_recovered"] else 0.0 for x in rs35])),
        "any_rate": float(np.mean([1.0 if x["any_recovered"] else 0.0 for x in rs35])),
        "r2_mean": float(np.mean([x["test_r2"] for x in rs35])),
    }
    return out


def run_exp2_nonlinear_ift() -> Dict[str, Any]:
    chk = verify_nonlinear_ift_vs_finite_diff(7070)
    runs = [run_nonlinear_ift_benchmark(s) for s in SEEDS]
    regs: Dict[str, Any] = {}
    for k in ("NL1_PreNonlinearEq_Cycle", "NL2_PreNonlinearEq_DegScale", "NL3_NonlinearEq_Null"):
        regs[k] = {
            "r2_mean": float(np.mean([r[k]["test_r2"] for r in runs])),
            "injected_rate": float(np.mean([1.0 if r[k]["injected"] else 0.0 for r in runs])),
            "solve_rate": float(np.mean([1.0 if r[k]["solved"] else 0.0 for r in runs])),
            "work_mean": float(np.mean([r[k]["work"] for r in runs])),
        }
    return {"finite_diff_and_newton": chk, "regimes": regs}


def run_exp3_template_free() -> Dict[str, Any]:
    runs = [run_template_free_discovery_experiment(s) for s in SEEDS]
    out: Dict[str, Any] = {}
    for k in ("T_Hidden_3CycleCurl", "T_Hidden_4CycleSquare", "T_Hidden_2HopCurvature", "T_PureNoiseNull"):
        out[k] = {
            "discovered_rate": float(np.mean([1.0 if r[k]["discovered"] else 0.0 for r in runs])),
            "exact_support_rate": float(np.mean([1.0 if r[k]["exact_support"] else 0.0 for r in runs])),
            "r2_mean": float(np.mean([r[k]["test_r2"] for r in runs])),
            "sample_terms": runs[0][k]["terms"],
            "setup_work_mean": float(np.mean([r[k]["setup_work"] for r in runs])),
        }
    return out


def write_leaderboard(data: Dict[str, Any]) -> Path:
    lines = ["# RSGL v0.5 Benchmark Leaderboard (Part A: 5 Fresh Seeds Theory + Part B: Real Scientific Graphs)"]

    lines.append("\n## Exp 1 (V4_M3): Variance-Component EB at Ultra-Weak 0.6x SNR (M=8)")
    lines.append("Mode\tArm\tBoth_Rec\tAny_Rec\tFWER\tR2_Mean")
    for mode, md in data["exp1_variance_component_eb"]["snr_0_6"].items():
        for arm, d in md.items():
            lines.append(f"{mode}\t{arm}\t{100*d['both_rate']:.0f}%\t{100*d['any_rate']:.0f}%\t{100*d['fwer']:.0f}%\t{d['r2_mean']:+.4f}")

    e2 = data["exp2_nonlinear_ift"]
    chk = e2["finite_diff_and_newton"]
    lines.append(f"\n## Exp 2 (V4_M4a): Nonlinear Newton-IFT Equilibrium (err={chk['nonlinear_ift_max_err']:.2e}, Newton={chk['newton_iters']} vs Picard={chk['picard_iters']} -> {chk['newton_speedup_ratio']}x)")
    lines.append("Regime\tR2_Mean\tInjected\tSolve_Rate\tWork_Mean")
    for k, d in e2["regimes"].items():
        lines.append(f"{k}\t{d['r2_mean']:+.4f}\t{100*d['injected_rate']:.0f}%\t{100*d['solve_rate']:.0f}%\t{d['work_mean']:.0f}")

    lines.append("\n## Exp 3 (V4_M1): Template-Free Universal k-Body Tensor Discovery")
    lines.append("Target\tDisc\tExactSupport\tTest_R2\tSample_Terms")
    for k, d in data["exp3_template_free_discovery"].items():
        lines.append(f"{k}\t{100*d['discovered_rate']:.0f}%\t{100*d['exact_support_rate']:.0f}%\t{d['r2_mean']:+.4f}\t{d['sample_terms']}")

    e4 = data["exp4_real_megascale_proteins"]
    lines.append(f"\n## Exp 4 (Real Domain 1): Rocklin MegaScale 3D Protein Contact Graphs (Cluster-Disjoint {e4['n_train_proteins']}/{e4['n_val_proteins']}/{e4['n_test_proteins']} proteins)")
    lines.append("Task\tModel\tSpearman_Mean\tCI95\tMAE_kcal\tPooled_R2")
    for task_k in ("site_vulnerability_graph_field", "mutation_zero_shot_ddg"):
        for mk, d in e4[task_k].items():
            lines.append(f"{task_k}\t{mk}\t{d['per_protein_spearman_mean']:.4f}\t[{d['spearman_ci95_lo']:.3f},{d['spearman_ci95_hi']:.3f}]\t{d['per_protein_mae_kcal']:.4f}\t{d['pooled_r2']:+.4f}")

    e5 = data["exp5_real_iscas85_circuits"]
    lines.append("\n## Exp 5 (Real Domain 2): Published ISCAS-85 Digital Logic Circuits (Zero-Shot to 1,719-gate c3540 & 2,448-node c6288)")
    lines.append("Model\tTest_R2\tTest_MAE\tTest_Spearman")
    for mk, d in e5["arms"].items():
        lines.append(f"{mk}\t{d['test_r2']:+.4f}\t{d['test_mae']:.4f}\t{d['test_spearman']:.4f}")

    p = THIS_DIR / "LEADERBOARD_RSGL_V05.tsv"
    p.write_text("\n".join(lines) + "\n")
    return p


def main() -> None:
    t0 = time.perf_counter()
    data = {
        "seeds": SEEDS,
        "exp1_variance_component_eb": run_exp1_vc_eb(),
        "exp2_nonlinear_ift": run_exp2_nonlinear_ift(),
        "exp3_template_free_discovery": run_exp3_template_free(),
        "exp4_real_megascale_proteins": run_real_protein_megascale_benchmark(7070),
        "exp5_real_iscas85_circuits": run_real_iscas85_circuit_benchmark(7070),
    }
    data["wall_seconds"] = round(time.perf_counter() - t0, 2)
    jp = RES_DIR / "rsgl_v05_results.json"
    jp.write_text(json.dumps(data, indent=2))
    tp = write_leaderboard(data)
    print(f"RSGL v0.5 benchmark finished in {data['wall_seconds']:.2f}s -> {jp} & {tp}")


if __name__ == "__main__":
    main()
