"""
benchmark_writer_reader_loops.py
Complete 4-experiment x 5-fresh-seed benchmark suite for Iterated Math <-> Graph Writer-Reader Loops:
  - Exp. 1: 12-Model x 8-Hop Clean Loop Benchmark (v1 Naive vs. v2 Debugged Canonical)
  - Exp. 2: Noisy Finite Loops (RG Phase Transition on Hodge Curl + Chaotic Lorenz Law vs Trajectory)
  - Exp. 3: Wolfram-Style Gauge Confluence (Syntactically Distinct Twins -> Identical Canonical Graph)
  - Exp. 4: Does the Fixed-Point Pattern Help the Writer? (Controlled Same-Reader Writer Ablation)

Outputs:
  - results/writer_reader_loops_results.json
  - LEADERBOARD.tsv
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from math_graph_ir import (
    MathModel,
    MathTerm,
    build_12_model_zoo,
    evaluate_model_distance,
)
from writer_reader_v1_v2 import (
    GraphToMathReader,
    MathToGraphWriter,
    run_writer_reader_loop,
)

SEEDS = [7070, 18071, 22072, 31415, 27182]
RES_DIR = THIS_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def run_exp1_12model_8hop() -> Dict[str, Any]:
    """Exp. 1: All 12 models x 8 hops x 5 seeds comparing v1 (naive) vs v2 (debugged canonical)."""
    w1, r1 = MathToGraphWriter("v1"), GraphToMathReader("v1")
    w2, r2 = MathToGraphWriter("v2", boundary_aware=True), GraphToMathReader("v2")

    model_ids = list(build_12_model_zoo(seed=SEEDS[0]).keys())
    by_model: Dict[str, Any] = {}

    for mid in model_ids:
        v1_runs, v2_runs = [], []
        for s in SEEDS:
            zoo = build_12_model_zoo(seed=s)
            m = zoo[mid]
            v1_runs.append(run_writer_reader_loop(m, w1, r1, n_hops=8, noise_sigma=0.0, seed=s))
            v2_runs.append(run_writer_reader_loop(m, w2, r2, n_hops=8, noise_sigma=0.0, seed=s))

        def _agg(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
            fp_pct = 100.0 * float(np.mean([r["regime"] == "EXACT_FIXED_POINT" for r in runs]))
            div_pct = 100.0 * float(np.mean([r["regime"] == "DIVERGENT_OR_COLLAPSED" for r in runs]))
            hop_curve = [float(np.mean([r["history"][h]["behav_err_vs_m0"] for r in runs])) for h in range(8)]
            return {
                "hop1_err": float(np.mean([r["hop1_err"] for r in runs])),
                "hop2_idemp": float(np.mean([r["hop2_idempotence_defect"] for r in runs])),
                "hop8_err": float(np.mean([r["hop8_err"] for r in runs])),
                "hop8_traj_rmse": float(np.mean([r["hop8_traj_rmse"] for r in runs])),
                "hop8_inv_err": float(np.mean([r["hop8_invariant_err"] for r in runs])),
                "init_graph_size": float(np.mean([r["initial_graph_size"] for r in runs])),
                "final_graph_size": float(np.mean([r["final_graph_size"] for r in runs])),
                "fixed_point_pct": fp_pct,
                "divergent_pct": div_pct,
                "hop_curve_err": hop_curve,
                "sample_final_eq": runs[0]["final_eq"],
            }

        by_model[mid] = {"v1": _agg(v1_runs), "v2": _agg(v2_runs)}

    v1_fp_total = sum(1 for mid in model_ids if by_model[mid]["v1"]["fixed_point_pct"] >= 80.0)
    v2_fp_total = sum(1 for mid in model_ids if by_model[mid]["v2"]["fixed_point_pct"] >= 80.0)
    v1_div_total = sum(1 for mid in model_ids if by_model[mid]["v1"]["divergent_pct"] >= 80.0)
    v2_div_total = sum(1 for mid in model_ids if by_model[mid]["v2"]["divergent_pct"] >= 80.0)
    return {
        "n_models": len(model_ids),
        "v1_fixed_point_models": v1_fp_total,
        "v2_fixed_point_models": v2_fp_total,
        "v1_divergent_models": v1_div_total,
        "v2_divergent_models": v2_div_total,
        "by_model": by_model,
    }


def run_exp2_noisy_rg_and_chaos() -> Dict[str, Any]:
    """Exp. 2: Noisy 8-hop loops showing:
      (2A) RG noise-ball phase transition on M07 Hodge curl (sub-noise -> 0, supra-noise -> fixed point),
      (2B) Lorenz chaos at sigma=0.015: governing ODE law stays accurate while 12s trajectory diverges!
      (2C) Noisy 8-hop robustness on M01, M02, M03, M05, M06."""
    w2, r2 = MathToGraphWriter("v2", boundary_aware=True), GraphToMathReader("v2")

    # 2A: Hodge Curl RG Phase Transition at edge noise sigma = 0.08 across gamma in [0.0, 0.12, 0.35, 1.20]
    rg_rows = []
    for gamma in [0.0, 0.12, 0.35, 1.20]:
        curl_surv_h1, curl_surv_h8, err_h8 = [], [], []
        for s in SEEDS:
            m_base = build_12_model_zoo(seed=s)["M07_HodgePotentialCurl"]
            f_grad = np.asarray(m_base.params["f_grad"], dtype=np.float64)
            f_curl_u = np.asarray(m_base.params["f_curl"], dtype=np.float64)
            f_curl_u = f_curl_u / max(float(np.linalg.norm(f_curl_u)), 1e-9)
            f_c = gamma * f_curl_u
            m_g = copy.deepcopy(m_base)
            m_g.params["f_curl"] = f_c.tolist()
            m_g.params["f_total"] = (f_grad + f_c).tolist()
            m_g.params["curl_norm"] = float(gamma)

            out = run_writer_reader_loop(m_g, w2, r2, n_hops=8, noise_sigma=0.08, seed=s)
            # Check whether curl survived (curl_norm > 0 in final_eq)
            h1_has_curl = "||curl||=0.000" not in out["history"][0]["equation"]
            h8_has_curl = "||curl||=0.000" not in out["history"][-1]["equation"]
            curl_surv_h1.append(1.0 if h1_has_curl else 0.0)
            curl_surv_h8.append(1.0 if h8_has_curl else 0.0)
            err_h8.append(out["hop8_err"])
        rg_rows.append({
            "gamma_curl": gamma,
            "noise_sigma": 0.08,
            "hop1_curl_survived_pct": 100.0 * float(np.mean(curl_surv_h1)),
            "hop8_curl_survived_pct": 100.0 * float(np.mean(curl_surv_h8)),
            "hop8_behav_err": float(np.mean(err_h8)),
        })

    # 2B: Lorenz Chaos at tiny noise sigma=0.015 (Law RHS preserved vs 12s chaotic trajectory lost!)
    lorenz_rhs_h1, lorenz_rhs_h8, lorenz_traj_h1, lorenz_traj_h8 = [], [], [], []
    for s in SEEDS:
        m_lor = build_12_model_zoo(seed=s)["M09_LorenzChaos"]
        out = run_writer_reader_loop(m_lor, w2, r2, n_hops=8, noise_sigma=0.015, seed=s)
        lorenz_rhs_h1.append(out["hop1_err"])
        lorenz_rhs_h8.append(out["hop8_err"])
        lorenz_traj_h1.append(out["history"][0]["traj_rmse_vs_m0"])
        lorenz_traj_h8.append(out["hop8_traj_rmse"])

    # 2C: Noisy 8-hop stability on core physics models (sigma=0.01)
    noisy_core = {}
    for mid in ["M01_HarmonicOscillator", "M02_DampedPendulum", "M03_MichaelisMenten", "M05_ConservationDiffusion", "M06_BipartiteSIR"]:
        h1s, h8s = [], []
        for s in SEEDS:
            m = build_12_model_zoo(seed=s)[mid]
            out = run_writer_reader_loop(m, w2, r2, n_hops=8, noise_sigma=0.01, seed=s)
            h1s.append(out["hop1_err"])
            h8s.append(out["hop8_err"])
        noisy_core[mid] = {"hop1_err": float(np.mean(h1s)), "hop8_err": float(np.mean(h8s))}

    return {
        "hodge_rg_transition": rg_rows,
        "lorenz_chaos_sigma_0015": {
            "hop1_rhs_rel_err": float(np.mean(lorenz_rhs_h1)),
            "hop8_rhs_rel_err": float(np.mean(lorenz_rhs_h8)),
            "hop1_12s_traj_rmse": float(np.mean(lorenz_traj_h1)),
            "hop8_12s_traj_rmse": float(np.mean(lorenz_traj_h8)),
        },
        "noisy_core_sigma_001": noisy_core,
    }


def run_exp3_wolfram_confluence() -> Dict[str, Any]:
    """Exp. 3: Wolfram-Style Gauge Confluence — syntactically distinct gauge twins collapse
    to the exact same canonical graph fixed point on Hop 1 across 5 seeds!"""
    w2, r2 = MathToGraphWriter("v2", boundary_aware=True), GraphToMathReader("v2")
    w1 = MathToGraphWriter("v1")

    results = {}
    # Twin Pair A: M10 Bloated Algebraic Twin (9 terms) vs Minimal Canonical Twin (4 terms)
    twin_dists, g1_sizes, g2_sizes = [], [], []
    for s in SEEDS:
        m_bloat = build_12_model_zoo(seed=s)["M10_AlgebraicGaugeTwin"]
        m_min = MathModel(
            "M10_MinimalTwin", "ode", ["u", "v"],
            terms=[
                MathTerm(0, "var", (1,), coef=1.5),
                MathTerm(0, "var", (0,), coef=-0.5),
                MathTerm(1, "var", (0,), coef=-0.8),
                MathTerm(1, "var", (1,), coef=-0.4),
            ],
            params=copy.deepcopy(m_bloat.params),
        )
        g1_sizes.append(w1.write(m_bloat, seed=s).size_complexity())
        g2_a = w2.write(m_bloat, seed=s)
        g2_b = w2.write(m_min, seed=s)
        g2_sizes.append(g2_a.size_complexity())
        m_a1 = r2.read(g2_a, seed=s)
        m_b1 = r2.read(g2_b, seed=s)
        twin_dists.append(evaluate_model_distance(m_a1, m_b1, seed=s)["behav_err"])
    results["algebraic_twin_M10"] = {
        "mean_twin_hop1_distance": float(np.mean(twin_dists)),
        "raw_v1_graph_size": float(np.mean(g1_sizes)),
        "canonical_v2_graph_size": float(np.mean(g2_sizes)),
        "size_reduction_pct": 100.0 * (1.0 - float(np.mean(g2_sizes)) / float(np.mean(g1_sizes))),
    }

    # Twin Pair B: M07 Hodge Potential with Gauge +7.5 vs Gauge -12.0
    h_dists, h_phi_diffs = [], []
    for s in SEEDS:
        m_p = build_12_model_zoo(seed=s)["M07_HodgePotentialCurl"]
        m_q = copy.deepcopy(m_p)
        m_q.params["phi_raw"] = (np.asarray(m_p.params["phi_raw"]) - 19.5).tolist()
        ma = r2.read(w2.write(m_p, seed=s), seed=s)
        mb = r2.read(w2.write(m_q, seed=s), seed=s)
        h_dists.append(evaluate_model_distance(ma, mb, seed=s)["behav_err"])
        h_phi_diffs.append(float(np.max(np.abs(np.asarray(ma.params["phi_raw"]) - np.asarray(mb.params["phi_raw"])))))
    results["hodge_gauge_twin_M07"] = {
        "mean_twin_hop1_distance": float(np.mean(h_dists)),
        "max_canonical_phi_diff": float(np.max(h_phi_diffs)),
    }

    # Twin Pair C: M08 Concentric Shell with 1 vs 4 Disconnected Redundant Negative Balls
    s_dists, s_raw_sz, s_can_sz = [], [], []
    for s in SEEDS:
        m_s1 = build_12_model_zoo(seed=s)["M08_ConcentricShell_HSS"]
        m_s4 = copy.deepcopy(m_s1)
        m_s4.params["neg_balls"] = list(m_s1.params["neg_balls"]) + [((-8.0, 8.0), 0.6), ((7.0, -9.0), 0.4), ((-9.0, -9.0), 0.5)]
        s_raw_sz.append(w1.write(m_s4, seed=s).size_complexity())
        g_a = w2.write(m_s1, seed=s)
        g_b = w2.write(m_s4, seed=s)
        s_can_sz.append(g_b.size_complexity())
        s_dists.append(evaluate_model_distance(r2.read(g_a, seed=s), r2.read(g_b, seed=s), seed=s)["behav_err"])
    results["hss_disconnected_balls_M08"] = {
        "mean_twin_hop1_distance": float(np.mean(s_dists)),
        "raw_v1_graph_size": float(np.mean(s_raw_sz)),
        "canonical_v2_graph_size": float(np.mean(s_can_sz)),
        "size_reduction_pct": 100.0 * (1.0 - float(np.mean(s_can_sz)) / float(np.mean(s_raw_sz))),
    }
    return results


def run_exp4_does_pattern_help_writer() -> Dict[str, Any]:
    """Exp. 4: Controlled Writer Ablation — feeding the EXACT SAME debugged ReaderV2 from:
      - WriterV1 (Euler, un-canonicalized, uniform sampling)
      - WriterV2_Uniform (Symplectic/RK4 + canonical gauge, uniform sampling)
      - WriterV2_BoundaryCanon (Symplectic/RK4 + canonical gauge + F47 boundary-aware sampling)
    Tests strictly whether the loop-discovered patterns help the Writer!"""
    r2 = GraphToMathReader("v2")
    w1 = MathToGraphWriter("v1")
    w2u = MathToGraphWriter("v2", boundary_aware=False)
    w2c = MathToGraphWriter("v2", boundary_aware=True)

    probe_models = [
        "M01_HarmonicOscillator",
        "M04_LotkaVolterra",
        "M05_ConservationDiffusion",
        "M08_ConcentricShell_HSS",
        "M09_LorenzChaos",
        "M12_HybridRarePocket_F06",
    ]
    out = {}
    for mid in probe_models:
        e_w1, e_w2u, e_w2c = [], [], []
        for s in SEEDS:
            m = build_12_model_zoo(seed=s)[mid]
            e_w1.append(run_writer_reader_loop(m, w1, r2, n_hops=8, noise_sigma=0.0, seed=s)["hop8_err"])
            e_w2u.append(run_writer_reader_loop(m, w2u, r2, n_hops=8, noise_sigma=0.0, seed=s)["hop8_err"])
            e_w2c.append(run_writer_reader_loop(m, w2c, r2, n_hops=8, noise_sigma=0.0, seed=s)["hop8_err"])
        out[mid] = {
            "w1_into_r2_hop8_err": float(np.mean(e_w1)),
            "w2_uniform_into_r2_hop8_err": float(np.mean(e_w2u)),
            "w2_boundary_into_r2_hop8_err": float(np.mean(e_w2c)),
        }
    return out


def main() -> None:
    t0 = time.perf_counter()
    print(f"Running 4-Experiment Writer-Reader Loop Suite across {len(SEEDS)} fresh seeds...", flush=True)

    exp1 = run_exp1_12model_8hop()
    print(f"  [Exp 1] Fixed-point models (/12): v1={exp1['v1_fixed_point_models']}/12 (div={exp1['v1_divergent_models']}) vs v2={exp1['v2_fixed_point_models']}/12 (div={exp1['v2_divergent_models']})", flush=True)

    exp2 = run_exp2_noisy_rg_and_chaos()
    print("  [Exp 2A] Hodge RG transition (gamma -> h8 curl%):", [(r["gamma_curl"], r["hop8_curl_survived_pct"]) for r in exp2["hodge_rg_transition"]], flush=True)
    print("  [Exp 2B] Lorenz chaos (sigma=0.015): h8 RHS err=", round(exp2["lorenz_chaos_sigma_0015"]["hop8_rhs_rel_err"], 4),
          "vs 12s traj RMSE=", round(exp2["lorenz_chaos_sigma_0015"]["hop8_12s_traj_rmse"], 3), flush=True)

    exp3 = run_exp3_wolfram_confluence()
    print("  [Exp 3] Wolfram Confluence:", {k: round(v["mean_twin_hop1_distance"], 6) for k, v in exp3.items()}, flush=True)

    exp4 = run_exp4_does_pattern_help_writer()
    print("  [Exp 4] Same-Reader Writer Ablation (W1 | W2_Unif | W2_Bound -> R2):",
          {k: (round(v["w1_into_r2_hop8_err"], 4), round(v["w2_uniform_into_r2_hop8_err"], 4), round(v["w2_boundary_into_r2_hop8_err"], 4)) for k, v in exp4.items()}, flush=True)

    wall_s = time.perf_counter() - t0
    full = {
        "seeds": SEEDS,
        "total_wall_s": round(wall_s, 2),
        "exp1_12model_8hop": exp1,
        "exp2_noisy_rg_and_chaos": exp2,
        "exp3_wolfram_confluence": exp3,
        "exp4_writer_ablation": exp4,
    }
    res_path = RES_DIR / "writer_reader_loops_results.json"
    res_path.write_text(json.dumps(full, indent=2))

    # Write LEADERBOARD.tsv
    lb = ["model_or_exp\tarm\thop1_err\thop8_err\tinvariant_or_note"]
    for mid, st in exp1["by_model"].items():
        lb.append(f"{mid}\tv1_Naive\t{st['v1']['hop1_err']:.4f}\t{st['v1']['hop8_err']:.4f}\tFP={st['v1']['fixed_point_pct']:.0f}%|Inv={st['v1']['hop8_inv_err']:.3f}")
        lb.append(f"{mid}\tv2_Canonical\t{st['v2']['hop1_err']:.4f}\t{st['v2']['hop8_err']:.4f}\tFP={st['v2']['fixed_point_pct']:.0f}%|Inv={st['v2']['hop8_inv_err']:.3f}")
    (THIS_DIR / "LEADERBOARD.tsv").write_text("\n".join(lb) + "\n")
    print(f"Done in {wall_s:.2f}s -> {res_path}", flush=True)


if __name__ == "__main__":
    main()
