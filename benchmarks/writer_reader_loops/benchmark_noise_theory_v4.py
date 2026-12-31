"""
benchmark_noise_theory_v4.py
Full 5-seed benchmark suite for the Unified Noise-Geometry & RG Stationary-Ball Theory
of Iterated Math <-> Graph Loops (v4):

  Exp 1: 6-Noise-Type Matrix (N0..N5) x 5 Dynamical Models (M01, M02, M06, M09, M13) x 8 Hops x 5 Seeds
         Comparing v2 (SavGol) vs v3 (Gaussian Weak-Form) vs v4 (Blind-Auto Noise-Matched)
         + Blind Noise-Geometry Classifier Confusion Accuracy (150 trajectories)
  Exp 2: Non-Gaussian Stress Tests on Static/Geometric Models (M07 Hodge, M12 Rare Pocket)
         under Heavy-Tailed Outliers (N1) & Quantization (N4) x 5 Seeds (v3 L2 vs v4 Huber)
  Exp 3: Direct Empirical Verification of Unified Theory Laws (5 Seeds):
         - 3A: Weak-Form Window Scaling Law (w^-3 White vs w^-1 Ito SDE vs Colored AR1, Lean Thm 23)
         - 3B: Colored AR(1) Correlation-Time Phase Sweep rho in {0.0, 0.4, 0.7, 0.85, 0.95}
         - 3C: Heavy-Tail Breakdown Sweep p_out in {0%, 2%, 6%, 12%, 20%} (Lean Thms 20-21)
         - 3D: Exact Constant Sensor Offset Annihilation (mu_0 = +100.0, Lean Thm 18)
  Exp 4: 16-Hop RG Stationary-Ball Invariance Trajectory (T^1..T^16, Lean Thm 25)

Outputs:
  - results/noise_theory_v4_results.json
  - LEADERBOARD_V4_NOISE.tsv
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np

from math_graph_ir import build_12_model_zoo
from writer_reader_v1_v2 import GraphToMathReader, run_writer_reader_loop
from writer_reader_v3 import (
    GraphToMathReaderV3,
    build_ood_4_models,
    build_weak_test_weights,
    run_v3_loop,
)
from noise_models_v4 import (
    NOISE_TYPES,
    MultiNoiseMathToGraphWriter,
    NoiseMatchedReaderV4,
    build_m17_irrational_harmonic,
    classify_trajectory_noise_blind,
    evaluate_finite_repr_allowance_audit,
)

SEEDS = [7070, 18071, 22072, 31415, 27182]
OUT_DIR = Path(__file__).resolve().parent
RES_DIR = OUT_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def _mean(xs: List[float]) -> float:
    return float(np.mean(xs)) if xs else 0.0


def _std(xs: List[float]) -> float:
    return float(np.std(xs)) if xs else 0.0


def _eval_exp1_cell(args: Tuple[str, float, str]) -> Tuple[str, str, Dict[str, Any], int, int]:
    """Worker for one (model_id, sigma, noise_type) cell across all 5 seeds (100% deterministic!)."""
    mid, sig, nt = args
    r2 = GraphToMathReader("v2")
    r3 = GraphToMathReaderV3()
    r4 = NoiseMatchedReaderV4()
    w = MultiNoiseMathToGraphWriter(noise_type=nt)

    e2s, e3s, e4s, tr4s = [], [], [], []
    c_ok, c_tot = 0, 0
    for s in SEEDS:
        zoo = build_12_model_zoo(s)
        ood = build_ood_4_models(s)
        m = zoo[mid] if mid in zoo else ood[mid]

        g1 = w.write(m, noise_sigma=sig, seed=s + 11)
        pred_cls = classify_trajectory_noise_blind(g1.payload["trajs"], g1.payload["dt"])["noise_class"]
        c_tot += 1
        if pred_cls == nt:
            c_ok += 1

        if mid in zoo:
            res2 = run_v3_loop(m, w, r2, n_hops=8, noise_sigma=sig, seed=s)
            e2s.append(res2["hop8_err"])
        res3 = run_v3_loop(m, w, r3, n_hops=8, noise_sigma=sig, seed=s)
        res4 = run_v3_loop(m, w, r4, n_hops=8, noise_sigma=sig, seed=s)
        e3s.append(res3["hop8_err"])
        e4s.append(res4["hop8_err"])
        tr4s.append(res4["hop8_traj_rmse"])

    cell = {
        "v2_hop8_mean": _mean(e2s) if e2s else None,
        "v3_hop8_mean": _mean(e3s),
        "v3_hop8_std": _std(e3s),
        "v4_hop8_mean": _mean(e4s),
        "v4_hop8_std": _std(e4s),
        "v4_traj_mean": _mean(tr4s),
        "gain_v4_vs_v3": _mean(e3s) / max(_mean(e4s), 1e-6),
        "gain_v4_vs_v2": (_mean(e2s) / max(_mean(e4s), 1e-6)) if e2s else None,
    }
    return mid, nt, cell, c_ok, c_tot


def run_exp1_six_noise_matrix() -> Dict[str, Any]:
    """Exp 1: 6 noise types x 5 dynamical models x 8 hops x 5 seeds (v2 vs v3 vs v4), parallel across cells."""
    models_cfg = [
        ("M01_HarmonicOscillator", 0.025),
        ("M02_DampedPendulum", 0.025),
        ("M06_BipartiteSIR", 0.010),
        ("M09_LorenzChaos", 0.025),
        ("M13_VanDerPolLimitCycle", 0.020),
    ]
    matrix: Dict[str, Dict[str, Any]] = {mid: {"sigma": sig, "by_noise": {}} for mid, sig in models_cfg}
    cls_total, cls_correct = 0, 0
    cls_by_noise: Dict[str, Dict[str, int]] = {nt: {"correct": 0, "total": 0} for nt in NOISE_TYPES}

    tasks = [(mid, sig, nt) for mid, sig in models_cfg for nt in NOISE_TYPES]
    n_workers = min(10, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for mid, nt, cell, c_ok, c_tot in ex.map(_eval_exp1_cell, tasks):
            matrix[mid]["by_noise"][nt] = cell
            cls_correct += c_ok
            cls_total += c_tot
            cls_by_noise[nt]["correct"] += c_ok
            cls_by_noise[nt]["total"] += c_tot

    return {
        "matrix": matrix,
        "classifier_accuracy": float(cls_correct / max(cls_total, 1)),
        "classifier_counts": {"correct": cls_correct, "total": cls_total},
        "classifier_by_noise": {
            nt: float(d["correct"] / max(d["total"], 1)) for nt, d in cls_by_noise.items()
        },
    }


def run_exp2_static_nongaussian() -> Dict[str, Any]:
    """Exp 2: Static/Geometric models (M07 Hodge, M12 Hybrid Pocket) under N1_Outliers & N4_Quantization."""
    r3 = GraphToMathReaderV3()
    r4 = NoiseMatchedReaderV4()
    cases = [
        ("M07_HodgePotentialCurl", "N1_Outliers", 0.08),
        ("M07_HodgePotentialCurl", "N4_Quantization", 0.08),
        ("M12_HybridRarePocket_F06", "N1_Outliers", 0.15),
        ("M12_HybridRarePocket_F06", "N4_Quantization", 0.15),
    ]
    out: Dict[str, Any] = {}
    for mid, nt, sig in cases:
        w = MultiNoiseMathToGraphWriter(noise_type=nt)
        e3s, inv3s, e4s, inv4s = [], [], [], []
        for s in SEEDS:
            m = build_12_model_zoo(s)[mid]
            res3 = run_v3_loop(m, w, r3, n_hops=8, noise_sigma=sig, seed=s)
            res4 = run_v3_loop(m, w, r4, n_hops=8, noise_sigma=sig, seed=s)
            e3s.append(res3["hop8_err"]); inv3s.append(res3["hop8_invariant_err"])
            e4s.append(res4["hop8_err"]); inv4s.append(res4["hop8_invariant_err"])
        out[f"{mid}__{nt}"] = {
            "model_id": mid, "noise_type": nt, "sigma": sig,
            "v3_hop8_mean": _mean(e3s), "v3_inv_mean": _mean(inv3s),
            "v4_hop8_mean": _mean(e4s), "v4_inv_mean": _mean(inv4s),
            "gain_v4_vs_v3": _mean(e3s) / max(_mean(e4s), 1e-6),
        }
    return out


def run_exp3_theoretical_laws() -> Dict[str, Any]:
    """Exp 3: Direct empirical verification of Unified Noise-Geometry Theoretical Laws (5 seeds)."""
    # 3A: Weak-Form Window Scaling Law (w^-3 White Gaussian vs w^-1 Ito SDE vs Colored AR1, Lean Thm 23!)
    # Measure exact weak-form LHS residual variance <(dpsi_w @ (x_obs - x_true))^2> across half-widths!
    m01 = build_12_model_zoo(7070)["M01_HarmonicOscillator"]
    # Use a long clean trajectory (steps=320, dt=0.04) so hw in [3, 5, 8, 12, 18] has zero boundary issues!
    m_long = build_12_model_zoo(7070)["M01_HarmonicOscillator"]
    m_long.params["dt"] = 0.04
    m_long.params["steps"] = 320
    hw_list = [3, 5, 8, 12, 18]
    scaling: Dict[str, Any] = {"half_widths": hw_list, "by_noise": {}}

    for nt in ("N0_Gaussian", "N4_Quantization", "N2_ColoredAR1", "N5_ProcessSDE"):
        var_by_hw: List[float] = []
        w_clean = MultiNoiseMathToGraphWriter(noise_type="N0_Gaussian")
        w_noisy = MultiNoiseMathToGraphWriter(noise_type=nt)
        for hw in hw_list:
            psi_w, dpsi_w = build_weak_test_weights(hw, 0.04, power=3)
            vars_s = []
            for s in SEEDS:
                g_c = w_clean.write(m_long, noise_sigma=0.0, seed=s)
                g_n = w_noisy.write(m_long, noise_sigma=0.025, seed=s)
                errs = []
                for tc, tn in zip(g_c.payload["trajs"], g_n.payload["trajs"]):
                    # Exact weak-form equation residual: -<psi', x_n> - <psi, f(x_n)> (zero on clean!)
                    f_n = m_long.rhs_ode(tn)
                    for c in range(hw, tc.shape[0] - hw, 2):
                        sl = slice(c - hw, c + hw + 1)
                        lhs = -(dpsi_w @ tn[sl])
                        rhs = psi_w @ f_n[sl]
                        errs.append(float(np.mean((lhs - rhs) ** 2)))
                vars_s.append(_mean(errs))
            var_by_hw.append(_mean(vars_s))
        # Fit empirical log-log power-law exponent: Var(hw) ~ C * hw^alpha
        log_w = np.log(np.asarray(hw_list, dtype=np.float64))
        log_v = np.log(np.maximum(np.asarray(var_by_hw, dtype=np.float64), 1e-14))
        slope = float(np.polyfit(log_w, log_v, 1)[0])
        scaling["by_noise"][nt] = {"variances": var_by_hw, "empirical_exponent": slope}

    # 3B: Colored AR(1) Correlation-Time Sweep rho in {0.0, 0.4, 0.7, 0.85, 0.95} on M01 & M06
    r3, r4 = GraphToMathReaderV3(), NoiseMatchedReaderV4()
    ar1_sweep: List[Dict[str, Any]] = []
    for rho in (0.0, 0.40, 0.70, 0.85, 0.95):
        w_ar = MultiNoiseMathToGraphWriter(noise_type="N2_ColoredAR1", ar1_rho=rho)
        m1_v3, m1_v4, m6_v3, m6_v4 = [], [], [], []
        for s in SEEDS:
            zoo = build_12_model_zoo(s)
            m1_v3.append(run_v3_loop(zoo["M01_HarmonicOscillator"], w_ar, r3, n_hops=8, noise_sigma=0.025, seed=s)["hop8_err"])
            m1_v4.append(run_v3_loop(zoo["M01_HarmonicOscillator"], w_ar, r4, n_hops=8, noise_sigma=0.025, seed=s)["hop8_err"])
            m6_v3.append(run_v3_loop(zoo["M06_BipartiteSIR"], w_ar, r3, n_hops=8, noise_sigma=0.010, seed=s)["hop8_err"])
            m6_v4.append(run_v3_loop(zoo["M06_BipartiteSIR"], w_ar, r4, n_hops=8, noise_sigma=0.010, seed=s)["hop8_err"])
        ar1_sweep.append({
            "rho": rho,
            "long_run_factor": (1.0 + rho) / max(1.0 - rho, 1e-6),
            "m01_v3": _mean(m1_v3), "m01_v4": _mean(m1_v4),
            "m06_v3": _mean(m6_v3), "m06_v4": _mean(m6_v4),
        })

    # 3C: Heavy-Tail Breakdown Sweep p_out in {0.0, 0.02, 0.06, 0.12, 0.20} on M06 SIR & M09 Lorenz (Lean Thms 20-21)
    out_sweep: List[Dict[str, Any]] = []
    for p_out in (0.0, 0.02, 0.06, 0.12, 0.20):
        w_out = MultiNoiseMathToGraphWriter(noise_type="N1_Outliers", outlier_prob=p_out)
        s6_v3, s6_v4, s9_v3, s9_v4 = [], [], [], []
        for s in SEEDS:
            zoo = build_12_model_zoo(s)
            s6_v3.append(run_v3_loop(zoo["M06_BipartiteSIR"], w_out, r3, n_hops=8, noise_sigma=0.010, seed=s)["hop8_err"])
            s6_v4.append(run_v3_loop(zoo["M06_BipartiteSIR"], w_out, r4, n_hops=8, noise_sigma=0.010, seed=s)["hop8_err"])
            s9_v3.append(run_v3_loop(zoo["M09_LorenzChaos"], w_out, r3, n_hops=8, noise_sigma=0.025, seed=s)["hop8_err"])
            s9_v4.append(run_v3_loop(zoo["M09_LorenzChaos"], w_out, r4, n_hops=8, noise_sigma=0.025, seed=s)["hop8_err"])
        out_sweep.append({
            "p_out": p_out,
            "m06_v3": _mean(s6_v3), "m06_v4": _mean(s6_v4),
            "m09_v3": _mean(s9_v3), "m09_v4": _mean(s9_v4),
        })

    # 3D: Exact Constant Sensor Offset Annihilation (mu_0 = +100.0, Lean Thm 18!)
    psi_w, dpsi_w = build_weak_test_weights(10, 0.05, power=3)
    const_leakage = float(abs(np.sum(dpsi_w * 100.0)))

    return {
        "window_scaling_law": scaling,
        "ar1_rho_sweep": ar1_sweep,
        "outlier_breakdown_sweep": out_sweep,
        "constant_offset_100_lhs_leakage": const_leakage,
    }


def run_exp4_16hop_rg_ball() -> Dict[str, Any]:
    """Exp 4: 16-Hop RG Stationary-Ball Invariance (Lean Thm 25) under N1_Outliers on M06 SIR & M09 Lorenz."""
    r3, r4 = GraphToMathReaderV3(), NoiseMatchedReaderV4()
    w = MultiNoiseMathToGraphWriter(noise_type="N1_Outliers", outlier_prob=0.06)
    out: Dict[str, Any] = {}
    for mid, sig in (("M06_BipartiteSIR", 0.010), ("M09_LorenzChaos", 0.025)):
        c3_all, c4_all = [], []
        for s in SEEDS:
            m = build_12_model_zoo(s)[mid]
            res3 = run_v3_loop(m, w, r3, n_hops=16, noise_sigma=sig, seed=s)
            res4 = run_v3_loop(m, w, r4, n_hops=16, noise_sigma=sig, seed=s)
            c3_all.append([h["behav_err_vs_m0"] for h in res3["history"]])
            c4_all.append([h["behav_err_vs_m0"] for h in res4["history"]])
        out[mid] = {
            "sigma": sig,
            "v3_hop1_to_16_mean": np.mean(c3_all, axis=0).tolist(),
            "v4_hop1_to_16_mean": np.mean(c4_all, axis=0).tolist(),
            "v3_hop16": float(np.mean(c3_all, axis=0)[-1]),
            "v4_hop16": float(np.mean(c4_all, axis=0)[-1]),
            "v4_max_over_16_hops": float(np.max(np.mean(c4_all, axis=0))),
        }
    return out


def run_exp5_finite_repr_and_allowance() -> Dict[str, Any]:
    """Exp 5: Finite-Representation Non-Equivalence (NO infinite 0.333... decimals!),
    Lattice-Snap Error Absorption (Lean Thms 26-27), and Systematic Representation Error
    Allowance epsilon_rep (Lean Thm 28) across M09 Lorenz (-8/3) & M17 Irrational (-pi, -sqrt(2)/2)."""
    m09 = build_12_model_zoo(7070)["M09_LorenzChaos"]
    m17 = build_m17_irrational_harmonic()
    configs = [
        (m09, "dyadic_b4", 0.025),
        (m09, "dyadic_b6", 0.010),
        (m09, "dyadic_b8", 0.005),
        (m09, "farey_q8", 0.005),
        (m09, "farey_q16", 0.005),
        (m17, "dyadic_b4", 0.025),
        (m17, "dyadic_b6", 0.012),
        (m17, "dyadic_b8", 0.005),
        (m17, "farey_q8", 0.012),
        (m17, "farey_q16", 0.005),
    ]
    rows: List[Dict[str, Any]] = []
    zero_fp_cnt, allow_fp_cnt, snap_cnt = 0, 0, 0
    for m, rm, allow in configs:
        r = evaluate_finite_repr_allowance_audit(m, rm, allowance_eps_rep=allow, n_hops=8, seed=7070)
        rows.append(r)
        if r["zero_allowance_false_alarm"]:
            zero_fp_cnt += 1
        if r["allowance_aware_false_alarm"]:
            allow_fp_cnt += 1
        if r["exact_lattice_snap"]:
            snap_cnt += 1
    return {
        "rows": rows,
        "zero_allowance_false_alarms": zero_fp_cnt,
        "allowance_aware_false_alarms": allow_fp_cnt,
        "exact_lattice_snaps": snap_cnt,
        "total_cases": len(rows),
    }


def main() -> None:
    t0 = time.time()
    print("Running Exp 1: 6-Noise-Type Matrix x 5 Models x 8 Hops x 5 Seeds...")
    exp1 = run_exp1_six_noise_matrix()
    print(f"  Exp 1 done ({time.time() - t0:.1f}s) | Blind Classifier Acc: {exp1['classifier_accuracy']*100:.1f}%")

    print("Running Exp 2: Static Non-Gaussian Stress (M07 Hodge & M12 Pocket)...")
    exp2 = run_exp2_static_nongaussian()
    print(f"  Exp 2 done ({time.time() - t0:.1f}s)")

    print("Running Exp 3: Unified Noise-Geometry Theoretical Laws (Scaling, AR1, Breakdown, Offset)...")
    exp3 = run_exp3_theoretical_laws()
    print(f"  Exp 3 done ({time.time() - t0:.1f}s)")

    print("Running Exp 4: 16-Hop RG Stationary-Ball Invariance (T^1..T^16)...")
    exp4 = run_exp4_16hop_rg_ball()
    print(f"  Exp 4 done ({time.time() - t0:.1f}s)")

    print("Running Exp 5: Finite-Precision Representation (Zero Infinites) & Systematic Allowance...")
    exp5 = run_exp5_finite_repr_and_allowance()
    print(f"  Exp 5 done ({time.time() - t0:.1f}s)")

    res = {
        "seeds": SEEDS,
        "elapsed_sec": round(time.time() - t0, 2),
        "exp1_six_noise_matrix": exp1,
        "exp2_static_nongaussian": exp2,
        "exp3_theoretical_laws": exp3,
        "exp4_16hop_rg_ball": exp4,
        "exp5_finite_repr_allowance": exp5,
    }
    (RES_DIR / "noise_theory_v4_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    # Save LEADERBOARD_V4_NOISE.tsv
    lines = ["model\tnoise_type\tv2_hop8\tv3_hop8\tv4_hop8\tgain_v4_vs_v3"]
    for mid, md in exp1["matrix"].items():
        for nt, d in md["by_noise"].items():
            v2s = f"{d['v2_hop8_mean']:.4f}" if d["v2_hop8_mean"] is not None else "OOD"
            lines.append(f"{mid}\t{nt}\t{v2s}\t{d['v3_hop8_mean']:.4f}\t{d['v4_hop8_mean']:.4f}\t{d['gain_v4_vs_v3']:.2f}x")
    for k, d in exp2.items():
        lines.append(f"{d['model_id']}\t{d['noise_type']}\tN/A\t{d['v3_hop8_mean']:.4f}\t{d['v4_hop8_mean']:.4f}\t{d['gain_v4_vs_v3']:.2f}x")
    (OUT_DIR / "LEADERBOARD_V4_NOISE.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\n=== V4 NOISE THEORY SUMMARY ({res['elapsed_sec']}s) ===")
    print(f"Blind Classifier Overall Accuracy: {exp1['classifier_counts']['correct']}/{exp1['classifier_counts']['total']} ({exp1['classifier_accuracy']*100:.1f}%)")
    for nt, acc in exp1["classifier_by_noise"].items():
        print(f"  cls {nt:18s}: {acc*100:.0f}%")
    print("\nExp 1 Highlights (v2 -> v3 -> v4):")
    for mid, md in exp1["matrix"].items():
        print(f"  {mid}:")
        for nt, d in md["by_noise"].items():
            v2s = f"{d['v2_hop8_mean']:.4f}" if d["v2_hop8_mean"] is not None else "   OOD"
            print(f"    {nt:18s}: v2={v2s} | v3={d['v3_hop8_mean']:.4f} | v4={d['v4_hop8_mean']:.4f} (v4/v3={d['gain_v4_vs_v3']:.2f}x)")
    print("\nExp 2 Static Outliers/Quantization:")
    for k, d in exp2.items():
        print(f"  {k:40s}: v3={d['v3_hop8_mean']:.4f} (inv={d['v3_inv_mean']:.4f}) -> v4={d['v4_hop8_mean']:.4f} (inv={d['v4_inv_mean']:.4f}) [{d['gain_v4_vs_v3']:.2f}x]")
    print("\nExp 3A Window Scaling Exponents (Theory: White ~ -3.0, Ito SDE ~ -1.0):")
    for nt, d in exp3["window_scaling_law"]["by_noise"].items():
        print(f"  {nt:18s}: exponent = {d['empirical_exponent']:+.2f}")
    print(f"Exp 3D Constant Offset (+100.0) LHS Leakage: {exp3['constant_offset_100_lhs_leakage']:.2e}")
    print("\nExp 3B AR(1) rho Sweep:")
    for r in exp3["ar1_rho_sweep"]:
        print(f"  rho={r['rho']:.2f} (LRF={r['long_run_factor']:4.1f}x): M01 v3={r['m01_v3']:.4f} v4={r['m01_v4']:.4f} | M06 v3={r['m06_v3']:.4f} v4={r['m06_v4']:.4f}")
    print("\nExp 3C Heavy-Tail Breakdown Sweep:")
    for r in exp3["outlier_breakdown_sweep"]:
        print(f"  p={r['p_out']*100:4.0f}%: M06 v3={r['m06_v3']:.4f} v4={r['m06_v4']:.4f} | M09 v3={r['m09_v3']:.4f} v4={r['m09_v4']:.4f}")
    print("\nExp 4 16-Hop RG Stationary Ball (N1_Outliers):")
    for mid, d in exp4.items():
        print(f"  {mid:24s}: v3_h16={d['v3_hop16']:.4f} vs v4_h16={d['v4_hop16']:.4f} (max_16={d['v4_max_over_16_hops']:.4f})")
    print(f"\nExp 5 Finite Representation (Zero Infinites) & Systematic Allowance: snaps={exp5['exact_lattice_snaps']}/{exp5['total_cases']}, 0-allow_FP={exp5['zero_allowance_false_alarms']}, allow_aware_FP={exp5['allowance_aware_false_alarms']}")
    for r in exp5["rows"]:
        print(f"  {r['model_id']:22s} {r['repr_mode']:9s}: eps_rep={r['true_eps_rep']:.5f} | h1={r['hop1_vs_m0']:.5f} h8={r['hop8_vs_m0']:.5f} | d12={r['delta_12']:.5f} | snap={str(r['exact_lattice_snap']):5s} | 0-FP={str(r['zero_allowance_false_alarm']):5s} | A-FP={str(r['allowance_aware_false_alarm']):5s}")


if __name__ == "__main__":
    main()
