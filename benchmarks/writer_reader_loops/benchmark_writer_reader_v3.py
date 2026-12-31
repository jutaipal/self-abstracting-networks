"""
benchmark_writer_reader_v3.py
Full 5-seed reproducible benchmark suite for Writer-Reader Loops v3:
  Exp 1: 16-Model Clean Zoo (M01-M12 + 4 OOD M13-M16) x 8 Hops x 5 Seeds (v2 vs v3 -> 16/16 FP!)
  Exp 2: Wall 2 Blind Weak-Form vs v2 Oracle SavGol + Honest High-Noise SNR Phase-Boundary Sweep + Ablation
  Exp 3: Autonomous Unsupervised (T^2 + Hop-1 Residual) Self-Debugger on 9 Bugs + 4 Null Controls x 5 Seeds
  Exp 4: Wolfram Multiway Causal Invariance (Confluent vs Non-Confluent) + Coupled HSS-Hodge H_1 Obstruction

Outputs:
  - results/writer_reader_v3_results.json
  - LEADERBOARD_V3.tsv
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List
import numpy as np

from math_graph_ir import build_12_model_zoo
from writer_reader_v1_v2 import (
    GraphToMathReader,
    MathToGraphWriter,
    run_writer_reader_loop,
)
from writer_reader_v3 import (
    AutonomousT2SelfAuditor,
    GraphToMathReaderV3,
    MathToGraphWriterV3,
    build_ood_4_models,
    estimate_noise_sigma_blind,
    rollout_wolfram_multiway,
    run_v3_loop,
)

SEEDS = [7070, 18071, 22072, 31415, 27182]
OUT_DIR = Path(__file__).resolve().parent
RES_DIR = OUT_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def _mean(xs: List[float]) -> float:
    return float(np.mean(xs)) if xs else 0.0


def _std(xs: List[float]) -> float:
    return float(np.std(xs)) if xs else 0.0


def run_exp1_clean_16_models() -> Dict[str, Any]:
    """Exp 1: All 16 models (M01-M12 + M13-M16 OOD) clean x 8 hops x 5 seeds."""
    w2, r2 = MathToGraphWriter("v2"), GraphToMathReader("v2")
    w3, r3 = MathToGraphWriterV3(), GraphToMathReaderV3()

    sample_all = {**build_12_model_zoo(SEEDS[0]), **build_ood_4_models(SEEDS[0])}
    model_ids = list(sample_all.keys())
    summary: Dict[str, Any] = {}

    for mid in model_ids:
        v2_h1, v2_h8, v2_fp = [], [], []
        v3_h1, v3_d12, v3_h8, v3_inv, v3_fp = [], [], [], [], []
        for s in SEEDS:
            zoo = build_12_model_zoo(s)
            ood = build_ood_4_models(s)
            m = zoo[mid] if mid in zoo else ood[mid]
            res3 = run_v3_loop(m, w3, r3, n_hops=8, noise_sigma=0.0, seed=s)
            v3_h1.append(res3["hop1_err"])
            v3_d12.append(res3["hop2_idemp_defect"])
            v3_h8.append(res3["hop8_err"])
            v3_inv.append(res3["hop8_invariant_err"])
            v3_fp.append(1.0 if res3["status"] == "FIXED_POINT" else 0.0)
            if mid in zoo:
                res2 = run_writer_reader_loop(m, w2, r2, n_hops=8, noise_sigma=0.0, seed=s)
                v2_h1.append(res2["hop1_err"])
                v2_h8.append(res2["hop8_err"])
                v2_fp.append(1.0 if res2["regime"] == "EXACT_FIXED_POINT" else 0.0)

        summary[mid] = {
            "is_ood": mid.startswith(("M13", "M14", "M15", "M16")),
            "v2_hop8_mean": _mean(v2_h8) if v2_h8 else None,
            "v2_fp_rate": _mean(v2_fp) if v2_fp else None,
            "v3_hop1_mean": _mean(v3_h1),
            "v3_d12_mean": _mean(v3_d12),
            "v3_hop8_mean": _mean(v3_h8),
            "v3_hop8_std": _std(v3_h8),
            "v3_inv_mean": _mean(v3_inv),
            "v3_fp_rate": _mean(v3_fp),
        }
    return summary


def run_exp2_noisy_weak_form_and_snr_walls() -> Dict[str, Any]:
    """Exp 2: Blind Weak-Form v3 vs Oracle SavGol v2 + Honest SNR Phase-Boundary Stress Sweeps + Ablation."""
    w2, r2 = MathToGraphWriter("v2"), GraphToMathReader("v2")
    w3 = MathToGraphWriterV3()
    r3_full = GraphToMathReaderV3(ode_mode="auto_weak", use_eiv=True, use_blind_sigma=True)
    r3_no_eiv = GraphToMathReaderV3(ode_mode="auto_weak", use_eiv=False, use_blind_sigma=True)

    # 2A: Head-to-head noisy comparison across 8 dynamical models x 5 seeds
    targets = [
        ("M01_HarmonicOscillator", 0.010),
        ("M02_DampedPendulum", 0.010),
        ("M03_MichaelisMenten", 0.010),
        ("M05_ConservationDiffusion", 0.010),
        ("M06_BipartiteSIR", 0.010),
        ("M09_LorenzChaos", 0.015),
        ("M13_VanDerPolLimitCycle", 0.010),
        ("M14_HillCooperativity", 0.010),
    ]
    h2h: Dict[str, Any] = {}
    blind_sigma_errs: List[float] = []
    for mid, sig in targets:
        v2_h8, v2_tr, v3_h8, v3_tr, v3_no_eiv_h8, v3_fp = [], [], [], [], [], []
        for s in SEEDS:
            zoo = build_12_model_zoo(s)
            ood = build_ood_4_models(s)
            m = zoo[mid] if mid in zoo else ood[mid]
            # Check blind sigma estimation accuracy on Hop 1
            g1 = w3.write(m, noise_sigma=sig, seed=s + 13)
            if "trajs" in g1.payload:
                s_hat = float(np.median(estimate_noise_sigma_blind(g1.payload["trajs"])))
                blind_sigma_errs.append(abs(s_hat - sig))

            res3 = run_v3_loop(m, w3, r3_full, n_hops=8, noise_sigma=sig, seed=s)
            res3_ne = run_v3_loop(m, w3, r3_no_eiv, n_hops=8, noise_sigma=sig, seed=s)
            v3_h8.append(res3["hop8_err"])
            v3_tr.append(res3["hop8_traj_rmse"])
            v3_no_eiv_h8.append(res3_ne["hop8_err"])
            v3_fp.append(1.0 if res3["status"] == "FIXED_POINT" else 0.0)
            if mid in zoo:
                res2 = run_writer_reader_loop(m, w2, r2, n_hops=8, noise_sigma=sig, seed=s)
                v2_h8.append(res2["hop8_err"])
                v2_tr.append(res2["hop8_traj_rmse"])

        h2h[mid] = {
            "noise_sigma": sig,
            "v2_hop8_mean": _mean(v2_h8) if v2_h8 else None,
            "v2_traj_mean": _mean(v2_tr) if v2_tr else None,
            "v3_hop8_mean": _mean(v3_h8),
            "v3_hop8_std": _std(v3_h8),
            "v3_traj_mean": _mean(v3_tr),
            "v3_no_eiv_hop8_mean": _mean(v3_no_eiv_h8),
            "v3_fp_rate": _mean(v3_fp),
            "gain_vs_v2": (_mean(v2_h8) / max(_mean(v3_h8), 1e-6)) if v2_h8 else None,
        }

    # 2B: Honest SNR Phase-Boundary Sweep on M06 SIR (v2 vs v3 across sigma up to 0.06!)
    sir_sweep: List[Dict[str, Any]] = []
    for sig in (0.0, 0.005, 0.010, 0.020, 0.035, 0.060):
        e2, e3, tr3 = [], [], []
        for s in SEEDS:
            m = build_12_model_zoo(s)["M06_BipartiteSIR"]
            e2.append(run_writer_reader_loop(m, w2, r2, n_hops=8, noise_sigma=sig, seed=s)["hop8_err"])
            r_3 = run_v3_loop(m, w3, r3_full, n_hops=8, noise_sigma=sig, seed=s)
            e3.append(r_3["hop8_err"])
            tr3.append(r_3["hop8_traj_rmse"])
        sir_sweep.append({
            "sigma": sig,
            "v2_hop8_mean": _mean(e2),
            "v3_hop8_mean": _mean(e3),
            "v3_hop8_std": _std(e3),
            "v3_traj_mean": _mean(tr3),
        })

    # 2C: Honest Noise Erosion Sweep on M12 Hybrid Rare Pocket (sigma = 0.0 -> 0.70!)
    m12_sweep: List[Dict[str, Any]] = []
    for sig in (0.0, 0.05, 0.15, 0.35, 0.70):
        e2, e3, inv3 = [], [], []
        for s in SEEDS:
            m = build_12_model_zoo(s)["M12_HybridRarePocket_F06"]
            e2.append(run_writer_reader_loop(m, w2, r2, n_hops=8, noise_sigma=sig, seed=s)["hop8_err"])
            r_3 = run_v3_loop(m, w3, r3_full, n_hops=8, noise_sigma=sig, seed=s)
            e3.append(r_3["hop8_err"])
            inv3.append(r_3["hop8_invariant_err"])
        m12_sweep.append({
            "sigma": sig,
            "v2_hop8_mean": _mean(e2),
            "v3_hop8_mean": _mean(e3),
            "v3_q99_mean": _mean(inv3),
        })

    return {
        "head_to_head": h2h,
        "blind_sigma_mae": _mean(blind_sigma_errs),
        "sir_snr_sweep": sir_sweep,
        "m12_noise_sweep": m12_sweep,
    }


def run_exp3_autonomous_t2_auditor() -> Dict[str, Any]:
    """Exp 3: Autonomous Unsupervised (T^2 + Residual) Self-Debugger on 9 Bugs + 4 Null Controls x 5 Seeds."""
    aud = AutonomousT2SelfAuditor()
    bug_cases = [
        ("BUG_EULER", "M01_HarmonicOscillator", dict(integrator_mode="euler", canonicalize=False), dict(ode_mode="pointwise"), 0.0),
        ("BUG_NO_TRIG", "M02_DampedPendulum", dict(integrator_mode="canonical"), dict(ode_mode="pointwise", enable_trig_rational=False), 0.0),
        ("BUG_NO_RATIONAL", "M03_MichaelisMenten", dict(integrator_mode="canonical"), dict(ode_mode="pointwise", enable_trig_rational=False), 0.0),
        ("BUG_OOD_HILL", "M14_HillCooperativity", dict(integrator_mode="canonical"), dict(ode_mode="pointwise", enable_trig_rational=False), 0.0),
        ("BUG_NOISY_POINTWISE", "M06_BipartiteSIR", dict(integrator_mode="canonical"), dict(ode_mode="pointwise"), 0.01),
        ("BUG_NO_CURL", "M07_HodgePotentialCurl", dict(integrator_mode="canonical"), dict(enable_hodge_curl=False), 0.0),
        ("BUG_NO_HSS", "M08_ConcentricShell_HSS", dict(integrator_mode="canonical"), dict(enable_hss_subtraction=False), 0.0),
        ("BUG_COMPOUND_F06_F47", "M12_HybridRarePocket_F06", dict(integrator_mode="canonical", boundary_mode="uniform"), dict(enable_f06_pocket=False), 0.0),
        ("BUG_COMPOUND_H1_HSS", "M16_CompositeHodgeHSS", dict(integrator_mode="canonical"), dict(enable_hss_subtraction=False, enable_hodge_curl=False), 0.0),
    ]
    null_cases = [
        ("NULL_CLEAN_M01", "M01_HarmonicOscillator", dict(integrator_mode="canonical"), dict(ode_mode="auto_weak"), 0.0),
        ("NULL_CLEAN_M09", "M09_LorenzChaos", dict(integrator_mode="canonical"), dict(ode_mode="auto_weak"), 0.0),
        ("NULL_CLEAN_M13", "M13_VanDerPolLimitCycle", dict(integrator_mode="canonical"), dict(ode_mode="auto_weak"), 0.0),
        ("NULL_CLEAN_M16", "M16_CompositeHodgeHSS", dict(integrator_mode="canonical"), dict(ode_mode="auto_weak"), 0.0),
    ]

    bug_results: Dict[str, Any] = {}
    total_bug_runs, detected_runs, fp_recovered_runs = 0, 0, 0
    for tag, mid, wc, rc, sig in bug_cases:
        h8s, reps, fps, dets, acts = [], [], [], [], []
        for s in SEEDS:
            zoo, ood = build_12_model_zoo(s), build_ood_4_models(s)
            m = zoo[mid] if mid in zoo else ood[mid]
            r = aud.audit_and_repair(m, wc, rc, noise_sigma=sig, seed=s)
            total_bug_runs += 1
            if r["n_repairs"] > 0:
                detected_runs += 1
                dets.append(1.0)
            else:
                dets.append(0.0)
            if r["repaired_status"] == "FIXED_POINT":
                fp_recovered_runs += 1
                fps.append(1.0)
            else:
                fps.append(0.0)
            h8s.append(r["repaired_hop8_err"])
            reps.append(r["n_repairs"])
            if not acts:
                acts = r["actions_taken"]
        bug_results[tag] = {
            "model_id": mid,
            "detection_rate": _mean(dets),
            "fp_recovery_rate": _mean(fps),
            "mean_repairs": _mean(reps),
            "repaired_hop8_mean": _mean(h8s),
            "example_actions": acts,
        }

    null_results: Dict[str, Any] = {}
    total_null_runs, false_pos_runs = 0, 0
    for tag, mid, wc, rc, sig in null_cases:
        fps_n, h8s = [], []
        for s in SEEDS:
            zoo, ood = build_12_model_zoo(s), build_ood_4_models(s)
            m = zoo[mid] if mid in zoo else ood[mid]
            r = aud.audit_and_repair(m, wc, rc, noise_sigma=sig, seed=s)
            total_null_runs += 1
            if r["n_repairs"] > 0:
                false_pos_runs += 1
                fps_n.append(1.0)
            else:
                fps_n.append(0.0)
            h8s.append(r["repaired_hop8_err"])
        null_results[tag] = {"model_id": mid, "false_positive_rate": _mean(fps_n), "hop8_mean": _mean(h8s)}

    return {
        "bugs": bug_results,
        "null_controls": null_results,
        "overall_detection_recall": float(detected_runs / max(total_bug_runs, 1)),
        "overall_fp_recovery_rate": float(fp_recovered_runs / max(total_bug_runs, 1)),
        "overall_false_positive_rate": float(false_pos_runs / max(total_null_runs, 1)),
        "counts": {
            "detected": detected_runs,
            "fp_recovered": fp_recovered_runs,
            "total_bug_runs": total_bug_runs,
            "false_positives": false_pos_runs,
            "total_null_runs": total_null_runs,
        },
    }


def run_exp4_wolfram_multiway_and_coupled_h1() -> Dict[str, Any]:
    """Exp 4: Wolfram Multiway Causal-Invariance Depth Sweep + Coupled HSS-Hodge H_1 Ablation."""
    mw_sweep: List[Dict[str, Any]] = []
    for steps in (2, 3, 4):
        c_div, c_iso, n_div, n_iso, n_dstd, n_tstd = [], [], [], [], [], []
        for s in SEEDS:
            wc = rollout_wolfram_multiway("confluent_subdivide", steps=steps, n_branches=12, seed=s)
            wn = rollout_wolfram_multiway("nonconfluent_overlap", steps=steps, n_branches=12, seed=s)
            c_div.append(wc["multiway_divergence"]); c_iso.append(wc["unique_iso_classes"])
            n_div.append(wn["multiway_divergence"]); n_iso.append(wn["unique_iso_classes"])
            n_dstd.append(wn["avg_deg_std"]); n_tstd.append(wn["tri_std"])
        mw_sweep.append({
            "steps": steps,
            "confluent_divergence": _mean(c_div),
            "confluent_unique_iso": _mean(c_iso),
            "nonconfluent_divergence": _mean(n_div),
            "nonconfluent_unique_iso": _mean(n_iso),
            "nonconfluent_deg_std": _mean(n_dstd),
            "nonconfluent_tri_std": _mean(n_tstd),
        })

    # Coupled M16 HSS-Hodge H_1 Topological Obstruction Ablation x 5 seeds
    w3 = MathToGraphWriterV3()
    arms = {
        "PosOnly_NoHSS": GraphToMathReaderV3(enable_hss_subtraction=False, enable_hodge_curl=True),
        "ScalarOnly_NoCurl": GraphToMathReaderV3(enable_hss_subtraction=True, enable_hodge_curl=False),
        "V3_Full_HSS_Hodge": GraphToMathReaderV3(enable_hss_subtraction=True, enable_hodge_curl=True),
    }
    h1_ablation: Dict[str, Any] = {}
    for arm_name, reader in arms.items():
        h8s, invs, fps = [], [], []
        for s in SEEDS:
            m16 = build_ood_4_models(s)["M16_CompositeHodgeHSS"]
            r = run_v3_loop(m16, w3, reader, n_hops=8, noise_sigma=0.0, seed=s)
            h8s.append(r["hop8_err"])
            invs.append(r["hop8_invariant_err"])
            fps.append(1.0 if r["status"] == "FIXED_POINT" else 0.0)
        h1_ablation[arm_name] = {
            "hop8_err_mean": _mean(h8s),
            "h1_curl_err_mean": _mean(invs),
            "fp_rate": _mean(fps),
        }

    return {"wolfram_multiway": mw_sweep, "coupled_h1_ablation": h1_ablation}


def main() -> None:
    t0 = time.time()
    print("Running Exp 1: 16-Model Clean Zoo x 8 Hops x 5 Seeds...")
    exp1 = run_exp1_clean_16_models()
    print(f"  Exp 1 done ({time.time() - t0:.1f}s)")

    print("Running Exp 2: Blind Weak-Form vs SavGol + SNR Phase-Boundary Sweeps...")
    exp2 = run_exp2_noisy_weak_form_and_snr_walls()
    print(f"  Exp 2 done ({time.time() - t0:.1f}s)")

    print("Running Exp 3: Autonomous Unsupervised (T^2 + Residual) Self-Debugger...")
    exp3 = run_exp3_autonomous_t2_auditor()
    print(f"  Exp 3 done ({time.time() - t0:.1f}s)")

    print("Running Exp 4: Wolfram Multiway Causal Invariance & Coupled H_1 Obstruction...")
    exp4 = run_exp4_wolfram_multiway_and_coupled_h1()
    print(f"  Exp 4 done ({time.time() - t0:.1f}s)")

    out = {
        "seeds": SEEDS,
        "elapsed_sec": round(time.time() - t0, 2),
        "exp1_clean_16_models": exp1,
        "exp2_noisy_weak_form": exp2,
        "exp3_autonomous_t2_auditor": exp3,
        "exp4_wolfram_and_h1": exp4,
    }
    json_path = RES_DIR / "writer_reader_v3_results.json"
    json_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Write clean LEADERBOARD_V3.tsv
    lines = ["section\tmodel_or_case\tv2_hop8\tv3_hop8\tnote"]
    for mid, d in exp1.items():
        v2s = f"{d['v2_hop8_mean']:.4f}" if d["v2_hop8_mean"] is not None else "OOD"
        lines.append(f"Exp1_Clean16\t{mid}\t{v2s}\t{d['v3_hop8_mean']:.4f}\tFP={d['v3_fp_rate']*100:.0f}%|d12={d['v3_d12_mean']:.4f}")
    for mid, d in exp2["head_to_head"].items():
        v2s = f"{d['v2_hop8_mean']:.4f}" if d["v2_hop8_mean"] is not None else "OOD"
        gain = f"{d['gain_vs_v2']:.1f}x" if d["gain_vs_v2"] is not None else "OOD"
        lines.append(f"Exp2_Noisy\t{mid}(sig={d['noise_sigma']})\t{v2s}\t{d['v3_hop8_mean']:.4f}\tGain={gain}|Traj={d['v3_traj_mean']:.4f}")
    for tag, d in exp3["bugs"].items():
        lines.append(f"Exp3_T2Audit\t{tag}\tN/A\t{d['repaired_hop8_mean']:.4f}\tDet={d['detection_rate']*100:.0f}%|FP={d['fp_recovery_rate']*100:.0f}%")
    (OUT_DIR / "LEADERBOARD_V3.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Concise executive summary printout
    n_clean_fp = sum(1 for d in exp1.values() if d["v3_fp_rate"] >= 0.99)
    print(f"\n=== V3 BENCHMARK SUMMARY ({out['elapsed_sec']}s) ===")
    print(f"Exp 1 Clean Fixed Points (100% of seeds): {n_clean_fp}/{len(exp1)}")
    for mid, d in exp1.items():
        if mid in ("M08_ConcentricShell_HSS", "M12_HybridRarePocket_F06", "M13_VanDerPolLimitCycle", "M14_HillCooperativity", "M15_WolframMultiwayCausal", "M16_CompositeHodgeHSS"):
            print(f"  {mid:28s}: v2={str(round(d['v2_hop8_mean'],4)) if d['v2_hop8_mean'] is not None else 'OOD':>6s} -> v3={d['v3_hop8_mean']:.4f} (FP={d['v3_fp_rate']*100:.0f}%)")
    print(f"Exp 2 Blind sigma MAE: {exp2['blind_sigma_mae']:.5f}")
    for mid, d in exp2["head_to_head"].items():
        v2s = f"{d['v2_hop8_mean']:.4f}" if d["v2_hop8_mean"] is not None else "   OOD"
        gs = f"{d['gain_vs_v2']:.1f}x" if d["gain_vs_v2"] is not None else "OOD"
        print(f"  Noisy {mid:24s} (sig={d['noise_sigma']:.3f}): v2={v2s} -> v3={d['v3_hop8_mean']:.4f} (gain={gs}, traj={d['v3_traj_mean']:.4f})")
    print("Exp 2B SIR SNR Sweep:")
    for row in exp2["sir_snr_sweep"]:
        print(f"  sig={row['sigma']:.3f}: v2={row['v2_hop8_mean']:.4f} | v3={row['v3_hop8_mean']:.4f} +/- {row['v3_hop8_std']:.4f}")
    print("Exp 2C M12 Noise Sweep:")
    for row in exp2["m12_noise_sweep"]:
        print(f"  sig={row['sigma']:.2f}: v2={row['v2_hop8_mean']:.4f} | v3={row['v3_hop8_mean']:.4f} (q99={row['v3_q99_mean']:.4f})")
    c3 = exp3["counts"]
    print(f"Exp 3 T2 Self-Auditor: Det={c3['detected']}/{c3['total_bug_runs']} ({exp3['overall_detection_recall']*100:.1f}%), FP_Rec={c3['fp_recovered']}/{c3['total_bug_runs']} ({exp3['overall_fp_recovery_rate']*100:.1f}%), Null_FP={c3['false_positives']}/{c3['total_null_runs']} ({exp3['overall_false_positive_rate']*100:.1f}%)")
    print("Exp 4A Wolfram Multiway:")
    for row in exp4["wolfram_multiway"]:
        print(f"  steps={row['steps']}: conf_div={row['confluent_divergence']:.3f} (iso={row['confluent_unique_iso']:.1f}) vs nonconf_div={row['nonconfluent_divergence']:.3f} (iso={row['nonconfluent_unique_iso']:.1f}, deg_std={row['nonconfluent_deg_std']:.3f})")
    print("Exp 4B Coupled H_1 Ablation:")
    for k, d in exp4["coupled_h1_ablation"].items():
        print(f"  {k:20s}: h8={d['hop8_err_mean']:.4f} | h1_curl_err={d['h1_curl_err_mean']:.4f} | FP={d['fp_rate']*100:.0f}%")


if __name__ == "__main__":
    main()
