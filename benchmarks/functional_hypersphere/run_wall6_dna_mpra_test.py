"""Wall 6 Targeted A/B Falsification Experiment on Track 2A (`DNA_MPRA_Compound_Noise` & `NULL`).

Tests whether Cross-Split Consistency-Gated Outlier Rejection (`cross_split_consistent_burst_gate`)
simultaneously:
  1. Rejects 5% random impulsive PCR/barcode spikes (±9.0) and heteroscedastic depth noise,
  2. Recovers 2%-frequency rare catastrophic biological dimers (`M11*M12` +3.6, `M13*M14` -3.4),
  3. Maintains 0 false discoveries and 0 decoy hits on `DNA_MPRA_Compound_NULL`!

Compares exact A/B arms on the locked `run_track2_bio_experiment.py` data generator (3 seeds):
  - `FHS_Marginal_Compound` (`enable_cross_split_burst_gate=False`)
  - `FHS_CrossSplitGate_Crystal` (`enable_cross_split_burst_gate=True`)
  - `FHS_CrossSplitGate_BiDir` (`enable_cross_split_burst_gate=True` + gated neural residual)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from adversarial_self_abstractor.discovery_engine.epistatic_dna_pwm_benchmark import (
    HiddenPowerLawDNAOracle,
    extract_dna_syntax_features,
)
from benchmarks.functional_hypersphere.run_track2_bio_experiment import (
    _add_dna_assay_noise,
    _attach_gated_neural_residual,
)
from san.fhs.loop import IterativeFHSLoop


def run_wall6_ab(seeds: List[int] = [0, 1, 2]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    t_start = time.perf_counter()
    configs = [
        ("DNA_MPRA_Compound_Noise", False),
        ("DNA_MPRA_Compound_NULL", True),
    ]
    out: Dict[str, Any] = {}

    for cname, is_null in configs:
        per_seed: List[Dict[str, Any]] = []
        for seed in seeds:
            rng = np.random.default_rng(5000 + 37 * seed + (100 if is_null else 0))
            oracle = HiddenPowerLawDNAOracle(seq_len=120, sigma=0.0, seed=100 + seed)

            seqs_d, _, y_clean_d, _ = oracle.sample_sequences(1400, seed=1000 + 10 * seed, interventional=False)
            seqs_cf, _, y_clean_cf, _ = oracle.sample_sequences(360, seed=2000 + 10 * seed, interventional=False)
            seqs_pr, _, _, _ = oracle.sample_sequences(360, seed=3000 + 10 * seed, interventional=False)
            seqs_id, _, y_clean_id, _ = oracle.sample_sequences(500, seed=4000 + 10 * seed, interventional=False)
            seqs_ood, _, y_clean_ood, masks_ood = oracle.sample_sequences(500, seed=5000 + 10 * seed, interventional=True)

            X_d, _ = extract_dna_syntax_features(seqs_d)
            X_cf, _ = extract_dna_syntax_features(seqs_cf)
            X_pr, _ = extract_dna_syntax_features(seqs_pr)
            X_id, _ = extract_dna_syntax_features(seqs_id)
            X_ood, _ = extract_dna_syntax_features(seqs_ood)

            if is_null:
                y_clean_d = np.zeros_like(y_clean_d)
                y_clean_cf = np.zeros_like(y_clean_cf)
                y_clean_id = np.zeros_like(y_clean_id)
                y_clean_ood = np.zeros_like(y_clean_ood)

            y_d = _add_dna_assay_noise(y_clean_d, X_d, "mpra_compound", rng)
            y_cf = _add_dna_assay_noise(y_clean_cf, X_cf, "mpra_compound", rng)

            def _score(graph: Any) -> Dict[str, Any]:
                pred_id = graph.predict(X_id)
                pred_ood = graph.predict(X_ood)
                e_id = np.abs(pred_id - y_clean_id)
                e_ood = np.abs(pred_ood - y_clean_ood)
                m_rare = masks_ood["rare_catastrophic_dimer"]
                rare_rmse = float(np.sqrt(np.mean((pred_ood[m_rare] - y_clean_ood[m_rare]) ** 2))) if np.any(m_rare) else 0.0
                avars = graph.active_input_vars()
                decoy_hits = sum(1 for v in avars if v in (15, 16, 17))
                return {
                    "id_rmse": round(float(np.sqrt(np.mean(e_id ** 2))), 4),
                    "ood_rmse": round(float(np.sqrt(np.mean(e_ood ** 2))), 4),
                    "rare_dimer_rmse": round(rare_rmse, 4),
                    "ood_cat_pct": round(100.0 * float(np.mean(e_ood > 1.5)), 2),
                    "n_nodes": int(len(graph.nodes)),
                    "decoy_hits": int(decoy_hits),
                    "flops": int(graph.flops_per_sample()),
                    "nodes": [n.describe() for n in graph.nodes],
                }

            # Arm A: Marginal compound_hetero_t (prior baseline)
            loop_m = IterativeFHSLoop(
                n_outer_rounds=3, n_replicas=4, replica_hidden=64, replica_epochs=140,
                inner_max_rounds=6, noise_primitive="auto",
                enable_cross_split_burst_gate=False, alpha=0.05, seed=seed,
            )
            g_m, _, _ = loop_m.fit(X_d, y_d, X_cf, y_cf, X_pr)

            # Arm B: Cross-Split Consistency-Gated compound_hetero_t (Wall 6!)
            loop_g = IterativeFHSLoop(
                n_outer_rounds=3, n_replicas=4, replica_hidden=64, replica_epochs=140,
                inner_max_rounds=6, noise_primitive="auto",
                enable_cross_split_burst_gate=True, alpha=0.05, seed=seed,
            )
            g_g, _, _ = loop_g.fit(X_d, y_d, X_cf, y_cf, X_pr)
            g_bi = _attach_gated_neural_residual(g_g, X_d, y_d, X_cf, y_cf, loop_g.last_noise_diagnosis, seed=seed)

            row = {
                "seed": seed,
                "diag": loop_g.last_noise_diagnosis.chosen_primitive if loop_g.last_noise_diagnosis else "unknown",
                "FHS_Marginal_Compound": _score(g_m),
                "FHS_CrossSplitGate_Crystal": _score(g_g),
                "FHS_CrossSplitGate_BiDir": _score(g_bi),
            }
            per_seed.append(row)
            print(
                f"[{cname} s={seed}] diag={row['diag']} | "
                f"OOD: Marg={row['FHS_Marginal_Compound']['ood_rmse']:.3f} -> GateC={row['FHS_CrossSplitGate_Crystal']['ood_rmse']:.3f} "
                f"GateBi={row['FHS_CrossSplitGate_BiDir']['ood_rmse']:.3f} | "
                f"RareE5: Marg={row['FHS_Marginal_Compound']['rare_dimer_rmse']:.3f} -> GateC={row['FHS_CrossSplitGate_Crystal']['rare_dimer_rmse']:.3f} | "
                f"Cat%: {row['FHS_Marginal_Compound']['ood_cat_pct']:.1f}%->{row['FHS_CrossSplitGate_Crystal']['ood_cat_pct']:.1f}% | "
                f"nodes={row['FHS_CrossSplitGate_Crystal']['n_nodes']} decoys={row['FHS_CrossSplitGate_Crystal']['decoy_hits']}",
                flush=True,
            )
            if not is_null:
                print(f"    GateC nodes: {row['FHS_CrossSplitGate_Crystal']['nodes']}", flush=True)

        summary: Dict[str, Any] = {}
        for an in ["FHS_Marginal_Compound", "FHS_CrossSplitGate_Crystal", "FHS_CrossSplitGate_BiDir"]:
            rs = [r[an] for r in per_seed]
            summary[an] = {
                "id_rmse_mean": round(float(np.mean([x["id_rmse"] for x in rs])), 4),
                "ood_rmse_mean": round(float(np.mean([x["ood_rmse"] for x in rs])), 4),
                "rare_dimer_rmse_mean": round(float(np.mean([x["rare_dimer_rmse"] for x in rs])), 4),
                "ood_cat_pct_mean": round(float(np.mean([x["ood_cat_pct"] for x in rs])), 2),
                "n_nodes_mean": round(float(np.mean([x["n_nodes"] for x in rs])), 2),
                "decoy_hits_mean": round(float(np.mean([x["decoy_hits"] for x in rs])), 2),
                "flops_mean": round(float(np.mean([x["flops"] for x in rs])), 1),
            }
        out[cname] = {"summary": summary, "runs": per_seed}

    res_path = ROOT / "benchmarks" / "functional_hypersphere" / "results" / "wall6_dna_mpra_results.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps({"wall_seconds": round(time.perf_counter() - t_start, 2), **out}, indent=2))
    print(f"\n=== WALL 6 A/B SUMMARY ({time.perf_counter() - t_start:.1f}s) ===")
    for cname in ("DNA_MPRA_Compound_Noise", "DNA_MPRA_Compound_NULL"):
        print(f"\n{cname}:")
        for an, sm in out[cname]["summary"].items():
            print(
                f"  {an:28s} | ID={sm['id_rmse_mean']:.4f} OOD={sm['ood_rmse_mean']:.4f} "
                f"RareE5={sm['rare_dimer_rmse_mean']:.4f} Cat={sm['ood_cat_pct_mean']:5.2f}% "
                f"Nodes={sm['n_nodes_mean']:.2f} Decoys={sm['decoy_hits_mean']:.2f}"
            )
    return out


if __name__ == "__main__":
    run_wall6_ab()
