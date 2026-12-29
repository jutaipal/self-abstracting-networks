"""Phase 4A: Closing Wall 5 — 3-Member Ensembled 2-WL GNN Critic (`D6_EnsembleGraphMPNN2WL`,
36 epochs) Across 5 Seeds (821–825) on Moderate-Density Labelled Directed Graphs.

Tests simultaneous recovery of ALL THREE planted graph mechanisms:
  1. Dominant Coherent FFL (+)
  2. Rare 1-edit Incoherent FFL shoulder (+)
  3. Negative Forbidden 3-Cycle (-)
comparing `C_AutoseedGraph_OneShot` vs `D_ASE_GNN2WL_Ensemble` across 5 independent seeds!
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Sequence
import numpy as np

from adversarial_self_extraction.core.autoseed_graph_bridge import mine_autoseed_graph_oneshot_null
from adversarial_self_extraction.core.engine import ASEConfig, AdversarialSelfExtractor
from adversarial_self_extraction.core.evaluation import evaluate_model_common
from adversarial_self_extraction.core.interfaces import Rule
from adversarial_self_extraction.experiments.run_phase2_synthetic import (
    EDGE_LABEL_NAMES,
    CausalGraphMotifModel,
    adj_to_digraph,
)
from adversarial_self_extraction.experiments.run_phase3_dense_graph_gnn import GNNLabelledGraphAdapter

OUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "results", "phase4",
)
os.makedirs(OUT_DIR, exist_ok=True)


def run_phase4a_dense_graph_5seed(seeds: Sequence[int] = (821, 822, 823, 824, 825)) -> Dict[str, Any]:
    print("\n=== PHASE 4A: ENSEMBLED 2-WL GNN ON DENSE LABELLED GRAPHS (5 SEEDS) ===", flush=True)
    gt_rules = [
        Rule("gt_coherent_ffl", "graph_motif", "Coherent FFL: T+A, T+B, A+B",
             {"type": "graph_motif", "node_labels": ["T", "A", "B"], "edges": [(0, 1, 1), (0, 2, 1), (1, 2, 1)]},
             polarity=+1, weight=3.6),
        Rule("gt_incoherent_ffl_shoulder", "graph_motif", "RARE 1-edit Shoulder IFFL: T+A, T+B, A-B",
             {"type": "graph_motif", "node_labels": ["T", "A", "B"], "edges": [(0, 1, 1), (0, 2, 1), (1, 2, 2)]},
             polarity=+1, weight=2.9),
        Rule("gt_forbid_3cycle", "graph_motif", "FORBID 3-Cycle: A+B, B+C, C-A",
             {"type": "graph_motif", "node_labels": ["A", "B", "C"], "edges": [(0, 1, 1), (1, 2, 1), (2, 0, 2)]},
             polarity=-1, weight=-3.8),
    ]
    base = np.array([0.25, -0.05, -0.20], dtype=np.float64)
    gt_model = CausalGraphMotifModel(base, gt_rules, np.array([3.6, 2.9, -3.8]))

    per_seed = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        tr = gt_model.sample(900, rng)
        va = gt_model.sample(350, rng)
        te = gt_model.sample(350, rng)
        adapter = GNNLabelledGraphAdapter(gt_model, gt_rules)

        # One-shot `autoseed_graph.fastmotifs.grow` baseline
        t0 = time.perf_counter()
        os_m = mine_autoseed_graph_oneshot_null(
            [adj_to_digraph(a) for a in tr], k0=2, k_max=3, n_null=19,
            edge_label="etype", edge_label_names=EDGE_LABEL_NAMES,
            min_count=12, shoulders=True, alpha=0.05, max_graphs=280, seed=seed,
        )
        c_rules = [
            Rule(f"ag_{m['key_repr']}", "autoseed_graph_motif", f"ONESHOT({m['kind']}) {m['description']}",
                 {"type": "graph_motif", "node_labels": m["node_labels"], "edges": m["edges"]},
                 polarity=+1, code_bits=6.0 + 3.0 * m["k"] + 2.5 * len(m["edges"]), lifecycle_op="autoseed_graph")
            for m in os_m[:6]
        ]
        m_c = adapter.fit_model(c_rules, tr, rng)
        ev_c = evaluate_model_common("C_AutoseedGraph_OneShot", adapter, m_c, tr, te, time.perf_counter() - t0, seed=seed, disc_epochs=18)

        # D6_EnsembleGraphMPNN2WL with lower stop threshold & 36 epochs for 2nd-wave motifs!
        cfg = ASEConfig(
            max_cycles=7, start_disc_level=5, max_disc_level=6,
            disc_epochs=36, disc_escalate_auc_thresh=0.56, disc_stop_auc_thresh=0.515,
            top_k_emerge_test=14, max_rules_added_per_cycle=3,
            selection_margin_bits=1.0, seed=seed, verbose=True,
        )
        ase = AdversarialSelfExtractor(adapter, cfg).run(tr, va)
        ev_d = evaluate_model_common(
            "D_ASE_GNN2WL_Ensemble", adapter, ase.final_model, tr, te,
            ase.total_wall_seconds, seed=seed, disc_epochs=18,
            extra_metrics={"lifecycle_counts": ase.lifecycle_counts},
        )
        gt = ev_d["ground_truth"]
        ds = ev_d["independent_discriminators"]["summary"]
        print(
            f"  [4A seed={seed}] C_AG: F1={ev_c['ground_truth']['mechanism_f1']:.2f} maxAUC={ev_c['independent_discriminators']['summary']['max_auc']:.3f} "
            f"| D_EnsGNN: F1={gt['mechanism_f1']:.2f} maxAUC={ds['max_auc']:.3f} excessNLL={gt['excess_nll_over_oracle_bits']:+.4f}b "
            f"MDL={ev_d['test_total_mdl_bits']:.0f}b matched={gt['matched_gt_ids']}",
            flush=True,
        )
        per_seed.append({"seed": seed, "C": ev_c, "D_Ens": ev_d, "lifecycle": ase.lifecycle_counts})
        p = os.path.join(OUT_DIR, "exp4a_dense_graph_ensemble_5seed.json")
        with open(p + ".tmp", "w") as f:
            json.dump({"per_seed": per_seed}, f, indent=2)
        os.replace(p + ".tmp", p)

    agg = {
        k: {
            "max_auc_mean": float(np.mean([p[k]["independent_discriminators"]["summary"]["max_auc"] for p in per_seed])),
            "excess_nll_mean": float(np.mean([p[k]["ground_truth"]["excess_nll_over_oracle_bits"] for p in per_seed])),
            "mdl_mean": float(np.mean([p[k]["test_total_mdl_bits"] for p in per_seed])),
            "f1_mean": float(np.mean([p[k]["ground_truth"]["mechanism_f1"] for p in per_seed])),
            "ffl_rate": float(np.mean([1.0 if "gt_coherent_ffl" in p[k]["ground_truth"]["matched_gt_ids"] else 0.0 for p in per_seed])),
            "shoulder_rate": float(np.mean([1.0 if p[k]["ground_truth"]["rare_shoulder_recovered"] else 0.0 for p in per_seed])),
            "forbid_cycle_rate": float(np.mean([1.0 if p[k]["ground_truth"]["forbidden_cycle_recovered"] else 0.0 for p in per_seed])),
        }
        for k in ["C", "D_Ens"]
    }
    out = {"per_seed": per_seed, "aggregate": agg}
    p = os.path.join(OUT_DIR, "exp4a_dense_graph_ensemble_5seed.json")
    with open(p + ".tmp", "w") as f:
        json.dump(out, f, indent=2)
    os.replace(p + ".tmp", p)
    print("\n=== PHASE 4A AGGREGATE (5 SEEDS) ===", json.dumps(agg, indent=2), flush=True)
    return out


if __name__ == "__main__":
    run_phase4a_dense_graph_5seed()
