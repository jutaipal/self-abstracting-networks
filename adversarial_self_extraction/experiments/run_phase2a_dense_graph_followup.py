"""Exp 2A-1b: Moderate-Density Labelled Directed Graph World (Signal-to-Noise Regime Check).

In Exp 2A-1 (sparse graphs, p(+)=16%, p(-)=10%, N_val=200), the 2-edge prerequisites for the
rare 1-edit shoulder (T+A, T+B, A-B) and forbidden 3-cycle (A+B, B+C, C-A) occurred rarely
enough that their total validation NLL impact (~10-20b) fell below the 28.5-bit 3-node MDL
gate — yet D_ASE_AutoseedGraph still recovered the dominant Coherent FFL on 3/3 seeds while
one-shot C_AutoseedGraph recovered 0/3.

Here we test the exact same 3 planted mechanisms at moderate edge density (p(none)=42%,
p(+)=31%, p(-)=27%, N_val=300) so all three mechanisms exceed the 28.5-bit MDL resolution
threshold, testing simultaneous recovery of:
  1. Dominant Coherent FFL (+)
  2. Rare 1-edit Incoherent FFL shoulder (+)
  3. Forbidden 3-cycle (-)  [impossible for positive-only one-shot C_AutoseedGraph!]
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
    OUT_DIR,
    CausalGraphMotifModel,
    LabelledGraphWorldAdapter,
    adj_to_digraph,
)


def run_dense_graph_followup(seeds: Sequence[int] = (821, 822, 823)) -> Dict[str, Any]:
    print("\n=== EXP 2A-1b: MODERATE-DENSITY LABELLED GRAPH WORLD (ALL 3 MOTIFS ABOVE MDL) ===", flush=True)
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
    # Moderate edge density: p(none)=42%, p(+)=31%, p(-)=27% -> 3-node motifs sit cleanly above 28.5b MDL!
    base = np.array([0.25, -0.05, -0.20], dtype=np.float64)
    gt_model = CausalGraphMotifModel(base, gt_rules, np.array([3.6, 2.9, -3.8]))

    per_seed = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        tr = gt_model.sample(700, rng)
        va = gt_model.sample(300, rng)
        te = gt_model.sample(300, rng)
        adapter = LabelledGraphWorldAdapter(gt_model, gt_rules)

        m_b = adapter.initial_model(tr, rng)
        ev_b = evaluate_model_common("B_EdgeDensityPrior", adapter, m_b, tr, te, 0.0, seed=seed, disc_epochs=18)

        t0 = time.perf_counter()
        os_motifs = mine_autoseed_graph_oneshot_null(
            [adj_to_digraph(a) for a in tr], k0=2, k_max=3, n_null=19,
            edge_label="etype", edge_label_names=EDGE_LABEL_NAMES,
            min_count=12, shoulders=True, alpha=0.05, max_graphs=250, seed=seed,
        )
        c_rules = [
            Rule(f"ag_{m['key_repr']}", "autoseed_graph_motif", f"ONESHOT({m['kind']}) {m['description']}",
                 {"type": "graph_motif", "node_labels": m["node_labels"], "edges": m["edges"]},
                 polarity=+1, code_bits=6.0 + 3.0 * m["k"] + 2.5 * len(m["edges"]), lifecycle_op="autoseed_graph")
            for m in os_motifs[:6]
        ]
        m_c = adapter.fit_model(c_rules, tr, rng)
        t_c = time.perf_counter() - t0
        ev_c = evaluate_model_common("C_AutoseedGraph_OneShot", adapter, m_c, tr, te, t_c, seed=seed, disc_epochs=18)

        cfg = ASEConfig(max_cycles=7, start_disc_level=1, max_disc_level=4, disc_epochs=18, seed=seed, verbose=True)
        ase = AdversarialSelfExtractor(adapter, cfg).run(tr, va)
        ev_d = evaluate_model_common("D_ASE_AutoseedGraph", adapter, ase.final_model, tr, te, ase.total_wall_seconds, seed=seed, disc_epochs=18)

        for tag, ev in [("B", ev_b), ("C_AG", ev_c), ("D_ASE_AG", ev_d)]:
            gt = ev["ground_truth"]
            ds = ev["independent_discriminators"]["summary"]
            print(
                f"  [dense seed={seed}] {tag:9s} | maxAUC={ds['max_auc']:.3f} | excessNLL={gt['excess_nll_over_oracle_bits']:+.3f}b "
                f"| MDL={ev['test_total_mdl_bits']:.0f}b (L={ev['model_bits']:.0f}b) | F1={gt['mechanism_f1']:.2f} "
                f"(shoulder={gt['rare_shoulder_recovered']}, forbidCyc={gt['forbidden_cycle_recovered']})",
                flush=True,
            )
        per_seed.append({"seed": seed, "B": ev_b, "C": ev_c, "D": ev_d, "lifecycle": ase.lifecycle_counts})

    agg = {
        k: {
            "max_auc_mean": float(np.mean([p[k]["independent_discriminators"]["summary"]["max_auc"] for p in per_seed])),
            "excess_nll_mean": float(np.mean([p[k]["ground_truth"]["excess_nll_over_oracle_bits"] for p in per_seed])),
            "mdl_mean": float(np.mean([p[k]["test_total_mdl_bits"] for p in per_seed])),
            "f1_mean": float(np.mean([p[k]["ground_truth"]["mechanism_f1"] for p in per_seed])),
            "shoulder_rate": float(np.mean([1.0 if p[k]["ground_truth"]["rare_shoulder_recovered"] else 0.0 for p in per_seed])),
            "forbid_cycle_rate": float(np.mean([1.0 if p[k]["ground_truth"]["forbidden_cycle_recovered"] else 0.0 for p in per_seed])),
        }
        for k in ["B", "C", "D"]
    }
    out = {"per_seed": per_seed, "aggregate": agg}
    p = os.path.join(OUT_DIR, "exp2a1b_dense_labelled_graph.json")
    with open(p + ".tmp", "w") as f:
        json.dump(out, f, indent=2)
    os.replace(p + ".tmp", p)
    print("\n=== EXP 2A-1b AGGREGATE ===", json.dumps(agg, indent=2), flush=True)
    return out


if __name__ == "__main__":
    run_dense_graph_followup()
