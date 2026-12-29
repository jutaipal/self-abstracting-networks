"""Phase 3B: Closing Wall 5 — Permutation-Equivariant 2-WL GNN Discriminator (`D5_GraphMPNN2WL`)
+ Rule-Lifting Self-Abstraction (`k=2 -> k=3` Subgraph Expansion) on Dense Labelled Graphs.

Directly tests whether upgrading our best Phase 2B dense-graph ASE model (`F1 = 0.13`, where
2D image CNNs `D1-D4` went blind at `val_AUC = 0.52-0.55` once Cycle 1 added `A-[+]->B`) with:
  1. Node-label diagonal channels in `to_tensor` (`C = 2 edge + 4 node_type = 6` channels)
  2. Permutation-equivariant `D5_GraphMPNN2WL` (typed message passing + explicit 2-WL FFL &
     3-cycle tensor contractions!)
  3. Self-abstraction rule lifting (`k=2 -> k=3` super-motif specialization + pruning)
simultaneously recovers ALL THREE planted mechanisms on moderate-density graphs across 3 seeds:
  - Dominant Coherent FFL (+)
  - Rare 1-edit Incoherent FFL shoulder (+)
  - Negative Forbidden 3-cycle (-)
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Sequence
import numpy as np

from adversarial_self_extraction.core.autoseed_graph_bridge import (
    mine_autoseed_graph_contrastive,
    mine_autoseed_graph_oneshot_null,
)
from adversarial_self_extraction.core.engine import ASEConfig, AdversarialSelfExtractor
from adversarial_self_extraction.core.evaluation import evaluate_model_common
from adversarial_self_extraction.core.interfaces import CandidateProposal, Rule
from adversarial_self_extraction.experiments.run_phase2_synthetic import (
    EDGE_LABEL_NAMES,
    GRAPH_N,
    GRAPH_NODE_LABELS,
    CausalGraphMotifModel,
    LabelledGraphWorldAdapter,
    adj_to_digraph,
)

OUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "results", "phase3",
)
os.makedirs(OUT_DIR, exist_ok=True)

NODE_TYPES = ["T", "A", "B", "C"]
NODE_TYPE_IDX = {lab: i for i, lab in enumerate(NODE_TYPES)}


class GNNLabelledGraphAdapter(LabelledGraphWorldAdapter):
    """Upgraded Labelled Graph Adapter exposing typed node-label channels for `D5_GraphMPNN2WL`
    plus `k=2 -> k=3` self-abstracting subgraph specialization (lifting!)."""

    name = "synth_labelled_graph_gnn"
    tensor_ndim = 3  # (6, 9, 9): 2 edge adjacency channels + 4 diagonal node-type channels

    def to_tensor(self, samples: Sequence[np.ndarray]) -> np.ndarray:
        arr = np.zeros((len(samples), 2 + len(NODE_TYPES), GRAPH_N, GRAPH_N), dtype=np.float32)
        for i, a in enumerate(samples):
            arr[i, 0] = (a == 1).astype(np.float32)
            arr[i, 1] = (a == 2).astype(np.float32)
            for u, lab in enumerate(GRAPH_NODE_LABELS):
                arr[i, 2 + NODE_TYPE_IDX[lab], u, u] = 1.0
        return arr

    def propose_emerge_candidates(
        self, real_samples, gen_samples, w_pos, w_neg, site_attr_pos, site_attr_neg, current_rules, cycle, rng
    ) -> List[Rule]:
        existing = {r.rule_id for r in current_rules}
        r_graphs = [adj_to_digraph(a) for a in real_samples]
        g_graphs = [adj_to_digraph(a) for a in gen_samples]
        # Mine k=3 motifs aggressively (and k=2 as fallback) with both positive & negative residuals!
        pos_m, neg_m = mine_autoseed_graph_contrastive(
            r_graphs, g_graphs, w_pos=w_pos, w_neg=w_neg,
            ks=(2, 3), edge_label="etype", edge_label_names=EDGE_LABEL_NAMES,
            min_count=6, top_pos=14, top_neg=12, max_graphs_per_side=320, threads=4,
        )
        cands: List[Rule] = []
        for item in pos_m + neg_m:
            rid = f"ag_{item['key_repr']}"
            if rid in existing:
                continue
            pol = int(item["polarity"])
            # Slightly prioritize k=3 structural motifs via exact code_bits
            cands.append(Rule(
                rule_id=rid, kind="autoseed_graph_motif",
                description=f"GRAPH({'+' if pol > 0 else '-'}) {item['description']} [z={item['z']:.1f}]",
                spec={"type": "graph_motif", "node_labels": item["node_labels"], "edges": item["edges"]},
                polarity=pol, code_bits=6.0 + 3.0 * item["k"] + 2.5 * len(item["edges"]),
                birth_cycle=cycle, lifecycle_op="emerge",
            ))
        return cands

    def propose_fragment_and_specialise(
        self, real_samples, gen_samples, w_pos, w_neg, bimodal_rules, current_rules, cycle, rng
    ) -> List[CandidateProposal]:
        """Self-Abstraction Rule Lifting: whenever a k=2 edge rule is active (e.g., A-[+]->B),
        propose lifting/replacing it with residual-enriched k=3 super-motifs from `fastmotifs`!"""
        k2_rules = [r for r in current_rules if len(r.spec.get("node_labels", [])) == 2]
        if not k2_rules:
            return []
        existing = {r.rule_id for r in current_rules}
        r_graphs = [adj_to_digraph(a) for a in real_samples]
        g_graphs = [adj_to_digraph(a) for a in gen_samples]
        pos_m, neg_m = mine_autoseed_graph_contrastive(
            r_graphs, g_graphs, w_pos=w_pos, w_neg=w_neg,
            ks=(3,), edge_label="etype", edge_label_names=EDGE_LABEL_NAMES,
            min_count=6, top_pos=8, top_neg=6, max_graphs_per_side=320, threads=4,
        )
        props: List[CandidateProposal] = []
        for r2 in k2_rules[:2]:
            labs2 = set(r2.spec["node_labels"])
            for item in pos_m + neg_m:
                rid = f"ag_{item['key_repr']}"
                if rid in existing or not labs2.issubset(set(item["node_labels"])):
                    continue
                pol = int(item["polarity"])
                r3 = Rule(
                    rule_id=rid, kind="autoseed_graph_motif",
                    description=f"LIFTED-GRAPH({'+' if pol > 0 else '-'}) {item['description']} [z={item['z']:.1f}]",
                    spec={"type": "graph_motif", "node_labels": item["node_labels"], "edges": item["edges"]},
                    polarity=pol, code_bits=6.0 + 3.0 * item["k"] + 2.5 * len(item["edges"]),
                    parent_ids=[r2.rule_id], birth_cycle=cycle, lifecycle_op="specialise",
                )
                # Propose both additive specialization and replacement of the k=2 proxy
                props.append(CandidateProposal(
                    op="specialise", add_rules=[r3], remove_rule_ids=[r2.rule_id],
                    score=float(item["z"]), reason=f"Lift k=2 proxy {r2.rule_id} -> k=3 {rid}",
                ))
        return props[:8]


def run_phase3b_dense_graph_gnn(seeds: Sequence[int] = (821, 822, 823)) -> Dict[str, Any]:
    print("\n=== PHASE 3B: DENSE LABELLED GRAPH + 2-WL GNN CRITIC + RULE LIFTING (WALL 5) ===", flush=True)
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
        tr = gt_model.sample(700, rng)
        va = gt_model.sample(300, rng)
        te = gt_model.sample(300, rng)
        adapter = GNNLabelledGraphAdapter(gt_model, gt_rules)

        # Start directly at D5_GraphMPNN2WL (permutation-equivariant 2-WL GNN critic!)
        cfg = ASEConfig(
            max_cycles=7, start_disc_level=5, max_disc_level=5,
            disc_epochs=24, top_k_emerge_test=12, max_rules_added_per_cycle=3,
            selection_margin_bits=1.0, seed=seed, verbose=True,
        )
        ase = AdversarialSelfExtractor(adapter, cfg).run(tr, va)
        ev_d = evaluate_model_common(
            "D_ASE_GNN2WL_SelfAbstract", adapter, ase.final_model, tr, te,
            ase.total_wall_seconds, seed=seed, disc_epochs=18,
            extra_metrics={"lifecycle_counts": ase.lifecycle_counts},
        )
        gt = ev_d["ground_truth"]
        ds = ev_d["independent_discriminators"]["summary"]
        print(
            f"  [GNN dense seed={seed}] maxAUC={ds['max_auc']:.3f} | excessNLL={gt['excess_nll_over_oracle_bits']:+.4f}b "
            f"| MDL={ev_d['test_total_mdl_bits']:.0f}b (L={ev_d['model_bits']:.0f}b) | F1={gt['mechanism_f1']:.2f} "
            f"| matched={gt['matched_gt_ids']} (shoulder={gt['rare_shoulder_recovered']}, forbidCyc={gt['forbidden_cycle_recovered']})",
            flush=True,
        )
        per_seed.append({"seed": seed, "D_GNN": ev_d, "lifecycle": ase.lifecycle_counts})
        p = os.path.join(OUT_DIR, "exp3b_dense_graph_gnn2wl.json")
        with open(p + ".tmp", "w") as f:
            json.dump({"per_seed": per_seed}, f, indent=2)
        os.replace(p + ".tmp", p)

    agg = {
        "max_auc_mean": float(np.mean([p["D_GNN"]["independent_discriminators"]["summary"]["max_auc"] for p in per_seed])),
        "excess_nll_mean": float(np.mean([p["D_GNN"]["ground_truth"]["excess_nll_over_oracle_bits"] for p in per_seed])),
        "mdl_mean": float(np.mean([p["D_GNN"]["test_total_mdl_bits"] for p in per_seed])),
        "f1_mean": float(np.mean([p["D_GNN"]["ground_truth"]["mechanism_f1"] for p in per_seed])),
        "ffl_rate": float(np.mean([1.0 if "gt_coherent_ffl" in p["D_GNN"]["ground_truth"]["matched_gt_ids"] else 0.0 for p in per_seed])),
        "shoulder_rate": float(np.mean([1.0 if p["D_GNN"]["ground_truth"]["rare_shoulder_recovered"] else 0.0 for p in per_seed])),
        "forbid_cycle_rate": float(np.mean([1.0 if p["D_GNN"]["ground_truth"]["forbidden_cycle_recovered"] else 0.0 for p in per_seed])),
    }
    out = {"per_seed": per_seed, "aggregate": agg}
    p = os.path.join(OUT_DIR, "exp3b_dense_graph_gnn2wl.json")
    with open(p + ".tmp", "w") as f:
        json.dump(out, f, indent=2)
    os.replace(p + ".tmp", p)
    print("\n=== PHASE 3B AGGREGATE ===", json.dumps(agg, indent=2), flush=True)
    return out


if __name__ == "__main__":
    run_phase3b_dense_graph_gnn()
