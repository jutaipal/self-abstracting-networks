"""Phase 2B: Music v2 — Real `autoseed_graph` Multi-Scale Graph Motifs + Level-2 Thematic
Phrase Returns on Mozart & Haydn Public-Domain String Quartets (>= 95-year editions).

Apples-to-apples test on the EXACT SAME quartet-grouped splits (seeds 601, 602, 603) and
16-symbol transposition-invariant stream as Benchmark 3 v1, adding:
  1. Real `autoseed_graph.fastmotifs` C-core multi-scale temporal graph mining
     (edges: temporal_next lag-1, skip lag-2, bar-phrase lag-4) -> automatically converted
     into causal `graph_triad` rules (both positive enriched & negative forbidden!).
  2. Level-2 Hierarchical Thematic Phrase-Return rules (`motif_copy` at periods 2,4,6,8,12,16:
     if x[t-1]==x[t-1-P], repeat x[t]==x[t-P]) + 4-note classical motives (`max_ngram=4`).
  3. Direct comparison of:
       - C_AutoseedGraph_OneShot (`fastmotifs.grow` vs Maslov-Sneppen null, no adversarial loop)
       - D_ASE_v2_GraphHier (core ASE + neural residuals -> `autoseed_graph` + Level-2 hierarchy)
       - Against Benchmark 3 v1 numbers (A_TrackAC, B_Markov1, C_Autoseed, D_v1, E_Transformer)
       + 8-phrase passage Mozart-vs-Haydn composer persistence under frozen real judges!
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import networkx as nx
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from adversarial_self_extraction.core.autoseed_graph_bridge import (
    mine_autoseed_graph_contrastive,
    mine_autoseed_graph_oneshot_null,
)
from adversarial_self_extraction.core.discriminators import train_neural_discriminator
from adversarial_self_extraction.core.engine import ASEConfig, AdversarialSelfExtractor
from adversarial_self_extraction.core.evaluation import evaluate_model_common
from adversarial_self_extraction.core.interfaces import Rule
from adversarial_self_extraction.core.rule_ebm import (
    fit_causal_rule_model,
    mine_sequence_and_grid_candidates,
)
from adversarial_self_extraction.domains.music import (
    MUSIC_VOCAB_NAMES,
    MUSIC_VOCAB_SIZE,
    PHRASE_LEN,
    MusicDomainAdapter,
    load_mozart_haydn_quartets_grouped,
)

MUSIC_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/music_quartets_pd"
OUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "results", "phase2",
)
os.makedirs(OUT_DIR, exist_ok=True)

EDGE_LAG_MAP = {1: 1, 2: 2, 3: 4}  # edge_type -> temporal lag
EDGE_NAME_MAP = {1: "next", 2: "lag2", 3: "bar4"}


def phrase_to_multiscale_digraph(seq: np.ndarray) -> nx.DiGraph:
    """Convert one 32-event musical phrase into a multi-scale labelled directed score graph
    with temporal_next (1), skip-2 (2), and bar/phrase lag-4 (3) edges for `autoseed_graph`."""
    G = nx.DiGraph()
    L = len(seq)
    for t in range(L):
        G.add_node(t, label=str(int(seq[t])))
    for t in range(L):
        if t + 1 < L:
            G.add_edge(t, t + 1, etype=1)
        if t + 2 < L:
            G.add_edge(t, t + 2, etype=2)
        if t + 4 < L:
            G.add_edge(t, t + 4, etype=3)
    return G


def _graph_motif_to_causal_triad_rule(item: Dict[str, Any], cycle: int, lifecycle_op: str = "emerge") -> Optional[Rule]:
    """Convert an `autoseed_graph` 3-node multi-scale score motif into an exact causal `graph_triad` rule
    whenever the motif has a clear sink node (largest temporal position) with 2 incoming causal edges!"""
    if item["k"] != 3:
        return None
    n_labs = [int(x) for x in item["node_labels"]]
    edges = item["edges"]  # (i, j, etype)
    # Assign relative temporal offsets from edges (u -> v with lag = EDGE_LAG_MAP[etype])
    # Try each node s in {0,1,2} as the target/sink (t = 0) and solve relative times for the other two
    in_edges: Dict[int, List[Tuple[int, int]]] = {0: [], 1: [], 2: []}
    for (u, v, e) in edges:
        in_edges[v].append((u, EDGE_LAG_MAP.get(int(e), 1)))
    # Case 1: sink has 2 direct parents (u -> s with lag_a, v -> s with lag_b)
    for s in range(3):
        if len(in_edges[s]) == 2:
            (u1, l1), (u2, l2) = in_edges[s]
            if l1 != l2:
                if l1 > l2:
                    u1, l1, u2, l2 = u2, l2, u1, l1
                ta, tb, nxt = n_labs[u1], n_labs[u2], n_labs[s]
                pol = int(item["polarity"])
                rid = f"gtriad_l{l1}_{ta}_l{l2}_{tb}_to_{nxt}"
                desc = (
                    f"GRAPH-MOTIF [t-{l2}:{MUSIC_VOCAB_NAMES[tb]} & t-{l1}:{MUSIC_VOCAB_NAMES[ta]}] "
                    f"=> {MUSIC_VOCAB_NAMES[nxt]} ({'+' if pol > 0 else '-'})"
                )
                return Rule(
                    rule_id=rid, kind="graph_triad", description=desc,
                    spec={"type": "graph_triad", "lag_a": l1, "tok_a": ta, "lag_b": l2, "tok_b": tb, "nxt": nxt},
                    polarity=pol, code_bits=6.0 + 3.0 * math.log2(MUSIC_VOCAB_SIZE) + 4.0,
                    birth_cycle=cycle, lifecycle_op=lifecycle_op,
                )
    # Case 2: chain a -(l1)-> b -(l2)-> s  => a is at lag (l1+l2), b is at lag l2
    for s in range(3):
        if len(in_edges[s]) == 1:
            b, l2 = in_edges[s][0]
            if len(in_edges[b]) == 1:
                a, l1 = in_edges[b][0]
                if a != s:
                    la, lb = l2, l1 + l2
                    ta, tb, nxt = n_labs[b], n_labs[a], n_labs[s]
                    pol = int(item["polarity"])
                    rid = f"gtriad_l{la}_{ta}_l{lb}_{tb}_to_{nxt}"
                    desc = (
                        f"GRAPH-CHAIN [t-{lb}:{MUSIC_VOCAB_NAMES[tb]} -> t-{la}:{MUSIC_VOCAB_NAMES[ta]}] "
                        f"=> {MUSIC_VOCAB_NAMES[nxt]} ({'+' if pol > 0 else '-'})"
                    )
                    return Rule(
                        rule_id=rid, kind="graph_triad", description=desc,
                        spec={"type": "graph_triad", "lag_a": la, "tok_a": ta, "lag_b": lb, "tok_b": tb, "nxt": nxt},
                        polarity=pol, code_bits=6.0 + 3.0 * math.log2(MUSIC_VOCAB_SIZE) + 4.0,
                        birth_cycle=cycle, lifecycle_op=lifecycle_op,
                    )
    return None


class MusicPhase2GraphHierAdapter(MusicDomainAdapter):
    """Upgraded Music Adapter: real `autoseed_graph.fastmotifs` multi-scale graph motifs
    + Level-2 hierarchical thematic phrase returns (`motif_copy`) + 4-gram motives!"""

    def __init__(self, composer_name: str):
        super().__init__(composer_name)
        self.name = f"music_v2_graph_{composer_name.lower()}"

    def propose_emerge_candidates(
        self, real_samples, gen_samples, w_pos, w_neg, site_attr_pos, site_attr_neg, current_rules, cycle, rng
    ) -> List[Rule]:
        existing = {r.rule_id for r in current_rules}
        # 1. Universal sequence & lag candidates (now up to 4-note classical motives!)
        cands = mine_sequence_and_grid_candidates(
            real_samples=real_samples, gen_samples=gen_samples,
            w_pos=w_pos, w_neg=w_neg, site_attr_pos=site_attr_pos, site_attr_neg=site_attr_neg,
            vocab_size=self.vocab_size, current_rules=current_rules, cycle=cycle,
            max_ngram=4, max_lag=16, enable_balance_rules=False, enable_period_rules=True,
        )
        for r in cands:
            sp = r.spec
            if sp["type"] == "ngram":
                c_str = "->".join(MUSIC_VOCAB_NAMES[c] for c in sp["ctx"] if 0 <= c < MUSIC_VOCAB_SIZE)
                r.description = f"MOTIF [{c_str}] => {MUSIC_VOCAB_NAMES[sp['nxt']]} ({'+' if r.polarity > 0 else '-'})"
            elif sp["type"] == "lag_pair":
                r.description = f"LAG-{sp['lag']}: {MUSIC_VOCAB_NAMES[sp['src']]} => {MUSIC_VOCAB_NAMES[sp['dst']]} ({'+' if r.polarity > 0 else '-'})"
            elif sp["type"] == "period_copy":
                r.description = f"THEMATIC RETURN p={sp['period']} ({'+' if r.polarity > 0 else '-'})"

        # 2. Level-2 Hierarchical Phrase-Motif Return (`motif_copy` at periods 2,4,6,8,12,16)
        for p in (2, 3, 4, 6, 8, 12, 16):
            rid = f"motif_copy_{p}"
            if rid not in existing:
                cands.append(Rule(
                    rid, "motif_copy", f"LEVEL-2 PHRASE-MOTIF RETURN p={p} (+)",
                    {"type": "motif_copy", "period": p},
                    polarity=+1, code_bits=6.0 + math.log2(PHRASE_LEN),
                    birth_cycle=cycle, lifecycle_op="emerge",
                ))

        # 3. REAL `autoseed_graph.fastmotifs` C-core contrastive multi-scale graph motifs!
        r_graphs = [phrase_to_multiscale_digraph(s) for s in real_samples]
        g_graphs = [phrase_to_multiscale_digraph(s) for s in gen_samples]
        pos_gm, neg_gm = mine_autoseed_graph_contrastive(
            r_graphs, g_graphs, w_pos=w_pos, w_neg=w_neg,
            ks=(3,), edge_label="etype", edge_label_names=EDGE_NAME_MAP,
            min_count=12, top_pos=12, top_neg=8, max_graphs_per_side=160, threads=4,
        )
        seen_new = {r.rule_id for r in cands} | existing
        for item in pos_gm + neg_gm:
            r_g = _graph_motif_to_causal_triad_rule(item, cycle=cycle)
            if r_g is not None and r_g.rule_id not in seen_new:
                cands.append(r_g)
                seen_new.add(r_g.rule_id)

        return cands


def _passage_auc(p_m: np.ndarray, p_h: np.ndarray, k: int = 8, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    lm = np.log(np.clip(p_m, 1e-5, 1.0 - 1e-5) / np.clip(1.0 - p_m, 1e-5, 1.0))
    lh = np.log(np.clip(p_h, 1e-5, 1.0 - 1e-5) / np.clip(1.0 - p_h, 1e-5, 1.0))
    sm = [float(np.mean(rng.choice(lm, size=k, replace=True))) for _ in range(120)]
    sh = [float(np.mean(rng.choice(lh, size=k, replace=True))) for _ in range(120)]
    return float(roc_auc_score(np.concatenate([np.ones(120), np.zeros(120)]), np.array(sm + sh)))


def run_phase2b_music(seeds: Sequence[int] = (601, 602, 603)) -> Dict[str, Any]:
    print("\n=== PHASE 2B: MUSIC V2 (REAL `autoseed_graph` + LEVEL-2 PHRASE RETURNS, 3 SEEDS) ===", flush=True)
    per_seed = []
    for seed in seeds:
        corpus = load_mozart_haydn_quartets_grouped(MUSIC_ROOT, max_phrases_per_movement=14, seed=seed)
        shared = MusicDomainAdapter("Classical")

        # Train frozen real Mozart-vs-Haydn judges on real train quartets
        X_m_tr, X_h_tr = shared.to_tensor(corpus["Mozart"]["train"]), shared.to_tensor(corpus["Haydn"]["train"])
        X_m_va, X_h_va = shared.to_tensor(corpus["Mozart"]["val"]), shared.to_tensor(corpus["Haydn"]["val"])
        nn_judge = train_neural_discriminator(X_m_tr, X_h_tr, X_m_va, X_h_va, level=2, epochs=24, seed=seed + 3000, check_neg_control=False)
        F_tr = np.concatenate([shared.summary_features(corpus["Mozart"]["train"]), shared.summary_features(corpus["Haydn"]["train"])])
        y_tr = np.concatenate([np.ones(len(corpus["Mozart"]["train"])), np.zeros(len(corpus["Haydn"]["train"]))])
        scaler = StandardScaler().fit(F_tr)
        lr_judge = LogisticRegression(C=0.5, max_iter=500, random_state=seed).fit(scaler.transform(F_tr), y_tr)

        real_pass8_nn = _passage_auc(
            nn_judge.predict_proba(shared.to_tensor(corpus["Mozart"]["test"])),
            nn_judge.predict_proba(shared.to_tensor(corpus["Haydn"]["test"])),
            k=8, seed=seed,
        )
        real_pass8_lr = _passage_auc(
            lr_judge.predict_proba(scaler.transform(shared.summary_features(corpus["Mozart"]["test"])))[:, 1],
            lr_judge.predict_proba(scaler.transform(shared.summary_features(corpus["Haydn"]["test"])))[:, 1],
            k=8, seed=seed + 1,
        )

        comp_evals: Dict[str, Dict[str, Any]] = {"Mozart": {}, "Haydn": {}}
        models_d: Dict[str, Any] = {}
        models_c: Dict[str, Any] = {}

        for comp in ["Mozart", "Haydn"]:
            tr, va, te = corpus[comp]["train"], corpus[comp]["val"], corpus[comp]["test"]
            ad = MusicPhase2GraphHierAdapter(comp)
            rng = np.random.default_rng(seed)

            # C_AG: True One-Shot `autoseed_graph.fastmotifs.grow(..., shoulders=True)` (zero adversarial loop!)
            t0 = time.perf_counter()
            os_gm = mine_autoseed_graph_oneshot_null(
                [phrase_to_multiscale_digraph(s) for s in tr[:160]], k0=2, k_max=3, n_null=9,
                edge_label="etype", edge_label_names=EDGE_NAME_MAP, min_count=15, shoulders=True, max_graphs=160, seed=seed,
            )
            c_rules = []
            seen_c = set()
            for item in os_gm:
                r = _graph_motif_to_causal_triad_rule(item, cycle=0, lifecycle_op="autoseed_graph")
                if r is not None and r.rule_id not in seen_c:
                    c_rules.append(r)
                    seen_c.add(r.rule_id)
                if len(c_rules) >= 16:
                    break
            m_c = ad.fit_model(c_rules, tr, rng)
            t_c = time.perf_counter() - t0
            ev_c = evaluate_model_common("C_AutoseedGraph_OneShot", ad, m_c, tr, te, t_c, seed=seed, disc_epochs=18)

            # D_v2: Adversarial Self-Extraction + `autoseed_graph` + Level-2 Phrase Returns (12 cycles, up to 4 rules/cycle)
            cfg = ASEConfig(
                max_cycles=12, start_disc_level=1, max_disc_level=4,
                disc_epochs=20, top_k_emerge_test=10, max_rules_added_per_cycle=4,
                selection_margin_bits=1.0, seed=seed, verbose=True,
            )
            ase = AdversarialSelfExtractor(ad, cfg).run(tr, va)
            ev_d = evaluate_model_common(
                "D_ASE_v2_GraphHier", ad, ase.final_model, tr, te, ase.total_wall_seconds, seed=seed, disc_epochs=18,
                extra_metrics={
                    "lifecycle_counts": ase.lifecycle_counts,
                    "n_graph_triad_rules": sum(1 for r in ase.final_model.get_rules() if r.kind == "graph_triad"),
                    "n_level2_motif_copy_rules": sum(1 for r in ase.final_model.get_rules() if r.kind == "motif_copy"),
                },
            )
            comp_evals[comp] = {"C_AG": ev_c, "D_v2": ev_d}
            models_c[comp] = m_c
            models_d[comp] = ase.final_model

            for tag, ev in [("C_AG", ev_c), ("D_v2", ev_d)]:
                ds = ev["independent_discriminators"]["summary"]
                print(
                    f"  [seed={seed} {comp:6s}] {tag:5s} | maxAUC={ds['max_auc']:.3f} neuralAUC={ds['max_neural_auc']:.3f} | "
                    f"testNLL={ev['test_mean_nll_bits']:.2f}b MDL={ev['test_total_mdl_bits']:.0f}b (L={ev['model_bits']:.0f}b, rules={ev['n_rules']})",
                    flush=True,
                )

        # 8-phrase passage composer persistence
        rng_g = np.random.default_rng(seed + 555)
        gm, gh = models_d["Mozart"].sample(320, rng_g), models_d["Haydn"].sample(320, rng_g)
        gen_pass8_nn = _passage_auc(nn_judge.predict_proba(shared.to_tensor(gm)), nn_judge.predict_proba(shared.to_tensor(gh)), k=8, seed=seed)
        gen_pass8_lr = _passage_auc(
            lr_judge.predict_proba(scaler.transform(shared.summary_features(gm)))[:, 1],
            lr_judge.predict_proba(scaler.transform(shared.summary_features(gh)))[:, 1],
            k=8, seed=seed + 1,
        )
        print(
            f"  [seed={seed}] 8-Phrase Mozart-vs-Haydn Persistence: REAL(NN={real_pass8_nn:.3f}, LR={real_pass8_lr:.3f}) "
            f"| D_v2_GraphHier(NN={gen_pass8_nn:.3f}, LR={gen_pass8_lr:.3f})",
            flush=True,
        )
        per_seed.append({
            "seed": seed,
            "real_pass8": {"nn": real_pass8_nn, "lr": real_pass8_lr},
            "gen_d_v2_pass8": {"nn": gen_pass8_nn, "lr": gen_pass8_lr},
            "evals": comp_evals,
        })
        p = os.path.join(OUT_DIR, "exp2b_music_v2_graph_hier.json")
        with open(p + ".tmp", "w") as f:
            json.dump({"per_seed": per_seed}, f, indent=2)
        os.replace(p + ".tmp", p)

    # Aggregate across all 3 seeds
    agg = {}
    for comp in ["Mozart", "Haydn"]:
        agg[comp] = {}
        for k in ["C_AG", "D_v2"]:
            ms = [p["evals"][comp][k] for p in per_seed]
            agg[comp][k] = {
                "max_auc_mean": float(np.mean([m["independent_discriminators"]["summary"]["max_auc"] for m in ms])),
                "max_neural_auc_mean": float(np.mean([m["independent_discriminators"]["summary"]["max_neural_auc"] for m in ms])),
                "test_nll_mean": float(np.mean([m["test_mean_nll_bits"] for m in ms])),
                "model_bits_mean": float(np.mean([m["model_bits"] for m in ms])),
                "total_mdl_mean": float(np.mean([m["test_total_mdl_bits"] for m in ms])),
                "n_rules_mean": float(np.mean([m["n_rules"] for m in ms])),
            }
    agg["pass8_composer_persistence"] = {
        "real_nn_mean": float(np.mean([p["real_pass8"]["nn"] for p in per_seed])),
        "real_lr_mean": float(np.mean([p["real_pass8"]["lr"] for p in per_seed])),
        "d_v2_nn_mean": float(np.mean([p["gen_d_v2_pass8"]["nn"] for p in per_seed])),
        "d_v2_lr_mean": float(np.mean([p["gen_d_v2_pass8"]["lr"] for p in per_seed])),
    }
    p = os.path.join(OUT_DIR, "exp2b_music_v2_graph_hier.json")
    with open(p + ".tmp", "w") as f:
        json.dump({"per_seed": per_seed, "aggregate": agg}, f, indent=2)
    os.replace(p + ".tmp", p)
    print("\n=== PHASE 2B AGGREGATE ===", json.dumps(agg, indent=2), flush=True)
    return {"per_seed": per_seed, "aggregate": agg}


if __name__ == "__main__":
    run_phase2b_music()
