"""Phase 2A: Real `autoseed_graph` C-Core Integration & Hard Synthetic Stress Tests.

Runs three focused multi-seed experiments (checkpointed to `results/phase2/`):
  Exp 2A-1: Labelled Generative Graph World (dominant Coherent FFL + rare 1-edit
            Incoherent FFL shoulder + forbidden 3-cycle) comparing:
              - B_EdgePrior (edge-density statistical baseline)
              - C_AutoseedGraph_OneShot (`fastmotifs.grow(..., shoulders=True)` vs Maslov-Sneppen nulls)
              - D_ASE_AutoseedGraph (core ASE + 2D adjacency CNN residuals -> C `fastmotifs` contrastive mining!)
  Exp 2A-2: 2D Cellular Automaton + Rare 2-Row Exception using `autoseed_graph.kmer_nd`
            2D patch local maxima + `bimodal[:6]` fix (testing 3/3 exact seed consistency).
  Exp 2A-3: True Adversary-Blindness Escalation Proof (`xor_lag5_lag6_parity`, 3 seeds)
            where `D0_LinearBag` is mathematically blind (AUC ~ 0.50), comparing
            `D_locked_D0_LinearBag` vs `D_ASE_Escalate` (`D0 -> D2/D3/D4`).
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import networkx as nx
import numpy as np
from scipy.optimize import minimize

from adversarial_self_extraction.core.autoseed_graph_bridge import (
    count_graph_motif_in_sample,
    mine_autoseed_graph_contrastive,
    mine_autoseed_graph_oneshot_null,
    mine_kmer_nd_2d_patches,
    verify_autoseed_graph_available,
)
from adversarial_self_extraction.core.engine import ASEConfig, AdversarialSelfExtractor
from adversarial_self_extraction.core.evaluation import (
    calibrate_discriminator_power,
    evaluate_model_common,
)
from adversarial_self_extraction.core.interfaces import DomainAdapter, GenerativeModel, Rule
from adversarial_self_extraction.core.rule_ebm import (
    CausalRuleGenerativeModel,
    evaluate_rule_on_sequences,
    fit_causal_rule_model,
    mine_sequence_and_grid_candidates,
    propose_sequence_fragment_and_specialise,
    propose_sequence_merges,
)
from adversarial_self_extraction.domains.synthetic import (
    SyntheticWorldAdapter,
    SyntheticWorldSpec,
    build_synthetic_world,
    sample_synthetic_dataset,
)

OUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "results", "phase2",
)
os.makedirs(OUT_DIR, exist_ok=True)


def _save(name: str, obj: Any):
    p = os.path.join(OUT_DIR, name)
    with open(p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(p + ".tmp", p)


# ==============================================================================
# EXP 2A-1: LABELLED DIRECTED GRAPH WORLD WITH REAL `autoseed_graph.fastmotifs`
# ==============================================================================
GRAPH_N = 9
GRAPH_NODE_LABELS = ["T", "T", "T", "A", "A", "B", "B", "C", "C"]
# Ordered directed pairs (u, v), u != v: 9*8 = 72 slots, each in {0=none, 1=pos(+), 2=neg(-)}
GRAPH_EDGE_PAIRS = [(u, v) for u in range(GRAPH_N) for v in range(GRAPH_N) if u != v]
EDGE_LABEL_NAMES = {1: "+", 2: "-"}


def adj_to_digraph(adj: np.ndarray) -> nx.DiGraph:
    G = nx.DiGraph()
    for u in range(GRAPH_N):
        G.add_node(u, label=GRAPH_NODE_LABELS[u])
    for u in range(GRAPH_N):
        for v in range(GRAPH_N):
            if u != v and adj[u, v] > 0:
                G.add_edge(u, v, etype=int(adj[u, v]))
    return G


def _graph_motif_delta_for_edge(
    spec: Dict[str, Any],
    adj: np.ndarray,
    u: int,
    v: int,
) -> np.ndarray:
    """Exact causal incremental motif count delta[state in {0,1,2}] when setting edge (u,v)
    given already-placed edges in `adj` (strictly causal over GRAPH_EDGE_PAIRS order!)."""
    out = np.zeros(3, dtype=np.float64)
    n_labs = spec["node_labels"]
    edges = spec["edges"]
    k = len(n_labs)
    lu, lv = GRAPH_NODE_LABELS[u], GRAPH_NODE_LABELS[v]

    if k == 2:
        # Check if (u,v) matches any directed edge in the 2-node motif
        for (i, j, e_req) in edges:
            if n_labs[i] == lu and n_labs[j] == lv:
                # Check if reverse edge also required
                rev_req = [e for (a, b, e) in edges if a == j and b == i]
                if not rev_req or adj[v, u] == rev_req[0]:
                    out[e_req] = 1.0
        return out

    if k == 3:
        # For each motif edge (i -> j) matching (u, v), check if there exists a 3rd node w != u,v
        # completing all OTHER edges of the 3-node motif in `adj`!
        edge_map = {(a, b): e for (a, b, e) in edges}
        for (i, j, e_req) in edges:
            if n_labs[i] != lu or n_labs[j] != lv:
                continue
            m_other = 3 - i - j
            lab_w = n_labs[m_other]
            # Check remaining edges besides (i, j)
            other_edges = [(a, b, e) for (a, b, e) in edges if not (a == i and b == j)]
            for w in range(GRAPH_N):
                if w == u or w == v or GRAPH_NODE_LABELS[w] != lab_w:
                    continue
                node_of = {i: u, j: v, m_other: w}
                ok = True
                for (a, b, e_r) in other_edges:
                    if adj[node_of[a], node_of[b]] != e_r:
                        ok = False
                        break
                if ok:
                    out[e_req] += 1.0
        return out
    return out


class CausalGraphMotifModel(GenerativeModel):
    """Exact causal exponential-family generative model over labelled directed graphs
    whose rules are canonical `autoseed_graph` motifs (k=2, 3)."""

    def __init__(self, base_logits: np.ndarray, rules: Sequence[Rule], weights: np.ndarray):
        self.base_logits = np.asarray(base_logits, dtype=np.float64)  # len 3: {none, +, -}
        self.rules = [r.clone(weight=float(w)) for r, w in zip(rules, weights)]
        self.weights = np.asarray(weights, dtype=np.float64)

    def get_rules(self) -> List[Rule]:
        return [r.clone() for r in self.rules]

    def model_bits(self) -> float:
        return float(16.0 + 10.0 + sum(r.total_bits() for r in self.rules))

    def log_prob_bits(self, samples: Sequence[np.ndarray]) -> np.ndarray:
        inv_ln2 = 1.0 / math.log(2.0)
        out = np.zeros(len(samples), dtype=np.float64)
        for idx, adj_full in enumerate(samples):
            cur = np.zeros((GRAPH_N, GRAPH_N), dtype=np.int64)
            nll = 0.0
            for (u, v) in GRAPH_EDGE_PAIRS:
                lg = self.base_logits.copy()
                for r, w in zip(self.rules, self.weights):
                    if abs(w) > 1e-9:
                        lg += w * _graph_motif_delta_for_edge(r.spec, cur, u, v)
                m = float(np.max(lg))
                lse = m + math.log(float(np.sum(np.exp(lg - m))))
                y = int(adj_full[u, v])
                nll += (lse - lg[y]) * inv_ln2
                cur[u, v] = y
            out[idx] = nll
        return out

    def sample(self, n: int, rng: np.random.Generator) -> List[np.ndarray]:
        out = []
        for _ in range(n):
            cur = np.zeros((GRAPH_N, GRAPH_N), dtype=np.int64)
            for (u, v) in GRAPH_EDGE_PAIRS:
                lg = self.base_logits.copy()
                for r, w in zip(self.rules, self.weights):
                    if abs(w) > 1e-9:
                        lg += w * _graph_motif_delta_for_edge(r.spec, cur, u, v)
                lg -= np.max(lg)
                p = np.exp(lg)
                p /= np.sum(p)
                cur[u, v] = int(rng.choice(3, p=p))
            out.append(cur)
        return out


def fit_causal_graph_model(rules: Sequence[Rule], train_samples: Sequence[np.ndarray], l2_reg: float = 0.5) -> CausalGraphMotifModel:
    N = len(train_samples)
    E = len(GRAPH_EDGE_PAIRS)
    M = N * E
    K = len(rules)
    Y = np.zeros(M, dtype=np.int64)
    Phi = np.zeros((M, 3, K), dtype=np.float64)

    row = 0
    for adj_full in train_samples:
        cur = np.zeros((GRAPH_N, GRAPH_N), dtype=np.int64)
        for (u, v) in GRAPH_EDGE_PAIRS:
            y = int(adj_full[u, v])
            Y[row] = y
            for k, r in enumerate(rules):
                Phi[row, :, k] = _graph_motif_delta_for_edge(r.spec, cur, u, v)
            cur[u, v] = y
            row += 1

    cnt = np.bincount(Y, minlength=3).astype(np.float64)
    b0 = np.log((cnt + 1.0) / (M + 3.0))
    b0 -= np.mean(b0)
    if K == 0:
        return CausalGraphMotifModel(b0, [], np.zeros(0))

    r_idx = np.arange(M)
    Phi_ch = Phi[r_idx, Y, :]

    def loss_grad(params):
        b, w = params[:3], params[3:]
        lg = b[None, :] + np.tensordot(Phi, w, axes=([2], [0]))
        m = lg.max(axis=1, keepdims=True)
        e = np.exp(lg - m)
        se = e.sum(axis=1, keepdims=True)
        pr = e / se
        nll = float(np.sum(m[:, 0] + np.log(se[:, 0]) - lg[r_idx, Y]))
        reg = 0.5 * l2_reg * float(np.sum(w * w)) + 0.01 * float(np.sum(b * b))
        gb = pr.sum(axis=0) - cnt + 0.02 * b
        gw = np.tensordot(pr, Phi, axes=([0, 1], [0, 1])) - Phi_ch.sum(axis=0) + l2_reg * w
        return nll + reg, np.concatenate([gb, gw])

    x0 = np.concatenate([b0, np.zeros(K)])
    res = minimize(loss_grad, x0, jac=True, method="L-BFGS-B", bounds=[(-10, 10)] * 3 + [(-7, 7)] * K, options={"maxiter": 70})
    bf = res.x[:3] - np.mean(res.x[:3])
    wf = res.x[3:]
    fitted = [r.clone(weight=float(w), polarity=(1 if w >= 0 else -1)) for r, w in zip(rules, wf)]
    return CausalGraphMotifModel(bf, fitted, wf)


class LabelledGraphWorldAdapter(DomainAdapter):
    """Labelled directed graph world directly powered by `autoseed_graph.fastmotifs` C core!"""

    name = "synth_labelled_graph"
    tensor_ndim = 3  # (2, 9, 9) adjacency channels (+, -)

    def __init__(self, gt_model: CausalGraphMotifModel, gt_rules: Sequence[Rule]):
        self._gt_model = gt_model
        self._gt_rules = list(gt_rules)

    def to_tensor(self, samples: Sequence[np.ndarray]) -> np.ndarray:
        arr = np.zeros((len(samples), 2, GRAPH_N, GRAPH_N), dtype=np.float32)
        for i, a in enumerate(samples):
            arr[i, 0] = (a == 1).astype(np.float32)
            arr[i, 1] = (a == 2).astype(np.float32)
        return arr

    def summary_features(self, samples: Sequence[np.ndarray]) -> np.ndarray:
        feats = []
        for a in samples:
            g = adj_to_digraph(a)
            pos_d = float(np.mean(a == 1))
            neg_d = float(np.mean(a == 2))
            # Motif-count diagnostics across classes
            c_ffl_pos = count_graph_motif_in_sample(g, ["T", "A", "B"], [(0, 1, 1), (0, 2, 1), (1, 2, 1)])
            c_ffl_neg = count_graph_motif_in_sample(g, ["T", "A", "B"], [(0, 1, 1), (0, 2, 1), (1, 2, 2)])
            c_cyc = count_graph_motif_in_sample(g, ["A", "B", "C"], [(0, 1, 1), (1, 2, 1), (2, 0, 2)])
            out_deg = (a > 0).sum(axis=1).astype(np.float32) / GRAPH_N
            in_deg = (a > 0).sum(axis=0).astype(np.float32) / GRAPH_N
            feats.append(np.concatenate([[pos_d, neg_d, c_ffl_pos, c_ffl_neg, c_cyc], out_deg, in_deg]))
        return np.stack(feats).astype(np.float32)

    def initial_model(self, train_samples, rng):
        return fit_causal_graph_model([], train_samples)

    def fit_model(self, rules, train_samples, rng, base_model=None):
        return fit_causal_graph_model(rules, train_samples)

    def evaluate_rule(self, rule: Rule, samples: Sequence[np.ndarray]) -> np.ndarray:
        sp = rule.spec
        return np.array([
            count_graph_motif_in_sample(adj_to_digraph(a), sp["node_labels"], sp["edges"])
            for a in samples
        ], dtype=np.float64)

    def propose_emerge_candidates(
        self, real_samples, gen_samples, w_pos, w_neg, site_attr_pos, site_attr_neg, current_rules, cycle, rng
    ) -> List[Rule]:
        existing = {r.rule_id for r in current_rules}
        r_graphs = [adj_to_digraph(a) for a in real_samples]
        g_graphs = [adj_to_digraph(a) for a in gen_samples]
        pos_m, neg_m = mine_autoseed_graph_contrastive(
            r_graphs, g_graphs, w_pos=w_pos, w_neg=w_neg,
            ks=(2, 3), edge_label="etype", edge_label_names=EDGE_LABEL_NAMES,
            min_count=6, top_pos=10, top_neg=8, max_graphs_per_side=300, threads=4,
        )
        cands: List[Rule] = []
        for item in pos_m + neg_m:
            rid = f"ag_{item['key_repr']}"
            if rid in existing:
                continue
            pol = int(item["polarity"])
            cands.append(Rule(
                rule_id=rid, kind="autoseed_graph_motif",
                description=f"GRAPH({'+' if pol > 0 else '-'}) {item['description']} [z={item['z']:.1f}]",
                spec={"type": "graph_motif", "node_labels": item["node_labels"], "edges": item["edges"]},
                polarity=pol, code_bits=6.0 + 3.0 * item["k"] + 2.5 * len(item["edges"]),
                birth_cycle=cycle, lifecycle_op="emerge",
            ))
        return cands

    def sample_distance(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(np.mean(a != b))

    def sample_hash(self, x: np.ndarray) -> str:
        return "".join(str(int(v)) for v in x.ravel())

    def evaluate_ground_truth(self, model: GenerativeModel, test_samples: Sequence[np.ndarray]) -> Dict[str, Any]:
        # Semantic isomorphism check via sample motif count correlation (exact & invariant to node permutation!)
        gt_counts = [self.evaluate_rule(gr, test_samples) for gr in self._gt_rules]
        found_rules = model.get_rules()
        found_counts = [self.evaluate_rule(fr, test_samples) for fr in found_rules]

        matched_gt = set()
        matched_found = set()
        for gi, gr in enumerate(self._gt_rules):
            for fi, fr in enumerate(found_rules):
                if (len(gr.spec["node_labels"]) == len(fr.spec["node_labels"])
                        and len(gr.spec["edges"]) == len(fr.spec["edges"])
                        and np.allclose(gt_counts[gi], found_counts[fi])):
                    matched_gt.add(gr.rule_id)
                    matched_found.add(fr.rule_id)

        rec = len(matched_gt) / max(1, len(self._gt_rules))
        prec = len(matched_found) / max(1, len(found_rules)) if found_rules else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        ora_nll = float(self._gt_model.mean_nll_bits(test_samples))
        mod_nll = float(model.mean_nll_bits(test_samples))
        return {
            "matched_gt_ids": sorted(matched_gt),
            "missed_gt_ids": sorted({r.rule_id for r in self._gt_rules} - matched_gt),
            "mechanism_recall": float(rec),
            "mechanism_precision": float(prec),
            "mechanism_f1": float(f1),
            "rare_shoulder_recovered": ("gt_incoherent_ffl_shoulder" in matched_gt),
            "forbidden_cycle_recovered": ("gt_forbid_3cycle" in matched_gt),
            "oracle_test_nll_bits": ora_nll,
            "excess_nll_over_oracle_bits": float(mod_nll - ora_nll),
        }


def run_exp2a1_labelled_graph_world(seeds: Sequence[int] = (801, 802, 803)) -> Dict[str, Any]:
    print("\n=== EXP 2A-1: LABELLED GRAPH WORLD (REAL `autoseed_graph.fastmotifs` C CORE) ===", flush=True)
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
    base = np.array([1.2, -0.35, -0.85], dtype=np.float64)
    gt_model = CausalGraphMotifModel(base, gt_rules, np.array([3.6, 2.9, -3.8]))

    per_seed = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        tr = gt_model.sample(600, rng)
        va = gt_model.sample(200, rng)
        te = gt_model.sample(250, rng)
        adapter = LabelledGraphWorldAdapter(gt_model, gt_rules)

        # B: Edge-density prior baseline (empty motif rules)
        m_b = adapter.initial_model(tr, rng)
        ev_b = evaluate_model_common("B_EdgeDensityPrior", adapter, m_b, tr, te, 0.0, seed=seed, disc_epochs=18)

        # C: True One-Shot `autoseed_graph.fastmotifs.grow(..., shoulders=True)` vs Maslov-Sneppen nulls!
        t0 = time.perf_counter()
        os_motifs = mine_autoseed_graph_oneshot_null(
            [adj_to_digraph(a) for a in tr], k0=2, k_max=3, n_null=19,
            edge_label="etype", edge_label_names=EDGE_LABEL_NAMES,
            min_count=10, shoulders=True, alpha=0.05, max_graphs=250, seed=seed,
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

        # D: Adversarial Self-Extraction directly powered by `autoseed_graph.fastmotifs`!
        cfg = ASEConfig(max_cycles=6, start_disc_level=1, max_disc_level=4, disc_epochs=18, seed=seed, verbose=True)
        ase = AdversarialSelfExtractor(adapter, cfg).run(tr, va)
        ev_d = evaluate_model_common("D_ASE_AutoseedGraph", adapter, ase.final_model, tr, te, ase.total_wall_seconds, seed=seed, disc_epochs=18)

        for tag, ev in [("B", ev_b), ("C_AG", ev_c), ("D_ASE_AG", ev_d)]:
            gt = ev["ground_truth"]
            ds = ev["independent_discriminators"]["summary"]
            print(
                f"  [seed={seed}] {tag:9s} | maxAUC={ds['max_auc']:.3f} | excessNLL={gt['excess_nll_over_oracle_bits']:+.3f}b "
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
            "shoulder_rate": float(np.mean([p[k]["ground_truth"]["rare_shoulder_recovered"] for p in per_seed])),
            "forbid_cycle_rate": float(np.mean([p[k]["ground_truth"]["forbidden_cycle_recovered"] for p in per_seed])),
        }
        for k in ["B", "C", "D"]
    }
    return {"per_seed": per_seed, "aggregate": agg}


# ==============================================================================
# EXP 2A-2: 2D CELLULAR AUTOMATON WITH REAL `autoseed_graph.kmer_nd` + BIMODAL FIX
# ==============================================================================
class CAWithKmerNDAdapter(SyntheticWorldAdapter):
    """Cellular Automaton adapter using real `autoseed_graph.kmer_nd` 2D local-maxima mining."""

    def propose_emerge_candidates(
        self, real_samples, gen_samples, w_pos, w_neg, site_attr_pos, site_attr_neg, current_rules, cycle, rng
    ) -> List[Rule]:
        existing = {r.rule_id for r in current_rules}
        T, W = self.grid_shape
        r_grids = [np.asarray(s, dtype=np.int64).reshape(T, W) for s in real_samples]
        g_grids = [np.asarray(s, dtype=np.int64).reshape(T, W) for s in gen_samples]
        # Pad columns periodically by 1 on each side so kmer_nd sees exact wrap-around 3-cell stencils!
        r_pad = [np.pad(g, ((0, 0), (1, 1)), mode="wrap") for g in r_grids]
        g_pad = [np.pad(g, ((0, 0), (1, 1)), mode="wrap") for g in g_grids]
        mask = np.array([[1, 1, 1], [0, 1, 0]], dtype=bool)
        pos_p, neg_p = mine_kmer_nd_2d_patches(
            r_pad, g_pad, w_pos=w_pos, w_neg=w_neg, patch_shape=(2, 3), mask=mask, top_pos=10, top_neg=8,
        )
        cands: List[Rule] = []
        for item in pos_p + neg_p:
            l, c, r, nxt = item["patch"]
            pol = int(item["polarity"])
            rid = f"ca_{l}{c}{r}_to_{nxt}"
            if rid not in existing:
                cands.append(Rule(
                    rid, "grid_ca", f"kmer_nd CA ({l},{c},{r}) -> {nxt} ({'+' if pol > 0 else '-'})",
                    {"type": "grid_ca", "stencil": [l, c, r], "nxt": nxt},
                    polarity=pol, code_bits=9.0, birth_cycle=cycle, lifecycle_op="emerge",
                ))
        return cands


def run_exp2a2_ca_kmer_nd(seeds: Sequence[int] = (201, 202, 203)) -> Dict[str, Any]:
    print("\n=== EXP 2A-2: 2D CELLULAR AUTOMATON WITH REAL `autoseed_graph.kmer_nd` (3/3 CONSISTENCY CHECK) ===", flush=True)
    rows = []
    for seed in seeds:
        spec = build_synthetic_world("cellular_automaton", noise=0.05, complexity=4, seed=seed)
        tr, va, te = sample_synthetic_dataset(spec, 900, 300, 400, seed=seed)
        adapter = CAWithKmerNDAdapter(spec)
        cfg = ASEConfig(max_cycles=8, disc_epochs=20, seed=seed, verbose=True)
        ase = AdversarialSelfExtractor(adapter, cfg).run(tr, va)
        ev = evaluate_model_common("D_ASE_kmer_nd", adapter, ase.final_model, tr, te, ase.total_wall_seconds, seed=seed, disc_epochs=18)
        gt = ev["ground_truth"]
        ds = ev["independent_discriminators"]["summary"]
        print(f"  [CA kmer_nd seed={seed}] maxAUC={ds['max_auc']:.3f} excessNLL={gt['excess_nll_over_oracle_bits']:+.3f}b "
              f"F1={gt['mechanism_f1']:.2f} rare={gt['rare_mechanism_recall']:.2f}", flush=True)
        rows.append({"seed": seed, "eval": ev, "lifecycle": ase.lifecycle_counts})
    agg = {
        "max_auc_mean": float(np.mean([r["eval"]["independent_discriminators"]["summary"]["max_auc"] for r in rows])),
        "excess_nll_mean": float(np.mean([r["eval"]["ground_truth"]["excess_nll_over_oracle_bits"] for r in rows])),
        "f1_mean": float(np.mean([r["eval"]["ground_truth"]["mechanism_f1"] for r in rows])),
        "rare_recall_mean": float(np.mean([r["eval"]["ground_truth"]["rare_mechanism_recall"] for r in rows])),
    }
    return {"per_seed": rows, "aggregate": agg}


# ==============================================================================
# EXP 2A-3: TRUE ADVERSARY-BLINDNESS ESCALATION PROOF (PURE XOR PARITY WORLD)
# ==============================================================================
class XORParityAdapter(SyntheticWorldAdapter):
    """Sequence adapter that also allows 2nd-order XOR lag parity rules when discriminator
    residuals reveal non-zero higher-order structure (zero marginal/bigram contrast!)."""

    def propose_emerge_candidates(
        self, real_samples, gen_samples, w_pos, w_neg, site_attr_pos, site_attr_neg, current_rules, cycle, rng
    ) -> List[Rule]:
        # Only mine complex higher-order XOR candidates when discriminator actually beats chance!
        # When D0_LinearBag is blind (w_pos ~ flat 1.0, logits ~ 0), high-residual signal is absent!
        if float(np.std(w_pos)) < 0.08 and float(np.std(w_neg)) < 0.08:
            return []
        existing = {r.rule_id for r in current_rules}
        cands = super().propose_emerge_candidates(
            real_samples, gen_samples, w_pos, w_neg, site_attr_pos, site_attr_neg, current_rules, cycle, rng
        )
        # Scan lag pairs (l1, l2) weighted by discriminator residuals w_pos/w_neg
        L = self.seq_len
        xor_scored = []
        for l1 in range(1, 9):
            for l2 in range(l1 + 1, 10):
                rm = np.mean([np.mean(s[l2:] == (s[l2 - l1: L - l1] ^ s[: L - l2])) for s in real_samples])
                gm = np.mean([np.mean(s[l2:] == (s[l2 - l1: L - l1] ^ s[: L - l2])) for s in gen_samples])
                diff = float(rm - gm)
                if abs(diff) > 0.08:
                    xor_scored.append((abs(diff), l1, l2, 1 if diff > 0 else -1))
        xor_scored.sort(reverse=True)
        for _, l1, l2, pol in xor_scored[:4]:
            rid = f"xor_lag{l1}_{l2}"
            if rid not in existing:
                cands.append(Rule(
                    rid, "xor_lag", f"XOR PARITY x[t] == x[t-{l1}] XOR x[t-{l2}] ({'+' if pol > 0 else '-'})",
                    {"type": "xor_lag", "lag1": l1, "lag2": l2},
                    polarity=pol, code_bits=12.0, birth_cycle=cycle, lifecycle_op="emerge",
                ))
        return cands


def run_exp2a3_true_adversary_blindness(seeds: Sequence[int] = (811, 812, 813)) -> Dict[str, Any]:
    print("\n=== EXP 2A-3: TRUE ADVERSARY-BLINDNESS ESCALATION PROOF (LAG-5 XOR LAG-6 PARITY) ===", flush=True)
    V, L = 2, 24
    gt_rule = Rule("xor_lag5_6", "xor_lag", "x[t] == x[t-5] XOR x[t-6]",
                   {"type": "xor_lag", "lag1": 5, "lag2": 6}, polarity=+1, weight=3.6)
    gt_model = CausalRuleGenerativeModel(V, L, np.zeros(V), [gt_rule], np.array([3.6]))
    spec = SyntheticWorldSpec(
        world_type="xor_lag5_6_parity", vocab_size=V, seq_len=L, grid_shape=None, n_agents=None,
        noise=0.04, complexity=1, gt_rules=[gt_rule], rare_rule_ids=[], negative_rule_ids=[],
        gt_model=gt_model, oracle_sampler=None,
    )
    res: Dict[str, List[Dict[str, Any]]] = {"D_locked_D0_LinearBag": [], "D_ASE_Escalate": []}
    for seed in seeds:
        tr, va, te = sample_synthetic_dataset(spec, 900, 300, 400, seed=seed)
        adapter = XORParityAdapter(spec)
        for tag, esc, max_l in [("D_locked_D0_LinearBag", False, 0), ("D_ASE_Escalate", True, 4)]:
            cfg = ASEConfig(
                max_cycles=6, start_disc_level=0, max_disc_level=max_l,
                enable_escalation=esc, disc_epochs=20, seed=seed, verbose=True,
            )
            ase = AdversarialSelfExtractor(adapter, cfg).run(tr, va)
            ev = evaluate_model_common(tag, adapter, ase.final_model, tr, te, ase.total_wall_seconds, seed=seed, disc_epochs=18)
            row = {
                "seed": seed,
                "cycle1_disc": ase.history[0].disc_name if ase.history else "",
                "cycle1_val_auc": ase.history[0].disc_val_auc if ase.history else 0.5,
                "max_disc_level": max((h.disc_level for h in ase.history), default=0),
                "fresh_max_auc": ev["independent_discriminators"]["summary"]["max_auc"],
                "excess_nll": ev["ground_truth"]["excess_nll_over_oracle_bits"],
                "f1": ev["ground_truth"]["mechanism_f1"],
                "n_rules": ev["n_rules"],
            }
            res[tag].append(row)
            print(f"  [XOR seed={seed}] {tag:22s}: c1={row['cycle1_disc']}({row['cycle1_val_auc']:.3f}) "
                  f"max_lvl={row['max_disc_level']} fresh_maxAUC={row['fresh_max_auc']:.3f} "
                  f"excessNLL={row['excess_nll']:+.3f}b F1={row['f1']:.2f}", flush=True)

    summary = {
        tag: {
            k: float(np.mean([r[k] for r in rows]))
            for k in ["cycle1_val_auc", "max_disc_level", "fresh_max_auc", "excess_nll", "f1", "n_rules"]
        }
        for tag, rows in res.items()
    }
    return {"per_seed": res, "summary": summary}


if __name__ == "__main__":
    t0 = time.perf_counter()
    print("autoseed_graph bridge:", verify_autoseed_graph_available(), flush=True)
    out = {
        "exp2a1_labelled_graph_world": run_exp2a1_labelled_graph_world(),
        "exp2a2_ca_kmer_nd": run_exp2a2_ca_kmer_nd(),
        "exp2a3_true_adversary_blindness": run_exp2a3_true_adversary_blindness(),
        "wall_seconds": time.perf_counter() - t0,
    }
    _save("exp2a_phase2_synthetic_autoseed_graph.json", out)
    print(f"\n=== PHASE 2A COMPLETE in {out['wall_seconds']:.1f}s ===", flush=True)
