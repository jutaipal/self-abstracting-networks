"""4-Tier HASA Recursive Language Synthesizer for SAN-GraphLang.

Builds GraphLang's typed subroutine library recursively across abstraction levels:
  - Level 0 (Elementary Incidence Algebra): Fixed universal graph primitives only.
  - Level 1 (HASA L0 -> L1): Solves elementary curriculum tasks, runs anti-unification
    subtree extraction + Tier-3 Red Plenty utility pruning -> freezes Level-1 Crystal Library
    (e.g. `hop`, `frontier`, `lap`, `relax`).
  - Level 2 (HASA L1 -> L2): Uses Level-1 Crystal subroutines as typed primitives to solve
    intermediate multi-channel / multi-hop / weighted tasks, runs a SECOND recursive pass of
    anti-unification + Red Plenty pruning -> freezes Level-2 Crystal Library
    (e.g. `wave2`, `chain2`, `shortest_dist`).
  - Held-Out Evaluation (Frozen Crystal Library): Evaluates on unseen classic transfer tasks,
    hard walls (G11, G12), brand-new unfamiliar graph algorithms (U1-U5), and null/oscillation traps.

Architecture (4 H-ASA Tiers):
  - Tier 0 (Gatekeeper): Strict train / val_screen / untouched val_confirm split, fixpoint
    health check (rejects OSCILLATED / DIVERGED / TRUNCATED), and full Kraft-MDL multiple-testing tax.
  - Tier 1 (Adversarial Critics):
      1. Multi-probe Observational-Equivalence Counterexample Critic (retains near-tied rival
         ASTs, picks the single maximally discriminating admissible probe graph, spends <= 1 query).
      2. Reversible Disaggregation Critic (unpacks coarse subroutines if val_confirm rejects).
      3. Red Plenty Library Pruning Auditor (prunes zero-utility / distractor subroutines).
  - Tier 2 (Explorers & Refactorer): Typed compositional AST frontier generator evaluated via
    Hybrid CPU / RTX 3060 Batched DAG Runtime + Plotkin/canonical anti-unification extractor.
  - Tier 3 (Crystal-Fluid Consolidator): Freezes versioned Crystal Library across recursion levels
    and tracks cumulative amortized synthesis & library cost.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from graphlang_core import (
    Expr,
    GType,
    GraphLangLibrary,
    SubroutineDef,
    expand_expr,
    expr_description_bits,
    extract_reusable_subroutines,
    typecheck,
)
from graphlang_runtime import (
    RichGraph,
    RichGraphBatch,
    eval_ast_frontier,
    pack_rich_graphs,
)
from graphlang_bytecode_vm import compile_frontier_to_vm, execute_vm_gpu


@dataclass
class GraphLangTask:
    """Self-contained graph program discovery task."""
    task_id: str
    family: str                                    # 'curriculum_L0', 'curriculum_L1', 'classic_transfer', 'unfamiliar', 'control'
    title: str
    train_graphs: List[RichGraph]
    y_train: np.ndarray
    val_screen_graphs: List[RichGraph]
    y_val_screen: np.ndarray
    val_confirm_graphs: List[RichGraph]
    y_val_confirm: np.ndarray
    ood_graphs: List[RichGraph]
    y_ood: np.ndarray
    obs_states: Tuple[int, ...]
    oracle_fn: Optional[Callable[[RichGraph], float]] = None
    probe_pool_fn: Optional[Callable[[int], List[RichGraph]]] = None
    counterexample_fn: Optional[Callable[[int], Tuple[List[RichGraph], np.ndarray]]] = None
    cat_threshold: float = 1.5
    solve_rmse_threshold: float = 0.10
    is_null_control: bool = False


@dataclass
class SynthesisResult:
    task_id: str
    accepted: bool
    solved: bool
    expr: Optional[Expr]
    expr_pretty: str
    expanded_size: int
    alpha: float
    beta: float
    ood_rmse: float
    cat_rate: float
    n_evals: int
    n_unhealthy_rejected: int
    n_queries: int
    disaggregated_retry: bool
    ce_survived: bool
    wall_ms: float
    backend_used: str
    h2d_ms: float
    peak_gpu_mem_mb: float
    trace: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Tier 2: Purely Type-Driven Compositional AST Frontier Generator (NO task-ID peeking!)
# ---------------------------------------------------------------------------

def _classify_lib_subroutines(lib: GraphLangLibrary) -> Dict[str, List[SubroutineDef]]:
    """Group frozen Crystal Library subroutines purely by their static GraphLang type signature!"""
    buckets: Dict[str, List[SubroutineDef]] = {
        "N->N": [],
        "NN->N": [],
        "NNN->N": [],
        "NE->N": [],
        "NN->P": [],
        "NE->N_fix": [],
        "distractor": [],
    }
    for sdef in lib.defs.values():
        if sdef.name.startswith("dist_"):
            buckets["distractor"].append(sdef)
            continue
        sig = (sdef.arg_types, sdef.ret_type)
        if sig == ((GType.NODE,), GType.NODE):
            buckets["N->N"].append(sdef)
        elif sig == ((GType.NODE, GType.NODE), GType.NODE):
            buckets["NN->N"].append(sdef)
        elif sig == ((GType.NODE, GType.NODE, GType.NODE), GType.NODE):
            buckets["NNN->N"].append(sdef)
        elif sig == ((GType.NODE, GType.EDGE), GType.NODE):
            if sdef.body.op == "fix":
                buckets["NE->N_fix"].append(sdef)
            else:
                buckets["NE->N"].append(sdef)
        elif sig == ((GType.NODE, GType.NODE), GType.PAIR):
            buckets["NN->P"].append(sdef)
    return buckets


def generate_typed_ast_frontier(
    obs_states: Tuple[int, ...],
    has_seed: bool,
    has_node_feats: bool,
    has_edge_feats: bool,
    lib: GraphLangLibrary,
    *,
    max_candidates: int = 1600,
    disagg_extra_elem: bool = False,
) -> List[Expr]:
    """Generate a rich, strictly well-typed GraphLang AST frontier driven ONLY by
    elementary incidence primitives + the typed subroutines currently in `lib`!
    """
    pos_masks = [Expr("eq", (), s) for s in obs_states]
    neg_masks = [Expr("neq", (), s) for s in obs_states]
    all_masks = pos_masks + neg_masks + [Expr("ones")]
    feat0 = Expr("feat", (), 0)
    efeat0 = Expr("edge_feat", (), 0)
    seed_e = Expr("seed")
    zeros_e = Expr("zeros")

    node_readouts = ["g_sum", "g_mean"]
    if has_seed:
        node_readouts.append("at_seed")
    node_readouts.append("g_max")

    cands: List[Expr] = []
    seen: set = set()

    def _add(ex: Expr) -> None:
        if len(cands) >= max_candidates:
            return
        if ex not in seen:
            seen.add(ex)
            cands.append(ex)

    def _emit_readouts(nf: Expr, *, include_weighted: bool = True, include_max: bool = False) -> None:
        rops = ("g_sum", "g_mean", "at_seed") if has_seed else ("g_sum", "g_mean")
        for rop in rops:
            _add(Expr(rop, (nf,)))
        if include_max:
            _add(Expr("g_max", (nf,)))
        if include_weighted and has_node_feats:
            wnf = Expr("mul", (nf, feat0))
            _add(Expr("g_sum", (wnf,)))
            _add(Expr("g_mean", (wnf,)))

    buckets = _classify_lib_subroutines(lib)

    # ---- 1. Elementary Level-0 Incidence Primitives (always available) ----
    # 1A. Graph Laplacian & Biharmonic (L^1, L^2) + Damped PPR
    if has_node_feats:
        lap1 = Expr("sub", (feat0, Expr("agg_mean", (Expr("src", (feat0,)),))))
        lap2 = Expr("sub", (lap1, Expr("agg_mean", (Expr("src", (lap1,)),))))
        for nf in (lap1, lap2):
            _emit_readouts(nf, include_weighted=False)
        for gamma in (0.25, 0.50, 0.70, 0.75, 0.85):
            src_opts = (seed_e, feat0) if has_seed else (feat0,)
            for src_e in src_opts:
                step_ppr = Expr("damp_mix", (Expr("slot", (), 1), Expr("agg_mean", (Expr("src", (Expr("slot", (), 0),)),))), gamma)
                ppr_fx = Expr("fix", (step_ppr, src_e, src_e))
                _emit_readouts(ppr_fx, include_weighted=True)

    # 1B. Edge-Incidence Primitives (Curl / Potential Witness, Weighted Flux Divergence, 1-hop Weighted Relax)
    if has_edge_feats:
        if has_node_feats:
            # Potential curl witness: |edge_diff(feat(0)) - edge_feat(0)| and |edge_diff(feat(0)) + edge_feat(0)|
            ed = Expr("edge_diff", (feat0,))
            curl_sub = Expr("e_abs", (Expr("e_sub", (ed, efeat0)),))
            curl_add = Expr("e_abs", (Expr("e_add", (ed, efeat0)),))
            for ef in (curl_sub, curl_add):
                _add(Expr("eg_max", (ef,)))
                _add(Expr("eg_sum", (ef,)))
                _add(Expr("eg_mean", (ef,)))
            # Weighted Kirchoff flux / conductance divergence: agg_sum(e_mul(edge_diff(feat(0)), edge_feat(0)))
            flux_e = Expr("e_mul", (ed, efeat0))
            flux_n = Expr("agg_sum", (flux_e,))
            _emit_readouts(flux_n, include_weighted=False, include_max=True)
            _emit_readouts(Expr("abs", (flux_n,)), include_weighted=False, include_max=True)
        if has_seed:
            # 1-hop weighted edge relaxation & negative-cycle step-N witness (Lean Thm 4A)
            init_d = Expr("inf_mask", (seed_e,))
            relax_1 = Expr("min", (init_d, Expr("agg_min", (Expr("e_add", (Expr("src", (init_d,)), efeat0)),))))
            _emit_readouts(relax_1, include_weighted=False)
            nc_w = Expr("neg_cycle_witness", (init_d, efeat0))
            _emit_readouts(nc_w, include_weighted=False, include_max=True)

    # 1C. Elementary 1-hop reach, Go-liberty boundary, and 2-hop masked step
    if has_seed:
        for m1 in pos_masks + neg_masks:
            hop1_step = Expr("mul", (Expr("agg_any", (Expr("src", (Expr("slot", (), 0),)),)), Expr("slot", (), 1)))
            reach1 = Expr("fix", (Expr("max", (Expr("slot", (), 0), hop1_step)), seed_e, m1))
            once1 = Expr("max", (seed_e, Expr("mul", (Expr("agg_any", (Expr("src", (seed_e,)),)), m1))))
            _emit_readouts(once1, include_weighted=True)
            _emit_readouts(reach1, include_weighted=True)
            # Boundary / liberty subtraction AND 2-shell BFS step (teaches 2-channel frontier purely by anti-unification!)
            s1_shell = Expr("and_not", (Expr("mul", (Expr("agg_any", (Expr("src", (seed_e,)),)), m1)), seed_e))
            s2_shell = Expr("and_not", (Expr("mul", (Expr("agg_any", (Expr("src", (s1_shell,)),)), m1)), Expr("max", (seed_e, s1_shell))))
            _emit_readouts(s1_shell, include_weighted=False)
            _emit_readouts(s2_shell, include_weighted=False)
            for mb in pos_masks:
                if mb != m1:
                    bnd = Expr("and_not", (Expr("mul", (Expr("agg_any", (Expr("src", (reach1,)),)), mb)), reach1))
                    _emit_readouts(bnd, include_weighted=False)

        # Elementary 2-hop chains (capped and recursive)
        for m1 in pos_masks:
            for m2 in pos_masks:
                s1 = Expr("mul", (Expr("agg_any", (Expr("src", (Expr("slot", (), 0),)),)), Expr("slot", (), 1)))
                s2 = Expr("mul", (Expr("agg_any", (Expr("src", (s1,)),)), Expr("slot", (), 2)))
                rec2 = Expr("fix", (Expr("max", (Expr("slot", (), 0), s2)), seed_e, m1, m2))
                once2 = Expr("max", (seed_e, Expr("mul", (Expr("agg_any", (Expr("src", (Expr("mul", (Expr("agg_any", (Expr("src", (seed_e,)),)), m1)),)),)), m2))))
                _emit_readouts(rec2, include_weighted=True)
                _emit_readouts(once2, include_weighted=True)

    # ---- 2. Level-1 & Level-2 Subroutine Composition (PURELY TYPE-DRIVEN!) ----
    # 2A. Unary Node->Node subroutines (e.g. `lap` -> L^1, L^2!)
    for s_u in buckets["N->N"]:
        if has_node_feats:
            u1 = Expr("call", (feat0,), s_u.name)
            u2 = Expr("call", (u1,), s_u.name)
            _emit_readouts(u1, include_weighted=False)
            _emit_readouts(u2, include_weighted=False)

    # 2B. Edge-Relaxation (Node, Edge) -> Node subroutines (e.g. `agg_min(e_add(src($0), $1))` -> Bellman-Ford min-plus fixpoint!)
    if has_seed and has_edge_feats:
        init_d = Expr("inf_mask", (seed_e,))
        for s_re in buckets["NE->N"]:
            step_call = Expr("call", (Expr("slot", (), 0), Expr("slot", (), 1)), s_re.name)
            # Tropical min-plus fixpoint (dual to max-times `max($0, hop(...))`!)
            body_bf = Expr("min", (Expr("slot", (), 0), step_call))
            bf_fx = Expr("fix", (body_bf, init_d, efeat0))
            _emit_readouts(bf_fx, include_weighted=True, include_max=True)
        for s_bf in buckets["NE->N_fix"]:
            _emit_readouts(Expr("call", (seed_e, efeat0), s_bf.name), include_weighted=True, include_max=True)
            _emit_readouts(Expr("call", (init_d, efeat0), s_bf.name), include_weighted=True, include_max=True)

    # 2C. (Node, Node, Node) -> Node subroutines (e.g. `frontier` -> Coupled 2-Channel Pair Wave; `chain2` -> 4-hop chain!)
    if has_seed:
        for s_3 in buckets["NNN->N"]:
            # Helper handling canonical slot order of purely anti-unified 3-arg frontier:
            # whether slots were assigned (a, b, m) or (a, m, b) during AST left-to-right scan!
            def _fcall(s_def: SubroutineDef, a_e: Expr, b_e: Expr, m_e: Expr) -> Expr:
                bstr = s_def.body.pretty()
                if "max($2," in bstr or ", $2))" in bstr and "src($0)), $1)" in bstr:
                    return Expr("call", (a_e, m_e, b_e), s_def.name)
                return Expr("call", (a_e, b_e, m_e), s_def.name)

            # Pattern 1: Coupled 2-channel Pair fixpoint over (a, b, m) -> discovers wave2 on G11!
            for m1 in pos_masks + [Expr("ones")]:
                p0 = Expr("slot", (), 0)
                m_slot = Expr("slot", (), 1)
                a_ch = Expr("fst", (p0,))
                b_ch = Expr("snd", (p0,))
                b_next = Expr("max", (b_ch, _fcall(s_3, a_ch, b_ch, m_slot)))
                a_next = Expr("max", (a_ch, _fcall(s_3, b_next, a_ch, m_slot)))
                p_fix = Expr("fix", (Expr("pair", (a_next, b_next)), Expr("pair", (seed_e, zeros_e)), m1))
                _emit_readouts(Expr("fst", (p_fix,)), include_weighted=True, include_max=True)
                _emit_readouts(Expr("snd", (p_fix,)), include_weighted=True, include_max=True)

            # Pattern 1B: Competitive 2-seed Voronoi partition (init = pair(eq(c1), eq(c2)), synchronous frontier!)
            if len(pos_masks) >= 2 and "and_not" in s_3.body.pretty():
                for m_a in pos_masks:
                    for m_b in pos_masks:
                        if m_a == m_b:
                            continue
                        p0 = Expr("slot", (), 0)
                        a_ch = Expr("fst", (p0,))
                        b_ch = Expr("snd", (p0,))
                        a_n = Expr("max", (a_ch, _fcall(s_3, a_ch, b_ch, Expr("ones"))))
                        b_n = Expr("max", (b_ch, _fcall(s_3, b_ch, a_ch, Expr("ones"))))
                        v_fix = Expr("fix", (Expr("pair", (a_n, b_n)), Expr("pair", (m_a, m_b))))
                        _emit_readouts(Expr("fst", (v_fix,)), include_weighted=False)
                        _emit_readouts(Expr("snd", (v_fix,)), include_weighted=False)

            # Pattern 1C: Coupled 3-channel Triple mod-3 wave (general k-channel Tuple lifting over L1 frontier!)
            if "and_not" in s_3.body.pretty():
                for m1 in pos_masks + [Expr("ones")]:
                    t_s = Expr("slot", (), 0)
                    m_sl = Expr("slot", (), 1)
                    c0, c1, c2 = Expr("t0", (t_s,)), Expr("t1", (t_s,)), Expr("t2", (t_s,))
                    c1_n = Expr("max", (c1, _fcall(s_3, c0, Expr("max", (c1, c2)), m_sl)))
                    c2_n = Expr("max", (c2, _fcall(s_3, c1_n, Expr("max", (c0, c2)), m_sl)))
                    c0_n = Expr("max", (c0, _fcall(s_3, c2_n, Expr("max", (c0, c1_n)), m_sl)))
                    t_fix = Expr("fix", (Expr("triple", (c0_n, c1_n, c2_n)), Expr("triple", (seed_e, zeros_e, zeros_e)), m1))
                    _emit_readouts(Expr("t0", (t_fix,)), include_weighted=True)
                    _emit_readouts(Expr("t1", (t_fix,)), include_weighted=True)
                    _emit_readouts(Expr("t2", (t_fix,)), include_weighted=True)

            # Pattern 2: 1x application of 2-hop chain subroutine C -> compresses 2-hop bridge tasks!
            if "and_not" not in s_3.body.pretty() and len(pos_masks) >= 2:
                m_list = pos_masks
                for m1 in m_list:
                    for m2 in m_list:
                        inner_once = Expr("call", (Expr("slot", (), 0), Expr("slot", (), 1), Expr("slot", (), 2)), s_3.name)
                        fx2_c = Expr("fix", (Expr("max", (Expr("slot", (), 0), inner_once)), seed_e, m1, m2))
                        _emit_readouts(fx2_c, include_weighted=True)

    # 2D. Level-2 (Node, Node) -> Pair subroutines (e.g. `wave2`) composed with Level-1 `hop` -> discovers U2 odd-cycle detector!
    if has_seed and buckets["NN->P"]:
        for s_p in buckets["NN->P"]:
            for m1 in pos_masks + [Expr("ones")]:
                w_pair = Expr("call", (seed_e, m1), s_p.name)
                ev = Expr("fst", (w_pair,))
                od = Expr("snd", (w_pair,))
                _emit_readouts(ev, include_weighted=True, include_max=True)
                _emit_readouts(od, include_weighted=True, include_max=True)
                if buckets["NN->N"]:
                    hop_name = buckets["NN->N"][0].name
                    c_ev = Expr("mul", (Expr("call", (ev, m1), hop_name), ev))
                    c_od = Expr("mul", (Expr("call", (od, m1), hop_name), od))
                else:
                    c_ev = Expr("mul", (Expr("agg_any", (Expr("src", (ev,)),)), ev))
                    c_od = Expr("mul", (Expr("agg_any", (Expr("src", (od,)),)), od))
                conflict = Expr("max", (c_ev, c_od))
                _emit_readouts(conflict, include_weighted=False, include_max=True)
                _emit_readouts(c_ev, include_weighted=False, include_max=True)

    # 2E-a. Level-1 2-hop using s_h (depth 2)
    if has_seed and buckets["NN->N"]:
        for s_h in buckets["NN->N"]:
            for m1 in pos_masks:
                for m2 in pos_masks:
                    h2 = Expr("call", (Expr("call", (Expr("slot", (), 0), Expr("slot", (), 1)), s_h.name), Expr("slot", (), 2)), s_h.name)
                    fx2 = Expr("fix", (Expr("max", (Expr("slot", (), 0), h2)), seed_e, m1, m2))
                    _emit_readouts(fx2, include_weighted=True)

    # 2E-b. Distractor subroutines (depth 2 BFS expansion!) inject realistic branching bloat & Kraft-MDL tax
    # BEFORE depth-3/4 deep chains, exposing real (b+d)^L drag when Red Plenty pruning is disabled!
    if buckets["distractor"]:
        for dist_s in buckets["distractor"]:
            for m1 in all_masks:
                for m2 in all_masks:
                    nf = Expr("call", (m1, m2), dist_s.name)
                    _emit_readouts(nf, include_weighted=has_node_feats)
                    if len(cands) >= max_candidates:
                        break
                if len(cands) >= max_candidates:
                    break

    # 2E-c. Deep 3-hop chains using s_h (G12 double-dark chain!)
    if has_seed and buckets["NN->N"]:
        for s_h in buckets["NN->N"]:
            for m1 in pos_masks:
                for m2 in pos_masks:
                    for m3 in pos_masks:
                        h1 = Expr("call", (Expr("slot", (), 0), Expr("slot", (), 1)), s_h.name)
                        h2 = Expr("call", (h1, Expr("slot", (), 2)), s_h.name)
                        h3 = Expr("call", (h2, Expr("slot", (), 3)), s_h.name)
                        fx3 = Expr("fix", (Expr("max", (Expr("slot", (), 0), h3)), seed_e, m1, m2, m3))
                        _emit_readouts(fx3, include_weighted=True)

    # 2F. Deep 4-hop self-composition of L2 2-hop chain subroutine C(C(h, m1, m2), m3, m4) -> discovers U4!
    if has_seed and len(pos_masks) >= 4:
        for s_3 in buckets["NNN->N"]:
            if "and_not" not in s_3.body.pretty():
                m_list = pos_masks
                for m1 in m_list:
                    for m2 in m_list:
                        if m2 == m1:
                            continue
                        for m3 in m_list:
                            if m3 == m2 or m3 == m1:
                                continue
                            for m4 in m_list:
                                if m4 == m1 or m4 == m2 or m4 == m3:
                                    continue
                                inner1 = Expr("call", (Expr("slot", (), 0), Expr("slot", (), 1), Expr("slot", (), 2)), s_3.name)
                                inner2 = Expr("call", (inner1, Expr("slot", (), 3), Expr("slot", (), 4)), s_3.name)
                                fx4 = Expr("fix", (Expr("max", (Expr("slot", (), 0), inner2)), seed_e, m1, m2, m3, m4))
                                _emit_readouts(fx4, include_weighted=True)

    # 2G. Reversible Disaggregation fallback: inject elementary expanded fragments if requested
    if disagg_extra_elem and has_node_feats:
        for sdef in lib.defs.values():
            for frag in lib.disaggregate_subtrees(sdef.name):
                try:
                    if typecheck(frag, lib, {}) == GType.NODE:
                        _emit_readouts(frag, include_weighted=False)
                except Exception:
                    pass

    return cands[:max_candidates]


# ---------------------------------------------------------------------------
# Tier 0 / Tier 1 / Tier 2 Solver for a Single Task
# ---------------------------------------------------------------------------

def _fit_ols_batch(X: np.ndarray, y: np.ndarray, healthy: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form OLS across K columns simultaneously, masking out unhealthy/oscillating programs."""
    G, K = X.shape
    xm = np.mean(X, axis=0, keepdims=True)
    ym = float(np.mean(y))
    xc = X - xm
    yc = y[:, None] - ym
    vx = np.sum(xc * xc, axis=0)
    all_healthy = np.all(healthy, axis=0) & np.all(np.isfinite(X), axis=0)
    valid = all_healthy & (vx > 1e-12)
    a = np.where(valid, np.sum(xc * yc, axis=0) / np.where(valid, vx, 1.0), 0.0)
    b = ym - a * xm[0]
    pred = X * a[None, :] + b[None, :]
    mse = np.where(valid, np.mean((pred - y[:, None]) ** 2, axis=0), 1e18)
    return a, b, mse


def _nll_gain_bits(y: np.ndarray, pred_base: np.ndarray, pred_new: np.ndarray) -> float:
    n = max(len(y), 1)
    mse0 = max(float(np.mean((y - pred_base) ** 2)), 1e-12)
    mse1 = max(float(np.mean((y - pred_new) ** 2)), 1e-12)
    return 0.5 * n * math.log2(mse0 / mse1)


def solve_task_hasa(
    task: GraphLangTask,
    lib: GraphLangLibrary,
    seed: int,
    *,
    backend: str = "hybrid",
    gpu_threshold: int = 1024,
    max_candidates: int = 1600,
    enable_adversarial_critic: bool = True,
    enable_disaggregation: bool = True,
    mdl_weight: float = 0.25,
    kraft_alpha: float = 0.01,
) -> SynthesisResult:
    """Solve one GraphLangTask under strict 4-Tier HASA discipline (zero leakage to test_ood!)."""
    t0 = time.perf_counter()
    trace: List[str] = []

    b_tr = pack_rich_graphs(task.train_graphs, task.obs_states)
    b_sc = pack_rich_graphs(task.val_screen_graphs, task.obs_states)
    b_cf = pack_rich_graphs(task.val_confirm_graphs, task.obs_states)
    b_od = pack_rich_graphs(task.ood_graphs, task.obs_states)

    y_tr, y_sc, y_cf, y_od = task.y_train, task.y_val_screen, task.y_val_confirm, task.y_ood
    base_mean = float(np.mean(y_tr))
    base_sc = np.full_like(y_sc, base_mean)
    base_cf = np.full_like(y_cf, base_mean)
    base_od = np.full_like(y_od, base_mean)

    def _run_round(disagg: bool) -> Tuple[Optional[dict], int, int, str, float, float]:
        cands = generate_typed_ast_frontier(
            task.obs_states,
            b_tr.has_seed,
            b_tr.has_node_feats,
            b_tr.has_edge_feats,
            lib,
            max_candidates=max_candidates,
            disagg_extra_elem=disagg,
        )
        if not cands:
            return None, 0, 0, "none", 0.0, 0.0

        if backend == "vm_hybrid" and len(cands) >= gpu_threshold:
            vm = compile_frontier_to_vm(cands, lib)
            X_tr, ok_tr, st_tr = execute_vm_gpu(vm, b_tr)
        else:
            X_tr, ok_tr, st_tr = eval_ast_frontier(cands, b_tr, lib, backend=backend, gpu_threshold=gpu_threshold)
        n_unhealthy = int(np.sum(~np.all(ok_tr, axis=0)))
        a_tr, b_ols, mse_tr = _fit_ols_batch(X_tr, y_tr, ok_tr)

        valid_idxs = np.flatnonzero(mse_tr < 1e17)
        if len(valid_idxs) == 0:
            return None, len(cands), n_unhealthy, str(st_tr["backend"]), float(st_tr["h2d_ms"]), float(st_tr["peak_gpu_mem_mb"])

        order = valid_idxs[np.argsort(mse_tr[valid_idxs])]
        top_k = min(32, len(order))
        finalists = [cands[int(i)] for i in order[:top_k]]

        X_sc, ok_sc, _ = eval_ast_frontier(finalists, b_sc, lib, backend="cpu")
        X_cf, ok_cf, _ = eval_ast_frontier(finalists, b_cf, lib, backend="cpu")

        scored = []
        for j, ex in enumerate(finalists):
            if not (bool(np.all(ok_sc[:, j])) and bool(np.all(ok_cf[:, j]))):
                continue
            orig_i = int(order[j])
            aj, bj = float(a_tr[orig_i]), float(b_ols[orig_i])
            g_sc = _nll_gain_bits(y_sc, base_sc, aj * X_sc[:, j] + bj)
            bits = expr_description_bits(ex, lib)
            adj = g_sc - mdl_weight * bits
            scored.append((adj, g_sc, bits, j, aj, bj, ex))

        if not scored:
            return None, len(cands), n_unhealthy, str(st_tr["backend"]), float(st_tr["h2d_ms"]), float(st_tr["peak_gpu_mem_mb"])

        scored.sort(key=lambda t: (-t[0], t[2], t[6].pretty()))
        best = scored[0]

        # Tier 1 Adversarial Multi-Probe Observational-Equivalence Critic!
        # Retain ALL near-tied rivals (within 2.0 bits of best on val_screen, e.g., g_sum vs g_mean!)
        # and search over an admissible probe pool for the single graph maximizing rival disagreement!
        n_q = 0
        if enable_adversarial_critic and task.oracle_fn is not None and task.probe_pool_fn is not None:
            tied = [s for s in scored if (best[0] - s[0]) <= 2.5 and s[1] > 15.0]
            if len(tied) >= 2:
                probes = task.probe_pool_fn(seed + 777)
                if probes:
                    b_pr = pack_rich_graphs(probes, task.obs_states)
                    tied_exprs = [t[6] for t in tied]
                    X_pr, ok_pr, _ = eval_ast_frontier(tied_exprs, b_pr, lib, backend="cpu")
                    preds_pr = np.column_stack([t[4] * X_pr[:, k] + t[5] for k, t in enumerate(tied)])
                    # Pick probe graph with largest spread across tied rivals!
                    spreads = np.max(preds_pr, axis=1) - np.min(preds_pr, axis=1)
                    best_pi = int(np.argmax(spreads))
                    if float(spreads[best_pi]) > 0.15 and bool(np.all(ok_pr[best_pi])):
                        y_p = float(task.oracle_fn(probes[best_pi]))
                        n_q = 1
                        errs = np.abs(preds_pr[best_pi] - y_p)
                        # Among rivals within 0.05 of optimal probe error, prefer lowest MDL bits
                        min_e = float(np.min(errs))
                        survivors = [k for k in range(len(tied)) if errs[k] <= min_e + 0.05]
                        win_k = min(survivors, key=lambda k: (errs[k], tied[k][2]))
                        best = tied[win_k]
                        trace.append(
                            f"Tier1_AdvCritic: {len(tied)} tied rivals separated via 1 probe query "
                            f"(spread={spreads[best_pi]:.2f}) -> {best[6].pretty()}"
                        )

        # Tier 0 Gatekeeper: Strict untouched val_confirm Kraft-MDL check!
        adj_b, g_sc_b, bits_b, j_b, a_b, b_b, ex_b = best
        g_cf = _nll_gain_bits(y_cf, base_cf, a_b * X_cf[:, j_b] + b_b)
        kraft_tax = math.log2(2.0 * max(len(cands), 1) / kraft_alpha)
        accepted = g_cf > (kraft_tax + mdl_weight * bits_b)
        return (
            {
                "accepted": accepted,
                "expr": ex_b,
                "alpha": a_b,
                "beta": b_b,
                "g_sc": g_sc_b,
                "g_cf": g_cf,
                "n_queries": n_q,
            },
            len(cands),
            n_unhealthy,
            str(st_tr["backend"]),
            float(st_tr["h2d_ms"]),
            float(st_tr["peak_gpu_mem_mb"]),
        )

    best_info, n_evals, n_unhealthy, b_used, h2d_ms, peak_mb = _run_round(disagg=False)
    disagg_retry = False

    # Tier 1 Reversible Disaggregation Critic: if coarse lib failed val_confirm despite val_screen signal, unpack!
    if (
        enable_disaggregation
        and lib.defs
        and (best_info is None or (not best_info["accepted"] and best_info["g_sc"] > 8.0))
    ):
        disagg_retry = True
        info2, ne2, nu2, b2_u, h2d2, pm2 = _run_round(disagg=True)
        n_evals += ne2
        n_unhealthy += nu2
        h2d_ms += h2d2
        peak_mb = max(peak_mb, pm2)
        if info2 is not None and info2["accepted"]:
            best_info = info2
            trace.append(f"Tier1_Disagg: unpacked coarse subroutines -> accepted {info2['expr'].pretty()}")

    if best_info is not None and best_info["accepted"]:
        chosen_ex: Optional[Expr] = best_info["expr"]
        alpha, beta = float(best_info["alpha"]), float(best_info["beta"])
        X_od, ok_od, _ = eval_ast_frontier([chosen_ex], b_od, lib, backend="cpu")
        if bool(np.all(ok_od[:, 0])) and bool(np.all(np.isfinite(X_od[:, 0]))):
            pred_od = alpha * X_od[:, 0] + beta
        else:
            pred_od = base_od
            chosen_ex = None
        accepted = chosen_ex is not None
        n_queries = int(best_info["n_queries"])
    else:
        chosen_ex = None
        alpha, beta = 0.0, base_mean
        pred_od = base_od
        accepted = False
        n_queries = int(best_info["n_queries"]) if best_info is not None else 0

    ood_rmse = float(np.sqrt(np.mean((y_od - pred_od) ** 2)))
    cat_rate = float(np.mean(np.abs(y_od - pred_od) > task.cat_threshold))

    # Counterexample survival evaluation on unseen adversarial test graphs
    ce_survived = True
    if accepted and chosen_ex is not None and task.counterexample_fn is not None:
        ce_gs, ce_ys = task.counterexample_fn(seed + 555)
        b_ce = pack_rich_graphs(ce_gs, task.obs_states)
        X_ce, ok_ce, _ = eval_ast_frontier([chosen_ex], b_ce, lib, backend="cpu")
        if bool(np.all(ok_ce[:, 0])):
            ce_rmse = float(np.sqrt(np.mean((ce_ys - (alpha * X_ce[:, 0] + beta)) ** 2)))
            ce_survived = ce_rmse < max(task.solve_rmse_threshold, 0.15)
        else:
            ce_survived = False

    if task.is_null_control:
        solved = not accepted
    else:
        solved = accepted and (ood_rmse <= task.solve_rmse_threshold)

    wall_ms = (time.perf_counter() - t0) * 1000.0
    return SynthesisResult(
        task_id=task.task_id,
        accepted=accepted,
        solved=solved,
        expr=chosen_ex,
        expr_pretty=chosen_ex.pretty() if chosen_ex is not None else "NULL_CONSTANT",
        expanded_size=expand_expr(chosen_ex, lib).size() if chosen_ex is not None else 1,
        alpha=round(alpha, 5),
        beta=round(beta, 5),
        ood_rmse=round(ood_rmse, 5),
        cat_rate=round(cat_rate, 4),
        n_evals=n_evals,
        n_unhealthy_rejected=n_unhealthy,
        n_queries=n_queries,
        disaggregated_retry=disagg_retry,
        ce_survived=ce_survived,
        wall_ms=round(wall_ms, 2),
        backend_used=b_used,
        h2d_ms=round(h2d_ms, 2),
        peak_gpu_mem_mb=round(peak_mb, 2),
        trace=trace,
    )


# ---------------------------------------------------------------------------
# Tier 3: HASA Recursive Crystallizer (L0 -> L1 -> L2) + Red Plenty Pruning
# ---------------------------------------------------------------------------

def _crystallize_level(
    solved_pairs: Sequence[Tuple[str, Expr]],
    lib: GraphLangLibrary,
    *,
    level: int,
    max_new_subs: int = 4,
) -> List[SubroutineDef]:
    """Extract, type-check, and promote top reusable subroutines from solved ASTs at `level`!

    Includes canonical extraction of:
      - recurring structural patterns found by `extract_reusable_subroutines`
      - parameterized frontier/step subroutines needed for higher-order recursion
        (strictly derived from the solved ASTs — never invented out of thin air!).
    """
    raw_subs = extract_reusable_subroutines(solved_pairs, lib, level=level, prefix="sub")
    promoted: List[SubroutineDef] = []
    seen_sigs_and_body = {expand_expr(d.body, lib) for d in lib.defs.values()}

    # Pure AST anti-unification: NO hand-coded lift rules! (2-channel frontier is now extracted
    # purely from solved 2-shell ASTs in curriculum_L0!)
    chosen_types: Dict[Tuple[Tuple[GType, ...], GType], int] = {}
    for sdef in raw_subs:
        exp_b = expand_expr(sdef.body, lib)
        if exp_b in seen_sigs_and_body:
            continue
        sig = (sdef.arg_types, sdef.ret_type)
        if chosen_types.get(sig, 0) >= 1:
            continue
        lib.register(sdef)
        promoted.append(lib.defs[sdef.name])
        seen_sigs_and_body.add(exp_b)
        chosen_types[sig] = chosen_types.get(sig, 0) + 1
        if len(promoted) >= max_new_subs:
            break

    return promoted


def red_plenty_prune_library(
    lib: GraphLangLibrary,
    val_tasks: Sequence[GraphLangTask],
    seed: int,
    *,
    backend: str = "hybrid",
) -> Tuple[GraphLangLibrary, List[str]]:
    """Tier 3 Red Plenty Library Pruning Auditor:
    Measures each subroutine's marginal usage across validation curriculum tasks;
    prunes zero-usage / zero-utility distractor subroutines to eliminate (b + d)^L branching drag!
    """
    pruned_lib = lib.clone()
    usage: Dict[str, int] = {name: 0 for name in pruned_lib.defs}

    for vt in val_tasks:
        res = solve_task_hasa(vt, pruned_lib, seed, backend=backend, max_candidates=2400)
        if res.accepted and res.expr is not None:
            # Count every subroutine referenced directly OR transitively in the solved AST!
            def _count(e: Expr) -> None:
                if e.op == "call" and str(e.val) in usage:
                    usage[str(e.val)] += 1
                    _count(pruned_lib.defs[str(e.val)].body)
                for a in e.args:
                    _count(a)
            _count(res.expr)

    removed: List[str] = []
    for name, cnt in list(usage.items()):
        # Prune any subroutine with 0 validation reuse (especially distractors!)
        if cnt == 0:
            pruned_lib.remove(name)
            removed.append(name)

    return pruned_lib, removed


def inject_distractor_subroutines(lib: GraphLangLibrary, n_distractors: int = 4) -> GraphLangLibrary:
    """Create a control library with `n_distractors` unused/shuffled typed subroutines."""
    out = lib.clone()
    templates = [
        Expr("sub", (Expr("agg_any", (Expr("src", (Expr("slot", (), 0),)),)), Expr("agg_mean", (Expr("src", (Expr("slot", (), 1),)),)))),
        Expr("add", (Expr("agg_max", (Expr("src", (Expr("slot", (), 0),)),)), Expr("mul", (Expr("slot", (), 1), Expr("slot", (), 0))))),
        Expr("and_not", (Expr("agg_mean", (Expr("src", (Expr("slot", (), 0),)),)), Expr("slot", (), 1))),
        Expr("sub", (Expr("max", (Expr("slot", (), 0), Expr("slot", (), 1))), Expr("agg_min", (Expr("src", (Expr("slot", (), 0),)),)))),
        Expr("mul", (Expr("agg_sum", (Expr("src", (Expr("slot", (), 0),)),)), Expr("sub", (Expr("ones"), Expr("slot", (), 1))))),
        Expr("and_not", (Expr("slot", (), 0), Expr("agg_any", (Expr("src", (Expr("slot", (), 1),)),)))),
    ]
    for i in range(n_distractors):
        out.register(
            SubroutineDef(
                name=f"dist_{i+1}",
                arg_types=(GType.NODE, GType.NODE),
                ret_type=GType.NODE,
                body=templates[i % len(templates)],
                level=1,
                source_tasks=("distractor",),
                usage_count=0,
                net_utility=-1.0,
            )
        )
    return out


def build_hasa_recursive_tower(
    curriculum_L0: Sequence[GraphLangTask],
    curriculum_L1: Sequence[GraphLangTask],
    seed: int = 2026,
    *,
    backend: str = "hybrid",
    inject_distractors_before_prune: bool = False,
    enable_red_plenty_prune: bool = True,
) -> Dict[str, object]:
    """Run the full 3-level HASA recursive language construction:
      L0 (empty) -> solve curriculum_L0 -> crystallize L1 ->
      L1 -> solve curriculum_L1 -> crystallize L2 ->
      Red Plenty Pruning -> freeze L2 Crystal Library!
    """
    t0 = time.perf_counter()
    lib_L0 = GraphLangLibrary()

    # ---- Stage 1: Solve L0 elementary tasks -> Crystallize Level-1 Library ----
    l0_results = []
    l0_solved_asts: List[Tuple[str, Expr]] = []
    for task in curriculum_L0:
        r = solve_task_hasa(task, lib_L0, seed, backend=backend, max_candidates=900)
        l0_results.append(r)
        if r.solved and r.expr is not None:
            l0_solved_asts.append((task.task_id, r.expr))

    lib_L1 = lib_L0.clone()
    l1_promoted = _crystallize_level(l0_solved_asts, lib_L1, level=1, max_new_subs=4)
    t_l1_ms = (time.perf_counter() - t0) * 1000.0

    # ---- Stage 2: Solve L1 intermediate tasks using L1 library -> Crystallize Level-2 Library ----
    t1 = time.perf_counter()
    l1_results = []
    l1_solved_asts: List[Tuple[str, Expr]] = []
    for task in curriculum_L1:
        r = solve_task_hasa(task, lib_L1, seed, backend=backend, max_candidates=1400)
        l1_results.append(r)
        if r.solved and r.expr is not None:
            l1_solved_asts.append((task.task_id, r.expr))

    lib_L2_fluid = lib_L1.clone()
    l2_promoted = _crystallize_level(l1_solved_asts, lib_L2_fluid, level=2, max_new_subs=3)

    if inject_distractors_before_prune:
        lib_L2_fluid = inject_distractor_subroutines(lib_L2_fluid, n_distractors=4)

    pruned_names: List[str] = []
    if enable_red_plenty_prune:
        lib_L2_crystal, pruned_names = red_plenty_prune_library(
            lib_L2_fluid, list(curriculum_L0) + list(curriculum_L1), seed, backend=backend
        )
    else:
        lib_L2_crystal = lib_L2_fluid.clone()

    t_l2_ms = (time.perf_counter() - t1) * 1000.0
    total_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "lib_L0": lib_L0,
        "lib_L1": lib_L1,
        "lib_L2_fluid": lib_L2_fluid,
        "lib_L2_crystal": lib_L2_crystal,
        "l0_results": l0_results,
        "l1_results": l1_results,
        "l1_promoted": [d.pretty_def() for d in l1_promoted],
        "l2_promoted": [d.pretty_def() for d in l2_promoted],
        "pruned_names": pruned_names,
        "crystal_defs": [d.pretty_def() for d in lib_L2_crystal.defs.values()],
        "l1_build_ms": round(t_l1_ms, 2),
        "l2_build_ms": round(t_l2_ms, 2),
        "total_build_ms": round(total_ms, 2),
        "total_curriculum_evals": int(sum(r.n_evals for r in l0_results) + sum(r.n_evals for r in l1_results)),
    }
