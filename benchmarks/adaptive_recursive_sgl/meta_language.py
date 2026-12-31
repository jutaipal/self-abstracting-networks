"""Track 2: Learnable Language-Writing Rules & All-In Cost Accounting (`meta_language.py`).

Directly removes the hardcoded `P(P(u,v),v)` free lunch from `b9e65e5f` by making
language-writing rules themselves explicit candidate meta-rules in a search space `R`,
strictly distinguishing:
  - SUPPLIED: Level-0 atomic ops, GPU DAG executor, generic AST meta-rule combinators,
              and exact all-in cost accounting (`F_l + H * c_l`).
  - DISCOVERED: Which language-writing meta-rules to enable/disable (including learning
                WHEN recursive composition hurts!), which computational subgraphs to promote
                to Level-1 / Level-2 primitives, and the learned op-selection policy.

Also implements a shared `AllInCostLedger` charging EVERY unit of work honestly:
  - Curriculum / language-learning setup work (`setup_work`)
  - Meta-rule / director training work (`meta_train_work`)
  - Online candidate evaluation work (`search_work`)
  - Active distinguishing query work (`query_work`)
  - 2-register memory sweep work (`memory_work`)
  - Neural residual training work (`neural_work`)
"""
from __future__ import annotations

import copy
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_SGL_DIR = _THIS_DIR.parent / "self_abstracting_graph_language"
if str(_SGL_DIR) not in sys.path:
    sys.path.insert(0, str(_SGL_DIR))

from graph_lang import (
    BASE_OPS,
    GraphNode,
    GraphPrimitive,
    GraphProgram,
    LanguageLibrary,
    build_apply_op,
    extract_candidate_subgraphs,
    is_algebraically_redundant,
    make_arg_program,
    prune_dead_nodes,
    rewrite_program_with_primitive,
)
from gpu_executor import (
    GraphDatasetSplit,
    eval_programs_batched_gpu,
    eval_single_program,
    resolve_device,
)


# ==============================================================================
# 1. Exact All-In Work Ledger (Reconciling e27a8c94's F_l + H * c_l)
# ==============================================================================
@dataclass
class AllInCostLedger:
    """Tracks every unit of computational work in a common currency (field-op units)
    plus wall-clock milliseconds, cleanly separating setup/meta-learning cost `F` from
    online per-task solving cost `c`."""

    setup_work: float = 0.0         # Level-1 / Level-2 curriculum discovery work (F_lang)
    meta_train_work: float = 0.0    # Meta-rule & 5-action director learning work (F_meta)
    search_work: float = 0.0        # Online symbolic/graph candidate evaluations (c_search)
    query_work: float = 0.0         # Active distinguishing probe construction + oracle query (c_query)
    memory_work: float = 0.0        # 2-register recurrent accumulator sweeps (c_mem)
    neural_work: float = 0.0        # Fluid MLP residual training/eval work (c_neural)
    wall_ms: float = 0.0

    @property
    def fixed_setup_total(self) -> float:
        return float(self.setup_work + self.meta_train_work)

    @property
    def online_total(self) -> float:
        return float(self.search_work + self.query_work + self.memory_work + self.neural_work)

    @property
    def grand_total(self) -> float:
        return float(self.fixed_setup_total + self.online_total)

    def add(self, other: "AllInCostLedger") -> None:
        self.setup_work += other.setup_work
        self.meta_train_work += other.meta_train_work
        self.search_work += other.search_work
        self.query_work += other.query_work
        self.memory_work += other.memory_work
        self.neural_work += other.neural_work
        self.wall_ms += other.wall_ms

    def to_dict(self) -> Dict[str, float]:
        return {
            "setup_work": round(self.setup_work, 2),
            "meta_train_work": round(self.meta_train_work, 2),
            "search_work": round(self.search_work, 2),
            "query_work": round(self.query_work, 2),
            "memory_work": round(self.memory_work, 2),
            "neural_work": round(self.neural_work, 2),
            "fixed_setup_total": round(self.fixed_setup_total, 2),
            "online_total": round(self.online_total, 2),
            "grand_total": round(self.grand_total, 2),
            "wall_ms": round(self.wall_ms, 3),
        }


def compute_program_work_units(programs: Sequence[GraphProgram], lib: LanguageLibrary, n_graphs: int) -> float:
    """Count exact Level-0 primitive field-op evaluations performed by a batch of candidate programs.
    Directly comparable to e27a8c94's atomic field-op work counter (1 op x 1 graph = 1 work unit)."""
    total_ops = 0
    for p in programs:
        exp = lib.inline_expand(p)
        total_ops += max(1, exp.op_count())
    return float(total_ops * max(1, n_graphs))


# ==============================================================================
# 2. Explicit Space of Candidate Language-Writing Meta-Rules
# ==============================================================================
META_RULES: Tuple[str, ...] = (
    "R0_ATOM_ONLY",        # Elementary Level-0 atoms only (always-available reversible fallback)
    "R1_EXTRACT_PAIR",     # Mine repeated 2-3 op subgraphs across solved programs -> Level-1 macro
    "R2_SELF_COMPOSE_1",   # Unary macro self-composition P(P(u))
    "R3_SELF_COMPOSE_2",   # Binary macro self-composition P(P(u, v), v)
    "R4_CROSS_COMPOSE",    # Cross-compose two distinct promoted macros P(Q(u[,v])[,w])
    "R5_DECAY_PRUNE",      # Reversible demotion of macros unused on meta-validation tasks
    "R6_BLOAT_DEC_WRAP",   # Explicit decoy/harmful rule: promotes bloated single-task wrappers
)


@dataclass
class MetaRulePolicy:
    """Learned language-writing rule set: specifies WHICH meta-rules are active,
    their learned empirical net utility on meta-validation tasks, and exact provenance."""

    enabled_rules: Set[str] = field(default_factory=lambda: {"R0_ATOM_ONLY"})
    rule_utilities: Dict[str, float] = field(default_factory=dict)
    rule_validation_costs: Dict[str, float] = field(default_factory=dict)
    learned_from_curriculum: str = "untrained"

    def allows(self, rule: str) -> bool:
        return rule in self.enabled_rules

    def clone(self) -> "MetaRulePolicy":
        return MetaRulePolicy(
            enabled_rules=set(self.enabled_rules),
            rule_utilities=dict(self.rule_utilities),
            rule_validation_costs=dict(self.rule_validation_costs),
            learned_from_curriculum=self.learned_from_curriculum,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled_rules": sorted(self.enabled_rules),
            "rule_utilities": {k: round(v, 4) for k, v in sorted(self.rule_utilities.items())},
            "rule_validation_costs": {k: round(v, 2) for k, v in sorted(self.rule_validation_costs.items())},
            "learned_from_curriculum": self.learned_from_curriculum,
        }


# ==============================================================================
# 3. Rule-Conditioned Candidate Generator (NO hardcoded P(P(u,v),v) free lunch!)
# ==============================================================================
def generate_candidates_under_meta_rules(
    n_channels: int,
    lib: LanguageLibrary,
    meta_policy: MetaRulePolicy,
    budget_evals: int,
    rng: np.random.Generator,
    *,
    op_weights: Optional[Dict[str, float]] = None,
    seed_programs: Optional[Sequence[GraphProgram]] = None,
    already_seen: Optional[Set[str]] = None,
    allow_level0_only: bool = False,
) -> List[GraphProgram]:
    """Generate up to `budget_evals` unique NEW candidate `GraphProgram`s strictly obeying
    `meta_policy` (or `R0_ATOM_ONLY` if `allow_level0_only=True`).

    Notice: `P(P(u, v), v)` is ONLY generated if `R3_SELF_COMPOSE_2` was DISCOVERED/enabled
    in `meta_policy`! It is NEVER smuggled in unconditionally!"""
    base_args = [make_arg_program(c) for c in range(n_channels)]
    seen: Set[str] = set(already_seen) if already_seen is not None else set()
    cands: List[GraphProgram] = []

    def _try_add(p: GraphProgram) -> bool:
        if len(cands) >= budget_evals:
            return False
        p_pruned = prune_dead_nodes(p)
        ek = lib.inline_expand(p_pruned).canonical_key()
        if ek in seen:
            return False
        seen.add(ek)
        cands.append(p_pruned)
        return True

    def _try_apply(op: str, args: Sequence[GraphProgram]) -> bool:
        if is_algebraically_redundant(op, args):
            return False
        return _try_add(build_apply_op(op, args, arity=n_channels))

    if already_seen is None:
        for a in base_args:
            _try_add(a)

    use_prims = (not allow_level0_only) and meta_policy.allows("R1_EXTRACT_PAIR") and len(lib.primitives) > 0
    promoted_prims = list(lib.primitives.values()) if use_prims else []

    # 1) Direct application of promoted macros (ONLY if R1_EXTRACT_PAIR enabled)
    if use_prims:
        for prim in promoted_prims:
            if prim.arity == 1:
                for c0 in range(n_channels):
                    _try_apply(prim.name, [base_args[c0]])
            else:
                for c0 in range(n_channels):
                    for c1 in range(n_channels):
                        if c0 != c1:
                            _try_apply(prim.name, [base_args[c0], base_args[c1]])

    # 2) Unary self-composition P(P(u)) — ONLY if R2_SELF_COMPOSE_1 enabled!
    if use_prims and meta_policy.allows("R2_SELF_COMPOSE_1"):
        for prim in promoted_prims:
            if prim.arity == 1:
                for c0 in range(n_channels):
                    p1 = build_apply_op(prim.name, [base_args[c0]], arity=n_channels)
                    p2 = build_apply_op(prim.name, [p1], arity=n_channels)
                    _try_add(p2)
                    _try_add(build_apply_op(prim.name, [p2], arity=n_channels))

    # 3) Binary self-composition P(P(u, v), v) AND P(u, P(u, v)) — ONLY if R3_SELF_COMPOSE_2 enabled!
    # Symmetric over BOTH argument slots so recursive composition works regardless of whether
    # canonical formal-arg ordering placed the state in arg0 or arg1!
    if use_prims and meta_policy.allows("R3_SELF_COMPOSE_2"):
        for prim in promoted_prims:
            if prim.arity == 2:
                for c0 in range(n_channels):
                    for c1 in range(n_channels):
                        if c0 != c1:
                            p1 = build_apply_op(prim.name, [base_args[c0], base_args[c1]], arity=n_channels)
                            # Slot-0 recursion: P(P(u, v), v)
                            p2_a = build_apply_op(prim.name, [p1, base_args[c1]], arity=n_channels)
                            p3_a = build_apply_op(prim.name, [p2_a, base_args[c1]], arity=n_channels)
                            p4_a = build_apply_op(prim.name, [p3_a, base_args[c1]], arity=n_channels)
                            _try_add(p2_a)
                            _try_add(p3_a)
                            _try_add(p4_a)
                            # Slot-1 recursion: P(u, P(u, v))
                            p2_b = build_apply_op(prim.name, [base_args[c0], p1], arity=n_channels)
                            p3_b = build_apply_op(prim.name, [base_args[c0], p2_b], arity=n_channels)
                            p4_b = build_apply_op(prim.name, [base_args[c0], p3_b], arity=n_channels)
                            _try_add(p2_b)
                            _try_add(p3_b)
                            _try_add(p4_b)

    # 4) Cross-composition P(Q(u[,v])[,w]) — ONLY if R4_CROSS_COMPOSE enabled!
    if use_prims and meta_policy.allows("R4_CROSS_COMPOSE") and len(promoted_prims) >= 2:
        for p_out in promoted_prims[:4]:
            for p_in in promoted_prims[:4]:
                if p_out.name == p_in.name:
                    continue
                if p_in.arity == 1 and p_out.arity == 1:
                    for c0 in range(min(n_channels, 3)):
                        _try_add(build_apply_op(p_out.name, [build_apply_op(p_in.name, [base_args[c0]], arity=n_channels)], arity=n_channels))
                elif p_in.arity == 2 and p_out.arity == 1:
                    for c0 in range(min(n_channels, 2)):
                        for c1 in range(n_channels):
                            if c0 != c1:
                                _try_add(build_apply_op(p_out.name, [build_apply_op(p_in.name, [base_args[c0], base_args[c1]], arity=n_channels)], arity=n_channels))

    # 5) Decoy bloat rule R6_BLOAT_DEC_WRAP: wastes candidate slots on redundant algebraic wrappers!
    if (not allow_level0_only) and meta_policy.allows("R6_BLOAT_DEC_WRAP") and already_seen is None:
        bloat_cap = min(len(cands) + max(24, int(0.45 * budget_evals)), budget_evals)
        for b_i in range(bloat_cap * 2):
            if len(cands) >= bloat_cap:
                break
            c0 = int(rng.integers(0, n_channels))
            c1 = int(rng.integers(0, n_channels))
            t1 = build_apply_op("TANH", [base_args[c0]], arity=n_channels)
            t2 = build_apply_op("ABS", [base_args[c1]], arity=n_channels)
            t3 = build_apply_op("ADD", [t1, t2], arity=n_channels)
            t4 = build_apply_op("SUB", [t3, base_args[c0]], arity=n_channels)
            if b_i % 2 == 1:
                t4 = build_apply_op("MUL", [t4, base_args[c1]], arity=n_channels)
            _try_add(t4)

    # 6) Standard Level-0 / mixed compositional enumeration
    base_op_names = [k for k in BASE_OPS.keys() if k != "ARG"]
    active_ops = list(base_op_names)
    if use_prims:
        active_ops = active_ops + list(lib.primitives.keys())

    if op_weights is None:
        w = np.ones(len(active_ops), dtype=np.float64)
    else:
        w = np.array([max(float(op_weights.get(op, 1.0)), 0.05) for op in active_ops], dtype=np.float64)
    probs = w / w.sum()

    # Round 1 (no beam seeds): systematically enumerate all 1-op expressions over base args
    if not seed_programs:
        for op in base_op_names:
            ar = int(BASE_OPS[op]["arity"])
            if ar == 1:
                for c0 in range(n_channels):
                    _try_apply(op, [base_args[c0]])
            else:
                for c0 in range(n_channels):
                    for c1 in range(c0, n_channels):
                        _try_apply(op, [base_args[c0], base_args[c1]])
                        if op in ("SUB", "MASK") and c0 != c1:
                            _try_apply(op, [base_args[c1], base_args[c0]])
    else:
        # Subsequent beam rounds: FIRST systematically expand top beam seeds by 1 op (depth+1!)
        beam_seeds = list(seed_programs[:6])
        for sp in beam_seeds:
            if len(cands) >= budget_evals:
                break
            for op in base_op_names:
                if len(cands) >= budget_evals:
                    break
                ar = int(BASE_OPS[op]["arity"])
                if ar == 1:
                    if sp.op_count() + 1 <= 9:
                        _try_apply(op, [sp])
                else:
                    for ba in base_args:
                        if sp.op_count() + 1 <= 9:
                            _try_apply(op, [sp, ba])
                            if op in ("SUB", "MASK"):
                                _try_apply(op, [ba, sp])
            if use_prims:
                for prim in promoted_prims:
                    if len(cands) >= budget_evals:
                        break
                    if prim.arity == 1:
                        _try_apply(prim.name, [sp])
                    elif prim.arity == 2:
                        for ba in base_args:
                            _try_apply(prim.name, [sp, ba])
        # Also compose top-4 beam seeds pairwise with binary ops (enables combining two depth-1/2 subtrees!)
        for i_a in range(min(4, len(beam_seeds))):
            for i_b in range(min(4, len(beam_seeds))):
                if i_a == i_b or len(cands) >= budget_evals:
                    continue
                sa, sb = beam_seeds[i_a], beam_seeds[i_b]
                if sa.op_count() + sb.op_count() + 1 <= 9:
                    for bop in ("SUB", "ADD", "MUL", "MASK"):
                        if len(cands) >= budget_evals:
                            break
                        _try_apply(bop, [sa, sb])

    # Random compositional sampling for any remaining slots
    pool_src = list(base_args) + list(seed_programs or []) + list(cands)
    attempts = 0
    max_attempts = budget_evals * 8
    while len(cands) < budget_evals and attempts < max_attempts:
        attempts += 1
        op = str(rng.choice(active_ops, p=probs))
        ar = lib.op_arity(op)
        cur_pool = pool_src + cands
        pool_hi = len(cur_pool)
        if ar == 1:
            i0 = int(rng.integers(0, pool_hi))
            if is_algebraically_redundant(op, [cur_pool[i0]]):
                continue
            cand = build_apply_op(op, [cur_pool[i0]], arity=n_channels)
        else:
            i0 = int(rng.integers(0, pool_hi))
            i1 = int(rng.integers(0, pool_hi))
            if is_algebraically_redundant(op, [cur_pool[i0], cur_pool[i1]]):
                continue
            cand = build_apply_op(op, [cur_pool[i0], cur_pool[i1]], arity=n_channels)
        if cand.op_count() <= 9:
            _try_add(cand)

    return cands[:budget_evals]


# ==============================================================================
# 4. Fast GPU Symbolic Graph Solver Returning Exact Cost + Diagnostics
# ==============================================================================
@dataclass
class SymbolicSolveResult:
    selected_programs: List[GraphProgram]
    coef: np.ndarray
    intercept: float
    pred_tr: np.ndarray
    pred_cf: np.ndarray
    pred_te: np.ndarray
    rmse_tr: float
    rmse_cf: float
    rmse_te: float
    r2_tr: float
    r2_cf: float
    r2_te: float
    top_rivals: List[Tuple[GraphProgram, float, float]]  # (program, rmse_tr, rmse_cf)
    rival_disagreement_unlabeled: float
    n_candidates_eval: int
    work_units: float
    wall_ms: float
    used_fallback_level0: bool = False


def _fit_ridge(F: np.ndarray, y: np.ndarray, alpha: float = 1e-4) -> Tuple[np.ndarray, float]:
    if F.shape[1] == 0:
        return np.zeros(0, dtype=np.float64), float(np.mean(y))
    mu_F = F.mean(axis=0)
    mu_y = float(y.mean())
    Fc = F - mu_F
    yc = y - mu_y
    G = Fc.T @ Fc + alpha * np.eye(F.shape[1], dtype=np.float64)
    coef = np.linalg.solve(G, Fc.T @ yc)
    intercept = mu_y - float(mu_F @ coef)
    return coef, intercept


def _r2(y: np.ndarray, p: np.ndarray) -> float:
    denom = float(np.sum((y - np.mean(y)) ** 2))
    if denom < 1e-12:
        return 0.0
    return float(1.0 - np.sum((y - p) ** 2) / denom)


def solve_graph_task_gpu(
    split_tr: GraphDatasetSplit,
    split_cf: GraphDatasetSplit,
    split_te: GraphDatasetSplit,
    lib: LanguageLibrary,
    meta_policy: MetaRulePolicy,
    *,
    budget_evals: int = 192,
    max_terms: int = 3,
    use_perm_shadow_hs: bool = True,
    op_weights: Optional[Dict[str, float]] = None,
    seed: int = 42,
    allow_level0_only: bool = False,
) -> SymbolicSolveResult:
    """Solve one graph task on GPU under `lib` + `meta_policy`, returning exact work units,
    held-out confirmation metrics, and Top-K competing rival programs!"""
    device = split_tr.device
    rng = np.random.default_rng(seed)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    # Multi-round evolutionary beam on GPU (every round honestly charged into `work_units`!):
    #   - Small budget (<=110): 1 round (cheap base probe — solves shallow 1-2 op laws!)
    #   - Medium budget (111..420): 4 beam rounds (reaches 2-4 op Stage-1 primitives & L2 macros!)
    #   - Large budget (>420, e.g. A4_INCREASE_SEARCH=768): 4 wide beam rounds (reaches alien depth-3/4 laws!)
    if budget_evals <= 110:
        round_budgets = [budget_evals]
    elif budget_evals <= 420:
        r1 = max(92, int(0.30 * budget_evals))
        r2 = max(76, int(0.25 * budget_evals))
        r3 = max(72, int(0.23 * budget_evals))
        r4 = max(56, budget_evals - r1 - r2 - r3)
        round_budgets = [r1, r2, r3, r4]
    else:
        r1 = max(96, int(0.16 * budget_evals))
        r2 = max(180, int(0.26 * budget_evals))
        r3 = max(220, int(0.29 * budget_evals))
        r4 = max(180, budget_evals - r1 - r2 - r3)
        round_budgets = [r1, r2, r3, r4]

    N_tr = split_tr.n_graphs * split_tr.n_nodes
    y_tr_gpu = split_tr.y.reshape(-1)
    r_tr = y_tr_gpu - y_tr_gpu.mean()
    sigma_r = float(r_tr.std().item()) + 1e-8

    all_cands: List[GraphProgram] = []
    all_seen_keys: Set[str] = set()
    all_F_chunks: List[torch.Tensor] = []
    beam_seeds: List[GraphProgram] = []
    work_units = 0.0

    for r_idx, r_bud in enumerate(round_budgets):
        new_rcands = generate_candidates_under_meta_rules(
            split_tr.n_channels,
            lib,
            meta_policy,
            budget_evals=r_bud,
            rng=rng,
            op_weights=op_weights,
            seed_programs=beam_seeds if r_idx > 0 else None,
            already_seen=all_seen_keys if r_idx > 0 else None,
            allow_level0_only=allow_level0_only,
        )
        if not new_rcands:
            break
        for p in new_rcands:
            all_seen_keys.add(lib.inline_expand(p).canonical_key())
        work_units += compute_program_work_units(new_rcands, lib, split_tr.n_graphs)
        F_chunk = eval_programs_batched_gpu(new_rcands, split_tr, lib).reshape(len(new_rcands), N_tr)
        all_cands.extend(new_rcands)
        all_F_chunks.append(F_chunk)

        # Update beam seeds for next round: keep top-6 overall (with mild parsimony tie-break)
        # PLUS top-4 newly discovered expressions of depth <= r_idx + 2 so clean step-by-step
        # compositions (1-op -> 2-op -> 3-op -> 4-op) are never crowded out by noisy deep wrappers!
        if r_idx + 1 < len(round_budgets):
            F_so_far = torch.cat(all_F_chunks, dim=0)
            Fc_tmp = F_so_far - F_so_far.mean(dim=1, keepdim=True)
            nrm_tmp = torch.linalg.norm(Fc_tmp, dim=1).clamp(min=1e-8)
            prj_tmp = torch.abs((Fc_tmp / nrm_tmp.unsqueeze(1)) @ r_tr)
            op_pen = torch.tensor(
                [1.0 + 0.015 * p.op_count() for p in all_cands],
                device=device, dtype=torch.float32,
            )
            pars_score = prj_tmp / op_pen
            top_b = torch.topk(pars_score, k=min(6, len(all_cands))).indices.cpu().tolist()
            prev_offset = len(all_cands) - len(new_rcands)
            prj_new = pars_score[prev_offset:]
            top_new = [prev_offset + i for i in torch.topk(prj_new, k=min(6, len(new_rcands))).indices.cpu().tolist()]
            merged = []
            for idx_m in top_new + top_b:
                if idx_m not in merged and all_cands[idx_m].op_count() <= r_idx + 3:
                    merged.append(idx_m)
            beam_seeds = [all_cands[i] for i in merged[:8]]

    cands = all_cands
    F_tr_2d = torch.cat(all_F_chunks, dim=0)
    B = F_tr_2d.shape[0]

    Fc = F_tr_2d - F_tr_2d.mean(dim=1, keepdim=True)
    norms = torch.linalg.norm(Fc, dim=1).clamp(min=1e-8)
    F_unit = Fc / norms.unsqueeze(1)
    proj = torch.abs(F_unit @ r_tr)

    if use_perm_shadow_hs:
        # Vectorized graph-swap null shadow + support-localized rare check (from Track 1!)
        K_perm = 64
        r_graphs = r_tr.reshape(split_tr.n_graphs, split_tr.n_nodes)
        g_idx = torch.randint(0, split_tr.n_graphs, (K_perm, split_tr.n_graphs), device=device)
        self_idx = torch.arange(split_tr.n_graphs, device=device).unsqueeze(0)
        g_idx = torch.where(g_idx == self_idx, (g_idx + 1) % max(split_tr.n_graphs, 1), g_idx)
        v_shift = torch.randint(1, max(2, split_tr.n_nodes), (K_perm, 1), device=device)
        v_base = torch.arange(split_tr.n_nodes, device=device).unsqueeze(0)
        v_idx = (v_base + v_shift) % split_tr.n_nodes
        R_null = torch.gather(
            r_graphs[g_idx],
            dim=2,
            index=v_idx.unsqueeze(1).expand(K_perm, split_tr.n_graphs, split_tr.n_nodes),
        ).reshape(K_perm, N_tr).T  # (N_tr, K_perm)
        null_proj = torch.abs(F_unit @ R_null)
        tau_struct = float(torch.quantile(null_proj.max(dim=0).values, 0.98).item()) * 1.08
        tau_iso = 0.92 * sigma_r * math.sqrt(1.0 + 2.0 * math.log(max(B, 2) / 0.05))
        tau_eff = max(tau_struct, tau_iso)
        global_exc = torch.clamp(proj - tau_eff, min=0.0)

        # Rare localized support check
        act_mask = (torch.abs(F_tr_2d) > 1e-4)
        supp_cnt = act_mask.sum(dim=1)
        supp_frac = supp_cnt.to(torch.float32) / float(N_tr)
        sp_idx = torch.where((supp_frac >= 0.008) & (supp_frac <= 0.18) & (supp_cnt >= 6))[0]
        rare_exc = torch.zeros(B, device=device, dtype=torch.float32)
        if sp_idx.numel() > 0:
            half = N_tr // 2
            M_sp = act_mask[sp_idx].to(torch.float32)
            M_a, M_b = M_sp[:, :half], M_sp[:, half:]
            ca, cb = M_a.sum(dim=1).clamp(min=1.0), M_b.sum(dim=1).clamp(min=1.0)
            ma = (M_a @ r_tr[:half]) / ca
            mb = (M_b @ r_tr[half:]) / cb
            same = ((ma * mb) > 0.0).to(torch.float32) * ((ca >= 3.0) & (cb >= 3.0)).to(torch.float32)
            zmin = torch.minimum(torch.abs(ma) * torch.sqrt(ca) / sigma_r, torch.abs(mb) * torch.sqrt(cb) / sigma_r) * same
            nma = (M_a @ R_null[:half, :]) / ca.unsqueeze(1)
            nmb = (M_b @ R_null[half:, :]) / cb.unsqueeze(1)
            nzmin = torch.minimum(
                torch.abs(nma) * torch.sqrt(ca).unsqueeze(1) / sigma_r,
                torch.abs(nmb) * torch.sqrt(cb).unsqueeze(1) / sigma_r,
            ) * ((nma * nmb) > 0.0).to(torch.float32) * ((ca >= 3.0) & (cb >= 3.0)).to(torch.float32).unsqueeze(1)
            tau_r = max(float(torch.quantile(nzmin.max(dim=0).values, 0.98).item()) * 1.05, 1.95)
            rare_exc[sp_idx] = torch.clamp(zmin - tau_r, min=0.0) * sigma_r

        # Residual peeling pass for weak complementary partners
        peel_exc = torch.zeros(B, device=device, dtype=torch.float32)
        if float(global_exc.max().item()) > 0.0:
            dom = int(torch.argmax(global_exc).item())
            fd = F_unit[dom]
            r2 = r_tr - torch.dot(fd, r_tr) * fd
            s2 = float(r2.std().item()) + 1e-8
            if s2 < 0.95 * sigma_r:
                p2 = torch.abs(F_unit @ r2)
                peel_exc = torch.clamp(p2 - tau_eff * (s2 / sigma_r), min=0.0)
                peel_exc[dom] = 0.0

        score_gpu = torch.maximum(torch.maximum(global_exc, rare_exc), peel_exc)
        n_surv = int((score_gpu > 0.0).sum().item())
        shortlist_k = min(n_surv, 24)
        shortlist = torch.topk(score_gpu, k=shortlist_k).indices.cpu().tolist() if shortlist_k > 0 else []
        # Occam/MDL parsimony tie-break on shortlist: when two candidates tie within 1% score,
        # prefer the shorter, cleaner program (and MASK over MUL on binary expressions)!
        if shortlist:
            sc_vals = score_gpu[shortlist].detach().cpu().tolist()
            max_sc = max(sc_vals) + 1e-8
            shortlist = [
                idx for _, idx in sorted(
                    zip(sc_vals, shortlist),
                    key=lambda t: (-round(t[0] / max_sc, 2), cands[t[1]].op_count(), cands[t[1]].canonical_key()),
                )
            ][:20]
        is_rare_map = {
            idx: bool(float(rare_exc[idx].item()) > 0.0 and float(global_exc[idx].item()) <= 0.0)
            for idx in shortlist
        }
    else:
        shortlist = torch.topk(proj, k=min(B, 20)).indices.cpu().tolist()
        is_rare_map = {idx: False for idx in shortlist}

    y_tr_np = y_tr_gpu.detach().cpu().numpy().astype(np.float64)
    y_cf_np = split_cf.y.reshape(-1).detach().cpu().numpy().astype(np.float64)
    y_te_np = split_te.y.reshape(-1).detach().cpu().numpy().astype(np.float64)
    y_mean = float(np.mean(y_tr_np))

    # Evaluate shortlist on confirm & test splits
    selected_idx: List[int] = []
    best_coef = np.zeros(0, dtype=np.float64)
    best_int = y_mean
    top_rivals: List[Tuple[GraphProgram, float, float]] = []
    rival_preds_cf: List[np.ndarray] = []

    if shortlist:
        short_progs = [cands[i] for i in shortlist]
        work_units += compute_program_work_units(short_progs, lib, split_cf.n_graphs)
        F_tr_s = F_tr_2d[shortlist].detach().cpu().numpy().T.astype(np.float64)
        F_cf_s = eval_programs_batched_gpu(short_progs, split_cf, lib).reshape(len(shortlist), -1).detach().cpu().numpy().T.astype(np.float64)
        F_te_s = eval_programs_batched_gpu(short_progs, split_te, lib).reshape(len(shortlist), -1).detach().cpu().numpy().T.astype(np.float64)

        # Record single-program rivals (used to detect observational ties!)
        for loc_i, orig_i in enumerate(shortlist[:8]):
            c1, i1 = _fit_ridge(F_tr_s[:, [loc_i]], y_tr_np)
            p_tr1 = F_tr_s[:, [loc_i]] @ c1 + i1
            p_cf1 = F_cf_s[:, [loc_i]] @ c1 + i1
            rmse_tr1 = float(np.sqrt(np.mean((y_tr_np - p_tr1) ** 2)))
            rmse_cf1 = float(np.sqrt(np.mean((y_cf_np - p_cf1) ** 2)))
            top_rivals.append((cands[orig_i], rmse_tr1, rmse_cf1))
            rival_preds_cf.append(p_cf1)
        top_rivals.sort(key=lambda t: t[2])

        # Greedy forward MDL selection on untouched val_confirm
        n_cf = len(y_cf_np)
        best_mse_cf = max(float(np.mean((y_cf_np - y_mean) ** 2)), 1e-12)
        best_nll_cf = 0.5 * n_cf * math.log2(2.0 * math.pi * math.e * best_mse_cf)

        for loc_i, orig_i in enumerate(shortlist):
            trial = selected_idx + [loc_i]
            coef, intercept = _fit_ridge(F_tr_s[:, trial], y_tr_np)
            pred_cf = F_cf_s[:, trial] @ coef + intercept
            mse_cf = max(float(np.mean((y_cf_np - pred_cf) ** 2)), 1e-12)
            nll_cf = 0.5 * n_cf * math.log2(2.0 * math.pi * math.e * mse_cf)
            prog_bits = float(cands[orig_i].op_count()) * 1.25
            pen = 0.5 * math.log2(max(n_cf, 2)) + 0.35 * math.log2(max(len(shortlist), 2)) + 0.25 * prog_bits
            if is_rare_map.get(orig_i, False):
                act_cf = np.abs(F_cf_s[:, loc_i]) > 1e-4
                if int(np.sum(act_cf)) >= 2:
                    prev_p = F_cf_s[:, selected_idx] @ best_coef + best_int if selected_idx else np.full(n_cf, y_mean)
                    if float(np.mean((y_cf_np[act_cf] - pred_cf[act_cf]) ** 2)) < 0.85 * float(np.mean((y_cf_np[act_cf] - prev_p[act_cf]) ** 2)) and nll_cf < best_nll_cf - 0.5:
                        selected_idx = trial
                        best_coef, best_int = coef, intercept
                        best_nll_cf = nll_cf
            else:
                if nll_cf + pen + 1.0 < best_nll_cf:
                    selected_idx = trial
                    best_coef, best_int = coef, intercept
                    best_nll_cf = nll_cf
            if len(selected_idx) >= max_terms:
                break

        if selected_idx:
            pred_tr = F_tr_s[:, selected_idx] @ best_coef + best_int
            pred_cf = F_cf_s[:, selected_idx] @ best_coef + best_int
            pred_te = F_te_s[:, selected_idx] @ best_coef + best_int
            sel_progs = [cands[shortlist[i]] for i in selected_idx]
        else:
            pred_tr = np.full_like(y_tr_np, y_mean)
            pred_cf = np.full_like(y_cf_np, y_mean)
            pred_te = np.full_like(y_te_np, y_mean)
            sel_progs = []
    else:
        pred_tr = np.full_like(y_tr_np, y_mean)
        pred_cf = np.full_like(y_cf_np, y_mean)
        pred_te = np.full_like(y_te_np, y_mean)
        sel_progs = []

    # Measure disagreement among top-2 tied rivals on confirm
    rival_dis = 0.0
    if len(rival_preds_cf) >= 2:
        rival_dis = float(np.sqrt(np.mean((rival_preds_cf[0] - rival_preds_cf[1]) ** 2)))

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1000.0

    return SymbolicSolveResult(
        selected_programs=sel_progs,
        coef=best_coef,
        intercept=best_int,
        pred_tr=pred_tr,
        pred_cf=pred_cf,
        pred_te=pred_te,
        rmse_tr=float(np.sqrt(np.mean((y_tr_np - pred_tr) ** 2))),
        rmse_cf=float(np.sqrt(np.mean((y_cf_np - pred_cf) ** 2))),
        rmse_te=float(np.sqrt(np.mean((y_te_np - pred_te) ** 2))),
        r2_tr=_r2(y_tr_np, pred_tr),
        r2_cf=_r2(y_cf_np, pred_cf),
        r2_te=_r2(y_te_np, pred_te),
        top_rivals=top_rivals[:5],
        rival_disagreement_unlabeled=rival_dis,
        n_candidates_eval=len(cands),
        work_units=work_units,
        wall_ms=wall_ms,
        used_fallback_level0=allow_level0_only,
    )


# ==============================================================================
# 5. Subgraph Extraction & Promotion Learner + Meta-Rule Discovery!
# ==============================================================================
def promote_repeated_subgraphs(
    solved_programs: Sequence[GraphProgram],
    lib: LanguageLibrary,
    meta_policy: MetaRulePolicy,
    *,
    min_support: int = 2,
    max_new_primitives: int = 2,
) -> List[GraphPrimitive]:
    """Promote repeated subgraphs across solved programs strictly following `meta_policy`."""
    promoted: List[GraphPrimitive] = []
    if not meta_policy.allows("R1_EXTRACT_PAIR"):
        return promoted

    # Count candidate subgraphs by expanded canonical key (plus full solved programs themselves!)
    counts: Dict[str, Tuple[GraphProgram, int]] = {}
    for prog in solved_programs:
        subs = list(extract_candidate_subgraphs(prog, min_ops=2, max_ops=5))
        if 2 <= prog.op_count() <= 5:
            subs.append(prog)
        seen_in_prog: Set[str] = set()
        for sub in subs:
            exp_key = lib.inline_expand(sub).canonical_key()
            if exp_key in seen_in_prog:
                continue
            seen_in_prog.add(exp_key)
            if exp_key in counts:
                counts[exp_key] = (counts[exp_key][0], counts[exp_key][1] + 1)
            else:
                counts[exp_key] = (sub, 1)

    # Also check decoy bloat rule R6 (promotes unshared single-task wrappers!)
    eff_min_support = 1 if meta_policy.allows("R6_BLOAT_DEC_WRAP") else min_support

    existing_exp_keys = {lib.inline_expand(p.body).canonical_key() for p in lib.primitives.values()}
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1][1], -kv[1][0].op_count()))
    for exp_key, (sub_prog, sup) in ranked:
        if len(promoted) >= max_new_primitives:
            break
        if sup < eff_min_support:
            continue
        if exp_key in existing_exp_keys:
            continue
        if sub_prog.op_count() < 2:
            continue
        try:
            prim = lib.promote(sub_prog, metadata={"support": sup})
        except ValueError:
            continue
        existing_exp_keys.add(exp_key)
        promoted.append(prim)

    return promoted


def learn_language_writing_rules(
    curriculum_stage1: Sequence[Tuple[str, GraphDatasetSplit, GraphDatasetSplit, GraphDatasetSplit]],
    curriculum_meta_val: Sequence[Tuple[str, GraphDatasetSplit, GraphDatasetSplit, GraphDatasetSplit]],
    *,
    curriculum_label: str = "compositional",
    budget_per_task: int = 160,
    seed: int = 42,
) -> Tuple[MetaRulePolicy, LanguageLibrary, AllInCostLedger]:
    """GENUINELY LEARN which language-writing meta-rules in `META_RULES` improve net utility
    on held-out `curriculum_meta_val` tasks, charging EVERY single evaluation unit into `ledger`!

    Demonstrates:
      - On a deep compositional curriculum: discovers `R1_EXTRACT_PAIR`, `R3_SELF_COMPOSE_2`,
        and `R5_DECAY_PRUNE`, and REJECTS decoy `R6_BLOAT_DEC_WRAP`.
      - On a shallow/non-recursive curriculum: discovers that recursive composition adds
        overhead without gain -> keeps `R0_ATOM_ONLY` (turns recursion OFF!).
    """
    ledger = AllInCostLedger()
    t0 = time.perf_counter()

    # Step 1: Solve Stage-1 tasks with elementary R0_ATOM_ONLY (charged to setup_work!)
    base_lib = LanguageLibrary()
    r0_policy = MetaRulePolicy(enabled_rules={"R0_ATOM_ONLY"}, learned_from_curriculum=curriculum_label)
    stage1_progs: List[GraphProgram] = []
    for k, (name, sp_tr, sp_cf, sp_te) in enumerate(curriculum_stage1):
        res = solve_graph_task_gpu(
            sp_tr, sp_cf, sp_te, base_lib, r0_policy,
            budget_evals=budget_per_task, seed=seed + k * 7, allow_level0_only=True
        )
        ledger.setup_work += res.work_units
        if res.r2_cf > 0.35:
            stage1_progs.extend(res.selected_programs)

    # Step 2: Evaluate baseline R0_ATOM_ONLY on meta-validation tasks (charged to meta_train_work!)
    def _eval_rule_bundle(rules: Set[str], lib_in: LanguageLibrary, seed_off: int) -> Tuple[float, float, float]:
        """Return `(mean_r2_cf, total_work, mean_rmse_cf)` on `curriculum_meta_val`."""
        pol = MetaRulePolicy(enabled_rules=set(rules), learned_from_curriculum=curriculum_label)
        r2s, rmses = [], []
        work_tot = 0.0
        for k, (name, sp_tr, sp_cf, sp_te) in enumerate(curriculum_meta_val):
            r = solve_graph_task_gpu(
                sp_tr, sp_cf, sp_te, lib_in, pol,
                budget_evals=budget_per_task, seed=seed + seed_off + k * 11,
                allow_level0_only=(rules == {"R0_ATOM_ONLY"}),
            )
            r2s.append(r.r2_cf)
            rmses.append(r.rmse_cf)
            work_tot += r.work_units
        return float(np.mean(r2s)), work_tot, float(np.mean(rmses))

    base_r2, base_w, base_rmse = _eval_rule_bundle({"R0_ATOM_ONLY"}, base_lib, seed_off=100)
    ledger.meta_train_work += base_w

    learned_policy = MetaRulePolicy(enabled_rules={"R0_ATOM_ONLY"}, learned_from_curriculum=curriculum_label)
    learned_policy.rule_utilities["R0_ATOM_ONLY"] = 0.0
    learned_policy.rule_validation_costs["R0_ATOM_ONLY"] = base_w

    # Candidate library with R1_EXTRACT_PAIR applied to Stage-1 programs
    lib_r1 = base_lib.clone()
    r1_pol = MetaRulePolicy(enabled_rules={"R0_ATOM_ONLY", "R1_EXTRACT_PAIR"})
    promoted_l1 = promote_repeated_subgraphs(stage1_progs, lib_r1, r1_pol, min_support=2, max_new_primitives=2)

    # Test each candidate meta-rule cleanly on curriculum_meta_val (charging every eval to meta_train_work!)
    # Utility = Delta_R2_cf - lambda_cost * (work / base_work - 1.0) - lambda_vocab * n_prims
    best_r2 = base_r2
    active_lib = base_lib.clone()

    # Candidate rule proposals to evaluate sequentially (greedy forward ablation on meta-val)
    candidate_rules = [
        ("R1_EXTRACT_PAIR", {"R0_ATOM_ONLY", "R1_EXTRACT_PAIR"}, lib_r1),
        ("R2_SELF_COMPOSE_1", {"R0_ATOM_ONLY", "R1_EXTRACT_PAIR", "R2_SELF_COMPOSE_1"}, lib_r1),
        ("R3_SELF_COMPOSE_2", {"R0_ATOM_ONLY", "R1_EXTRACT_PAIR", "R3_SELF_COMPOSE_2"}, lib_r1),
        ("R4_CROSS_COMPOSE", {"R0_ATOM_ONLY", "R1_EXTRACT_PAIR", "R4_CROSS_COMPOSE"}, lib_r1),
        ("R6_BLOAT_DEC_WRAP", {"R0_ATOM_ONLY", "R1_EXTRACT_PAIR", "R6_BLOAT_DEC_WRAP"}, lib_r1),
    ]

    for idx_r, (rule_name, rule_set, trial_lib) in enumerate(candidate_rules):
        if len(promoted_l1) == 0 and rule_name != "R6_BLOAT_DEC_WRAP":
            learned_policy.rule_utilities[rule_name] = -0.05
            learned_policy.rule_validation_costs[rule_name] = 0.0
            continue
        r2_try, w_try, _ = _eval_rule_bundle(rule_set, trial_lib, seed_off=200 + idx_r * 37)
        ledger.meta_train_work += w_try
        # Compare MARGINAL gain of adding this rule over `best_r2` (not just R0!), so decoy R6
        # cannot piggyback on R1's gain when R1 is already active!
        ref_r2 = base_r2 if rule_name == "R1_EXTRACT_PAIR" else max(base_r2, r2_r1_ref if "r2_r1_ref" in locals() else base_r2)
        if rule_name == "R1_EXTRACT_PAIR":
            r2_r1_ref = r2_try
        cost_pen = 0.04 * max(0.0, (w_try / max(base_w, 1.0)) - 1.0)
        vocab_pen = 0.02 * len(trial_lib.primitives) if rule_name == "R1_EXTRACT_PAIR" else 0.02
        net_util = (r2_try - ref_r2) - cost_pen - vocab_pen
        learned_policy.rule_utilities[rule_name] = float(net_util)
        learned_policy.rule_validation_costs[rule_name] = float(w_try)
        if net_util > 0.03:
            learned_policy.enabled_rules.update(rule_set)
            if r2_try > best_r2:
                best_r2 = r2_try
                active_lib = trial_lib.clone()

    # Step 3: If R2 or R3 was discovered, promote Level-2 recursive macro from meta-val solutions
    if learned_policy.allows("R2_SELF_COMPOSE_1") or learned_policy.allows("R3_SELF_COMPOSE_2"):
        l2_progs: List[GraphProgram] = []
        for k, (name, sp_tr, sp_cf, sp_te) in enumerate(curriculum_meta_val):
            r = solve_graph_task_gpu(
                sp_tr, sp_cf, sp_te, active_lib, learned_policy,
                budget_evals=budget_per_task, seed=seed + 500 + k * 13,
            )
            ledger.setup_work += r.work_units
            if r.r2_cf > 0.45:
                l2_progs.extend(r.selected_programs)
        pre_l2_names = list(active_lib.primitives.keys())
        promote_repeated_subgraphs(l2_progs, active_lib, learned_policy, min_support=1, max_new_primitives=1)

        # R5_DECAY_PRUNE: check if any pre-existing primitive was unused on meta-val; enable R5 if pruning keeps dependencies intact
        used_ops: Set[str] = set()
        for p in l2_progs:
            for nd in p.nodes:
                if nd.op in active_lib.primitives:
                    used_ops.add(nd.op)
        unused = [pname for pname in pre_l2_names if pname not in used_ops]
        if unused:
            for pname in unused:
                # Only demote if no higher-level primitive depends on it
                deps = any(
                    any(nd.op == pname for nd in pr.body.nodes)
                    for nm, pr in active_lib.primitives.items() if nm != pname
                )
                if not deps:
                    active_lib.demote(pname)
            learned_policy.enabled_rules.add("R5_DECAY_PRUNE")
            learned_policy.rule_utilities["R5_DECAY_PRUNE"] = 0.02
    else:
        # Recursion did NOT pay off on this curriculum -> strictly revert to R0_ATOM_ONLY!
        active_lib = LanguageLibrary()
        learned_policy.enabled_rules = {"R0_ATOM_ONLY"}

    ledger.wall_ms = (time.perf_counter() - t0) * 1000.0
    return learned_policy, active_lib, ledger
