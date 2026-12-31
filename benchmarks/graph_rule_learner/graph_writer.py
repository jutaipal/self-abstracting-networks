"""SAN Graph-Writing Discovery Engine (Level 2 Scratch & Level 3 Transfer).

Constructs executable computational graphs with leashed trainable parameters
purely from elementary atomic operations (NO supplied BFS/closure!), integrates:
  - Adversarial residual analysis & Kraft-MDL gating on untouched `val_confirm`
  - Reversible branch pruning, branch swapping, and KN context splitting
  - Autonomous repeated-subgraph detection -> MacroDef compression -> Tarski/Banach
    certified FixPoint recursion synthesis
  - Competing hypothesis preservation (version space) + Active Disambiguation
  - Level-3 Layer Cake meta-policy + Red Plenty Kantorovich online prior mixing
  - Lazy-PyTorch Neural Pioneer residual critic
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from .active_query import DisambiguationResult, QueryDomainSpec, run_active_disambiguation
from .graph_ir import (
    ComputationalGraph,
    Expr,
    GraphBatch,
    GraphInstance,
    MacroDef,
    MacroLibrary,
    anti_unify,
    certify_fixpoint_admissibility,
    detect_repeated_endomorphisms,
    evaluate_expr,
    expand_macros,
    expr_compressed_bits,
    expr_hop_depth,
    expr_param_names,
    expr_uses_recursion,
    fit_leashed_graph,
    replace_subexpr,
)
from .meta_policy import (
    DESCRIPTOR_NAMES,
    EditStepLog,
    GraphWritingPolicy,
    RedPlentyTransferMixer,
)
from .neural_pioneer import GraphNeuralPioneer, PioneerReport


@dataclass
class CandidateEdit:
    """One proposed structural modification to the current ComputationalGraph."""
    kind: str  # 'add_branch', 'swap_branch', 'context_split', 'macro_branch', 'fixpoint_branch'
    new_branches: Tuple[Expr, ...]
    new_node_field: Optional[Expr]
    preview_expr: Expr
    swap_index: int = -1
    context_split: bool = False
    macro_id: Optional[str] = None
    is_repeat_template: bool = False
    is_boundary_shell: bool = False
    is_continuous_prop: bool = False
    op_family: str = "nbr_any"


@dataclass
class DiscoveryResult:
    task_id: str
    mode: str
    model: ComputationalGraph
    competing_models: List[ComputationalGraph]
    ambiguous_before_query: bool
    disambiguation: Optional[DisambiguationResult]
    discovered_macros: List[MacroDef]
    step_logs: List[EditStepLog]
    n_candidates_evaluated: int
    n_rounds: int
    train_rmse: float
    val_confirm_rmse: float
    atomic_bits: float
    compressed_bits: float
    used_recursion: bool
    red_plenty_alpha_final: float
    red_plenty_prior_rejected: bool
    pioneer_reports: List[Dict[str, Any]]
    trace: List[str]
    wall_seconds: float


def _gaussian_nll_bits(y_true: np.ndarray, y_pred: np.ndarray, sigma_ref: float) -> float:
    """Gaussian negative log-likelihood in bits under reference noise scale."""
    err2 = float(np.sum((y_true - y_pred) ** 2))
    n = len(y_true)
    var = max(float(sigma_ref) ** 2, 1e-10)
    return 0.5 * (err2 / var + n * math.log(2.0 * math.pi * var)) / math.log(2.0)


def _nll_gain_bits(y_true: np.ndarray, pred_old: np.ndarray, pred_new: np.ndarray) -> float:
    """Empirical log-likelihood ratio gain in bits (scale-adaptive, exact for noiseless & noisy)."""
    mse_old = float(np.mean((y_true - pred_old) ** 2))
    mse_new = float(np.mean((y_true - pred_new) ** 2))
    n = len(y_true)
    floor = max(1e-12, 1e-10 * (float(np.var(y_true)) + 1e-8))
    if mse_new >= mse_old:
        return 0.5 * n * math.log2((mse_old + floor) / (mse_new + floor))
    return 0.5 * n * math.log2((mse_old + floor) / (mse_new + floor))


def _atomic_leaves(batch: GraphBatch) -> Tuple[List[Expr], List[Expr]]:
    """Return `(seed_like_fields, mask_fields)` available strictly from `batch` inputs.

    Deduplicates observationally identical masks on `batch`, preferring state-invariant
    `eq_seed` / `neq_seed` over constant `eq_state(c)` when they agree identically on all
    training nodes (e.g., when all training seeds share one color).
    """
    raw_masks: List[Expr] = []
    if batch.has_seed:
        raw_masks.append(Expr("eq_seed"))
        raw_masks.append(Expr("neq_seed"))
    for st in batch.observed_states[:4]:
        raw_masks.append(Expr("eq_state", (), int(st)))
    if batch.node_feats is not None:
        for j in range(min(2, batch.node_feats.shape[1])):
            raw_masks.append(Expr("node_feat", (), j))

    # Deduplicate observationally identical masks on training batch (domain-independent!)
    masks: List[Expr] = []
    seen_sigs: List[np.ndarray] = []
    cache: Dict[Expr, np.ndarray] = {}
    for m in raw_masks:
        v = evaluate_expr(m, batch, cache=cache)
        if not any(np.allclose(v, prev, atol=1e-9) for prev in seen_sigs):
            seen_sigs.append(v)
            masks.append(m)

    seeds: List[Expr] = []
    if batch.has_seed:
        seeds.append(Expr("seed"))
    seeds.append(Expr("ones"))
    return seeds, masks


def _extract_primary_node_field(scalar_expr: Expr) -> Optional[Expr]:
    """Recover the main NodeField underlying a scalar readout branch."""
    if scalar_expr.op in ("sum", "mean", "max", "at_seed") and scalar_expr.args:
        inner = scalar_expr.args[0]
        # If inner is a masked boundary shell `mul(and_not(nbr_any(h), h), m)`, extract `h`!
        if inner.op == "mul" and len(inner.args) == 2:
            a, b = inner.args
            if a.op == "and_not" and len(a.args) == 2:
                return a.args[1]
            if b.op == "and_not" and len(b.args) == 2:
                return b.args[1]
            return a
        if inner.op == "and_not" and len(inner.args) == 2:
            return inner.args[1]
        return inner
    return None


def _compute_descriptors(
    cands: Sequence[CandidateEdit],
    current_model: ComputationalGraph,
    train_batch: GraphBatch,
    r_tr: np.ndarray,
    lib: MacroLibrary,
    pioneer: Optional[PioneerReport],
    current_depth: int,
) -> np.ndarray:
    """Compute strictly domain-independent candidate descriptors WITHOUT full refits."""
    n_c = len(cands)
    D = len(DESCRIPTOR_NAMES)
    X = np.zeros((n_c, D), dtype=np.float64)
    if n_c == 0:
        return X

    r_norm = float(np.linalg.norm(r_tr)) + 1e-12
    r_centered = r_tr - float(np.mean(r_tr))
    r_sd = float(np.std(r_centered)) + 1e-12
    cache: Dict[Expr, np.ndarray] = {}
    default_params = {"gamma": 0.5}

    # Context discrepancy signal (for reversible KN context split):
    # Checks BOTH mean residual shift AND slope/variance discrepancy across contexts!
    ctx_disc = 0.0
    m0 = train_batch.context == 0
    m1 = train_batch.context == 1
    if np.any(m0) and np.any(m1):
        mean_diff = abs(float(np.mean(r_tr[m0])) - float(np.mean(r_tr[m1]))) / r_sd
        # Also check per-context residual correlation with first active branch (slope flip!)
        slope_diff = 0.0
        if current_model.branches:
            b0_val = evaluate_expr(current_model.branches[0], train_batch, lib=lib, params=current_model.internal_params, cache=cache)
            if float(np.std(b0_val[m0])) > 1e-9 and float(np.std(b0_val[m1])) > 1e-9:
                c0 = float(np.corrcoef(b0_val[m0], r_tr[m0])[0, 1]) if float(np.std(r_tr[m0])) > 1e-9 else 0.0
                c1 = float(np.corrcoef(b0_val[m1], r_tr[m1])[0, 1]) if float(np.std(r_tr[m1])) > 1e-9 else 0.0
                slope_diff = abs(c0 - c1)
        ctx_disc = min(1.0, max(mean_diff, slope_diff))

    # Pre-evaluate current branch predictions for frontier delta
    cur_branch_vals: List[np.ndarray] = [
        evaluate_expr(b, train_batch, lib=lib, params=current_model.internal_params, cache=cache)
        for b in current_model.branches
    ]

    for i, ce in enumerate(cands):
        if ce.kind == "context_split":
            abs_c = min(1.0, ctx_disc)
            c_sq = abs_c * abs_c
            f_corr = abs_c
            supp = 1.0
        else:
            vals = evaluate_expr(ce.preview_expr, train_batch, lib=lib, params=default_params, cache=cache)
            if not np.all(np.isfinite(vals)):
                vals = np.zeros(train_batch.n_graphs, dtype=np.float64)
            v_sd = float(np.std(vals))
            if v_sd < 1e-10:
                abs_c, c_sq, supp = 0.0, 0.0, 0.0
            else:
                vc = vals - float(np.mean(vals))
                c_val = float((vc @ r_centered) / ((float(np.linalg.norm(vc)) + 1e-12) * (float(np.linalg.norm(r_centered)) + 1e-12)))
                abs_c = abs(c_val)
                # If already context-split, check within-context correlation too!
                if current_model.context_split and np.any(m0) and np.any(m1):
                    for cm in (m0, m1):
                        if float(np.std(vals[cm])) > 1e-9 and float(np.std(r_tr[cm])) > 1e-9:
                            cc = abs(float(np.corrcoef(vals[cm], r_tr[cm])[0, 1]))
                            abs_c = max(abs_c, 0.85 * cc)
                c_sq = abs_c * abs_c
                supp = float(np.mean(np.abs(vals) > 1e-9))

            # Scale-invariant tangent alignment of a SWAP edit `b_old -> b_new`:
            # Project out `b_old` (orthogonal residual `dv = vc - proj_{b_old}(vc)`), which
            # maximizes exact partial correlation with `r` invariant to arbitrary rescaling!
            if ce.swap_index >= 0 and ce.swap_index < len(cur_branch_vals):
                old_v = cur_branch_vals[ce.swap_index]
                old_c = old_v - float(np.mean(old_v))
                vc_cur = vals - float(np.mean(vals))
                old_n2 = float(old_c @ old_c)
                proj = ((vc_cur @ old_c) / old_n2) * old_c if old_n2 > 1e-12 else 0.0
                dv = vc_cur - proj
                dv_sd = float(np.std(dv))
                if dv_sd > 1e-10:
                    f_corr = abs(float((dv @ r_centered) / ((float(np.linalg.norm(dv)) + 1e-12) * (float(np.linalg.norm(r_centered)) + 1e-12))))
                else:
                    f_corr = 0.0
                abs_c = max(abs_c, f_corr)
                c_sq = abs_c * abs_c
            else:
                f_corr = abs_c

        is_macro = 1.0 if ce.kind == "macro_branch" else 0.0
        is_fix = 1.0 if ce.kind == "fixpoint_branch" else 0.0
        m_use = math.log1p(lib.macros[ce.macro_id].usage_count) if (ce.macro_id and ce.macro_id in lib.macros) else 0.0
        is_rep = 1.0 if ce.is_repeat_template else 0.0
        h_d = min(expr_hop_depth(ce.preview_expr, lib), 6) / 6.0 if ce.kind != "context_split" else 0.0
        is_sh = 1.0 if ce.is_boundary_shell else 0.0
        is_cont = 1.0 if ce.is_continuous_prop else 0.0
        has_p = 1.0 if (ce.kind != "context_split" and len(expr_param_names(ce.preview_expr, lib)) > 0) else 0.0
        bits = expr_compressed_bits(ce.preview_expr, lib) if ce.kind != "context_split" else 4.0
        bits_n = min(bits, 128.0) / 32.0
        is_sw = 1.0 if ce.swap_index >= 0 else 0.0
        ctx_sig = ctx_disc if ce.kind == "context_split" else 0.0

        p_op = 0.0
        p_dep = 0.0
        p_r2 = 0.0
        if pioneer is not None and not pioneer.aborted_low_signal:
            p_r2 = max(0.0, float(pioneer.critic_val_r2))
            p_op = float(pioneer.op_affinity.get(ce.op_family, 0.0))
            if pioneer.needs_deeper_hops and (expr_hop_depth(ce.preview_expr, lib) > current_depth or is_fix > 0.5):
                p_dep = 1.0

        X[i] = [
            abs_c,
            c_sq,
            f_corr,
            supp,
            is_macro,
            is_fix,
            m_use,
            is_rep,
            h_d,
            is_sh,
            is_cont,
            has_p,
            bits_n,
            is_sw,
            ctx_sig,
            p_op,
            p_dep,
            p_r2,
            c_sq / max(bits_n, 0.15),
            abs_c * is_macro,
            abs_c * is_fix,
            f_corr * is_rep,
        ]
    return X


class SANGraphWriter:
    """Self-Abstracting Computational Graph Writer.

    Modes:
      - `level2_scratch`: Starts with empty `MacroLibrary`, discovers compositions from
        atomic operations, detects repeated subgraphs, compresses into macros + certified
        FixPoint recursion, preserves ties, and synthesizes active queries.
      - `level3_full`: Starts with frozen cross-problem `MacroLibrary` + Layer Cake
        `GraphWritingPolicy` + Red Plenty Kantorovich online prior mixer + Neural Pioneer.
      - `level3_macros_only`: Frozen `MacroLibrary` + analytical scorer (no Layer Cake policy).
      - `level3_permuted`: Frozen `MacroLibrary` + task-permuted null policy control.
      - `greedy_atomic`: Pure analytical greedy atomic search (no macro library, no
        repetition compression, no recursion synthesis).
      - `bfs_grammar`: Systematic size-ordered grammar enumeration at matched budget.
    """

    def __init__(
        self,
        *,
        mode: str = "level2_scratch",
        library: Optional[MacroLibrary] = None,
        policy: Optional[GraphWritingPolicy] = None,
        eval_budget_per_round: int = 12,
        max_rounds: int = 5,
        max_branches: int = 3,
        kraft_alpha: float = 0.01,
        mdl_weight: float = 0.15,
        use_pioneer: bool = True,
        enable_compression: bool = True,
        enable_recursion: bool = True,
        seed: int = 42,
    ) -> None:
        self.mode = mode
        self.init_library = library.clone() if library is not None else MacroLibrary()
        self.policy = policy
        self.eval_budget_per_round = int(eval_budget_per_round)
        self.max_rounds = int(max_rounds)
        self.max_branches = int(max_branches)
        self.kraft_alpha = float(kraft_alpha)
        self.mdl_weight = float(mdl_weight)
        self.use_pioneer = bool(use_pioneer)
        self.enable_compression = bool(enable_compression)
        self.enable_recursion = bool(enable_recursion)
        self.seed = int(seed)

    def _generate_candidates(
        self,
        current: ComputationalGraph,
        active_fields: Sequence[Expr],
        train_batch: GraphBatch,
        lib: MacroLibrary,
        prev_template: Optional[Expr],
    ) -> List[CandidateEdit]:
        seeds, masks = _atomic_leaves(train_batch)
        cands: List[CandidateEdit] = []
        seen_keys: set = set()

        def _add_field_readouts(
            nf: Expr,
            *,
            kind: str,
            macro_id: Optional[str] = None,
            is_repeat: bool = False,
            is_shell: bool = False,
            is_cont: bool = False,
            op_fam: str = "nbr_any",
            readout_ops: Sequence[str] = ("sum",),
            allow_swap: bool = True,
        ) -> None:
            for rop in readout_ops:
                if rop == "at_seed" and not train_batch.has_seed:
                    continue
                sc = Expr(rop, (nf,))
                # 1. Add as new branch (if under branch cap and not already present)
                if len(current.branches) < self.max_branches and sc not in current.branches:
                    new_br = current.branches + (sc,)
                    key = ("add", new_br, current.context_split)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        cands.append(CandidateEdit(
                            kind=kind, new_branches=new_br, new_node_field=nf,
                            preview_expr=sc, swap_index=-1, context_split=current.context_split,
                            macro_id=macro_id, is_repeat_template=is_repeat,
                            is_boundary_shell=is_shell, is_continuous_prop=is_cont, op_family=op_fam,
                        ))
                # 2. Reversible swap: upgrade an existing branch in place
                if allow_swap and current.branches:
                    for bi in range(len(current.branches)):
                        if sc == current.branches[bi]:
                            continue
                        nb_list = list(current.branches)
                        nb_list[bi] = sc
                        new_br = tuple(nb_list)
                        key = ("swap", new_br, current.context_split)
                        if key not in seen_keys:
                            seen_keys.add(key)
                            cands.append(CandidateEdit(
                                kind=kind, new_branches=new_br, new_node_field=nf,
                                preview_expr=sc, swap_index=bi, context_split=current.context_split,
                                macro_id=macro_id, is_repeat_template=is_repeat,
                                is_boundary_shell=is_shell, is_continuous_prop=is_cont, op_family=op_fam,
                            ))

        # Helper: emit both interior and boundary-shell readouts of a candidate field `h`
        def _emit_field_with_shells(
            h: Expr,
            *,
            kind: str,
            macro_id: Optional[str] = None,
            is_repeat: bool = False,
            is_cont: bool = False,
            op_fam: str = "nbr_any",
        ) -> None:
            # Interior readouts
            rops = ("sum", "mean") if not train_batch.has_seed else ("sum", "at_seed")
            _add_field_readouts(
                h, kind=kind, macro_id=macro_id, is_repeat=is_repeat,
                is_shell=False, is_cont=is_cont, op_fam=op_fam, readout_ops=rops,
            )
            # Continuous attribute weighted interior readout if node features exist
            if train_batch.node_feats is not None:
                for j in range(min(2, train_batch.node_feats.shape[1])):
                    w_h = Expr("mul", (h, Expr("node_feat", (), j)))
                    _add_field_readouts(
                        w_h, kind=kind, macro_id=macro_id, is_repeat=is_repeat,
                        is_shell=False, is_cont=True, op_fam=op_fam, readout_ops=("sum", "mean"),
                    )
            # Exterior 1-hop boundary shell `and_not(nbr_any(h), h)` (atomic!) + masked shells
            if not is_cont:
                shell = Expr("and_not", (Expr("nbr_any", (h,)), h))
                _add_field_readouts(
                    shell, kind=kind, macro_id=macro_id, is_repeat=is_repeat,
                    is_shell=True, is_cont=False, op_fam="nbr_any", readout_ops=("sum",),
                )
                for m in masks:
                    if m.op == "node_feat":
                        continue
                    mshell = Expr("mul", (shell, m))
                    _add_field_readouts(
                        mshell, kind=kind, macro_id=macro_id, is_repeat=is_repeat,
                        is_shell=True, is_cont=False, op_fam="nbr_any", readout_ops=("sum",),
                    )

        # ------------------------------------------------------------------
        # A. Elementary Atomic 1-Hop Constructions from `active_fields`
        # ------------------------------------------------------------------
        for h in active_fields:
            # A0. Direct field readouts (depth 0 / base fields + masked leaves)
            if expr_hop_depth(h, lib) == 0:
                _emit_field_with_shells(h, kind="add_branch", is_cont=False, op_fam="nbr_any")
                # Also 1-hop masked neighbor count directly (e.g. enemy contacts around seed!)
                nbr_h = Expr("nbr_any", (h,))
                for m in masks:
                    if m.op == "node_feat":
                        continue
                    _add_field_readouts(
                        Expr("mul", (nbr_h, m)), kind="add_branch", is_shell=True,
                        is_cont=False, op_fam="nbr_any", readout_ops=("sum",),
                    )

            # A1. Atomic 1-hop monotone masked expansion: `or(h, mul(nbr_any(h), m))`
            #     (Strictly 1 hop! Repeating it in Round 2 creates F(F(h0))!)
            if h.op not in ("nbr_sum", "nbr_mean", "damp_mix"):
                nbr_a = Expr("nbr_any", (h,))
                # Unmasked 1-hop expansion: `or(h, nbr_any(h))`
                u_exp = Expr("or", (h, nbr_a))
                is_rep_u = (prev_template is not None and prev_template == Expr("or", (Expr("slot", (), 0), Expr("nbr_any", (Expr("slot", (), 0),)))))
                _emit_field_with_shells(u_exp, kind="add_branch", is_repeat=is_rep_u, is_cont=False, op_fam="nbr_any")

                for m in masks:
                    if m.op == "node_feat":
                        continue
                    m_exp = Expr("or", (h, Expr("mul", (nbr_a, m))))
                    tmpl = Expr("or", (Expr("slot", (), 0), Expr("mul", (Expr("nbr_any", (Expr("slot", (), 0),)), Expr("slot", (), 1)))))
                    is_rep = (prev_template is not None and prev_template == tmpl)
                    _emit_field_with_shells(m_exp, kind="add_branch", is_repeat=is_rep, is_cont=False, op_fam="nbr_any")

            # A2. Atomic 1-hop continuous propagations: `nbr_mean`, `nbr_sum`, `nbr_max`, `damp_mix`
            hm = Expr("nbr_mean", (h,))
            _emit_field_with_shells(hm, kind="add_branch", is_cont=True, op_fam="nbr_mean")

            hs = Expr("nbr_sum", (h,))
            _add_field_readouts(hs, kind="add_branch", is_cont=True, op_fam="nbr_sum", readout_ops=("sum", "mean", "max"))
            if train_batch.node_feats is not None:
                _add_field_readouts(
                    Expr("mul", (hs, Expr("node_feat", (), 0))), kind="add_branch",
                    is_cont=True, op_fam="nbr_sum", readout_ops=("sum", "mean"),
                )
            # Whole-graph heterogeneous edges & degree invariants when h is Ones or EqState
            if h.op in ("ones", "eq_state", "eq_seed"):
                _add_field_readouts(
                    Expr("mul", (Expr("nbr_sum", (h,)), Expr("not", (h,)))),
                    kind="add_branch", is_cont=True, op_fam="global", readout_ops=("sum", "mean"),
                )

            # Damped continuous 1-hop mixing with leashed parameter `gamma`!
            if train_batch.has_seed:
                dm = Expr("damp_mix", (Expr("seed"), Expr("nbr_mean", (h,))), "gamma")
                dm_tmpl = Expr("damp_mix", (Expr("slot", (), 1), Expr("nbr_mean", (Expr("slot", (), 0),))), "gamma")
                is_rep_dm = (prev_template is not None and prev_template == dm_tmpl)
                _emit_field_with_shells(dm, kind="add_branch", is_repeat=is_rep_dm, is_cont=True, op_fam="nbr_mean")

        # ------------------------------------------------------------------
        # B. Transferred Reusable Subgraph Macros & Certified FixPoints (Level 3!)
        # ------------------------------------------------------------------
        if lib.macros and self.mode not in ("greedy_atomic", "bfs_grammar"):
            for mid, mdef in lib.macros.items():
                is_cont_m = ("nbr_mean" in mdef.body.pretty() or "nbr_sum" in mdef.body.pretty() or "damp_mix" in mdef.body.pretty())
                op_fam_m = "nbr_mean" if is_cont_m else "nbr_any"
                # Choose context arguments matching slot count
                ctx_pool: List[Tuple[Expr, ...]] = []
                if mdef.n_slots == 1:
                    ctx_pool = [()]
                elif mdef.n_slots == 2:
                    if mdef.uses_param is not None and train_batch.has_seed:
                        ctx_pool = [(Expr("seed"),)]
                    else:
                        ctx_pool = [(m,) for m in masks if m.op != "node_feat"]
                for h in active_fields:
                    for ctx in ctx_pool:
                        # 1-step macro instantiation
                        mc = Expr("macro_call", (h,) + ctx, mid)
                        _emit_field_with_shells(
                            mc, kind="macro_branch", macro_id=mid,
                            is_repeat=True, is_cont=is_cont_m, op_fam=op_fam_m,
                        )
                        # Certified FixPoint instantiation (only on base seeds/fields!)
                        if self.enable_recursion and mdef.is_fixpoint_admissible and expr_hop_depth(h, lib) == 0:
                            fp = Expr("fixpoint", (h,) + ctx, mid)
                            _emit_field_with_shells(
                                fp, kind="fixpoint_branch", macro_id=mid,
                                is_repeat=True, is_cont=is_cont_m, op_fam=op_fam_m,
                            )

        # ------------------------------------------------------------------
        # C. Reversible Context Split (Kantorovich-Novozhilov regime separation!)
        #    Allowed even from base graph when contexts have different mean/mechanisms!
        # ------------------------------------------------------------------
        has_both_ctx = bool(np.any(train_batch.context == 0) and np.any(train_batch.context == 1))
        if has_both_ctx and not current.context_split:
            cands.append(CandidateEdit(
                kind="context_split",
                new_branches=current.branches,
                new_node_field=None,
                preview_expr=current.branches[0] if current.branches else Expr("ones"),
                swap_index=-1,
                context_split=True,
                op_family="global",
            ))

        return cands

    def _try_self_abstraction(
        self,
        model: ComputationalGraph,
        train_batch: GraphBatch,
        y_train: np.ndarray,
        val_confirm_batch: GraphBatch,
        y_val_confirm: np.ndarray,
        lib: MacroLibrary,
        trace: List[str],
    ) -> Tuple[ComputationalGraph, List[ComputationalGraph], List[MacroDef]]:
        """Inspect accepted DAG for repeated isomorphic subgraphs, compress into
        MacroDef, certify Tarski/Banach FixPoint admissibility, and preserve ties!"""
        discovered_here: List[MacroDef] = []
        competing: List[ComputationalGraph] = [model]

        if not self.enable_compression or not model.branches:
            return model, competing, discovered_here

        # Check each branch for repeated isomorphic endomorphisms F(F(...(h0)...))
        compressed_branches = list(model.branches)
        fixpoint_variants: List[Tuple[ComputationalGraph, str]] = []

        for bi, br in enumerate(model.branches):
            if expr_uses_recursion(br):
                continue
            reps = detect_repeated_endomorphisms(br, lib)
            if not reps:
                continue
            outer_chain, body, base_init, ctx_args, k_rep = reps[0]
            # Check if body uses internal parameter
            p_names = expr_param_names(body)
            uses_p = p_names[0] if p_names else None
            # Register discovered macro
            n_slots = 1 + len(ctx_args)
            new_id = f"M{len(lib.macros) + 1}"
            mdef = MacroDef(
                macro_id=new_id,
                body=body,
                n_slots=n_slots,
                is_endomorphism=True,
                is_fixpoint_admissible=False,
                convergence_mode="none",
                uses_param=uses_p,
                usage_count=1,
                origin="repetition",
            )
            # Certify Tarski / Banach fixed-point admissibility!
            admissible, conv_mode, metric_val = certify_fixpoint_admissibility(
                mdef, base_init, ctx_args, train_batch, lib=lib, params=model.internal_params,
            )
            mdef.is_fixpoint_admissible = admissible
            mdef.convergence_mode = conv_mode
            mid = lib.add(mdef)
            mdef_reg = lib.macros[mid]
            discovered_here.append(mdef_reg)

            # Compress the bounded k-step chain into nested MacroCall(mid, ...)
            cur_comp = base_init
            for _ in range(k_rep):
                cur_comp = Expr("macro_call", (cur_comp,) + ctx_args, mid)
            compressed_br = replace_subexpr(expand_macros(br, lib), outer_chain, cur_comp)
            compressed_branches[bi] = compressed_br
            trace.append(
                f"SELF-ABSTRACT: Detected {k_rep}x repeated subgraph -> {mid} = {body.pretty()} "
                f"[fixpoint_admissible={admissible}, mode={conv_mode}]"
            )

            # Spawn competing recursive hypothesis FixPoint(mid, ...) if certified!
            if self.enable_recursion and admissible:
                fp_node = Expr("fixpoint", (base_init,) + ctx_args, mid)
                fp_br = replace_subexpr(expand_macros(br, lib), outer_chain, fp_node)
                fp_branches = list(compressed_branches)
                fp_branches[bi] = fp_br
                fp_model = fit_leashed_graph(
                    fp_branches, train_batch, y_train,
                    lib=lib, context_split=model.context_split,
                    l2_readout=model.l2_readout, l2_internal=model.l2_internal,
                )
                fp_model.name = f"recursive_{mid}"
                fixpoint_variants.append((fp_model, mid))

        # Rebuild compressed bounded model (numerically identical to `model`, shorter MDL!)
        bounded_model = fit_leashed_graph(
            compressed_branches, train_batch, y_train,
            lib=lib, context_split=model.context_split,
            l2_readout=model.l2_readout, l2_internal=model.l2_internal,
        )
        bounded_model.name = f"bounded_d{bounded_model.max_hop_depth()}"

        # Compare bounded vs recursive hypotheses strictly on untouched `val_confirm`!
        pred_b = bounded_model.predict(val_confirm_batch)
        mse_b = float(np.mean((y_val_confirm - pred_b) ** 2))
        competing = [bounded_model]
        chosen = bounded_model

        for fp_model, mid in fixpoint_variants:
            pred_fp = fp_model.predict(val_confirm_batch)
            mse_fp = float(np.mean((y_val_confirm - pred_fp) ** 2))
            gain_fp_vs_b = _nll_gain_bits(y_val_confirm, pred_b, pred_fp)
            trace.append(
                f"RIVAL CHECK ({mid}): bounded_val_rmse={math.sqrt(mse_b):.5f} vs "
                f"recursive_val_rmse={math.sqrt(mse_fp):.5f} (delta_bits={gain_fp_vs_b:+.2f})"
            )
            tie_tol_bits = 3.0
            if gain_fp_vs_b > tie_tol_bits:
                # Recursive strictly beats bounded on validation!
                chosen = fp_model
                competing = [fp_model]
                trace.append(f"  -> Recursive {mid} strictly beats bounded on val_confirm.")
            elif gain_fp_vs_b < -tie_tol_bits:
                # Bounded strictly beats recursive -> recursion FALSIFIED!
                trace.append(f"  -> Recursive {mid} FALSIFIED on val_confirm; keeping bounded.")
            else:
                # INDISTINGUISHABLE TIE! Preserve BOTH competing explanations!
                competing.append(fp_model)
                trace.append(f"  -> AMBIGUITY PRESERVED: bounded and recursive {mid} tie on val_confirm!")

        return chosen, competing, discovered_here

    def fit(
        self,
        task_id: str,
        train_batch: GraphBatch,
        y_train: np.ndarray,
        val_batch: GraphBatch,
        y_val: np.ndarray,
        *,
        oracle_fn: Optional[Callable[[GraphInstance], float]] = None,
        query_spec: Optional[QueryDomainSpec] = None,
        query_budget: int = 0,
        query_strategy: str = "active",
        include_spurious_scale_rival: bool = False,
        record_full_step_logs: bool = False,
    ) -> DiscoveryResult:
        t0 = time.perf_counter()
        rng = np.random.default_rng(self.seed)
        y_tr = np.asarray(y_train, dtype=np.float64).ravel()
        y_va = np.asarray(y_val, dtype=np.float64).ravel()

        # Strict internal split of validation into `val_screen` (screening/Pioneer) and `val_confirm` (Kraft gate!)
        n_va = len(y_va)
        perm_va = rng.permutation(n_va)
        mid_va = max(1, n_va // 2)
        sc_idx = perm_va[:mid_va]
        cf_idx = perm_va[mid_va:] if mid_va < n_va else perm_va[:mid_va]
        val_screen_b = val_batch.subset(sc_idx)
        y_sc = y_va[sc_idx]
        val_confirm_b = val_batch.subset(cf_idx)
        y_cf = y_va[cf_idx]

        lib = self.init_library.clone()
        mixer = RedPlentyTransferMixer(self.policy) if (self.policy is not None and self.mode in ("level3_full", "level3_permuted")) else None
        pioneer_mod = GraphNeuralPioneer(seed=self.seed) if self.use_pioneer else None

        # Start from constant predictor (0 branches)
        current = fit_leashed_graph((), train_batch, y_tr, lib=lib)
        current.name = "const_base"
        seeds, _ = _atomic_leaves(train_batch)
        active_fields: List[Expr] = list(seeds)
        prev_template: Optional[Expr] = None

        trace: List[str] = [f"INIT {task_id} [{self.mode}]: base val_confirm_rmse={math.sqrt(float(np.mean((y_cf - current.predict(val_confirm_b))**2))):.5f}"]
        pioneer_logs: List[Dict[str, Any]] = []
        step_logs: List[EditStepLog] = []
        discovered_macros: List[MacroDef] = []
        competing_models: List[ComputationalGraph] = [current]
        n_evals = 0
        rounds_done = 0

        for r_idx in range(1, self.max_rounds + 1):
            rounds_done = r_idx
            pred_tr = current.predict(train_batch)
            pred_sc = current.predict(val_screen_b)
            pred_cf = current.predict(val_confirm_b)
            r_tr = y_tr - pred_tr
            r_sc = y_sc - pred_sc

            tr_rmse = math.sqrt(float(np.mean(r_tr ** 2)))
            cf_rmse = math.sqrt(float(np.mean((y_cf - pred_cf) ** 2)))
            if tr_rmse < 1e-6 and cf_rmse < 1e-6:
                trace.append(f"Round {r_idx}: Exact fit reached (rmse={cf_rmse:.2e}), stopping expansion.")
                break

            # Optional Neural Pioneer residual diagnosis (strictly on train + val_screen!)
            p_rep: Optional[PioneerReport] = None
            if pioneer_mod is not None and (r_idx == 1 or r_idx == 3):
                p_rep = pioneer_mod.diagnose(
                    train_batch, r_tr, val_screen_b, r_sc,
                    current_depth=current.max_hop_depth(),
                )
                pioneer_logs.append({
                    "round": r_idx,
                    "val_r2": p_rep.critic_val_r2,
                    "aborted": p_rep.aborted_low_signal,
                    "op_affinity": p_rep.op_affinity,
                    "needs_deeper": p_rep.needs_deeper_hops,
                })

            cands = self._generate_candidates(current, active_fields, train_batch, lib, prev_template)
            if not cands:
                break

            X_desc = _compute_descriptors(cands, current, train_batch, r_tr, lib, p_rep, current.max_hop_depth())

            # Score & order candidates according to arm mode
            if self.mode == "bfs_grammar":
                # Pure breadth-first size order (no residual alignment, no learned policy!)
                sizes = np.array([expr_compressed_bits(c.preview_expr, lib) for c in cands], dtype=np.float64)
                tie = rng.permutation(len(cands))
                order = tie[np.argsort(sizes[tie], kind="stable")]
            elif mixer is not None:
                scores = mixer.score_candidates(X_desc)
                tie = rng.permutation(len(cands))
                order = tie[np.argsort(-scores[tie], kind="stable")]
            else:
                # Pure analytical residual alignment (corr_sq + efficiency)
                idx_csq = DESCRIPTOR_NAMES.index("corr_sq")
                idx_eff = DESCRIPTOR_NAMES.index("corr_sq_over_bits")
                scores = X_desc[:, idx_csq] + 0.15 * X_desc[:, idx_eff]
                tie = rng.permutation(len(cands))
                order = tie[np.argsort(-scores[tie], kind="stable")]

            # Budgeted refits on top candidates (or wider sweep when logging source curriculum!)
            k_try = min(len(cands), 28 if record_full_step_logs else self.eval_budget_per_round)
            tried_idx = order[:k_try]

            # Evaluate tried candidates: fit strictly on `train`, screen on `val_screen`!
            best_sc_gain = -1e18
            best_cand_model: Optional[ComputationalGraph] = None
            best_cand_edit: Optional[CandidateEdit] = None
            tried_gains = np.zeros(len(tried_idx), dtype=np.float64)

            for pos, ci in enumerate(tried_idx):
                ce = cands[int(ci)]
                m_cand = fit_leashed_graph(
                    ce.new_branches, train_batch, y_tr,
                    lib=lib, context_split=ce.context_split,
                )
                n_evals += 1
                g_sc = _nll_gain_bits(y_sc, pred_sc, m_cand.predict(val_screen_b))
                tried_gains[pos] = g_sc
                # Penalize MDL slightly when screening
                d_bits = max(0.0, m_cand.compressed_bits() - current.compressed_bits())
                adj_sc = g_sc - self.mdl_weight * d_bits
                if adj_sc > best_sc_gain:
                    best_sc_gain = adj_sc
                    best_cand_model = m_cand
                    best_cand_edit = ce

            if record_full_step_logs and len(tried_idx) >= 4:
                step_logs.append(EditStepLog(
                    task_id=task_id,
                    round_idx=r_idx,
                    X=X_desc[tried_idx].copy(),
                    val_gains=tried_gains.copy(),
                ))

            # Update Red Plenty Kantorovich online prior mixer from observed target outcomes!
            if mixer is not None:
                mixer.update(X_desc[tried_idx], tried_gains)

            if best_cand_model is None or best_cand_edit is None:
                break

            # Role 3 (Kraft-MDL Surveyor): Confirm strictly on UNTOUCHED `val_confirm`!
            g_cf = _nll_gain_bits(y_cf, pred_cf, best_cand_model.predict(val_confirm_b))
            kraft_tax = math.log2(2.0 * max(len(tried_idx), 1) / self.kraft_alpha)
            d_bits_cf = max(0.0, best_cand_model.compressed_bits() - current.compressed_bits())
            req_bits = kraft_tax + self.mdl_weight * d_bits_cf

            if g_cf <= req_bits:
                trace.append(
                    f"Round {r_idx}: REJECTED best edit {best_cand_edit.preview_expr.pretty()} "
                    f"(val_confirm gain={g_cf:+.2f} <= kraft_req={req_bits:.2f} bits)"
                )
                break

            # Accept edit!
            current = best_cand_model
            nf_primary = _extract_primary_node_field(best_cand_edit.preview_expr)
            if nf_primary is not None and nf_primary not in active_fields:
                active_fields.append(nf_primary)
            elif best_cand_edit.new_node_field is not None and not best_cand_edit.is_boundary_shell and best_cand_edit.new_node_field not in active_fields:
                active_fields.append(best_cand_edit.new_node_field)
            # Keep active_fields compact (base seeds + 4 most recent useful fields)
            if len(active_fields) > len(seeds) + 4:
                active_fields = list(seeds) + active_fields[-4:]
            # Track structural template for repeat detection
            if nf_primary is not None and nf_primary.op == "or":
                prev_template = Expr("or", (Expr("slot", (), 0), Expr("mul", (Expr("nbr_any", (Expr("slot", (), 0),)), Expr("slot", (), 1)))))
            elif nf_primary is not None and nf_primary.op == "damp_mix":
                prev_template = Expr("damp_mix", (Expr("slot", (), 1), Expr("nbr_mean", (Expr("slot", (), 0),))), "gamma")

            trace.append(
                f"Round {r_idx}: ACCEPTED {best_cand_edit.kind} -> {current.describe()} "
                f"(val_confirm gain={g_cf:+.2f} > {req_bits:.2f} bits, evals={n_evals})"
            )

            # Reversible Pruning: remove any earlier redundant branch if dropping it doesn't hurt val_confirm
            if len(current.branches) > 1:
                cur_pred_cf = current.predict(val_confirm_b)
                for drop_i in range(len(current.branches) - 1, -1, -1):
                    reduced_br = tuple(b for j, b in enumerate(current.branches) if j != drop_i)
                    m_red = fit_leashed_graph(reduced_br, train_batch, y_tr, lib=lib, context_split=current.context_split)
                    loss_diff = _nll_gain_bits(y_cf, m_red.predict(val_confirm_b), cur_pred_cf)
                    if loss_diff < 2.0:  # branch is redundant -> prune reversibly!
                        trace.append(f"  REVERSIBLE PRUNE: dropped redundant branch {current.branches[drop_i].pretty()} (loss_diff={loss_diff:.2f} bits)")
                        current = m_red
                        cur_pred_cf = current.predict(val_confirm_b)

        # ------------------------------------------------------------------
        # Autonomous Subgraph Compression & Competing Recursion Synthesis
        # ------------------------------------------------------------------
        current, competing_models, disc_m = self._try_self_abstraction(
            current, train_batch, y_tr, val_confirm_b, y_cf, lib, trace,
        )
        discovered_macros.extend(disc_m)

        # Also check if a recursive model was selected directly via Level-3 macro library:
        # If so, synthesize its bounded depth-2 rival to verify whether recursion is ACTUALLY needed
        # (protects against over-applying recursion when bounded depth ties on short training graphs!)
        if self.enable_recursion and current.uses_recursion() and len(competing_models) == 1:
            for bi, br in enumerate(current.branches):
                if expr_uses_recursion(br):
                    # Find fixpoint node and unroll 2 steps as bounded rival
                    def _unroll_fp(e: Expr, k: int) -> Expr:
                        if e.op == "fixpoint" and str(e.val) in lib.macros:
                            mid = str(e.val)
                            cur_u = e.args[0]
                            ctx_u = e.args[1:]
                            for _ in range(k):
                                cur_u = Expr("macro_call", (cur_u,) + ctx_u, mid)
                            return cur_u
                        if not e.args:
                            return e
                        return Expr(e.op, tuple(_unroll_fp(a, k) for a in e.args), e.val)

                    unrolled_br = list(current.branches)
                    unrolled_br[bi] = _unroll_fp(br, 2)
                    b_rival = fit_leashed_graph(unrolled_br, train_batch, y_tr, lib=lib, context_split=current.context_split)
                    b_rival.name = "bounded_d2_rival"
                    pred_cur = current.predict(val_confirm_b)
                    pred_riv = b_rival.predict(val_confirm_b)
                    diff_bits = _nll_gain_bits(y_cf, pred_riv, pred_cur)
                    if abs(diff_bits) <= 3.0:
                        current.name = current.name or "recursive_selected"
                        competing_models = [b_rival, current]
                        trace.append(
                            f"AMBIGUITY CHECK: Level-3 recursive hypothesis ties with bounded_d2 on val_confirm "
                            f"(delta={diff_bits:+.2f} bits) -> preserving both!"
                        )
                    elif diff_bits < -3.0:
                        trace.append(
                            f"REVERSIBLE SPLIT: bounded_d2 beats Level-3 recursive on val_confirm ({-diff_bits:+.2f} bits)!"
                        )
                        current = b_rival
                        competing_models = [b_rival]
                    break

        # Optional check for spurious degree-scaling identifiability rival (as in Go center-only probe)
        if include_spurious_scale_rival and train_batch.has_seed and competing_models:
            deg_seed_expr = Expr("at_seed", (Expr("nbr_sum", (Expr("ones"),)),))
            deg_vals = evaluate_expr(deg_seed_expr, train_batch, lib=lib)
            if float(np.std(deg_vals)) < 1e-9 and float(np.mean(deg_vals)) > 0.0:
                extra_rivals: List[ComputationalGraph] = []
                for hm in competing_models:
                    if len(hm.branches) == 1:
                        scaled_br = (Expr("s_mul", (hm.branches[0], deg_seed_expr)),)
                        sm = fit_leashed_graph(scaled_br, train_batch, y_tr, lib=lib, context_split=hm.context_split)
                        sm.name = f"{hm.name}_deg_scaled"
                        # Confirm exact tie on val_confirm
                        if abs(_nll_gain_bits(y_cf, hm.predict(val_confirm_b), sm.predict(val_confirm_b))) <= 1.0:
                            extra_rivals.append(sm)
                if extra_rivals:
                    competing_models.extend(extra_rivals)
                    trace.append(
                        f"IDENTIFIABILITY AUDIT: Constant seed degree ({float(np.mean(deg_vals)):.1f}) "
                        f"creates {len(extra_rivals)} spurious degree-scaled exact rival(s)."
                    )

        ambiguous_before = len(competing_models) > 1
        disambig: Optional[DisambiguationResult] = None

        if ambiguous_before and oracle_fn is not None and query_spec is not None and query_budget > 0:
            # Compute validation log-likelihood weights for competing models
            sigma_est = max(math.sqrt(float(np.mean((y_cf - current.predict(val_confirm_b)) ** 2))), query_spec.noise_std, 1e-4)
            init_lw = np.array([-_gaussian_nll_bits(y_cf, m.predict(val_confirm_b), sigma_est) * math.log(2.0) for m in competing_models])
            disambig = run_active_disambiguation(
                competing_models,
                oracle_fn,
                query_spec,
                query_budget=query_budget,
                strategy=query_strategy,
                base_instances=train_batch.instances,
                init_log_weights=init_lw,
                seed=self.seed + 777,
            )
            current = competing_models[disambig.selected_index]
            trace.append(
                f"ACTIVE QUERY ({query_strategy}, Q={disambig.queries_used}): "
                f"resolved={disambig.resolved}, survivors={len(disambig.surviving_indices)}/{len(competing_models)}, "
                f"selected={current.name} ({current.describe()})"
            )

        tr_rmse_final = math.sqrt(float(np.mean((y_tr - current.predict(train_batch)) ** 2)))
        cf_rmse_final = math.sqrt(float(np.mean((y_cf - current.predict(val_confirm_b)) ** 2)))

        return DiscoveryResult(
            task_id=task_id,
            mode=self.mode,
            model=current,
            competing_models=competing_models,
            ambiguous_before_query=ambiguous_before,
            disambiguation=disambig,
            discovered_macros=discovered_macros,
            step_logs=step_logs,
            n_candidates_evaluated=n_evals,
            n_rounds=rounds_done,
            train_rmse=round(tr_rmse_final, 6),
            val_confirm_rmse=round(cf_rmse_final, 6),
            atomic_bits=round(current.atomic_bits(), 2),
            compressed_bits=round(current.compressed_bits(), 2),
            used_recursion=current.uses_recursion(),
            red_plenty_alpha_final=round(mixer.alpha, 4) if mixer is not None else 0.0,
            red_plenty_prior_rejected=bool(mixer.prior_rejected) if mixer is not None else False,
            pioneer_reports=pioneer_logs,
            trace=trace,
            wall_seconds=round(time.perf_counter() - t0, 3),
        )


def consolidate_macro_library(
    results: Sequence[DiscoveryResult],
) -> MacroLibrary:
    """Self-abstract a unified MacroLibrary across solved source problems via
    deduplication, empirical reuse counting, and Plotkin anti-unification."""
    lib = MacroLibrary()
    for res in results:
        for m in res.discovered_macros:
            lib.add(MacroDef.from_dict(m.to_dict()))

    # Count actual macro reuse across all solved source models (for exact Shannon prior -log2 p(m))
    def _count_uses(e: Expr) -> None:
        if e.op in ("macro_call", "fixpoint") and str(e.val) in lib.macros:
            lib.macros[str(e.val)].usage_count += 1
        for a in e.args:
            _count_uses(a)

    for res in results:
        for br in res.model.branches:
            _count_uses(br)

    # Also anti-unify pairs of discovered macros that differ only in a constant leaf
    # to form even more general reusable abstractions
    m_list = list(lib.macros.values())
    for i in range(len(m_list)):
        for j in range(i + 1, len(m_list)):
            gen, pairs = anti_unify(m_list[i].body, m_list[j].body)
            if expr_hop_depth(gen) >= 1 and len(pairs) <= 2 and gen != m_list[i].body and gen != m_list[j].body:
                au_id = f"M_au_{len(lib.macros) + 1}"
                admissible = m_list[i].is_fixpoint_admissible and m_list[j].is_fixpoint_admissible
                mode = m_list[i].convergence_mode if admissible else "none"
                lib.add(MacroDef(
                    macro_id=au_id,
                    body=gen,
                    n_slots=max(m_list[i].n_slots, m_list[j].n_slots, len(pairs)),
                    is_endomorphism=True,
                    is_fixpoint_admissible=admissible,
                    convergence_mode=mode,
                    usage_count=m_list[i].usage_count + m_list[j].usage_count,
                    origin="anti_unification",
                ))
    return lib
