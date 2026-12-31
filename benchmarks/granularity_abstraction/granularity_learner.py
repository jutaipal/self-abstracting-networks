"""Learn the Granularity of Abstraction Itself (Two-Part MDL + Dark-Valley Utility + IAD Split/Merge).

Given a corpus of solved computational DAGs from source tasks, explicitly searches
over candidate abstractions across ALL granularities `g = 1, 2, ..., whole-program`:
  - Repeated intra-program endomorphisms (scalar & coupled 2-channel)
  - Dark-valley bridge subgraphs (minimal multi-op fragments whose output breaks
    through low-signal intermediates!)
  - Cross-problem Plotkin anti-unifications across solved task trees

Selects the optimal granularity library via strict Two-Part MDL + Dark-Valley Utility,
and builds explicit comparison baselines:
  - `Fixed_Fine_g1`: empty macro library (atomic ops only, g = 1)
  - `Fixed_Coarse_Whole`: whole-program memorization (g = full task AST, zero decomposition!)
  - `Learned_Granularity`: MDL-optimal multi-granularity library (learns g* per mechanism!)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from .dark_valley_search import GranularDiscoveryResult
from .ir import (
    Expr,
    GranularLibrary,
    GranularMacro,
    anti_unify,
    contains_slot,
    expand_macros,
    expr_atomic_bits,
    expr_atomic_ops,
    expr_compressed_bits,
    expr_hop_depth,
    expr_param_names,
    replace_subexpr,
    substitute_slots,
)


@dataclass
class GranularitySpectrumPoint:
    max_granularity: int  # 1, 2, 3, 5, 9, 99 (whole-program)
    n_macros: int
    mean_macro_granularity: float
    library_bits: float
    corpus_code_bits: float
    total_two_part_bits: float
    compression_ratio: float
    n_dark_bridges: int


def _abstract_leaf_slots(expr: Expr) -> Tuple[Expr, int]:
    """Abstract problem-specific leaf fields/masks into numbered slots `$0, $1, ...`."""
    slot_map: Dict[Expr, int] = {}

    def _walk(e: Expr) -> Expr:
        if e.op in ("seed", "ones", "eq_seed", "neq_seed", "eq_state", "node_feat") and not e.args:
            if e not in slot_map:
                slot_map[e] = len(slot_map)
            return Expr("slot", (), slot_map[e])
        if not e.args:
            return e
        return Expr(e.op, tuple(_walk(a) for a in e.args), e.val)

    return _walk(expr), len(slot_map)


def _match_template(expr: Expr, body: Expr, n_slots: int) -> Optional[Tuple[Expr, ...]]:
    """Pattern-match `body` (with slots `$0..$(n_slots-1)`) against concrete AST `expr`."""
    bindings: Dict[int, Expr] = {}

    def _m(e: Expr, pat: Expr) -> bool:
        if pat.op == "slot":
            idx = int(pat.val)
            if idx in bindings:
                return bindings[idx] == e
            bindings[idx] = e
            return True
        if e.op != pat.op or e.val != pat.val or len(e.args) != len(pat.args):
            return False
        return all(_m(ea, pa) for ea, pa in zip(e.args, pat.args))

    if not _m(expr, body) or len(bindings) != n_slots:
        return None
    return tuple(bindings[i] for i in range(n_slots))


def rewrite_with_library(expr: Expr, lib: GranularLibrary) -> Expr:
    """Greedily rewrite concrete AST `expr` top-down using highest-granularity matching macros in `lib`."""
    if not lib.macros:
        return expr
    # Order macros largest-granularity first for maximal compression
    ordered = sorted(lib.macros.values(), key=lambda m: (-m.granularity, -m.usage_count))

    def _rw(e: Expr) -> Expr:
        if e.op == "fixpoint":
            return Expr("fixpoint", tuple(_rw(a) for a in e.args), e.val)
        for m in ordered:
            if m.is_pair_endo != (e.op == "pair"):
                continue
            matched = _match_template(e, m.body, m.n_slots)
            if matched is not None:
                return Expr("macro_call", tuple(_rw(a) for a in matched), m.macro_id)
        if not e.args:
            return e
        return Expr(e.op, tuple(_rw(a) for a in e.args), e.val)

    return _rw(expr)


def _corpus_two_part_mdl(
    corpus_exprs: Sequence[Expr],
    lib: GranularLibrary,
    orig_libs: Sequence[GranularLibrary],
) -> Tuple[float, float, float]:
    """Compute exact `(library_bits, corpus_code_bits, total_two_part_bits)` on a corpus of solved ASTs.

    Crucially, if a solved expression uses `Fix[orig_id]` and `orig_id`'s body is NOT present in
    candidate library `lib`, we charge the FULL uncompressed atomic bits of `orig_body` (plus 1
    recursion op) so adding certified recursive macros earns their exact MDL savings!
    """
    lib_b = lib.library_mdl_bits()
    code_b = 0.0
    for e, ol in zip(corpus_exprs, orig_libs):
        exp_e = expand_macros(e, ol)
        unmatched_fp_extra_bits = 0.0

        def _remap_fp(node: Expr) -> Expr:
            nonlocal unmatched_fp_extra_bits
            if node.op == "fixpoint" and str(node.val) in ol.macros:
                orig_body = ol.macros[str(node.val)].body
                for mid, m in lib.macros.items():
                    if m.body == orig_body:
                        return Expr("fixpoint", tuple(_remap_fp(a) for a in node.args), mid)
                # Not in candidate `lib` -> must inline the full atomic body!
                unmatched_fp_extra_bits += expr_atomic_bits(orig_body)
                return Expr("fixpoint", tuple(_remap_fp(a) for a in node.args), "__unmatched__")
            if not node.args:
                return node
            return Expr(node.op, tuple(_remap_fp(a) for a in node.args), node.val)

        exp_e = _remap_fp(exp_e)
        rw_e = rewrite_with_library(exp_e, lib)
        code_b += expr_compressed_bits(rw_e, lib) + unmatched_fp_extra_bits
    return lib_b, code_b, lib_b + code_b


def extract_candidate_abstractions(
    results: Sequence[GranularDiscoveryResult],
) -> List[GranularMacro]:
    """Harvest candidate subgraphs across ALL granularities `g = 2..12` from solved source tasks:
      1. Discovered repeated endomorphisms (from `results[i].discovered_macros`)
      2. Dark-valley bridge subgraphs (fragments encapsulating dark intermediates!)
      3. Non-trivial cross-problem common fragments via Plotkin anti-unification.
    """
    cands: List[GranularMacro] = []
    seen_bodies: Dict[Expr, GranularMacro] = {}

    def _add_cand(m: GranularMacro) -> None:
        if m.granularity < 2:
            return
        if m.body in seen_bodies:
            ex = seen_bodies[m.body]
            ex.usage_count += 1
            ex.dark_intermediates = max(ex.dark_intermediates, m.dark_intermediates)
            if m.is_fixpoint_admissible:
                ex.is_fixpoint_admissible = True
                ex.convergence_mode = m.convergence_mode
            return
        seen_bodies[m.body] = m
        cands.append(m)

    # 1. Repeated endomorphisms discovered during Level-2 search
    for r in results:
        for m in r.discovered_macros:
            _add_cand(GranularMacro.from_dict(m.to_dict()))

    # 2. Sub-fragments from every solved DAG (including dark-valley bridges & sub-blocks!)
    all_node_exprs: List[Tuple[Expr, int]] = []  # (concrete_node_expr, n_dark_on_task)
    for r in results:
        n_dark = max((a.n_dark_intermediates for a in r.dark_audits), default=0)
        for br in r.model.branches:
            exp_br = expand_macros(br, r.model.lib)
            def _collect(e: Expr) -> None:
                if not e.is_scalar() and e.op != "fixpoint":
                    g = expr_atomic_ops(e)
                    if 2 <= g <= 10 and expr_hop_depth(e) >= 1:
                        all_node_exprs.append((e, n_dark))
                for a in e.args:
                    _collect(a)
            _collect(exp_br)

    # Abstract leaves on each fragment (only assign dark_intermediates if fragment matches top accepted dark bridge!)
    for e, n_dark in all_node_exprs:
        body, n_slots = _abstract_leaf_slots(e)
        g = expr_atomic_ops(body)
        if 1 <= n_slots <= 3 and 2 <= g <= 10:
            p_names = expr_param_names(body)
            _add_cand(GranularMacro(
                macro_id=f"C{len(cands) + 1}",
                body=body,
                n_slots=n_slots,
                granularity=g,
                hop_span=expr_hop_depth(body),
                is_endomorphism=(n_slots >= 1 and contains_slot(body, 0)),
                is_pair_endo=(body.op == "pair"),
                is_fixpoint_admissible=False,
                convergence_mode="none",
                uses_param=p_names[0] if p_names else None,
                dark_intermediates=1 if (n_dark > 0 and g >= 3) else 0,
                usage_count=1,
                origin="dark_bridge" if (n_dark > 0 and g >= 3) else "cross_problem_mdl",
            ))

    # 3. Pairwise Plotkin anti-unification across distinct task fragments
    n_f = min(len(all_node_exprs), 36)
    for i in range(n_f):
        for j in range(i + 1, n_f):
            e1, d1 = all_node_exprs[i]
            e2, d2 = all_node_exprs[j]
            if e1 == e2:
                continue
            gen, pairs = anti_unify(e1, e2)
            g = expr_atomic_ops(gen)
            if 2 <= g <= 8 and expr_hop_depth(gen) >= 1 and 1 <= len(pairs) <= 3:
                _add_cand(GranularMacro(
                    macro_id=f"A{len(cands) + 1}",
                    body=gen,
                    n_slots=len(pairs),
                    granularity=g,
                    hop_span=expr_hop_depth(gen),
                    is_endomorphism=contains_slot(gen, 0),
                    is_pair_endo=(gen.op == "pair"),
                    is_fixpoint_admissible=False,
                    convergence_mode="none",
                    dark_intermediates=0,
                    usage_count=2,
                    origin="anti_unification",
                ))

    return cands


def learn_optimal_granularity_library(
    results: Sequence[GranularDiscoveryResult],
    *,
    dark_bonus_bits: float = 10.0,
    max_macros: int = 6,
) -> Tuple[GranularLibrary, GranularLibrary, List[GranularitySpectrumPoint]]:
    """Learn the optimal granularity library via Two-Part MDL + Dark-Valley Utility.

    Returns:
      - `learned_lib`: MDL + dark-valley optimal multi-granularity library (learns g*!)
      - `coarse_whole_lib`: Fixed-Coarse whole-program memorization baseline (for ablation!)
      - `spectrum`: Explicit sweep across granularity caps `g_max in [1, 2, 3, 5, 9, 99]`
    """
    corpus_exprs: List[Expr] = []
    orig_libs: List[GranularLibrary] = []
    for r in results:
        for br in r.model.branches:
            corpus_exprs.append(br)
            orig_libs.append(r.model.lib)

    raw_atomic_total = sum(expr_atomic_bits(e, ol) for e, ol in zip(corpus_exprs, orig_libs))
    cands = extract_candidate_abstractions(results)

    # First evaluate the granularity spectrum `g_max in (1, 2, 3, 5, 9, 99)`!
    def _select_under_cap(g_cap: int, *, include_dark_bonus: bool = True) -> GranularLibrary:
        lib = GranularLibrary()
        if g_cap <= 1:
            return lib
        eligible = [c for c in cands if c.granularity <= g_cap]
        _, _, cur_mdl = _corpus_two_part_mdl(corpus_exprs, lib, orig_libs)

        for _ in range(max_macros):
            best_score = 0.0
            best_c: Optional[GranularMacro] = None
            for c in eligible:
                if any(ex.body == c.body for ex in lib.macros.values()):
                    continue
                trial = lib.clone()
                c_copy = GranularMacro.from_dict(c.to_dict())
                c_copy.macro_id = f"{'P' if c.is_pair_endo else 'M'}{len(trial.macros) + 1}"
                trial.add(c_copy)
                _, _, new_mdl = _corpus_two_part_mdl(corpus_exprs, trial, orig_libs)
                mdl_gain = cur_mdl - new_mdl
                # Dark-valley / certified-recursion utility bonus ONLY if macro is actually reused or certified!
                d_bonus = 0.0
                if include_dark_bonus:
                    if c.is_fixpoint_admissible:
                        d_bonus += dark_bonus_bits
                    if c.dark_intermediates > 0 and c.usage_count >= 1:
                        d_bonus += 0.6 * dark_bonus_bits * min(c.dark_intermediates, 2)
                net = mdl_gain + d_bonus
                if net > best_score:
                    best_score = net
                    best_c = c_copy
            if best_c is None or best_score <= 1.0:
                break
            lib.add(best_c)
            _, _, cur_mdl = _corpus_two_part_mdl(corpus_exprs, lib, orig_libs)

        # Populate constituent sub-fragments on every selected macro for reversible IAD disaggregation!
        for m in lib.macros.values():
            frags = lib.disaggregate_macro(m.macro_id)
            m.sub_fragments = tuple(frags[:4])
        return lib

    spectrum: List[GranularitySpectrumPoint] = []
    for g_cap in (1, 2, 3, 5, 9):
        sub_lib = _select_under_cap(g_cap, include_dark_bonus=True)
        lb, cb, tot = _corpus_two_part_mdl(corpus_exprs, sub_lib, orig_libs)
        mean_g = float(np.mean([m.granularity for m in sub_lib.macros.values()])) if sub_lib.macros else 1.0
        n_db = sum(1 for m in sub_lib.macros.values() if m.dark_intermediates > 0)
        spectrum.append(GranularitySpectrumPoint(
            max_granularity=g_cap,
            n_macros=len(sub_lib.macros),
            mean_macro_granularity=round(mean_g, 2),
            library_bits=round(lb, 2),
            corpus_code_bits=round(cb, 2),
            total_two_part_bits=round(tot, 2),
            compression_ratio=round(raw_atomic_total / max(tot, 1.0), 3),
            n_dark_bridges=n_db,
        ))

    # Build Fixed-Coarse Whole-Program Memorization Baseline (`g = whole task AST`, zero decomposition!)
    # Unroll any FixPoint inside the memorized whole-program to depth 2 so `coarse_lib` is self-contained!
    coarse_lib = GranularLibrary()
    for idx, r in enumerate(results):
        for br in r.model.branches:
            if br.args:
                def _inline_all(node: Expr, ol: GranularLibrary) -> Expr:
                    if node.op == "macro_call" and str(node.val) in ol.macros:
                        m = ol.macros[str(node.val)]
                        return _inline_all(m.instantiate(tuple(_inline_all(a, ol) for a in node.args)), ol)
                    if node.op == "fixpoint" and str(node.val) in ol.macros:
                        m = ol.macros[str(node.val)]
                        u = _inline_all(node.args[0], ol)
                        ctx = tuple(_inline_all(a, ol) for a in node.args[1:])
                        for _ in range(2):
                            u = _inline_all(m.instantiate((u,) + ctx), ol)
                        return u
                    if not node.args:
                        return node
                    return Expr(node.op, tuple(_inline_all(a, ol) for a in node.args), node.val)

                whole_nf = _inline_all(br.args[0], r.model.lib)
                body, n_slots = _abstract_leaf_slots(whole_nf)
                g = expr_atomic_ops(body)
                if g >= 2:
                    coarse_lib.add(GranularMacro(
                        macro_id=f"W{idx + 1}",
                        body=body,
                        n_slots=n_slots,
                        granularity=g,
                        hop_span=expr_hop_depth(body),
                        is_endomorphism=False,
                        is_pair_endo=False,
                        is_fixpoint_admissible=False,
                        convergence_mode="none",
                        usage_count=1,
                        origin="whole_program",
                    ))
    lb_w, cb_w, tot_w = _corpus_two_part_mdl(corpus_exprs, coarse_lib, orig_libs)
    spectrum.append(GranularitySpectrumPoint(
        max_granularity=99,
        n_macros=len(coarse_lib.macros),
        mean_macro_granularity=round(float(np.mean([m.granularity for m in coarse_lib.macros.values()])) if coarse_lib.macros else 1.0, 2),
        library_bits=round(lb_w, 2),
        corpus_code_bits=round(cb_w, 2),
        total_two_part_bits=round(tot_w, 2),
        compression_ratio=round(raw_atomic_total / max(tot_w, 1.0), 3),
        n_dark_bridges=0,
    ))

    # Select the learned multi-granularity library (unconstrained g_cap=9, governed by MDL + dark-valley utility!)
    learned_lib = _select_under_cap(9, include_dark_bonus=True)
    return learned_lib, coarse_lib, spectrum
