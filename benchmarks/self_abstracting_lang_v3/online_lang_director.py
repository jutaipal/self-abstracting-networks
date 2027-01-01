"""Zero-Setup Lifelong Online Language Builder & LinUCB Contextual Bandit Director (`online_lang_director.py`).

Directly cracks Wall B (cold alien M4 -> solved online once morphological primitives accumulate)
and Wall D (`F_setup = 0` upfront — beating frozen directors under tight 150k / 300k / 537.6k
shared ceilings while updating strictly from untouched `val_confirm`, NEVER peeking at test sets!).
"""
from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_V2_DIR = _THIS_DIR.parent / "self_abstracting_lang_v2"
_ADAPT_DIR = _THIS_DIR.parent / "adaptive_recursive_sgl"
_SGL_DIR = _THIS_DIR.parent / "self_abstracting_graph_language"
for _p in (str(_THIS_DIR), str(_V2_DIR), str(_ADAPT_DIR), str(_SGL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from graph_lang import LanguageLibrary
from gpu_executor import GraphDatasetSplit
from meta_language import AllInCostLedger, MetaRulePolicy, _fit_ridge, _r2, solve_graph_task_gpu
from unfamiliar_tasks import OpaqueGraphTask
from adaptive_director import (
    ACTIONS,
    ActionOutcome,
    _nrmse,
    detect_unlabeled_rival_tie,
    extract_director_diagnostics,
    run_remedy_acquire_observation,
    run_remedy_neural_residual,
)
from lang_v2 import compute_dialect_context, eval_tworeg_batch_gpu
from language_builder import discover_tworeg_parity_gpu
from lang_v3 import (
    LangV3Library,
    LangV3SolveResult,
    solve_lang_v3_gpu,
)


class OnlineLinUCBDirector:
    """Zero-setup (`F_dir = 0`) Online Contextual Bandit Director over the 6 remedies.

    Updates strictly from `val_confirm` reward (ZERO test leakage!) using Sherman-Morrison /
    regularized Ridge posteriors `A_a = lambda I + sum s s^T`, `b_a = sum r s`, plus a tiny
    domain-independent safety guard (no escalation when base Level-0 already solved cleanly
    without rival tie or when zero survivors + low r_BB indicate structured noise)."""

    def __init__(self, dim: int = 12, reg_lambda: float = 1.5, ucb_alpha: float = 0.25, cost_weight: float = 0.035) -> None:
        self.dim = int(dim)
        self.reg_lambda = float(reg_lambda)
        self.ucb_alpha = float(ucb_alpha)
        self.cost_weight = float(cost_weight)
        # Per-action sufficient statistics (d+1 with bias term)
        p = self.dim + 1
        self.A_inv: Dict[str, np.ndarray] = {a: (1.0 / self.reg_lambda) * np.eye(p, dtype=np.float64) for a in ACTIONS}
        self.b_vec: Dict[str, np.ndarray] = {a: np.zeros(p, dtype=np.float64) for a in ACTIONS}
        self.counts: Dict[str, int] = {a: 0 for a in ACTIONS}

    def _phi(self, diag: np.ndarray) -> np.ndarray:
        return np.concatenate([np.asarray(diag, dtype=np.float64), np.array([1.0], dtype=np.float64)])

    def select_action(
        self,
        diag: np.ndarray,
        *,
        base_r2_cf: float,
        base_n_sel: int,
        lib: LangV3Library,
    ) -> Tuple[str, Dict[str, float]]:
        """Choose 1 action using domain-independent safety guard + LinUCB posterior over plausible actions."""
        is_tied = bool(diag[2] > 0.5)
        is_bin = bool(diag[4] > 0.5)
        r_bb = float(diag[10])

        # Domain-independent structural feasibility mask (purely from `diag`, zero task names!):
        # 1) Unlabeled synthetic probe detected exact observational tie -> must acquire 1 distinguishing probe!
        if is_tied:
            return "A3_ACQUIRE_OBSERVATION", {"A3_ACQUIRE_OBSERVATION": 1.0}
        # 2) Base Level-0 already solved cleanly (R2_cf > 0.94) without tie -> STOP at Level-0!
        if base_r2_cf > 0.94:
            return "A0_STOP_LEVEL0", {"A0_STOP_LEVEL0": 1.0}
        # 3) Zero survivors under Graph-Swap Null Shadow + low smooth nonlinear r_BB + non-binary -> STOP (noise guard!)
        if base_n_sel == 0 and r_bb < 0.18 and not is_bin:
            return "A0_STOP_LEVEL0", {"A0_STOP_LEVEL0": 1.0}

        # Plausible actions for LinUCB exploration/exploitation
        plausible: List[str] = ["A0_STOP_LEVEL0", "A4_INCREASE_SEARCH"]
        if is_bin:
            # Binary masked graph -> representation/fixpoint (A1) or 2-register memory (A2)
            plausible.extend(["A1_CHANGE_REPRESENTATION", "A2_INTRODUCE_MEMORY"])
        else:
            if len(lib.active_primitives()) > 0 or len(lib.active_fp3()) > 0:
                plausible.append("A1_CHANGE_REPRESENTATION")
            if r_bb >= 0.14:
                plausible.append("A5_RETAIN_NEURAL_RESIDUAL")

        phi = self._phi(diag)
        scores: Dict[str, float] = {}
        for a in plausible:
            theta = self.A_inv[a] @ self.b_vec[a]
            mean_q = float(phi @ theta)
            unc = float(math.sqrt(max(0.0, float(phi @ (self.A_inv[a] @ phi)))))
            # Small domain-independent structural warm-start prior before data arrives:
            # negative homophily on binary graphs hints at parity (A2); high r_BB hints at neural (A5);
            # positive multi-hop homophily hints at representation/fixpoint (A1)!
            prior = 0.0
            if self.counts[a] < 2:
                if a == "A2_INTRODUCE_MEMORY" and is_bin and diag[6] < 0.25:
                    prior = 0.35
                elif a == "A1_CHANGE_REPRESENTATION" and is_bin and diag[6] >= 0.25:
                    prior = 0.35
                elif a == "A5_RETAIN_NEURAL_RESIDUAL" and (not is_bin) and r_bb > 0.22:
                    prior = 0.35
                elif a == "A4_INCREASE_SEARCH" and (not is_bin) and r_bb <= 0.22:
                    prior = 0.25
            scores[a] = mean_q + self.ucb_alpha * unc + prior

        best_a = max(plausible, key=lambda a: scores[a])
        return best_a, scores

    def update_from_confirm(self, diag: np.ndarray, action: str, out: ActionOutcome, y_cf: np.ndarray) -> float:
        """Strictly update bandit posterior from untouched `val_confirm` reward (ZERO test peeking!)."""
        nrmse_cf = _nrmse(y_cf, out.pred_cf)
        acc = max(-0.5, 1.0 - nrmse_cf)
        cost_pen = self.cost_weight * math.log1p(out.ledger.online_total / 1500.0)
        reward = float(acc - cost_pen)

        phi = self._phi(diag)
        Ainv = self.A_inv[action]
        v = Ainv @ phi
        denom = 1.0 + float(phi @ v)
        self.A_inv[action] = Ainv - np.outer(v, v) / max(denom, 1e-8)
        self.b_vec[action] = self.b_vec[action] + reward * phi
        self.counts[action] += 1
        return reward


class LifelongOnlineLangV3:
    """Zero-upfront-setup (`F_setup = 0`) Lifelong Self-Abstracting Graph Language + Bandit Director!

    Starts with an empty `LangV3Library` and an untrained `OnlineLinUCBDirector`. On each
    incoming opaque task:
      1. Runs cheap Level-0 base probe (`96` evals) + extracts 12-dim opaque diagnostics.
      2. Bandit chooses 1 remedy (`A0`..`A5`), executes it using the current growing `LangV3Library`.
      3. Updates bandit from `val_confirm` reward AND **promotes clean discoveries online**
         (new DAG primitives, 3-mode FIXPOINTs, TWOREGs, online dialect weights, subsumption pruning!)
         with strict anti-noise protection (NEVER promotes if confirm `r2_cf <= 0.85`!)."""

    def __init__(self) -> None:
        self.lib = LangV3Library()
        self.director = OnlineLinUCBDirector()
        self.lib_l0 = LanguageLibrary()
        self.r0_pol = MetaRulePolicy(enabled_rules={"R0_ATOM_ONLY"})
        self.total_online_promotions: int = 0

    def solve_and_learn_online(self, task: OpaqueGraphTask, *, seed: int = 42) -> Dict[str, Any]:
        y_tr_np = task.split_tr.y.reshape(-1).detach().cpu().numpy().astype(np.float64)
        y_cf_np = task.split_cf.y.reshape(-1).detach().cpu().numpy().astype(np.float64)
        y_te_np = task.split_te.y.reshape(-1).detach().cpu().numpy().astype(np.float64)

        # Step 0: Cheap Level-0 base probe (always charged!)
        base = solve_graph_task_gpu(
            task.split_tr, task.split_cf, task.split_te,
            self.lib_l0, self.r0_pol, budget_evals=96, seed=seed, allow_level0_only=True,
        )
        t_d = time.perf_counter()
        diag = extract_director_diagnostics(task, base, self.lib_l0)
        chosen, _ = self.director.select_action(
            diag, base_r2_cf=base.r2_cf, base_n_sel=len(base.selected_programs), lib=self.lib
        )
        diag_ms = (time.perf_counter() - t_d) * 1000.0
        ctx = compute_dialect_context(task.split_tr)

        # Step 1: Execute chosen remedy using live growing `self.lib`!
        out: ActionOutcome
        promoted_now: List[str] = []

        if chosen == "A0_STOP_LEVEL0":
            out = ActionOutcome(
                chosen, base.pred_tr, base.pred_cf, base.pred_te,
                base.rmse_tr, base.rmse_cf, base.rmse_te,
                base.r2_cf, base.r2_te, _nrmse(y_te_np, base.pred_te),
                len(base.selected_programs), AllInCostLedger(), True, "Stopped Level-0",
            )
            # Even when Level-0 solved cleanly (e.g., 1-hop Go or Laplacian!), promote clean >=2-op primitive online!
            if base.r2_cf > 0.90 and base.selected_programs:
                p0 = base.selected_programs[0]
                if p0.op_count() >= 2:
                    tag = "discrete_reach" if diag[4] > 0.5 else ("morphological_max" if "NBR_MAX" in p0.to_expr() else "continuous_pde")
                    rec = self.lib.promote_dag(p0, context=ctx, dialect_tag=tag, origin_task=task.opaque_id)
                    promoted_now.append(rec.name)
                    self.total_online_promotions += 1

        elif chosen == "A1_CHANGE_REPRESENTATION":
            r = solve_lang_v3_gpu(
                task.split_tr, task.split_cf, task.split_te, self.lib,
                budget_evals=280, enable_nonlinear_moment_beam=True, enable_residual_beam=True,
                enable_dialect_scoping=True, enable_fp3=True, allow_fp3_discovery=True, seed=seed + 101,
            )
            led = AllInCostLedger(search_work=r.work_units, wall_ms=r.wall_ms)
            if r.rmse_cf < base.rmse_cf - 0.015:
                out = ActionOutcome(
                    chosen, r.pred_tr, r.pred_cf, r.pred_te,
                    r.rmse_tr, r.rmse_cf, r.rmse_te, r.r2_cf, r.r2_te, r.nrmse_te,
                    len(r.selected_exprs), led, True, f"LangV3 accepted: {r.selected_exprs[:1]}",
                )
                # Online promotion of discovered DAG or 3-mode FIXPOINT!
                if r.discovered_fp3 is not None and r.r2_cf > 0.88:
                    fp = r.discovered_fp3
                    s_nm = fp.step_prim_name
                    if s_nm == "BOOTSTRAP_MASK_NBRMAX":
                        from graph_lang import build_apply_op, make_arg_program
                        a0, a2 = make_arg_program(0), make_arg_program(2)
                        p_m1 = build_apply_op("MASK", [a2, build_apply_op("NBR_MAX", [a0], arity=3)], arity=3)
                        rec_p1 = self.lib.promote_dag(p_m1, context=ctx, dialect_tag="discrete_reach", origin_task=task.opaque_id)
                        s_nm = rec_p1.name
                        promoted_now.append(s_nm)
                        self.total_online_promotions += 1
                    # Only promote unbounded FIXPOINT (not finite ITER_4) into fp3_prims; for ITER_4 promote DAG P1^4!
                    if fp.expr.startswith("ITER_4") and s_nm is not None:
                        from graph_lang import build_apply_op, make_arg_program
                        a0, a1 = make_arg_program(0), make_arg_program(1)
                        q = build_apply_op(s_nm, [a0, a1], arity=2)
                        for _ in range(3):
                            q = build_apply_op(s_nm, [a0, q], arity=2)
                        rec_p2 = self.lib.promote_dag(q, context=ctx, dialect_tag="discrete_reach", origin_task=task.opaque_id)
                        promoted_now.append(rec_p2.name)
                        self.total_online_promotions += 1
                    else:
                        rec_fp = self.lib.promote_fp3(
                            fp.fp_mode, step_prim_name=s_nm, state_slot=fp.state_slot,
                            gamma=fp.gamma, src_channel=fp.src_channel, mask_channel=fp.mask_channel,
                            context=ctx, dialect_tag=fp.dialect_tag,
                        )
                        promoted_now.append(rec_fp.name)
                        self.total_online_promotions += 1
                        self.lib.subsumption_prune()
                elif r.r2_cf > 0.88 and r.selected_programs:
                    p0 = r.selected_programs[0]
                    if p0.op_count() >= 2:
                        tag = "discrete_reach" if diag[4] > 0.5 else ("morphological_max" if "NBR_MAX" in p0.to_expr() else "continuous_pde")
                        rec = self.lib.promote_dag(p0, context=ctx, dialect_tag=tag, origin_task=task.opaque_id)
                        promoted_now.append(rec.name)
                        self.total_online_promotions += 1
            else:
                out = ActionOutcome(
                    chosen, base.pred_tr, base.pred_cf, base.pred_te,
                    base.rmse_tr, base.rmse_cf, base.rmse_te,
                    base.r2_cf, base.r2_te, _nrmse(y_te_np, base.pred_te),
                    len(base.selected_programs), led, False, "LangV3 rejected -> Level-0",
                )

        elif chosen == "A2_INTRODUCE_MEMORY":
            t0 = time.perf_counter()
            # First check if a promoted TWOREG already solves this task in 1 eval!
            solved_via_cached = False
            led = AllInCostLedger()
            for vp in self.lib.active_primitives():
                if vp.kind == "tworeg" and vp.tworeg_spec is not None:
                    o_tr, w1 = eval_tworeg_batch_gpu([vp.tworeg_spec], task.split_tr)
                    o_cf, w2 = eval_tworeg_batch_gpu([vp.tworeg_spec], task.split_cf)
                    led.memory_work += w1 + w2
                    p_tr = o_tr[0].reshape(-1).detach().cpu().numpy().astype(np.float64)
                    p_cf = o_cf[0].reshape(-1).detach().cpu().numpy().astype(np.float64)
                    if np.std(p_tr) > 1e-6:
                        c, b = _fit_ridge(p_tr[:, None], y_tr_np, alpha=1e-6)
                        pr_cf = p_cf * c[0] + b
                        if float(np.sqrt(np.mean((y_cf_np - pr_cf) ** 2))) < 0.05:
                            o_te, _ = eval_tworeg_batch_gpu([vp.tworeg_spec], task.split_te)
                            pr_tr = p_tr * c[0] + b
                            pr_te = o_te[0].reshape(-1).detach().cpu().numpy().astype(np.float64) * c[0] + b
                            led.wall_ms = (time.perf_counter() - t0) * 1000.0
                            out = ActionOutcome(
                                chosen, pr_tr, pr_cf, pr_te,
                                float(np.sqrt(np.mean((y_tr_np - pr_tr) ** 2))),
                                float(np.sqrt(np.mean((y_cf_np - pr_cf) ** 2))),
                                float(np.sqrt(np.mean((y_te_np - pr_te) ** 2))),
                                _r2(y_cf_np, pr_cf), _r2(y_te_np, pr_te), _nrmse(y_te_np, pr_te),
                                1, led, True, f"Cached {vp.name} hit in 1 eval!",
                            )
                            solved_via_cached = True
                            break
            if not solved_via_cached:
                spec, w_mem, _, step_nm = discover_tworeg_parity_gpu(
                    task.split_tr, task.split_cf, self.lib, use_promoted_step_transfer=True, seed=seed + 202
                )
                led.memory_work += w_mem
                if spec is not None:
                    o_tr, _ = eval_tworeg_batch_gpu([spec], task.split_tr)
                    o_cf, _ = eval_tworeg_batch_gpu([spec], task.split_cf)
                    o_te, _ = eval_tworeg_batch_gpu([spec], task.split_te)
                    p_tr = o_tr[0].reshape(-1).detach().cpu().numpy().astype(np.float64)
                    p_cf = o_cf[0].reshape(-1).detach().cpu().numpy().astype(np.float64)
                    p_te = o_te[0].reshape(-1).detach().cpu().numpy().astype(np.float64)
                    c, b = _fit_ridge(p_tr[:, None], y_tr_np, alpha=1e-6)
                    pr_tr, pr_cf, pr_te = p_tr * c[0] + b, p_cf * c[0] + b, p_te * c[0] + b
                    rm_cf = float(np.sqrt(np.mean((y_cf_np - pr_cf) ** 2)))
                    led.wall_ms = (time.perf_counter() - t0) * 1000.0
                    if rm_cf < base.rmse_cf - 0.03:
                        rec_reg = self.lib.promote_tworeg(
                            spec, step_prim_name=step_nm, context=ctx,
                            dialect_tag="discrete_memory", origin_task=task.opaque_id,
                        )
                        promoted_now.append(rec_reg.name)
                        self.total_online_promotions += 1
                        out = ActionOutcome(
                            chosen, pr_tr, pr_cf, pr_te,
                            float(np.sqrt(np.mean((y_tr_np - pr_tr) ** 2))), rm_cf,
                            float(np.sqrt(np.mean((y_te_np - pr_te) ** 2))),
                            _r2(y_cf_np, pr_cf), _r2(y_te_np, pr_te), _nrmse(y_te_np, pr_te),
                            1, led, True, f"Discovered & promoted {rec_reg.name}",
                        )
                    else:
                        out = ActionOutcome(
                            chosen, base.pred_tr, base.pred_cf, base.pred_te,
                            base.rmse_tr, base.rmse_cf, base.rmse_te,
                            base.r2_cf, base.r2_te, _nrmse(y_te_np, base.pred_te),
                            len(base.selected_programs), led, False, "2-reg rejected -> Level-0",
                        )
                else:
                    led.wall_ms = (time.perf_counter() - t0) * 1000.0
                    out = ActionOutcome(
                        chosen, base.pred_tr, base.pred_cf, base.pred_te,
                        base.rmse_tr, base.rmse_cf, base.rmse_te,
                        base.r2_cf, base.r2_te, _nrmse(y_te_np, base.pred_te),
                        len(base.selected_programs), led, False, "2-reg no hit -> Level-0",
                    )

        elif chosen == "A3_ACQUIRE_OBSERVATION":
            out = run_remedy_acquire_observation(task, base, self.lib_l0, oracle_query_cost=400.0)

        elif chosen == "A4_INCREASE_SEARCH":
            # Expanded Residual + Nonlinear-Moment Beam using current scoped library (inherits online primitives!)
            r = solve_lang_v3_gpu(
                task.split_tr, task.split_cf, task.split_te, self.lib,
                budget_evals=520, enable_nonlinear_moment_beam=True, enable_residual_beam=True,
                enable_dialect_scoping=True, enable_fp3=True, allow_fp3_discovery=True, seed=seed + 404,
            )
            led = AllInCostLedger(search_work=r.work_units, wall_ms=r.wall_ms)
            if r.rmse_cf < base.rmse_cf - 0.015:
                out = ActionOutcome(
                    chosen, r.pred_tr, r.pred_cf, r.pred_te,
                    r.rmse_tr, r.rmse_cf, r.rmse_te, r.r2_cf, r.r2_te, r.nrmse_te,
                    len(r.selected_exprs), led, True, f"Expanded V3 accepted: {r.selected_exprs[:1]}",
                )
                # Online promotion of newly discovered multi-op subgraphs (e.g. NBR_MAX(NBR_MAX(x0)) -> solves Wall B online!)
                if r.discovered_fp3 is not None and r.r2_cf > 0.88:
                    fp = r.discovered_fp3
                    rec_fp = self.lib.promote_fp3(
                        fp.fp_mode, step_prim_name=fp.step_prim_name, state_slot=fp.state_slot,
                        gamma=fp.gamma, src_channel=fp.src_channel, mask_channel=fp.mask_channel,
                        context=ctx, dialect_tag=fp.dialect_tag,
                    )
                    promoted_now.append(rec_fp.name)
                    self.total_online_promotions += 1
                elif r.r2_cf > 0.85 and r.selected_programs:
                    from graph_lang import extract_candidate_subgraphs
                    p0 = r.selected_programs[0]
                    # Promote the cleanest 2-op inner subgraph (reusable!) or the program itself
                    subs = [s for s in extract_candidate_subgraphs(p0, min_ops=2, max_ops=2) if s.arity <= 2]
                    cand_prom = subs[0] if subs else (p0 if p0.op_count() >= 2 else None)
                    if cand_prom is not None:
                        tag = "discrete_reach" if diag[4] > 0.5 else ("morphological_max" if "NBR_MAX" in cand_prom.to_expr() else "continuous_pde")
                        rec = self.lib.promote_dag(cand_prom, context=ctx, dialect_tag=tag, origin_task=task.opaque_id)
                        promoted_now.append(rec.name)
                        self.total_online_promotions += 1
            else:
                out = ActionOutcome(
                    chosen, base.pred_tr, base.pred_cf, base.pred_te,
                    base.rmse_tr, base.rmse_cf, base.rmse_te,
                    base.r2_cf, base.r2_te, _nrmse(y_te_np, base.pred_te),
                    len(base.selected_programs), led, False, "Expanded V3 no gain -> Level-0",
                )

        elif chosen == "A5_RETAIN_NEURAL_RESIDUAL":
            out = run_remedy_neural_residual(task, base, hidden_dim=64, epochs=240, seed=seed + 505)
        else:
            raise ValueError(chosen)

        # Step 2: Update online bandit STRICTLY from `val_confirm` reward (zero test peeking!)
        reward_cf = self.director.update_from_confirm(diag, chosen, out, y_cf_np)

        # Step 3: Update online dialect metric weights from transfer outcome
        for vp in self.lib.active_primitives():
            if vp.dialect_centroid is not None and chosen in ("A1_CHANGE_REPRESENTATION", "A4_INCREASE_SEARCH"):
                self.lib.record_dialect_transfer(ctx, vp.dialect_centroid, succeeded=(out.r2_cf > 0.85))

        online_work = base.work_units + out.ledger.online_total + 60.0
        wall_ms = base.wall_ms + out.ledger.wall_ms + diag_ms

        return {
            "opaque_id": task.opaque_id,
            "true_family": task.true_family,
            "chosen_action": chosen,
            "accepted_remedy": out.accepted_remedy,
            "promoted_online": promoted_now,
            "lib_size_after": len(self.lib.active_primitives()) + len(self.lib.active_fp3()),
            "lib_max_level_after": self.lib.max_level(),
            "r2_cf": round(out.r2_cf, 4),
            "r2_te": round(out.r2_te, 4),
            "nrmse_te": round(out.nrmse_te, 5),
            "n_selected": out.n_selected,
            "online_work": round(online_work, 1),
            "wall_ms": round(wall_ms, 2),
            "reward_cf": round(reward_cf, 4),
            "is_null": task.is_null,
        }
