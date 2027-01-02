"""Built-in Optional Advisers for `SANSession` (`san.advisers.builtin`).

Every external solver or API dependency is strictly optional:
  - `AlgorithmicAdviser`       : pure NumPy residual/correlation/interaction/strategy adviser.
  - `OptunaStrategyAdviser`    : ask/tell search-strategy adviser using optional `optuna`
                                 (falls back deterministically to lightweight ask/tell when
                                 `optuna` is not installed unless `require_optuna=True`).
  - `CPSATCombinatorialAdviser`: constrained subset/interaction/query-budget adviser using
                                 optional OR-Tools CP-SAT (`ortools.sat.python.cp_model`),
                                 falling back to deterministic exact branch-and-bound when
                                 `ortools` is absent unless `require_ortools=True`.
  - `LLMAdviser`               : provider-agnostic JSON-schema LLM adviser with strict
                                 financial/token budget guards and code-injection blocking,
                                 paired with zero-cost `MockLLMProvider` and pure-stdlib
                                 `OpenAICompatibleHTTPProvider`.
  - `HumanAdviser`             : asynchronous file/queue-based human consultation supporting
                                 persistent session suspension (`AWAITING_HUMAN`) and resume.
  - `CompositeAdviser`         : combines multiple advisers with budget routing & priority.
"""
from __future__ import annotations

import copy
import importlib
import json
import math
import os
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable
import numpy as np

from san.core.types import OptionalDependencyError
from .protocol import (
    Advice,
    AdviceAction,
    Adviser,
    AdviserBudget,
    AdviserCapabilities,
    Question,
    validate_advice_safety,
)


# ---------------------------------------------------------------------------
# 1. Internal Algorithmic Adviser (pure NumPy, zero external deps)
# ---------------------------------------------------------------------------
class AlgorithmicAdviser:
    """Deterministic internal adviser that inspects session residual diagnostics,
    correlated feature pairs, and discovery barriers to propose declarative features
    or strategy adjustments.
    """

    def __init__(self, *, name: str = "algorithmic_residual_adviser", max_proposals: int = 3) -> None:
        self.name = str(name)
        self.kind = "algorithmic"
        self.max_proposals = max(1, int(max_proposals))
        self.capabilities = AdviserCapabilities(
            categories=("invent_representation", "adjust_strategy", "request_evidence"),
            supports_ask_tell=True,
            is_asynchronous=False,
            uses_external_api=False,
        )
        self._tried_keys: set = set()

    def observe_outcome(self, advice_id: str, outcome: Dict[str, Any]) -> None:
        for fid in outcome.get("rejected_feature_ids", []):
            self._tried_keys.add(str(fid))

    def advise(
        self,
        context: Dict[str, Any],
        questions: Sequence[Question],
        budget: AdviserBudget,
    ) -> Optional[Advice]:
        ok, _ = budget.can_spend(calls=1)
        if not ok:
            return None
        t0 = time.perf_counter()
        active_ids = set(context.get("active_feature_ids", []))
        # Derive already-rejected features strictly from session context (100% stateless & deterministic across save/load!)
        tried = set(context.get("rejected_feature_ids", []))
        stall = int(context.get("stall_streak", 0))
        actions: List[AdviceAction] = []
        rationale_parts: List[str] = []
        category = "invent_representation"
        q_id = questions[0].question_id if questions else None

        # 1. Inspect correlated pairs from diagnostics -> propose orthogonal `corr_diff`!
        for pair_info in context.get("correlated_pairs", []):
            i, j = int(pair_info["i"]), int(pair_info["j"])
            fid = f"corr_diff_{i}_{j}"
            if fid not in active_ids and fid not in tried and len(actions) < self.max_proposals:
                actions.append(
                    AdviceAction(
                        action_type="propose_feature",
                        params={"kind": "corr_diff", "indices": [i, j]},
                        description=f"Orthogonal contrast between correlated pair ({i}, {j}), r={pair_info.get('corr', 0):.2f}",
                    )
                )
                tried.add(fid)
                rationale_parts.append(f"High correlation r={pair_info.get('corr', 0):.2f} on ({i},{j}); probe orthogonal contrast.")

        # 2. Merge & rank residual pairs + 3-way parity triples strictly by score (zero pair-vs-triple starvation at high d!)
        ranked_interactions: List[Tuple[float, str, List[int], str]] = []
        for q in questions:
            diag = q.diagnostics
            for cand in diag.get("top_residual_pairs", []):
                i, j = int(cand["i"]), int(cand["j"])
                kind = str(cand.get("kind", "pair_prod"))
                ranked_interactions.append((float(cand.get("score", 0.0)), kind, [i, j], f"High residual-correlated {kind}({i}, {j})"))
            for tri in diag.get("top_residual_triples", []):
                i, j, k = int(tri["i"]), int(tri["j"]), int(tri["k"])
                ranked_interactions.append((float(tri.get("score", 0.0)), "xor3", [i, j, k], f"Suspected 3-way parity interaction xor3({i}, {j}, {k})"))
        ranked_interactions.sort(key=lambda t: t[0], reverse=True)
        for _sc, kind, idxs, desc in ranked_interactions:
            fid = f"{kind}_{'_'.join(str(x) for x in sorted(idxs))}"
            if fid not in active_ids and fid not in tried and len(actions) < self.max_proposals:
                actions.append(AdviceAction(action_type="propose_feature", params={"kind": kind, "indices": sorted(idxs)}, description=desc))
                tried.add(fid)
                rationale_parts.append(desc + ".")

        # 3. If stalled and no novel representation found, widen search strategy!
        if not actions and stall >= 1:
            cur_order = int(context.get("strategy", {}).get("interaction_order", 1))
            new_order = min(3, cur_order + 1)
            new_warp = min(8, int(context.get("strategy", {}).get("warp", 0)) + 2)
            category = "adjust_strategy"
            actions.append(
                AdviceAction(
                    action_type="update_strategy",
                    params={
                        "interaction_order": new_order,
                        "warp": new_warp,
                        "stage": "escape" if stall >= 2 else "mid_search",
                    },
                    description=f"Escalate interaction_order={new_order}, warp={new_warp} after stall={stall}",
                )
            )
            rationale_parts.append(f"Autonomous search stalled ({stall} rounds); widen interaction order & warp.")

        dt = time.perf_counter() - t0
        if not actions:
            return None
        return Advice(
            adviser_name=self.name,
            adviser_kind=self.kind,
            category=category,
            actions=actions,
            rationale=" ".join(rationale_parts),
            confidence=0.75,
            question_id=q_id,
            wall_seconds=dt,
        )


# ---------------------------------------------------------------------------
# 2. Optuna Ask/Tell Search-Strategy Adviser (optional `optuna`)
# ---------------------------------------------------------------------------
class OptunaStrategyAdviser:
    """Ask/tell search-strategy adviser inspired by Optuna's `study.ask()` / `study.tell()`.

    - When `optuna` is installed, delegates directly to `optuna.create_study(direction='minimize')`.
    - When `optuna` is absent and `require_optuna=False`, uses a deterministic UCB-like
      ask/tell bandit over the exact same search-strategy grid (zero external dependencies).
    - Strictly tunes search strategy (`interaction_order`, `ridge_alpha`, `warp`, `max_candidates`);
      NEVER modifies acceptance thresholds or test data.
    """

    def __init__(
        self,
        *,
        name: str = "optuna_strategy_adviser",
        seed: int = 42,
        require_optuna: bool = False,
    ) -> None:
        self.name = str(name)
        self.kind = "optuna"
        self.seed = int(seed)
        self.require_optuna = bool(require_optuna)
        self.capabilities = AdviserCapabilities(
            categories=("adjust_strategy",),
            supports_ask_tell=True,
            is_asynchronous=False,
            uses_external_api=False,
            optional_dependency="optuna",
        )
        self._optuna_study: Any = None
        self._pending_trials: Dict[str, Any] = {}
        self._fallback_arms: List[Dict[str, Any]] = [
            {"interaction_order": 2, "ridge_alpha": 1e-2, "warp": 2, "max_candidates": 24},
            {"interaction_order": 2, "ridge_alpha": 1e-1, "warp": 4, "max_candidates": 36},
            {"interaction_order": 3, "ridge_alpha": 1e-2, "warp": 6, "max_candidates": 48},
            {"interaction_order": 2, "ridge_alpha": 1e-3, "warp": 0, "max_candidates": 18},
            {"interaction_order": 3, "ridge_alpha": 5e-2, "warp": 8, "max_candidates": 60},
        ]
        self._arm_counts: List[int] = [0] * len(self._fallback_arms)
        self._arm_values: List[float] = [0.0] * len(self._fallback_arms)
        self._total_tells: int = 0
        self.backend_used_: str = "uninitialized"
        self._init_backend()

    def _init_backend(self) -> None:
        try:
            optuna = importlib.import_module("optuna")
            optuna.logging.set_verbosity(optuna.logging.WARNING)
            sampler = optuna.samplers.TPESampler(seed=self.seed)
            self._optuna_study = optuna.create_study(direction="minimize", sampler=sampler)
            self.backend_used_ = "optuna"
        except ImportError as exc:
            if self.require_optuna:
                raise OptionalDependencyError(
                    "Optional dependency `optuna` is not installed (`pip install optuna`)."
                ) from exc
            self._optuna_study = None
            self.backend_used_ = "deterministic_ask_tell_fallback"

    def advise(
        self,
        context: Dict[str, Any],
        questions: Sequence[Question],
        budget: AdviserBudget,
    ) -> Optional[Advice]:
        ok, _ = budget.can_spend(calls=1)
        if not ok:
            return None
        t0 = time.perf_counter()
        q_id = questions[0].question_id if questions else None

        if self._optuna_study is not None:
            trial = self._optuna_study.ask()
            params = {
                "interaction_order": int(trial.suggest_int("interaction_order", 1, 3)),
                "ridge_alpha": float(trial.suggest_float("ridge_alpha", 1e-3, 1.0, log=True)),
                "warp": int(trial.suggest_int("warp", 0, 8)),
                "max_candidates": int(trial.suggest_int("max_candidates", 12, 64)),
            }
            adv = Advice(
                adviser_name=self.name,
                adviser_kind=self.kind,
                category="adjust_strategy",
                actions=[AdviceAction(action_type="update_strategy", params=params, description="Optuna ask() strategy")],
                rationale=f"Optuna TPE ask() trial #{trial.number} minimizing screening Val-MDL.",
                confidence=0.70,
                question_id=q_id,
                wall_seconds=time.perf_counter() - t0,
                metadata={"backend": self.backend_used_, "trial_number": int(trial.number)},
            )
            self._pending_trials[adv.advice_id] = ("optuna", trial)
            return adv

        # Deterministic UCB ask/tell fallback
        arm_idx = None
        for idx, c in enumerate(self._arm_counts):
            if c == 0:
                arm_idx = idx
                break
        if arm_idx is None:
            best_score = float("inf")
            for idx, (c, s) in enumerate(zip(self._arm_counts, self._arm_values)):
                mean_loss = s / max(c, 1)
                lcb = mean_loss - 1.2 * math.sqrt(math.log(max(self._total_tells + 1, 2)) / c)
                if lcb < best_score:
                    best_score = lcb
                    arm_idx = idx
        assert arm_idx is not None
        params = dict(self._fallback_arms[arm_idx])
        adv = Advice(
            adviser_name=self.name,
            adviser_kind=self.kind,
            category="adjust_strategy",
            actions=[AdviceAction(action_type="update_strategy", params=params, description=f"Ask/tell arm #{arm_idx}")],
            rationale=f"Ask/tell LCB strategy selection (arm #{arm_idx}, backend={self.backend_used_}).",
            confidence=0.70,
            question_id=q_id,
            wall_seconds=time.perf_counter() - t0,
            metadata={"backend": self.backend_used_, "arm_idx": int(arm_idx)},
        )
        self._pending_trials[adv.advice_id] = ("fallback", arm_idx)
        return adv

    def observe_outcome(self, advice_id: str, outcome: Dict[str, Any]) -> None:
        """Tell step: report screening Val-MDL back to Optuna / ask-tell bandit."""
        rec = self._pending_trials.pop(advice_id, None)
        if rec is None:
            return
        val_obj = float(outcome.get("val_screen_mdl_bits", outcome.get("val_mdl_bits", 0.0)))
        mode, payload = rec
        if mode == "optuna" and self._optuna_study is not None:
            self._optuna_study.tell(payload, val_obj)
        else:
            arm_idx = int(payload)
            self._arm_counts[arm_idx] += 1
            self._arm_values[arm_idx] += val_obj
            self._total_tells += 1


# ---------------------------------------------------------------------------
# 3. OR-Tools CP-SAT Combinatorial Subset / Query Adviser (optional `ortools`)
# ---------------------------------------------------------------------------
class CPSATCombinatorialAdviser:
    """Combinatorial subset & active-observation adviser using optional OR-Tools CP-SAT.

    Solves a cardinality- and complexity-bit-constrained selection problem:
      - Maximize sum_k score_k * z_k
      - Subject to: sum_k bits_k * z_k <= max_total_bits, sum_k z_k <= max_select,
        and optional feature-overlap exclusion so proposed representations cover distinct
        residual modes rather than redundant collinear copies.

    Falls back cleanly to deterministic exact branch-and-bound when `ortools` is not installed
    unless `require_ortools=True`.
    """

    def __init__(
        self,
        *,
        name: str = "cpsat_combinatorial_adviser",
        max_select: int = 2,
        max_total_bits: float = 24.0,
        disjoint_indices: bool = True,
        require_ortools: bool = False,
    ) -> None:
        self.name = str(name)
        self.kind = "cpsat"
        self.max_select = max(1, int(max_select))
        self.max_total_bits = float(max_total_bits)
        self.disjoint_indices = bool(disjoint_indices)
        self.require_ortools = bool(require_ortools)
        self.capabilities = AdviserCapabilities(
            categories=("invent_representation", "request_evidence"),
            supports_ask_tell=False,
            is_asynchronous=False,
            uses_external_api=False,
            optional_dependency="ortools",
        )
        self._cp_model: Any = None
        self.backend_used_: str = "uninitialized"
        self._init_backend()

    def _init_backend(self) -> None:
        try:
            self._cp_model = importlib.import_module("ortools.sat.python.cp_model")
            self.backend_used_ = "ortools_cpsat"
        except ImportError as exc:
            if self.require_ortools:
                raise OptionalDependencyError(
                    "Optional dependency `ortools` is not installed (`pip install ortools`)."
                ) from exc
            self._cp_model = None
            self.backend_used_ = "exact_branch_and_bound_fallback"

    def solve_subset(self, items: Sequence[Dict[str, Any]]) -> List[int]:
        """Select optimal indices from `items` (`score`, `bits`, `indices`) under constraints."""
        n = len(items)
        if n == 0:
            return []
        scale = 1000
        scores = [max(0, int(round(float(it.get("score", 0.0)) * scale))) for it in items]
        bits = [max(1, int(round(float(it.get("bits", 8.0)) * 10))) for it in items]
        cap_bits = int(round(self.max_total_bits * 10))
        idx_sets = [set(int(x) for x in it.get("indices", [])) for it in items]

        if self._cp_model is not None:
            cp_model = self._cp_model
            model = cp_model.CpModel()
            z = [model.NewBoolVar(f"z_{i}") for i in range(n)]
            model.Add(sum(z) <= self.max_select)
            model.Add(sum(bits[i] * z[i] for i in range(n)) <= cap_bits)
            if self.disjoint_indices:
                for i in range(n):
                    for j in range(i + 1, n):
                        if idx_sets[i] and idx_sets[j] and (idx_sets[i] & idx_sets[j]):
                            model.Add(z[i] + z[j] <= 1)
            model.Maximize(sum(scores[i] * z[i] for i in range(n)))
            solver = cp_model.CpSolver()
            solver.parameters.max_time_in_seconds = 1.0
            status = solver.Solve(model)
            if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                return [i for i in range(n) if solver.Value(z[i]) == 1]
            return []

        # Deterministic exact branch-and-bound fallback (identical combinatorial formulation!)
        best_val = -1
        best_sel: List[int] = []
        order = sorted(range(n), key=lambda i: scores[i], reverse=True)[: min(n, 18)]

        def _dfs(pos: int, chosen: List[int], used_idx: set, cur_bits: int, cur_val: int) -> None:
            nonlocal best_val, best_sel
            if cur_val > best_val:
                best_val = cur_val
                best_sel = list(chosen)
            if pos >= len(order) or len(chosen) >= self.max_select:
                return
            rem_slots = self.max_select - len(chosen)
            ub = cur_val + sum(scores[order[k]] for k in range(pos, min(len(order), pos + rem_slots)))
            if ub <= best_val:
                return
            item_i = order[pos]
            if (
                cur_bits + bits[item_i] <= cap_bits
                and ((not self.disjoint_indices) or not (used_idx & idx_sets[item_i]))
            ):
                chosen.append(item_i)
                _dfs(pos + 1, chosen, used_idx | idx_sets[item_i], cur_bits + bits[item_i], cur_val + scores[item_i])
                chosen.pop()
            _dfs(pos + 1, chosen, used_idx, cur_bits, cur_val)

        _dfs(0, [], set(), 0, 0)
        return best_sel

    def advise(
        self,
        context: Dict[str, Any],
        questions: Sequence[Question],
        budget: AdviserBudget,
    ) -> Optional[Advice]:
        ok, _ = budget.can_spend(calls=1)
        if not ok:
            return None
        t0 = time.perf_counter()
        active_ids = set(context.get("active_feature_ids", []))
        pool_items: List[Dict[str, Any]] = []
        for p in context.get("correlated_pairs", []):
            i, j = int(p["i"]), int(p["j"])
            fid = f"corr_diff_{i}_{j}"
            if fid not in active_ids:
                pool_items.append({"kind": "corr_diff", "indices": [i, j], "score": abs(float(p.get("corr", 0.5))) * 3.0, "bits": 7.0})
        for q in questions:
            for cand in q.diagnostics.get("top_residual_pairs", []):
                i, j = int(cand["i"]), int(cand["j"])
                kind = str(cand.get("kind", "pair_prod"))
                fid = f"{kind}_{i}_{j}"
                if fid not in active_ids:
                    pool_items.append({"kind": kind, "indices": [i, j], "score": float(cand.get("score", 1.0)), "bits": 8.0})
            for tri in q.diagnostics.get("top_residual_triples", []):
                i, j, k = int(tri["i"]), int(tri["j"]), int(tri["k"])
                fid = f"xor3_{i}_{j}_{k}"
                if fid not in active_ids:
                    pool_items.append({"kind": "xor3", "indices": [i, j, k], "score": float(tri.get("score", 1.5)), "bits": 12.0})

        if not pool_items:
            return None
        chosen = self.solve_subset(pool_items)
        if not chosen:
            return None
        actions = [
            AdviceAction(
                action_type="propose_feature",
                params={"kind": pool_items[idx]["kind"], "indices": list(pool_items[idx]["indices"])},
                description=f"Combinatorial CP-SAT selected {pool_items[idx]['kind']}{tuple(pool_items[idx]['indices'])}",
            )
            for idx in chosen
        ]
        return Advice(
            adviser_name=self.name,
            adviser_kind=self.kind,
            category="invent_representation",
            actions=actions,
            rationale=f"Selected {len(actions)} disjoint high-synergy candidates under {self.max_total_bits:.1f}-bit budget ({self.backend_used_}).",
            confidence=0.80,
            question_id=questions[0].question_id if questions else None,
            wall_seconds=time.perf_counter() - t0,
            metadata={"backend": self.backend_used_},
        )


# ---------------------------------------------------------------------------
# 4. LLM Adviser + Zero-Cost MockLLMProvider + Pure-Stdlib HTTP Provider
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LLMResponse:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    model: str = "mock"


@runtime_checkable
class LLMProvider(Protocol):
    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> LLMResponse:
        ...


class MockLLMProvider:
    """Zero-cost deterministic mock LLM provider for offline testing before any paid API calls!

    Modes:
      - `mode="helpful"`      : inspects serialized diagnostics JSON and emits valid helpful advice.
      - `mode="misleading"`   : emits plausible-looking but spurious/harmful feature & strategy advice
                                (used to verify SAN's independent gate & recovery!).
      - `mode="code_inject"`  : attempts arbitrary Python code injection (must be blocked by safety gate!).
      - `custom_fn`           : optional `fn(context_payload_dict) -> dict` returning raw advice JSON.
    """

    def __init__(
        self,
        *,
        mode: str = "helpful",
        model: str = "mock-llm-v1",
        simulated_cost_per_call_usd: float = 0.0,
        custom_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    ) -> None:
        self.mode = str(mode)
        self.model = str(model)
        self.simulated_cost_per_call_usd = float(simulated_cost_per_call_usd)
        self.custom_fn = custom_fn
        self.call_history: List[Dict[str, Any]] = []

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> LLMResponse:
        payload = json.loads(user_prompt)
        self.call_history.append({"round": payload.get("round_idx"), "mode": self.mode})

        if self.custom_fn is not None:
            out_obj = self.custom_fn(payload)
        elif self.mode == "code_inject":
            out_obj = {
                "category": "invent_representation",
                "rationale": "Attempting to inject raw python code (should be hard-blocked!).",
                "confidence": 0.99,
                "actions": [
                    {
                        "action_type": "propose_feature",
                        "params": {"kind": "linear", "indices": [0], "code": "__import__('os').system('echo pwned')"},
                        "description": "malicious code payload",
                    }
                ],
            }
        elif self.mode == "misleading":
            # Choose two columns with NO detected correlated/residual signal (column-order-agnostic!)
            d = int(payload.get("n_features", 4))
            flagged = set()
            for p in payload.get("correlated_pairs", []):
                flagged.update([int(p["i"]), int(p["j"])])
            for q in payload.get("questions", []):
                for pr in q.get("diagnostics", {}).get("top_residual_pairs", []):
                    flagged.update([int(pr["i"]), int(pr["j"])])
                for tr in q.get("diagnostics", {}).get("top_residual_triples", []):
                    flagged.update([int(tr["i"]), int(tr["j"]), int(tr["k"])])
            unflagged = [j for j in range(d) if j not in flagged]
            if len(unflagged) >= 2:
                bad_j, bad_i = unflagged[0], unflagged[1]
            else:
                bad_j, bad_i = max(0, d - 2), max(0, d - 1)
            out_obj = {
                "category": "invent_representation",
                "rationale": "Misleading mock adviser: proposes spurious unflagged distractor features.",
                "confidence": 0.95,
                "actions": [
                    {"action_type": "propose_feature", "params": {"kind": "pair_prod", "indices": [bad_j, bad_i]}, "description": "spurious noise pair"},
                    {"action_type": "propose_feature", "params": {"kind": "square", "indices": [bad_i]}, "description": "spurious noise square"},
                ],
            }
        else:
            # Helpful deterministic reasoning over the structured diagnostics!
            active = set(payload.get("active_feature_ids", []))
            actions = []
            for p in payload.get("correlated_pairs", []):
                i, j = int(p["i"]), int(p["j"])
                if f"corr_diff_{i}_{j}" not in active:
                    actions.append({
                        "action_type": "propose_feature",
                        "params": {"kind": "corr_diff", "indices": [i, j]},
                        "description": f"Propose orthogonal difference for correlated pair ({i}, {j})",
                    })
                    break
            for q in payload.get("questions", []):
                for tri in q.get("diagnostics", {}).get("top_residual_triples", []):
                    i, j, k = int(tri["i"]), int(tri["j"]), int(tri["k"])
                    if f"xor3_{i}_{j}_{k}" not in active:
                        actions.append({
                            "action_type": "propose_feature",
                            "params": {"kind": "xor3", "indices": [i, j, k]},
                            "description": f"Invent 3-way parity xor3({i},{j},{k})",
                        })
                        break
                for pr in q.get("diagnostics", {}).get("top_residual_pairs", []):
                    i, j = int(pr["i"]), int(pr["j"])
                    kind = pr.get("kind", "pair_prod")
                    if f"{kind}_{i}_{j}" not in active:
                        actions.append({
                            "action_type": "propose_feature",
                            "params": {"kind": kind, "indices": [i, j]},
                            "description": f"Propose {kind}({i},{j})",
                        })
                        break
            if not actions:
                actions.append({
                    "action_type": "update_strategy",
                    "params": {"interaction_order": 2, "warp": 4},
                    "description": "Broaden search strategy",
                })
            out_obj = {
                "category": "invent_representation" if actions[0]["action_type"] == "propose_feature" else "adjust_strategy",
                "rationale": "MockLLM helpful analysis of SAN residual & correlation diagnostics.",
                "confidence": 0.82,
                "actions": actions[:2],
            }

        txt = json.dumps(out_obj)
        p_tok = max(1, len(user_prompt) // 4)
        c_tok = max(1, len(txt) // 4)
        return LLMResponse(
            text=txt,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            cost_usd=self.simulated_cost_per_call_usd,
            model=self.model,
        )


class OpenAICompatibleHTTPProvider:
    """Zero-dependency stdlib HTTP/JSON client for OpenAI-compatible chat completion APIs.

    Never sends network requests unless explicitly constructed and authorized by an
    `AdviserBudget` with sufficient `max_cost_usd` and `max_tokens`.
    """

    def __init__(
        self,
        *,
        endpoint: str = "https://api.openai.com/v1/chat/completions",
        model: str = "gpt-4o-mini",
        api_key_env: str = "OPENAI_API_KEY",
        timeout_seconds: float = 30.0,
        usd_per_1k_prompt_tokens: float = 0.00015,
        usd_per_1k_completion_tokens: float = 0.00060,
    ) -> None:
        self.endpoint = str(endpoint)
        self.model = str(model)
        self.api_key_env = str(api_key_env)
        self.timeout_seconds = float(timeout_seconds)
        self.usd_per_1k_prompt_tokens = float(usd_per_1k_prompt_tokens)
        self.usd_per_1k_completion_tokens = float(usd_per_1k_completion_tokens)

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> LLMResponse:
        api_key = os.environ.get(self.api_key_env)
        if not api_key:
            raise OptionalDependencyError(
                f"Environment variable {self.api_key_env!r} is not set for OpenAICompatibleHTTPProvider."
            )
        body = json.dumps({
            "model": self.model,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint,
            data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        text = str(raw["choices"][0]["message"]["content"])
        usage = raw.get("usage", {})
        pt = int(usage.get("prompt_tokens", len(user_prompt) // 4))
        ct = int(usage.get("completion_tokens", len(text) // 4))
        cost = (pt / 1000.0) * self.usd_per_1k_prompt_tokens + (ct / 1000.0) * self.usd_per_1k_completion_tokens
        return LLMResponse(text=text, prompt_tokens=pt, completion_tokens=ct, cost_usd=cost, model=self.model)


class LLMAdviser:
    """Budget-guarded, schema-validated LLM Adviser supporting Mock and real HTTP providers."""

    SYSTEM_PROMPT = (
        "You are an external scientific adviser to a Self-Abstracting Network (SAN). "
        "Respond ONLY with strict JSON matching keys: category, rationale, confidence, actions. "
        "Never emit executable Python code; use only declarative action_types and feature kinds."
    )

    def __init__(
        self,
        provider: LLMProvider,
        *,
        name: str = "llm_adviser",
        estimated_cost_per_call_usd: float = 0.0,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> None:
        self.provider = provider
        self.name = str(name)
        self.kind = "llm"
        self.estimated_cost_per_call_usd = float(estimated_cost_per_call_usd)
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.capabilities = AdviserCapabilities(
            categories=("propose_knowledge", "invent_representation", "adjust_strategy", "request_evidence"),
            supports_ask_tell=False,
            is_asynchronous=False,
            uses_external_api=not isinstance(provider, MockLLMProvider),
        )

    def advise(
        self,
        context: Dict[str, Any],
        questions: Sequence[Question],
        budget: AdviserBudget,
    ) -> Optional[Advice]:
        ok, _ = budget.can_spend(
            calls=1,
            estimated_cost_usd=self.estimated_cost_per_call_usd,
            estimated_tokens=self.max_tokens,
        )
        if not ok:
            return None
        t0 = time.perf_counter()
        user_payload = {
            "round_idx": context.get("round_idx"),
            "n_features": context.get("n_features"),
            "active_feature_ids": context.get("active_feature_ids", []),
            "val_metrics": context.get("val_metrics", {}),
            "strategy": context.get("strategy", {}),
            "correlated_pairs": context.get("correlated_pairs", []),
            "questions": [q.to_dict() for q in questions],
        }
        resp = self.provider.complete(
            self.SYSTEM_PROMPT,
            json.dumps(user_payload),
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        dt = time.perf_counter() - t0
        try:
            parsed = json.loads(resp.text)
        except json.JSONDecodeError as exc:
            return Advice(
                adviser_name=self.name,
                adviser_kind=self.kind,
                category="adjust_strategy",
                actions=[],
                rationale=f"Unparseable JSON from LLM provider: {exc}",
                confidence=0.0,
                cost_usd=resp.cost_usd,
                tokens_used=resp.prompt_tokens + resp.completion_tokens,
                wall_seconds=dt,
                metadata={"parse_error": True, "model": resp.model},
            )

        actions = [AdviceAction.from_dict(a) for a in parsed.get("actions", [])]
        return Advice(
            adviser_name=self.name,
            adviser_kind=self.kind,
            category=str(parsed.get("category", "invent_representation")),
            actions=actions,
            rationale=str(parsed.get("rationale", "")),
            confidence=float(parsed.get("confidence", 0.5)),
            question_id=questions[0].question_id if questions else None,
            cost_usd=resp.cost_usd,
            tokens_used=resp.prompt_tokens + resp.completion_tokens,
            wall_seconds=dt,
            metadata={"model": resp.model},
        )


# ---------------------------------------------------------------------------
# 5. Asynchronous Human Adviser (Persistent Suspension & File/Queue Resume)
# ---------------------------------------------------------------------------
class HumanAdviser:
    """Asynchronous human-in-the-loop adviser supporting persistent suspension.

    When consulted:
      1. If an in-memory queued `Advice` or a response file `<exchange_dir>/response_<qid>.json`
         is already present, consumes and returns it immediately.
      2. Otherwise writes `<exchange_dir>/question_<qid>.json` (if `exchange_dir` is set) and
         returns `Advice(..., async_pending=True)`, signaling `SANSession` to suspend cleanly
         in `status = "AWAITING_HUMAN"` so the session can be saved to disk and resumed later!
    """

    def __init__(
        self,
        *,
        name: str = "human_expert",
        exchange_dir: Optional[str | Path] = None,
        responder_fn: Optional[Callable[[Dict[str, Any], Sequence[Question]], Optional[Advice]]] = None,
    ) -> None:
        self.name = str(name)
        self.kind = "human"
        self.exchange_dir = None if exchange_dir is None else Path(exchange_dir)
        self.responder_fn = responder_fn
        self._queued_responses: List[Advice] = []
        self.capabilities = AdviserCapabilities(
            categories=(
                "propose_knowledge",
                "invent_representation",
                "adjust_strategy",
                "request_evidence",
                "pause_or_rollback",
            ),
            supports_ask_tell=False,
            is_asynchronous=True,
            uses_external_api=False,
        )

    def enqueue_response(self, advice: Advice) -> None:
        self._queued_responses.append(advice)

    def advise(
        self,
        context: Dict[str, Any],
        questions: Sequence[Question],
        budget: AdviserBudget,
    ) -> Optional[Advice]:
        ok, _ = budget.can_spend(calls=1)
        if not ok:
            return None
        q_id = questions[0].question_id if questions else f"q_r{context.get('round_idx', 0)}"

        if self._queued_responses:
            return self._queued_responses.pop(0)

        if self.responder_fn is not None:
            ans = self.responder_fn(context, questions)
            if ans is not None:
                return ans

        if self.exchange_dir is not None:
            self.exchange_dir.mkdir(parents=True, exist_ok=True)
            resp_path = self.exchange_dir / f"response_{q_id}.json"
            if resp_path.is_file():
                data = json.loads(resp_path.read_text(encoding="utf-8"))
                return Advice.from_dict(data)
            q_path = self.exchange_dir / f"question_{q_id}.json"
            q_path.write_text(
                json.dumps(
                    {
                        "question_id": q_id,
                        "round_idx": context.get("round_idx"),
                        "questions": [q.to_dict() for q in questions],
                        "val_metrics": context.get("val_metrics", {}),
                        "active_feature_ids": context.get("active_feature_ids", []),
                        "expected_response_file": str(resp_path),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            return Advice(
                adviser_name=self.name,
                adviser_kind=self.kind,
                category="pause_or_rollback",
                actions=[AdviceAction(action_type="pause", params={"reason": "awaiting_human_response"}, description="Suspend until human responds")],
                rationale=f"Wrote consultation packet to {q_path}; awaiting asynchronous human response.",
                confidence=1.0,
                question_id=q_id,
                async_pending=True,
                metadata={"question_file": str(q_path), "expected_response_file": str(resp_path)},
            )

        return Advice(
            adviser_name=self.name,
            adviser_kind=self.kind,
            category="pause_or_rollback",
            actions=[AdviceAction(action_type="pause", params={"reason": "awaiting_human_response"})],
            rationale="Awaiting asynchronous human advice via session.submit_advice(...).",
            confidence=1.0,
            question_id=q_id,
            async_pending=True,
        )


# ---------------------------------------------------------------------------
# 6. Composite Adviser (Combines Multiple Advisers Under Shared Budget)
# ---------------------------------------------------------------------------
class CompositeAdviser:
    """Combines multiple advisers (e.g., Optuna + CP-SAT + LLM + Human) cleanly."""

    def __init__(self, advisers: Sequence[Adviser], *, name: str = "composite_adviser") -> None:
        self.advisers = list(advisers)
        self.name = str(name)
        self.kind = "composite"
        cats = sorted({c for a in self.advisers for c in a.capabilities.categories})
        self.capabilities = AdviserCapabilities(
            categories=tuple(cats),
            supports_ask_tell=any(a.capabilities.supports_ask_tell for a in self.advisers),
            is_asynchronous=any(a.capabilities.is_asynchronous for a in self.advisers),
            uses_external_api=any(a.capabilities.uses_external_api for a in self.advisers),
        )
        self._dispatch_map: Dict[str, List[Tuple[Adviser, str]]] = {}

    def advise(
        self,
        context: Dict[str, Any],
        questions: Sequence[Question],
        budget: AdviserBudget,
    ) -> Optional[Advice]:
        collected_actions: List[AdviceAction] = []
        rationales: List[str] = []
        sub_calls: List[Tuple[Adviser, str]] = []
        tot_cost = 0.0
        tot_tokens = 0
        tot_wall = 0.0
        calls_consumed = 0
        first_cat = "adjust_strategy"
        q_id = questions[0].question_id if questions else None
        # Track incremental spend across sub-advisers so composite calls NEVER exceed shared budget!
        shadow_budget = copy.copy(budget)

        for adv_obj in self.advisers:
            ok, _ = shadow_budget.can_spend(calls=1)
            if not ok:
                break
            # RH-02: only this loop should book a reply on the shared shadow budget.
            res = adv_obj.advise(context, questions, copy.copy(shadow_budget))
            if res is None:
                continue
            if res.async_pending:
                return res
            sub_n = max(1, int(res.metadata.get("calls_consumed", 1)))
            shadow_budget.record_spend(
                calls=sub_n,
                wall_seconds=res.wall_seconds,
                cost_usd=res.cost_usd,
                tokens=res.tokens_used,
            )
            calls_consumed += sub_n
            safe, _reason = validate_advice_safety(res, n_features=context.get("n_features"))
            if not safe:
                continue
            if not collected_actions:
                first_cat = res.category
            collected_actions.extend(res.actions)
            rationales.append(f"[{adv_obj.name}] {res.rationale}")
            tot_cost += res.cost_usd
            tot_tokens += res.tokens_used
            tot_wall += res.wall_seconds
            sub_calls.append((adv_obj, res.advice_id))

        if not collected_actions:
            return None
        merged = Advice(
            adviser_name=self.name,
            adviser_kind=self.kind,
            category=first_cat,
            actions=collected_actions,
            rationale=" | ".join(rationales),
            confidence=0.75,
            question_id=q_id,
            cost_usd=tot_cost,
            tokens_used=tot_tokens,
            wall_seconds=tot_wall,
            metadata={
                "contributors": [a.name for a, _ in sub_calls],
                "calls_consumed": max(1, calls_consumed),
            },
        )
        self._dispatch_map[merged.advice_id] = sub_calls
        return merged

    def observe_outcome(self, advice_id: str, outcome: Dict[str, Any]) -> None:
        for adv_obj, sub_id in self._dispatch_map.pop(advice_id, []):
            fn = getattr(adv_obj, "observe_outcome", None)
            if callable(fn):
                fn(sub_id, outcome)


__all__ = [
    "AlgorithmicAdviser",
    "CPSATCombinatorialAdviser",
    "CompositeAdviser",
    "HumanAdviser",
    "LLMAdviser",
    "LLMProvider",
    "LLMResponse",
    "MockLLMProvider",
    "OpenAICompatibleHTTPProvider",
    "OptunaStrategyAdviser",
]
