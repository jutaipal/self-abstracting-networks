"""Common Adviser Protocol & Safe Declarative Advice Schema (`san.advisers.protocol`).

Establishes a paradigm-neutral, strictly typed interface allowing internal algorithms,
mathematical optimizers (Optuna ask/tell, OR-Tools CP-SAT), external LLM APIs, human
experts, and composite ensembles to advise a `SANSession` between rounds.

Scientific & Security Invariants:
  1. **Advisers propose; SAN's independent gate decides.** No adviser action may force
     scientific acceptance or bypass held-out MDL/Kraft verification.
  2. **Strict Role Separation:** Every `Advice` object is tagged with one of five explicit
     categories distinguishing:
       - `propose_knowledge`     (existing domain knowledge / priors / EKI candidates)
       - `invent_representation` (declarative new composite features / transformations)
       - `adjust_strategy`       (search hyperparameters, stage, warp, schedule)
       - `request_evidence`      (informative next observations / active queries / diagnostics)
       - `pause_or_rollback`     (suspend for human review or roll back to a checkpoint)
  3. **Zero Arbitrary Code Execution:** `validate_advice_safety()` rejects callables, raw
     code strings, dunder escapes, and unknown action types before any advice reaches the
     session engine.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

VALID_ADVICE_CATEGORIES = frozenset({
    "propose_knowledge",
    "invent_representation",
    "adjust_strategy",
    "request_evidence",
    "pause_or_rollback",
})

VALID_ADVISER_KINDS = frozenset({
    "algorithmic",
    "optuna",
    "cpsat",
    "llm",
    "human",
    "composite",
    "custom",
})

# Strictly allow-listed declarative action types (zero arbitrary Python execution)
VALID_ACTION_TYPES = frozenset({
    "propose_feature",        # declarative feature spec: kind + indices + optional params
    "propose_eki_candidate",  # explicit EKI basis candidate spec
    "update_prior",           # StructurePrior field patch (soft mode enforced unless explicit)
    "update_strategy",        # search hyperparameter patch (stage, warp, interaction_order, ...)
    "suggest_observations",   # active EIG / informative pool query indices
    "request_diagnostic",     # ask session for a specific residual/uncertainty check
    "pause",                  # pause session execution
    "rollback",               # request rollback to a named checkpoint_id
})

VALID_FEATURE_KINDS = frozenset({
    "linear",
    "square",
    "abs",
    "threshold",
    "hinge_pos",
    "log_pos",
    "inv_pos",
    "sin",
    "cos",
    "lorentzian",
    "frac_sawtooth",
    "hyperbolic_sqrt",
    "pair_prod",
    "pair_and",
    "corr_diff",
    "corr_sum",
    "abs_diff",
    "sq_diff",
    "ratio_pos",
    "cos_diff",
    "sin_diff",
    "cos_prod",
    "sin_prod",
    "oblique_cancel",
    "oblique_cancel_sq",
    "xor2",
    "xor3",
    "xor4",
    "eki_product",
    "pos_part_prod",
    "neg_part_prod",
    "compose",
})

VALID_COMPOSE_OPS = frozenset({
    # Unary on an already-accepted feature
    "log_pos",
    "inv_pos",
    "sqrt_pos",
    "square",
    "cos",
    "sin",
    # Binary on two already-accepted features
    "prod",
    "max",
    "min",
    "l2_norm",
    "sum_sq",
    "log_sum_sq",
    "inv_sum_sq",
    "ratio_pos",
})

_FORBIDDEN_CODE_KEYS = frozenset({
    "code",
    "python",
    "python_code",
    "exec",
    "eval",
    "lambda",
    "callable",
    "source",
    "script",
    "__import__",
})

_FORBIDDEN_CODE_TOKENS = (
    "__import__",
    "eval(",
    "exec(",
    "lambda ",
    "os.system",
    "subprocess",
    "open(",
    "compile(",
)


@dataclass(frozen=True)
class AdviserCapabilities:
    """Declares what categories of advice an adviser supports and whether it is async/paid."""
    categories: Tuple[str, ...] = ("adjust_strategy",)
    supports_ask_tell: bool = False
    is_asynchronous: bool = False
    uses_external_api: bool = False
    optional_dependency: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "categories": list(self.categories),
            "supports_ask_tell": bool(self.supports_ask_tell),
            "is_asynchronous": bool(self.is_asynchronous),
            "uses_external_api": bool(self.uses_external_api),
            "optional_dependency": self.optional_dependency,
        }


@dataclass
class AdviserBudget:
    """Explicit computational and financial budget controlling external & internal advisers."""
    max_calls: Optional[int] = 20
    max_wall_seconds: Optional[float] = 60.0
    max_cost_usd: Optional[float] = 0.0   # Default $0.00 prevents accidental paid API calls!
    max_tokens: Optional[int] = 50_000
    calls_used: int = 0
    wall_used: float = 0.0
    cost_usd_used: float = 0.0
    tokens_used: int = 0

    def can_spend(
        self,
        *,
        calls: int = 1,
        estimated_cost_usd: float = 0.0,
        estimated_tokens: int = 0,
    ) -> Tuple[bool, str]:
        if self.max_calls is not None and (self.calls_used + calls) > self.max_calls:
            return False, f"adviser call budget exhausted ({self.calls_used}/{self.max_calls})"
        if self.max_wall_seconds is not None and self.wall_used >= self.max_wall_seconds:
            return False, f"adviser wall-time budget exhausted ({self.wall_used:.2f}s/{self.max_wall_seconds:.2f}s)"
        if self.max_cost_usd is not None and (self.cost_usd_used + estimated_cost_usd) > self.max_cost_usd + 1e-12:
            return False, f"adviser financial budget exhausted (${self.cost_usd_used:.4f}/${self.max_cost_usd:.4f})"
        if self.max_tokens is not None and (self.tokens_used + estimated_tokens) > self.max_tokens:
            return False, f"adviser token budget exhausted ({self.tokens_used}/{self.max_tokens})"
        return True, "ok"

    def record_spend(
        self,
        *,
        calls: int = 1,
        wall_seconds: float = 0.0,
        cost_usd: float = 0.0,
        tokens: int = 0,
    ) -> None:
        self.calls_used += int(calls)
        self.wall_used += float(max(0.0, wall_seconds))
        self.cost_usd_used += float(max(0.0, cost_usd))
        self.tokens_used += int(max(0, tokens))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_calls": self.max_calls,
            "max_wall_seconds": self.max_wall_seconds,
            "max_cost_usd": self.max_cost_usd,
            "max_tokens": self.max_tokens,
            "calls_used": int(self.calls_used),
            "wall_used": round(float(self.wall_used), 6),
            "cost_usd_used": round(float(self.cost_usd_used), 6),
            "tokens_used": int(self.tokens_used),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AdviserBudget":
        return cls(
            max_calls=d.get("max_calls"),
            max_wall_seconds=d.get("max_wall_seconds"),
            max_cost_usd=d.get("max_cost_usd"),
            max_tokens=d.get("max_tokens"),
            calls_used=int(d.get("calls_used", 0)),
            wall_used=float(d.get("wall_used", 0.0)),
            cost_usd_used=float(d.get("cost_usd_used", 0.0)),
            tokens_used=int(d.get("tokens_used", 0)),
        )


@dataclass
class Question:
    """Specific, diagnostic-backed question formulated by SAN for an adviser or human."""
    question_id: str
    round_idx: int
    kind: str  # "residual_structure" | "high_uncertainty" | "competing_explanations" | "catastrophic_error" | "discovery_barrier" | "informative_observation"
    summary: str
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    allowed_categories: Tuple[str, ...] = tuple(sorted(VALID_ADVICE_CATEGORIES))
    suggested_observations: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question_id": self.question_id,
            "round_idx": int(self.round_idx),
            "kind": self.kind,
            "summary": self.summary,
            "diagnostics": dict(self.diagnostics),
            "allowed_categories": list(self.allowed_categories),
            "suggested_observations": [int(i) for i in self.suggested_observations],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Question":
        return cls(
            question_id=str(d["question_id"]),
            round_idx=int(d["round_idx"]),
            kind=str(d["kind"]),
            summary=str(d["summary"]),
            diagnostics=dict(d.get("diagnostics", {})),
            allowed_categories=tuple(d.get("allowed_categories", tuple(sorted(VALID_ADVICE_CATEGORIES)))),
            suggested_observations=[int(i) for i in d.get("suggested_observations", [])],
        )


@dataclass
class AdviceAction:
    """Single declarative, JSON-safe action proposed by an adviser."""
    action_type: str
    params: Dict[str, Any] = field(default_factory=dict)
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action_type": self.action_type,
            "params": dict(self.params),
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AdviceAction":
        return cls(
            action_type=str(d["action_type"]),
            params=dict(d.get("params", {})),
            description=str(d.get("description", "")),
        )


@dataclass
class Advice:
    """Structured advice returned by any adviser (algorithmic, solver, LLM, or human)."""
    adviser_name: str
    adviser_kind: str
    category: str
    actions: List[AdviceAction] = field(default_factory=list)
    rationale: str = ""
    confidence: float = 0.5
    question_id: Optional[str] = None
    advice_id: str = field(default_factory=lambda: f"adv_{uuid.uuid4().hex[:10]}")
    cost_usd: float = 0.0
    tokens_used: int = 0
    wall_seconds: float = 0.0
    async_pending: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "advice_id": self.advice_id,
            "adviser_name": self.adviser_name,
            "adviser_kind": self.adviser_kind,
            "category": self.category,
            "actions": [a.to_dict() for a in self.actions],
            "rationale": self.rationale,
            "confidence": float(self.confidence),
            "question_id": self.question_id,
            "cost_usd": float(self.cost_usd),
            "tokens_used": int(self.tokens_used),
            "wall_seconds": float(self.wall_seconds),
            "async_pending": bool(self.async_pending),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Advice":
        return cls(
            advice_id=str(d.get("advice_id", f"adv_{uuid.uuid4().hex[:10]}")),
            adviser_name=str(d.get("adviser_name", "unknown")),
            adviser_kind=str(d.get("adviser_kind", "custom")),
            category=str(d.get("category", "adjust_strategy")),
            actions=[AdviceAction.from_dict(a) for a in d.get("actions", [])],
            rationale=str(d.get("rationale", "")),
            confidence=float(d.get("confidence", 0.5)),
            question_id=d.get("question_id"),
            cost_usd=float(d.get("cost_usd", 0.0)),
            tokens_used=int(d.get("tokens_used", 0)),
            wall_seconds=float(d.get("wall_seconds", 0.0)),
            async_pending=bool(d.get("async_pending", False)),
            metadata=dict(d.get("metadata", {})),
        )


def _scan_value_for_code_injection(val: Any, path: str = "params") -> Optional[str]:
    if callable(val):
        return f"callable object rejected at {path} (arbitrary code execution forbidden)"
    if isinstance(val, dict):
        for k, v in val.items():
            ks = str(k).lower()
            if ks in _FORBIDDEN_CODE_KEYS or ks.startswith("__"):
                return f"forbidden key {k!r} at {path}"
            err = _scan_value_for_code_injection(v, f"{path}.{k}")
            if err is not None:
                return err
    elif isinstance(val, (list, tuple)):
        for i, item in enumerate(val):
            err = _scan_value_for_code_injection(item, f"{path}[{i}]")
            if err is not None:
                return err
    elif isinstance(val, str):
        low = val.lower()
        for tok in _FORBIDDEN_CODE_TOKENS:
            if tok in low:
                return f"forbidden code token {tok!r} in string at {path}"
    return None


def validate_advice_safety(advice: Advice, *, n_features: Optional[int] = None) -> Tuple[bool, str]:
    """Strictly validate that `advice` is declarative, JSON-serializable, schema-compliant,
    and contains ZERO executable code or out-of-bounds feature indices."""
    if advice.category not in VALID_ADVICE_CATEGORIES:
        return False, f"invalid advice category {advice.category!r}"
    if advice.adviser_kind not in VALID_ADVISER_KINDS:
        return False, f"invalid adviser_kind {advice.adviser_kind!r}"
    if not (0.0 <= float(advice.confidence) <= 1.0):
        return False, f"confidence must be in [0, 1], got {advice.confidence}"

    for idx, act in enumerate(advice.actions):
        if act.action_type not in VALID_ACTION_TYPES:
            return False, f"action[{idx}] has disallowed action_type {act.action_type!r}"
        inj = _scan_value_for_code_injection(act.params, f"action[{idx}].params")
        if inj is not None:
            return False, inj
        # Ensure strict JSON serializability (blocks pickled objects / arbitrary Python types)
        try:
            json.dumps(act.params)
        except (TypeError, ValueError) as exc:
            return False, f"action[{idx}].params not JSON-serializable: {exc}"

        if act.action_type in ("propose_feature", "propose_eki_candidate"):
            kind = act.params.get("kind")
            if kind not in VALID_FEATURE_KINDS:
                return False, f"action[{idx}] has disallowed feature kind {kind!r}"
            indices = act.params.get("indices")
            if not isinstance(indices, list) or not indices or not all(isinstance(i, int) and not isinstance(i, bool) for i in indices):
                return False, f"action[{idx}] must supply non-empty list[int] 'indices'"
            if n_features is not None and any(i < 0 or i >= n_features for i in indices):
                return False, f"action[{idx}] feature index out of bounds for d={n_features}: {indices}"
            if kind in ("pair_prod", "pair_and", "corr_diff", "corr_sum", "abs_diff", "sq_diff", "ratio_pos", "cos_diff", "sin_diff", "cos_prod", "sin_prod", "oblique_cancel", "oblique_cancel_sq", "xor2", "pos_part_prod", "neg_part_prod") and len(indices) != 2:
                return False, f"action[{idx}] kind={kind!r} requires exactly 2 indices"
            if kind == "xor3" and len(indices) != 3:
                return False, f"action[{idx}] kind='xor3' requires exactly 3 indices"
            if kind == "xor4" and len(indices) != 4:
                return False, f"action[{idx}] kind='xor4' requires exactly 4 indices"
            if kind in ("linear", "square", "abs", "threshold", "hinge_pos", "log_pos", "inv_pos", "sin", "cos", "lorentzian", "frac_sawtooth", "hyperbolic_sqrt") and len(indices) != 1:
                return False, f"action[{idx}] kind={kind!r} requires exactly 1 index"
            if kind == "compose":
                c_params = act.params.get("params") or {}
                c_op = c_params.get("op")
                c_children = c_params.get("children")
                if c_op not in VALID_COMPOSE_OPS:
                    return False, f"action[{idx}] compose op {c_op!r} not in VALID_COMPOSE_OPS"
                if not isinstance(c_children, list) or not (1 <= len(c_children) <= 2):
                    return False, f"action[{idx}] compose requires 1 or 2 child specs"
            if kind in ("threshold", "hinge_pos"):
                f_params = act.params.get("params")
                if f_params is not None:
                    if not isinstance(f_params, dict):
                        return False, f"action[{idx}] kind={kind!r} params must be a dict"
                    for p_key in ("knot", "threshold"):
                        if p_key in f_params:
                            val_num = f_params[p_key]
                            if isinstance(val_num, bool) or not isinstance(val_num, (int, float)):
                                return False, f"action[{idx}] {kind} {p_key!r} must be a finite number"
                            if not (float("-inf") < float(val_num) < float("inf")):
                                return False, f"action[{idx}] {kind} {p_key!r} must be finite"

    return True, "ok"


@runtime_checkable
class Adviser(Protocol):
    """Common structural protocol for all SAN advisers (algorithmic, solver, LLM, human, composite)."""
    name: str
    kind: str
    capabilities: AdviserCapabilities

    def advise(
        self,
        context: Dict[str, Any],
        questions: Sequence[Question],
        budget: AdviserBudget,
    ) -> Optional[Advice]:
        """Inspect session summary & formulated questions and return declarative `Advice` (or `None`)."""
        ...


__all__ = [
    "Advice",
    "AdviceAction",
    "Adviser",
    "AdviserBudget",
    "AdviserCapabilities",
    "Question",
    "VALID_ACTION_TYPES",
    "VALID_ADVICE_CATEGORIES",
    "VALID_ADVISER_KINDS",
    "VALID_COMPOSE_OPS",
    "VALID_FEATURE_KINDS",
    "validate_advice_safety",
]
