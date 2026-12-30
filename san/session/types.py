"""Persistent Session State, Budget, and Intervention Audit Types (`san.session.types`).

Pure stdlib + NumPy, 100% JSON-serializable (zero pickle).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from san.advisers.protocol import AdviserBudget, Question

VALID_SESSION_STATUSES = frozenset({
    "READY",
    "RUNNING",
    "PAUSED",
    "AWAITING_HUMAN",
    "COMPLETED",
    "STOPPED_BUDGET",
})


@dataclass
class SessionBudget:
    """Explicit computational, search, and financial budgets for a `SANSession`."""
    max_rounds: int = 12
    max_wall_seconds: Optional[float] = 120.0
    max_total_candidates: Optional[int] = 10_000
    adviser_budget: AdviserBudget = field(default_factory=AdviserBudget)
    rounds_used: int = 0
    wall_used: float = 0.0
    candidates_used: int = 0

    def can_run_round(self) -> Tuple[bool, str]:
        if self.rounds_used >= self.max_rounds:
            return False, f"max_rounds reached ({self.rounds_used}/{self.max_rounds})"
        if self.max_wall_seconds is not None and self.wall_used >= self.max_wall_seconds:
            return False, f"max_wall_seconds reached ({self.wall_used:.2f}s/{self.max_wall_seconds:.2f}s)"
        if self.max_total_candidates is not None and self.candidates_used >= self.max_total_candidates:
            return False, f"max_total_candidates reached ({self.candidates_used}/{self.max_total_candidates})"
        return True, "ok"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_rounds": int(self.max_rounds),
            "max_wall_seconds": self.max_wall_seconds,
            "max_total_candidates": self.max_total_candidates,
            "adviser_budget": self.adviser_budget.to_dict(),
            "rounds_used": int(self.rounds_used),
            "wall_used": round(float(self.wall_used), 6),
            "candidates_used": int(self.candidates_used),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SessionBudget":
        return cls(
            max_rounds=int(d.get("max_rounds", 12)),
            max_wall_seconds=d.get("max_wall_seconds"),
            max_total_candidates=d.get("max_total_candidates"),
            adviser_budget=AdviserBudget.from_dict(d.get("adviser_budget", {})),
            rounds_used=int(d.get("rounds_used", 0)),
            wall_used=float(d.get("wall_used", 0.0)),
            candidates_used=int(d.get("candidates_used", 0)),
        )


@dataclass(frozen=True)
class FeatureSpec:
    """Declarative, JSON-safe feature / representation specification (zero arbitrary code)."""
    feature_id: str
    kind: str
    indices: Tuple[int, ...]
    params: Dict[str, Any] = field(default_factory=dict)
    struct_bits: float = 8.0
    origin: str = "autonomous"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature_id": self.feature_id,
            "kind": self.kind,
            "indices": list(self.indices),
            "params": dict(self.params),
            "struct_bits": float(self.struct_bits),
            "origin": self.origin,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "FeatureSpec":
        return cls(
            feature_id=str(d["feature_id"]),
            kind=str(d["kind"]),
            indices=tuple(int(i) for i in d["indices"]),
            params=dict(d.get("params", {})),
            struct_bits=float(d.get("struct_bits", 8.0)),
            origin=str(d.get("origin", "autonomous")),
        )


@dataclass(frozen=True)
class InterventionRecord:
    """Immutable provenance & audit record for every adviser/human intervention (accepted or rejected)."""
    round_idx: int
    advice_id: str
    adviser_name: str
    adviser_kind: str
    category: str
    rationale: str
    actions: List[Dict[str, Any]]
    safety_passed: bool
    decision: str  # "accepted" | "rejected" | "applied_strategy" | "deferred_human" | "rolled_back" | "safety_blocked"
    delta_val_mdl_bits: Optional[float] = None
    delta_val_rmse: Optional[float] = None
    kraft_margin_bits: Optional[float] = None
    wall_seconds: float = 0.0
    cost_usd: float = 0.0
    tokens_used: int = 0
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "round_idx": int(self.round_idx),
            "advice_id": self.advice_id,
            "adviser_name": self.adviser_name,
            "adviser_kind": self.adviser_kind,
            "category": self.category,
            "rationale": self.rationale,
            "actions": list(self.actions),
            "safety_passed": bool(self.safety_passed),
            "decision": self.decision,
            "delta_val_mdl_bits": self.delta_val_mdl_bits,
            "delta_val_rmse": self.delta_val_rmse,
            "kraft_margin_bits": self.kraft_margin_bits,
            "wall_seconds": round(float(self.wall_seconds), 6),
            "cost_usd": round(float(self.cost_usd), 6),
            "tokens_used": int(self.tokens_used),
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "InterventionRecord":
        return cls(
            round_idx=int(d["round_idx"]),
            advice_id=str(d["advice_id"]),
            adviser_name=str(d["adviser_name"]),
            adviser_kind=str(d["adviser_kind"]),
            category=str(d["category"]),
            rationale=str(d.get("rationale", "")),
            actions=list(d.get("actions", [])),
            safety_passed=bool(d.get("safety_passed", True)),
            decision=str(d["decision"]),
            delta_val_mdl_bits=d.get("delta_val_mdl_bits"),
            delta_val_rmse=d.get("delta_val_rmse"),
            kraft_margin_bits=d.get("kraft_margin_bits"),
            wall_seconds=float(d.get("wall_seconds", 0.0)),
            cost_usd=float(d.get("cost_usd", 0.0)),
            tokens_used=int(d.get("tokens_used", 0)),
            notes=str(d.get("notes", "")),
        )


@dataclass
class RoundReport:
    """Complete multi-metric & provenance summary of a single `SANSession` round."""
    round_idx: int
    status: str
    val_metrics: Dict[str, Any]
    val_screen_mdl_bits: float
    val_confirm_mdl_bits: float
    n_active_features: int
    candidates_tested_this_round: int
    cumulative_candidates_tested: int
    kraft_margin_bits: float
    accepted_feature_ids: List[str] = field(default_factory=list)
    rejected_feature_ids: List[str] = field(default_factory=list)
    questions: List[Question] = field(default_factory=list)
    interventions: List[InterventionRecord] = field(default_factory=list)
    stall_streak: int = 0
    wall_seconds: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "round_idx": int(self.round_idx),
            "status": self.status,
            "val_metrics": dict(self.val_metrics),
            "val_screen_mdl_bits": float(self.val_screen_mdl_bits),
            "val_confirm_mdl_bits": float(self.val_confirm_mdl_bits),
            "n_active_features": int(self.n_active_features),
            "candidates_tested_this_round": int(self.candidates_tested_this_round),
            "cumulative_candidates_tested": int(self.cumulative_candidates_tested),
            "kraft_margin_bits": float(self.kraft_margin_bits),
            "accepted_feature_ids": list(self.accepted_feature_ids),
            "rejected_feature_ids": list(self.rejected_feature_ids),
            "questions": [q.to_dict() for q in self.questions],
            "interventions": [iv.to_dict() for iv in self.interventions],
            "stall_streak": int(self.stall_streak),
            "wall_seconds": round(float(self.wall_seconds), 6),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RoundReport":
        return cls(
            round_idx=int(d["round_idx"]),
            status=str(d["status"]),
            val_metrics=dict(d.get("val_metrics", {})),
            val_screen_mdl_bits=float(d["val_screen_mdl_bits"]),
            val_confirm_mdl_bits=float(d["val_confirm_mdl_bits"]),
            n_active_features=int(d["n_active_features"]),
            candidates_tested_this_round=int(d["candidates_tested_this_round"]),
            cumulative_candidates_tested=int(d["cumulative_candidates_tested"]),
            kraft_margin_bits=float(d["kraft_margin_bits"]),
            accepted_feature_ids=list(d.get("accepted_feature_ids", [])),
            rejected_feature_ids=list(d.get("rejected_feature_ids", [])),
            questions=[Question.from_dict(q) for q in d.get("questions", [])],
            interventions=[InterventionRecord.from_dict(iv) for iv in d.get("interventions", [])],
            stall_streak=int(d.get("stall_streak", 0)),
            wall_seconds=float(d.get("wall_seconds", 0.0)),
        )


__all__ = [
    "FeatureSpec",
    "InterventionRecord",
    "RoundReport",
    "SessionBudget",
    "VALID_SESSION_STATUSES",
]
