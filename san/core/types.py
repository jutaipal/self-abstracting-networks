"""Minimal, paradigm-neutral value containers for Self-Abstracting Networks (SAN).

Design rule:
  - Pure stdlib + NumPy only (zero PyTorch, SciPy, NetworkX, or Autoseed imports).
  - Every field representing an optional capability (rules, uncertainty decomposition,
    description length, residuals, revision history, provenance) defaults to `None` or
    empty so continuous neural models, discrete symbolic models, probabilistic programs,
    and future learning paradigms can interoperate without forced boilerplate.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np


class OptionalDependencyError(ImportError):
    """Raised when an optional specialist dependency (e.g., `autoseed_graph`, `torch`) is absent."""


@dataclass(frozen=True)
class Provenance:
    """Lightweight audit metadata tracking where a model, feature, or rule came from."""
    origin: str = "unknown"
    parent_ids: Tuple[str, ...] = ()
    birth_step: int = 0
    op: str = "init"
    lifecycle_state: str = "active"  # "ephemeral" | "active" | "dormant" | "version_space"
    upstream_ref: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "origin": self.origin,
            "parent_ids": list(self.parent_ids),
            "birth_step": int(self.birth_step),
            "op": self.op,
            "lifecycle_state": self.lifecycle_state,
            "upstream_ref": self.upstream_ref,
            "extra": dict(self.extra),
        }


@dataclass(frozen=True)
class DescriptionLength:
    """Optional Two-Part / Rissanen description length accounting in bits.

    All fields are optional so algorithms that do not compute MDL can omit it cleanly.
    """
    struct_bits: Optional[float] = None
    param_bits: Optional[float] = None
    data_nll_bits: Optional[float] = None
    selection_tax_bits: Optional[float] = None
    notes: str = ""

    @property
    def model_bits(self) -> Optional[float]:
        if self.struct_bits is None and self.param_bits is None:
            return None
        return float((self.struct_bits or 0.0) + (self.param_bits or 0.0))

    @property
    def total_mdl_bits(self) -> Optional[float]:
        if self.data_nll_bits is None:
            return None
        mb = self.model_bits or 0.0
        st = self.selection_tax_bits or 0.0
        return float(mb + self.data_nll_bits + st)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "struct_bits": self.struct_bits,
            "param_bits": self.param_bits,
            "model_bits": self.model_bits,
            "data_nll_bits": self.data_nll_bits,
            "selection_tax_bits": self.selection_tax_bits,
            "total_mdl_bits": self.total_mdl_bits,
            "notes": self.notes,
        }


@dataclass
class UncertaintyEstimate:
    """Optional uncertainty container supporting scalar std, partial, or 4-way decomposition.

    Models need only populate the components they actually estimate; unset fields remain `None`.
    """
    total_std: Optional[np.ndarray] = None
    aleatoric_var: Optional[np.ndarray] = None
    parameter_var: Optional[np.ndarray] = None
    structural_var: Optional[np.ndarray] = None
    ood_score: Optional[np.ndarray] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def resolved_std(self) -> Optional[np.ndarray]:
        if self.total_std is not None:
            return np.asarray(self.total_std, dtype=np.float64)
        parts = [
            np.asarray(v, dtype=np.float64)
            for v in (self.aleatoric_var, self.parameter_var, self.structural_var)
            if v is not None
        ]
        if not parts:
            return None
        tot_var = parts[0].copy()
        for p in parts[1:]:
            tot_var = tot_var + p
        return np.sqrt(np.maximum(tot_var, 0.0))


@dataclass
class Prediction:
    """Pure prediction payload returned by `Predictor.predict` or `OnlineLearner.predict_one`."""
    mean: np.ndarray
    uncertainty: Optional[UncertaintyEstimate] = None
    probs: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


def _to_float64_array(val: Any) -> np.ndarray:
    """Safely convert NumPy arrays, Python scalars/lists, or PyTorch CPU/GPU tensors to float64."""
    if hasattr(val, "detach"):
        val = val.detach()
    if hasattr(val, "cpu"):
        val = val.cpu()
    if hasattr(val, "numpy"):
        val = val.numpy()
    return np.asarray(val, dtype=np.float64)


def coerce_prediction(raw: Any) -> Prediction:
    """Normalize either a `Prediction` object, a `(mean, std)` tuple, or a plain array/tensor/scalar."""
    if isinstance(raw, Prediction):
        return raw
    if isinstance(raw, tuple) and len(raw) >= 2 and not isinstance(raw[0], str):
        mean_arr = _to_float64_array(raw[0])
        std_arr = _to_float64_array(raw[1])
        meta = dict(raw[2]) if len(raw) >= 3 and isinstance(raw[2], dict) else {}
        return Prediction(
            mean=mean_arr,
            uncertainty=UncertaintyEstimate(total_std=std_arr),
            metadata=meta,
        )
    return Prediction(mean=_to_float64_array(raw))


@dataclass
class ResidualPacket:
    """Structured residual handoff between evaluators/adversaries and optional `FeatureProposer`s."""
    kind: str  # "predictive" | "generative" | "joint"
    values: Optional[np.ndarray] = None
    sample_weights: Optional[np.ndarray] = None
    neg_weights: Optional[np.ndarray] = None
    log_odds_real: Optional[np.ndarray] = None
    log_odds_gen: Optional[np.ndarray] = None
    site_attr_pos: Optional[np.ndarray] = None
    site_attr_neg: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CostReport:
    """Actual computational cost accounting (wall-clock, evaluations, escalations, parameters)."""
    wall_seconds: float = 0.0
    n_model_evals: Optional[int] = None
    n_discriminator_calls: Optional[int] = None
    n_params: Optional[int] = None
    tier1_escalation_rate: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "wall_seconds": round(float(self.wall_seconds), 4),
            "n_model_evals": self.n_model_evals,
            "n_discriminator_calls": self.n_discriminator_calls,
            "n_params": self.n_params,
            "tier1_escalation_rate": self.tier1_escalation_rate,
            "extra": dict(self.extra),
        }


@dataclass
class Rule:
    """Optional explicit rule/feature/mechanism descriptor for interpretable models.

    Not all SAN learners need rules; this type provides a common interchange schema when
    models do expose discrete or symbolic structure (ASA, Feature-Keeper, ITSA, Layer-Cake).
    """
    rule_id: str
    kind: str
    description: str = ""
    spec: Dict[str, Any] = field(default_factory=dict)
    polarity: int = 0
    weight: Optional[float] = None
    description_length: Optional[DescriptionLength] = None
    provenance: Provenance = field(default_factory=Provenance)

    @property
    def total_bits(self) -> Optional[float]:
        return None if self.description_length is None else self.description_length.model_bits

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "kind": self.kind,
            "description": self.description,
            "spec": dict(self.spec),
            "polarity": int(self.polarity),
            "weight": self.weight,
            "description_length": (
                None if self.description_length is None else self.description_length.to_dict()
            ),
            "provenance": self.provenance.to_dict(),
        }

    @classmethod
    def from_legacy_rule(cls, legacy: Any) -> "Rule":
        """Convert `adversarial_self_extraction.core.interfaces.Rule` -> `san.core.Rule`."""
        return cls(
            rule_id=str(legacy.rule_id),
            kind=str(legacy.kind),
            description=str(getattr(legacy, "description", "")),
            spec=dict(getattr(legacy, "spec", {})),
            polarity=int(getattr(legacy, "polarity", 0)),
            weight=float(getattr(legacy, "weight", 0.0)),
            description_length=DescriptionLength(
                struct_bits=float(getattr(legacy, "code_bits", 0.0)),
                param_bits=float(getattr(legacy, "param_bits", 0.0)),
            ),
            provenance=Provenance(
                origin="asa_generative",
                parent_ids=tuple(getattr(legacy, "parent_ids", ())),
                birth_step=int(getattr(legacy, "birth_cycle", 0)),
                op=str(getattr(legacy, "lifecycle_op", "emerge")),
            ),
        )


@dataclass
class CandidateProposal:
    """Optional structural edit proposal emitted by a `FeatureProposer`."""
    op: str
    add_rules: List[Rule] = field(default_factory=list)
    remove_rule_ids: List[str] = field(default_factory=list)
    score: float = 0.0
    reason: str = ""
    payload: Any = None  # arbitrary continuous/hybrid/neural candidate object if non-rule-based
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RevisionRecord:
    """Immutable record of a single reversible structural or parameter revision."""
    step: int
    op: str
    accepted: bool
    added_ids: Tuple[str, ...] = ()
    removed_ids: Tuple[str, ...] = ()
    delta_mdl_bits: Optional[float] = None
    gate_name: Optional[str] = None
    reason: str = ""
    checkpoint_id: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": int(self.step),
            "op": self.op,
            "accepted": bool(self.accepted),
            "added_ids": list(self.added_ids),
            "removed_ids": list(self.removed_ids),
            "delta_mdl_bits": self.delta_mdl_bits,
            "gate_name": self.gate_name,
            "reason": self.reason,
            "checkpoint_id": self.checkpoint_id,
            "extra": dict(self.extra),
        }


@dataclass
class RevisionHistory:
    """Append-only audit trail of model revisions supporting provenance and rollback."""
    records: List[RevisionRecord] = field(default_factory=list)

    def append(self, rec: RevisionRecord) -> None:
        self.records.append(rec)

    def accepted(self) -> List[RevisionRecord]:
        return [r for r in self.records if r.accepted]

    def summary(self) -> Dict[str, Any]:
        by_op: Dict[str, int] = {}
        for r in self.records:
            if r.accepted:
                by_op[r.op] = by_op.get(r.op, 0) + 1
        return {
            "n_total": len(self.records),
            "n_accepted": sum(1 for r in self.records if r.accepted),
            "accepted_by_op": by_op,
        }

    def to_list(self) -> List[Dict[str, Any]]:
        return [r.to_dict() for r in self.records]


@dataclass
class AbstractionReport:
    """Uniform, extensible result envelope returned by SAN learners and adapters."""
    method: str
    mode: str
    model: Any
    metrics: Dict[str, Any] = field(default_factory=dict)
    cost: CostReport = field(default_factory=CostReport)
    description_length: Optional[DescriptionLength] = None
    rules: Optional[List[Rule]] = None
    revision_history: RevisionHistory = field(default_factory=RevisionHistory)
    provenance: Provenance = field(default_factory=Provenance)
    backend_result: Any = None

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "mode": self.mode,
            "metrics": dict(self.metrics),
            "cost": self.cost.to_dict(),
            "description_length": (
                None if self.description_length is None else self.description_length.to_dict()
            ),
            "n_rules": None if self.rules is None else len(self.rules),
            "revisions": self.revision_history.summary(),
            "provenance": self.provenance.to_dict(),
        }
