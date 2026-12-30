"""Minimal structural protocols for Self-Abstracting Networks (SAN).

Key architectural principles:
  1. Structural subtyping (`typing.Protocol`): NO learner is ever forced to inherit
     from a SAN base class. Any existing or future continuous, discrete, neural,
     symbolic, or hybrid model participates simply by exposing the needed methods.
  2. Strict causal separation: prediction (`Predictor.predict`, `OnlineLearner.predict_one`)
     is strictly separated from observation (`observe`) and learning/revision (`fit`, `revise`)
     so future-information leakage is structurally prevented.
  3. Optional capabilities: rules, uncertainty decomposition, MDL accounting,
     reversibility, and feature proposal are independent opt-in protocols rather than
     mandatory fields on every learner.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Protocol, Sequence, runtime_checkable
import numpy as np

from .types import (
    CandidateProposal,
    DescriptionLength,
    Prediction,
    ResidualPacket,
    Rule,
)

SAN_CONTRACT_VERSION = "0.1"


# ---------------------------------------------------------------------------
# Core execution protocols (paradigm-neutral)
# ---------------------------------------------------------------------------
@runtime_checkable
class Predictor(Protocol):
    """Pure predictive interface. MUST NOT mutate model state or consume labels."""

    def predict(self, X: Any) -> Any:
        """Return predictions (a `Prediction`, `(mean, std)` tuple, or NumPy array)."""
        ...


@runtime_checkable
class Generator(Protocol):
    """Pure generative interface. MUST NOT mutate model state or copy training samples."""

    def sample(self, n: int, rng: np.random.Generator) -> Sequence[Any]:
        """Draw `n` synthetic observations."""
        ...

    def log_prob_bits(self, samples: Sequence[Any]) -> np.ndarray:
        """Return per-sample negative log2-probability `-log2 P_M(x)` in bits, shape `(N,)`."""
        ...


@runtime_checkable
class OnlineLearner(Protocol):
    """Strictly causal online / inference-time learner.

    Causal invariant:
      - `predict_one(x)` is evaluated strictly BEFORE observing `y` and MUST NOT
        consume future labels or mutate persistent episode parameters.
      - `observe(x, y)` incorporates the realized outcome.
      - `revise()` applies or checks for structural revisions (may be a no-op if
        revisions are applied inside `observe`, returning events/records).
    """

    def predict_one(self, x: Any) -> Any:
        ...

    def observe(self, x: Any, y: Any) -> Any:
        ...

    def revise(self) -> Any:
        ...

    def start_episode(self) -> None:
        ...


@runtime_checkable
class Learner(Protocol):
    """Minimal offline learning protocol (intentionally unconstrained signature)."""

    def fit(self, *args: Any, **kwargs: Any) -> Any:
        ...


# ---------------------------------------------------------------------------
# Optional capability protocols (opt-in; never required for all learners)
# ---------------------------------------------------------------------------
@runtime_checkable
class HasRules(Protocol):
    """Optional capability for models exposing explicit interpretable rules/mechanisms."""

    def get_rules(self) -> Sequence[Rule]:
        ...


@runtime_checkable
class HasUncertainty(Protocol):
    """Optional capability for models producing calibrated or decomposed uncertainty."""

    def predict_with_uncertainty(self, X: Any) -> Prediction:
        ...


@runtime_checkable
class HasDescriptionLength(Protocol):
    """Optional capability for models reporting explicit Two-Part / Rissanen MDL."""

    def description_length(self, data: Any = None) -> DescriptionLength:
        ...


@runtime_checkable
class Reversible(Protocol):
    """Optional capability supporting explicit snapshot checkpoints and rollback."""

    def checkpoint(self) -> Any:
        ...

    def rollback(self, snapshot: Any) -> None:
        ...


@runtime_checkable
class FeatureProposer(Protocol):
    """Optional composition seam: propose candidate features, rules, or modules from residuals.

    Allows `autoseed_graph`, Feature-Keeper, FQW-JTH, EKI, or any unfamiliar new algorithm
    to compose with ASA or ITSA without rewriting internals.
    """

    def propose(
        self,
        data: Any,
        residuals: Optional[ResidualPacket] = None,
        current_rules: Sequence[Rule] = (),
    ) -> Sequence[CandidateProposal]:
        ...


@runtime_checkable
class JointModel(Predictor, Generator, Protocol):
    """Optional contract for genuine Joint ASA research: a single model supporting BOTH
    generative density/sampling `P_M(X)` and predictive mapping `P_M(Y | X)`.
    """

    def fit_joint(
        self,
        X_train: Any,
        y_train: Any,
        *,
        rules: Optional[Sequence[Rule]] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> "JointModel":
        ...


def capabilities_of(obj: Any) -> Dict[str, bool]:
    """Inspect which core and optional SAN protocols an arbitrary object satisfies."""
    return {
        "predictor": isinstance(obj, Predictor),
        "generator": isinstance(obj, Generator),
        "online_learner": isinstance(obj, OnlineLearner),
        "learner": isinstance(obj, Learner),
        "has_rules": isinstance(obj, HasRules),
        "has_uncertainty": isinstance(obj, HasUncertainty),
        "has_description_length": isinstance(obj, HasDescriptionLength),
        "reversible": isinstance(obj, Reversible),
        "feature_proposer": isinstance(obj, FeatureProposer),
        "joint_model": isinstance(obj, JointModel),
    }
