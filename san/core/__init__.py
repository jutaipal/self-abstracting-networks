"""`san.core` — Minimal, paradigm-neutral contracts and value types for SAN.

Strictly stdlib + NumPy only. Explicit rules, uncertainty decompositions, MDL accounting,
priors, and guards are all optional capabilities.
"""
from __future__ import annotations

from .priors import PRIOR_PRESETS, StructurePrior
from .protocols import (
    FeatureProposer,
    Generator,
    HasDescriptionLength,
    HasRules,
    HasUncertainty,
    JointModel,
    Learner,
    OnlineLearner,
    Predictor,
    Reversible,
    SAN_CONTRACT_VERSION,
    capabilities_of,
)
from .types import (
    AbstractionReport,
    CandidateProposal,
    CostReport,
    DescriptionLength,
    OptionalDependencyError,
    Prediction,
    Provenance,
    ResidualPacket,
    RevisionHistory,
    RevisionRecord,
    Rule,
    UncertaintyEstimate,
    coerce_prediction,
)

__all__ = [
    "AbstractionReport",
    "CandidateProposal",
    "CostReport",
    "DescriptionLength",
    "FeatureProposer",
    "Generator",
    "HasDescriptionLength",
    "HasRules",
    "HasUncertainty",
    "JointModel",
    "Learner",
    "OnlineLearner",
    "OptionalDependencyError",
    "PRIOR_PRESETS",
    "Prediction",
    "Predictor",
    "Provenance",
    "ResidualPacket",
    "Reversible",
    "RevisionHistory",
    "RevisionRecord",
    "Rule",
    "SAN_CONTRACT_VERSION",
    "StructurePrior",
    "UncertaintyEstimate",
    "capabilities_of",
    "coerce_prediction",
]
