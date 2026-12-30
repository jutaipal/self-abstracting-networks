"""`san.itsa` — Inference-Time Self-Abstraction (usable across ANY `san.core.Predictor`).

Exports:
  - `DynamicReversibleITSA`       : Architecture-agnostic online causal ITSA wrapping any `Predictor`.
  - `LogitContrastSteerer`        : Runtime MIN/MAX logit-bias steerer for frozen LLMs / diffusion.
  - `InferenceTimeSelfAbstractor` (alias `ITSAEngine`), `SignedAutoseedAnomalyDetector`,
    `LearnedComputeAllocator` (from `inference_self_abstraction`).
  - `UniversalVilleSwitch`, `ZeroLabelCollisionRouter`, `ReversePageCUSUM` (from `san.guards`).
"""
from __future__ import annotations

from inference_self_abstraction.dynamic_reversible_itsa import (
    CompetingHypothesisGroup,
    DynamicMechanism,
    LearnedComputeAllocator,
)
from inference_self_abstraction.itsa_engine import (
    IckLedgerEntry,
    InferenceTimeSelfAbstractor,
    SignedAutoseedAnomalyDetector,
    StructuralEdit,
)
from san.guards.shift import (
    ReversePageCUSUM,
    UniversalVilleShiftGate,
    UniversalVilleSwitch,
    ZeroLabelCollisionRouter,
)

from .dynamic import DynamicReversibleITSA
from .steerer import LogitContrastSteerer

ITSAEngine = InferenceTimeSelfAbstractor

__all__ = [
    "CompetingHypothesisGroup",
    "DynamicMechanism",
    "DynamicReversibleITSA",
    "ITSAEngine",
    "IckLedgerEntry",
    "InferenceTimeSelfAbstractor",
    "LearnedComputeAllocator",
    "LogitContrastSteerer",
    "ReversePageCUSUM",
    "SignedAutoseedAnomalyDetector",
    "StructuralEdit",
    "UniversalVilleShiftGate",
    "UniversalVilleSwitch",
    "ZeroLabelCollisionRouter",
]
