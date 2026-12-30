"""`san.itsa` — Inference-Time Self-Abstraction (usable across ANY `san.core.Predictor`).

Uses lazy attribute loading so pure-Python/NumPy tools (`LogitContrastSteerer`,
`UniversalVilleSwitch`, `ZeroLabelCollisionRouter`, `ReversePageCUSUM`) do NOT eagerly
import PyTorch.
"""
from __future__ import annotations

import importlib
from typing import Any

_EXPORTS = {
    "DynamicReversibleITSA": (".dynamic", "DynamicReversibleITSA"),
    "HierarchicalTriPermissionITSA": (".hierarchical", "HierarchicalTriPermissionITSA"),
    "InferenceAbstractionArtifact": (".steerer", "InferenceAbstractionArtifact"),
    "LogitContrastSteerer": (".steerer", "LogitContrastSteerer"),
    "CompetingHypothesisGroup": ("inference_self_abstraction.dynamic_reversible_itsa", "CompetingHypothesisGroup"),
    "DynamicMechanism": ("inference_self_abstraction.dynamic_reversible_itsa", "DynamicMechanism"),
    "LearnedComputeAllocator": ("inference_self_abstraction.dynamic_reversible_itsa", "LearnedComputeAllocator"),
    "HierarchicalDormantTree": ("inference_self_abstraction.hierarchical_tri_permission_itsa", "HierarchicalDormantTree"),
    "HierarchicalMechanism": ("inference_self_abstraction.hierarchical_tri_permission_itsa", "HierarchicalMechanism"),
    "OrthogonalPairGroup": ("inference_self_abstraction.hierarchical_tri_permission_itsa", "OrthogonalPairGroup"),
    "discover_correlated_pair_groups": ("inference_self_abstraction.hierarchical_tri_permission_itsa", "discover_correlated_pair_groups"),
    "select_next_query_eig": ("inference_self_abstraction.hierarchical_tri_permission_itsa", "select_next_query_eig"),
    "IckLedgerEntry": ("inference_self_abstraction.itsa_engine", "IckLedgerEntry"),
    "InferenceTimeSelfAbstractor": ("inference_self_abstraction.itsa_engine", "InferenceTimeSelfAbstractor"),
    "ITSAEngine": ("inference_self_abstraction.itsa_engine", "InferenceTimeSelfAbstractor"),
    "SignedAutoseedAnomalyDetector": ("inference_self_abstraction.itsa_engine", "SignedAutoseedAnomalyDetector"),
    "StructuralEdit": ("inference_self_abstraction.itsa_engine", "StructuralEdit"),
    "ReversePageCUSUM": ("san.guards.shift", "ReversePageCUSUM"),
    "UniversalVilleShiftGate": ("san.guards.shift", "UniversalVilleShiftGate"),
    "UniversalVilleSwitch": ("san.guards.shift", "UniversalVilleSwitch"),
    "ZeroLabelCollisionRouter": ("san.guards.shift", "ZeroLabelCollisionRouter"),
}


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_name, attr = _EXPORTS[name]
        mod = importlib.import_module(mod_name, __name__ if mod_name.startswith(".") else None)
        return getattr(mod, attr)
    if name in ("dynamic", "hierarchical", "steerer"):
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module 'san.itsa' has no attribute {name!r}")


__all__ = sorted(_EXPORTS.keys())
