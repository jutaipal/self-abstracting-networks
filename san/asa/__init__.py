"""`san.asa` — Consolidated Adversarial Self-Abstractor (Generative, Predictive, Joint).

Uses lazy attribute loading so importing `san.asa` or `san.asa.schedules` does not eagerly
pull in PyTorch, SciPy, or scikit-learn unless a specialist backend is accessed.
"""
from __future__ import annotations

import importlib
from typing import Any

_EXPORTS = {
    "ASEConfig": (".generative", "ASEConfig"),
    "ASEResult": (".generative", "ASEResult"),
    "DeepLIFTProposalReport": (".deeplift_proposer", "DeepLIFTProposalReport"),
    "DeepLIFTResidualProposer": (".deeplift_proposer", "DeepLIFTResidualProposer"),
    "FeatureKeeperASA": (".generative", "FeatureKeeperASA"),
    "GenerativeASA": (".generative", "GenerativeASA"),
    "JointASA": (".joint", "JointASA"),
    "JointASAConfig": (".joint", "JointASAConfig"),
    "PredictiveASA": (".predictive", "PredictiveASA"),
    "ProposedSymbolicFeature": (".deeplift_proposer", "ProposedSymbolicFeature"),
    "ResidualCritiqueConv1D": (".deeplift_proposer", "ResidualCritiqueConv1D"),
    "select_deeplift_proposals_kraft_mdl": (".deeplift_proposer", "select_deeplift_proposals_kraft_mdl"),
    "uncertainty_from_discovery_engine": (".predictive", "uncertainty_from_discovery_engine"),
    "PriorController": (".schedules", "PriorController"),
    "SearchSchedule": (".schedules", "SearchSchedule"),
    "StructurePrior": (".schedules", "StructurePrior"),
    "PRIOR_PRESETS": (".schedules", "PRIOR_PRESETS"),
    "PRIOR_FIELD_STATUS": (".schedules", "PRIOR_FIELD_STATUS"),
    "WARP_SCALE_TABLE": (".schedules", "WARP_SCALE_TABLE"),
}


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_name, attr = _EXPORTS[name]
        mod = importlib.import_module(mod_name, __name__)
        return getattr(mod, attr)
    if name in ("deeplift_proposer", "generative", "predictive", "joint", "schedules"):
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module 'san.asa' has no attribute {name!r}")


__all__ = sorted(_EXPORTS.keys())
