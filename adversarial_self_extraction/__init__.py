"""Adversarial Self-Extraction (ASE): domain-agnostic interpretable generative discovery."""
from .core.engine import ASEConfig, ASEResult, AdversarialSelfExtractor
from .core.priors import PRIOR_PRESETS, PriorController, StructurePrior

__all__ = [
    "ASEConfig",
    "ASEResult",
    "AdversarialSelfExtractor",
    "PRIOR_PRESETS",
    "PriorController",
    "StructurePrior",
]
