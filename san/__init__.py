"""Self-Abstracting Networks (SAN) — Minimal Protocol-First Architecture.

Layers:
  - `san.core`    : Tiny, paradigm-neutral execution & capability protocols + value types (NumPy only).
  - `san.guards`  : Optional, canonical statistical & MDL guards with explicit theory provenance.
  - `san.asa`     : Consolidated Adversarial Self-Abstractor (Generative, Predictive, Joint contract).
  - `san.itsa`    : Inference-Time Self-Abstraction (DynamicReversibleITSA, ITSAEngine, LogitContrastSteerer).
  - `san.autoseed`: Thin optional bridge to independently installable `autoseed_graph`.
  - `san.eval`    : Multi-metric F45 evaluation, strict causal online evaluation, thin GAME adapter.
"""
from __future__ import annotations

from . import core, guards
from .core import SAN_CONTRACT_VERSION

__version__ = "0.1.0"
__all__ = ["SAN_CONTRACT_VERSION", "__version__", "core", "guards"]
