"""Self-Abstracting Networks (SAN) — Minimal Protocol-First Architecture.

Layers:
  - `san.core`    : Tiny, paradigm-neutral execution & capability protocols + value types (NumPy only).
  - `san.guards`  : Optional, canonical statistical & MDL guards with explicit theory provenance.
  - `san.asa`     : Consolidated Adversarial Self-Abstractor (Generative, Predictive, Joint contract).
  - `san.itsa`    : Inference-Time Self-Abstraction (DynamicReversibleITSA, ITSAEngine, LogitContrastSteerer).
  - `san.autoseed`: Thin optional bridge to independently installable `autoseed_graph`.
  - `san.eval`    : Multi-metric F45 evaluation, strict causal online evaluation, thin GAME adapter.

Specialists are imported lazily so `import san` stays lightweight and zero-torch.
"""
from __future__ import annotations

import importlib
from typing import Any

from . import core, guards
from .core import SAN_CONTRACT_VERSION

__version__ = "0.1.0"
_LAZY_SUBMODULES = {"asa", "itsa", "autoseed", "eval"}


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module 'san' has no attribute {name!r}")


__all__ = [
    "SAN_CONTRACT_VERSION",
    "__version__",
    "asa",
    "autoseed",
    "core",
    "eval",
    "guards",
    "itsa",
]
