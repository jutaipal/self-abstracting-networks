"""Self-Abstracting Networks (SAN) — Minimal Protocol-First Architecture.

Layers:
  - `san.core`    : Tiny, paradigm-neutral execution & capability protocols + value types (NumPy only).
  - `san.guards`  : Optional, canonical statistical & MDL guards with explicit theory provenance.
  - `san.asa`     : Consolidated Adversarial Self-Abstractor (Generative, Predictive, Joint contract).
  - `san.itsa`    : Inference-Time Self-Abstraction (DynamicReversibleITSA, HierarchicalTriPermissionITSA,
                    ITSAEngine, LogitContrastSteerer).
  - `san.autoseed`: Thin optional bridge to independently installable `autoseed_graph`.
  - `san.eval`    : Multi-metric F45 evaluation, strict causal online evaluation, thin GAME adapter.
  - `san.advisers`: Optional common Adviser protocol (Algorithmic, Optuna ask/tell, OR-Tools CP-SAT,
                    budget-guarded LLM APIs + MockLLMProvider, asynchronous HumanAdviser, Composite).
  - `san.session` : Optional persistent, externally steerable multi-round SANSession (step/run,
                    ask/tell, pause/resume, JSON save/load, checkpoint/rollback, independent Kraft gate).
  - `san.visionary`: Optional stall-triggered sparse beyond-horizon escape solver (PriorEffortField,
                    vague-vision vMF cone + Warp-11 sparse jumper + Kraft-accounted Destructor).
  - `san.hasa`    : External H-ASA (Hierarchical Adversarial Self-Abstractor) sitting strictly
                    OUTSIDE the inner ASA loop (Tier 0 Auftragstaktik/Kraft/Overfit gates,
                    Tier 1 reasoning_helper router, Tier 2A/2B/2C/2D specialists + Parallel EKI,
                    Tier 3 Crystal <-> Fluid consolidation).

  - `san.fhs`     : Opt-in Functional Hypersphere Subtraction (function-space noise subtraction,
                    anisotropic gradient/Hessian operators, graph reconstruction, recursive Meta-FHS).

Specialists are imported lazily so `import san` stays lightweight and zero-torch.
"""
from __future__ import annotations

import importlib
from typing import Any

from . import core, guards
from .core import SAN_CONTRACT_VERSION

__version__ = "1.0.0-rc1"
_LAZY_SUBMODULES = {"advisers", "asa", "autoseed", "eval", "fhs", "hasa", "itsa", "session", "visionary"}


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module 'san' has no attribute {name!r}")


__all__ = [
    "SAN_CONTRACT_VERSION",
    "__version__",
    "advisers",
    "asa",
    "autoseed",
    "core",
    "eval",
    "fhs",
    "guards",
    "hasa",
    "itsa",
    "session",
    "visionary",
]
