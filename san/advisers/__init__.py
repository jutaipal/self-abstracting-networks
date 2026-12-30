"""`san.advisers` — Common Adviser Protocol & Optional Built-in Advisers.

Pure stdlib + NumPy by default; `optuna`, `ortools`, and external LLM HTTP providers are
strictly optional.
"""
from __future__ import annotations

from .builtin import (
    AlgorithmicAdviser,
    CPSATCombinatorialAdviser,
    CompositeAdviser,
    HumanAdviser,
    LLMAdviser,
    LLMProvider,
    LLMResponse,
    MockLLMProvider,
    OpenAICompatibleHTTPProvider,
    OptunaStrategyAdviser,
)
from .protocol import (
    Advice,
    AdviceAction,
    Adviser,
    AdviserBudget,
    AdviserCapabilities,
    Question,
    VALID_ACTION_TYPES,
    VALID_ADVICE_CATEGORIES,
    VALID_ADVISER_KINDS,
    VALID_FEATURE_KINDS,
    validate_advice_safety,
)

__all__ = [
    "Advice",
    "AdviceAction",
    "Adviser",
    "AdviserBudget",
    "AdviserCapabilities",
    "AlgorithmicAdviser",
    "CPSATCombinatorialAdviser",
    "CompositeAdviser",
    "HumanAdviser",
    "LLMAdviser",
    "LLMProvider",
    "LLMResponse",
    "MockLLMProvider",
    "OpenAICompatibleHTTPProvider",
    "OptunaStrategyAdviser",
    "Question",
    "VALID_ACTION_TYPES",
    "VALID_ADVICE_CATEGORIES",
    "VALID_ADVISER_KINDS",
    "VALID_FEATURE_KINDS",
    "validate_advice_safety",
]
