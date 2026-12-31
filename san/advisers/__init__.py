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

from .reasoning_helper import (
    FAILURE_MODE_CATALOG,
    MaturityPolicy,
    ReasoningAudit,
    ReasoningHelperAdviser,
    assess_maturity_policy,
    detect_background_hypersphere,
    detect_heavy_tails,
    detect_localized_rare_pocket,
    load_reasoning_helper_docs,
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
    "FAILURE_MODE_CATALOG",
    "HumanAdviser",
    "LLMAdviser",
    "LLMProvider",
    "LLMResponse",
    "MaturityPolicy",
    "MockLLMProvider",
    "OpenAICompatibleHTTPProvider",
    "OptunaStrategyAdviser",
    "Question",
    "ReasoningAudit",
    "ReasoningHelperAdviser",
    "VALID_ACTION_TYPES",
    "VALID_ADVICE_CATEGORIES",
    "VALID_ADVISER_KINDS",
    "VALID_FEATURE_KINDS",
    "assess_maturity_policy",
    "detect_background_hypersphere",
    "detect_heavy_tails",
    "detect_localized_rare_pocket",
    "load_reasoning_helper_docs",
    "validate_advice_safety",
]
