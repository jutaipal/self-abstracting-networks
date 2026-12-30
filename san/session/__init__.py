"""`san.session` — Persistent, Externally Steerable, Multi-Round SAN Session Interface.

Pure stdlib + NumPy; 100% JSON-serializable state for pause/resume, asynchronous human
consultation, checkpoint/rollback, and exact deterministic continuation.
"""
from __future__ import annotations

from .engine import SANSession, SESSION_SCHEMA_VERSION, eval_feature_spec, make_feature_spec
from .types import (
    FeatureSpec,
    InterventionRecord,
    RoundReport,
    SessionBudget,
    VALID_SESSION_STATUSES,
)

__all__ = [
    "FeatureSpec",
    "InterventionRecord",
    "RoundReport",
    "SANSession",
    "SESSION_SCHEMA_VERSION",
    "SessionBudget",
    "VALID_SESSION_STATUSES",
    "eval_feature_spec",
    "make_feature_spec",
]
