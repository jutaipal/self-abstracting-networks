"""`san.eval` — Paradigm-Neutral Evaluation, Strict Causal Online Testing, and GAME Adapter."""
from __future__ import annotations

from .causal import evaluate_online_causal
from .game import GamePredictorAdapter
from .metrics import detect_overfitting_and_memorization, evaluate_generator, evaluate_predictor_f45

__all__ = [
    "GamePredictorAdapter",
    "detect_overfitting_and_memorization",
    "evaluate_generator",
    "evaluate_online_causal",
    "evaluate_predictor_f45",
]
