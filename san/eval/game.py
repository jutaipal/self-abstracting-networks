"""Thin GAME (Genomic API for Model Evaluation) Transport Adapter (`san.eval.game`).

Follows `AGENTS.md` GAME interoperability policy:
  - Separates predictors from evaluators; keeps transport thin with ZERO duplicated scientific logic.
  - Native in-process execution is always the default; JSON request handling enables
    localhost HTTP / containerized GAME interoperability and numerical-equivalence verification.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence
import numpy as np

from san.core.protocols import Predictor
from san.core.types import coerce_prediction


class GamePredictorAdapter:
    """Thin native + GAME-JSON transport wrapper for ANY `san.core.Predictor` or callable."""

    def __init__(
        self,
        predictor: Any,
        *,
        name: str = "san_predictor",
        encode_fn: Optional[Callable[[Sequence[Any]], Any]] = None,
    ) -> None:
        if not (isinstance(predictor, Predictor) or callable(predictor)):
            raise TypeError(f"Expected Predictor or callable, got {type(predictor).__name__}")
        self.predictor = predictor
        self.name = str(name)
        self.encode_fn = encode_fn

    def predict_native(self, X: Any) -> np.ndarray:
        """Fast in-process batched prediction (no HTTP/JSON serialization)."""
        X_enc = self.encode_fn(X) if self.encode_fn is not None else X
        raw = self.predictor.predict(X_enc) if isinstance(self.predictor, Predictor) else self.predictor(X_enc)
        return np.asarray(coerce_prediction(raw).mean, dtype=np.float64)

    def handle_game_request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Handle a GAME-compatible JSON prediction request (`{"sequences": [...]}` or `{"inputs": [...]}`)."""
        if "sequences" in payload:
            inputs = payload["sequences"]
        elif "inputs" in payload:
            inputs = payload["inputs"]
        else:
            raise ValueError("GAME payload must contain 'sequences' or 'inputs'.")
        preds = self.predict_native(inputs)
        return {
            "predictor_name": self.name,
            "predictions": preds.tolist(),
            "n_inputs": int(len(inputs)),
        }

    def verify_native_game_equivalence(
        self,
        inputs: Sequence[Any],
        *,
        atol: float = 1e-12,
    ) -> Dict[str, Any]:
        """Verify numerical equivalence between native batched calls and GAME JSON payloads."""
        native = self.predict_native(inputs)
        via_json = np.asarray(
            self.handle_game_request({"inputs": list(inputs)})["predictions"],
            dtype=np.float64,
        )
        max_abs_diff = float(np.max(np.abs(native - via_json))) if native.size else 0.0
        return {
            "equivalent": bool(max_abs_diff <= atol),
            "max_abs_diff": max_abs_diff,
            "atol": float(atol),
        }


__all__ = ["GamePredictorAdapter"]
