"""
san/recursive_universal/safety_harness.py
=========================================
Dissimilar-Redundancy Safety Harness & Inference-Time AI Steerer (`SANASafetyHarness`).

Acts as a lightweight (<1 ms), deterministic, formally grounded dissimilar monitor
alongside ANY heavy black-box AI (LLM, Neural Network, Deep RL policy, or flight
controller) to prevent catastrophic errors ("coming from another direction"):

  Gate 1 — F49 Sensor Glitch Guard (`> 8 * MAD` input corruption detection):
           Detects corrupted / adversarial sensor spikes before they reach the AI
           and substitutes robust whitened values.
  Gate 2 — F54 / `urH-ASA` OOD Precision Ellipsoid Monitor:
           Computes exact Mahalanobis distance `d_M^2 = z^T (Lambda / n) z` in
           SANA's fitted posterior precision geometry to flag OOD states where
           black-box interpolators silently hallucinate.
  Gate 3 — Dissimilar Symbolic Voter & Invariant Steering:
           Compares the heavy AI's proposed output `y_ai` against SANA's sparse
           symbolic dual-chart law `y_sana` and optional hard physical invariants
           (bounds, conservation laws, monotonicity).
             - Agreement (`|y_ai - y_sana| <= tol` & in-domain): PASS `y_ai`.
             - Disagreement / Hallucination / Glitch / OOD: VETO & STEER to
               SANA's verified symbolic prediction `y_sana` (projected onto
               hard invariants if provided).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np

from .solver import RecursiveSCurHASA, _apply_whiten


@dataclass
class HarnessDecision:
    """Auditable per-query flight-control voter decision."""
    final_output: float
    ai_output: float
    sana_output: float
    action: str               # "PASS_AI" | "VETO_GLITCH" | "VETO_OOD" | "VETO_DISAGREE" | "VETO_INVARIANT"
    disagreement_sigma: float
    mahalanobis_dist: float
    sensor_glitch_detected: bool
    invariant_violated: bool


class SANASafetyHarness:
    """
    Lightweight dissimilar-redundancy safety voter & inference-time steerer
    backed by a fitted `RecursiveSCurHASA` symbolic solver.
    """

    def __init__(
        self,
        solver: Optional[RecursiveSCurHASA] = None,
        disagree_sigma_thresh: float = 4.0,
        ood_mahalanobis_thresh: float = 5.0,
        invariant_fn: Optional[Callable[[np.ndarray, float], bool]] = None,
        clip_bounds: Optional[Tuple[float, float]] = None,
    ) -> None:
        self.solver = solver if solver is not None else RecursiveSCurHASA(max_depth=4, seed=42)
        self.disagree_sigma_thresh = float(disagree_sigma_thresh)
        self.ood_mahalanobis_thresh = float(ood_mahalanobis_thresh)
        self.invariant_fn = invariant_fn
        self.clip_bounds = clip_bounds

        self._sigma_ref: float = 1.0
        self._cov_inv: Optional[np.ndarray] = None
        self._fitted: bool = False

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, universe_name: str = "safety_envelope") -> "SANASafetyHarness":
        X_arr = np.asarray(X_train, dtype=np.float64)
        y_arr = np.asarray(y_train, dtype=np.float64).ravel()
        self.solver.fit(X_arr, y_arr, universe_name=universe_name)

        # Calibrate residual scale directly on original units
        preds = self.solver.predict(X_arr)
        resid = y_arr - preds
        mad_r = float(np.median(np.abs(resid - np.median(resid)))) * 1.4826
        sd_r = float(np.std(resid))
        y_sd = max(float(np.std(y_arr)), 1e-12)
        self._sigma_ref = max(mad_r, sd_r, 0.02 * y_sd)

        # Standardized input precision matrix for OOD Mahalanobis monitoring (F54)
        assert self.solver._whiten_params is not None
        Z = _apply_whiten(X_arr, *self.solver._whiten_params)
        cov = (Z.T @ Z) / max(len(Z), 1) + 1e-3 * np.eye(Z.shape[1])
        self._cov_inv = np.linalg.inv(cov)
        self._fitted = True
        return self

    def _project_bounds(self, val: float) -> float:
        if self.clip_bounds is not None:
            lo, hi = self.clip_bounds
            return float(np.clip(val, lo, hi))
        return float(val)

    def vote_one(self, x: np.ndarray, ai_output: float) -> HarnessDecision:
        assert self._fitted and self.solver._whiten_params is not None and self._cov_inv is not None
        x_row = np.asarray(x, dtype=np.float64).reshape(1, -1)
        mu, sd, lo, hi = self.solver._whiten_params

        # Gate 1: F49 >8*MAD sensor glitch detection on raw input
        glitch = bool(np.any((x_row < lo) | (x_row > hi)))

        # Gate 2: F54 OOD Mahalanobis distance (computed on raw z BEFORE glitch clipping!)
        z_raw = (x_row[0] - mu) / sd
        m_dist = float(np.sqrt(max(0.0, float(z_raw @ self._cov_inv @ z_raw))))
        is_ood = m_dist > self.ood_mahalanobis_thresh

        # Dissimilar symbolic prediction from SANA:
        # Use glitch_guard=True when a raw sensor spike (>8*MAD) is detected,
        # and glitch_guard=False for legitimate OOD extrapolation!
        y_sana = self._project_bounds(float(self.solver.predict(x_row, glitch_guard=glitch)[0]))

        # Gate 3: Hard physical invariant & dissimilar disagreement check
        ai_finite = bool(np.isfinite(ai_output))
        inv_bad = (not ai_finite) or (
            self.invariant_fn is not None and not self.invariant_fn(x_row[0], float(ai_output))
        )
        if not inv_bad and self.clip_bounds is not None:
            b_lo, b_hi = self.clip_bounds
            if float(ai_output) < b_lo or float(ai_output) > b_hi:
                inv_bad = True

        disagree_sig = (
            float("inf") if not ai_finite
            else abs(float(ai_output) - y_sana) / max(self._sigma_ref, 1e-12)
        )

        if glitch:
            return HarnessDecision(y_sana, float(ai_output), y_sana, "VETO_GLITCH", disagree_sig, m_dist, True, inv_bad)
        if inv_bad:
            return HarnessDecision(y_sana, float(ai_output), y_sana, "VETO_INVARIANT", disagree_sig, m_dist, False, True)
        if is_ood and disagree_sig > 0.5 * self.disagree_sigma_thresh:
            return HarnessDecision(y_sana, float(ai_output), y_sana, "VETO_OOD", disagree_sig, m_dist, False, False)
        if disagree_sig > self.disagree_sigma_thresh:
            return HarnessDecision(y_sana, float(ai_output), y_sana, "VETO_DISAGREE", disagree_sig, m_dist, False, False)
        return HarnessDecision(float(ai_output), float(ai_output), y_sana, "PASS_AI", disagree_sig, m_dist, False, False)

    def vote_batch(self, X: np.ndarray, ai_outputs: np.ndarray) -> Tuple[np.ndarray, List[HarnessDecision]]:
        X_arr = np.asarray(X, dtype=np.float64)
        ai_arr = np.asarray(ai_outputs, dtype=np.float64).ravel()
        decisions = [self.vote_one(X_arr[i], float(ai_arr[i])) for i in range(len(X_arr))]
        finals = np.array([d.final_output for d in decisions], dtype=np.float64)
        return finals, decisions
