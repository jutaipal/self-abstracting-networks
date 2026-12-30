"""Anytime Kraft, Effective-Rank, Covering-Net, and Law-2 Warp Selection Guards.

Pure stdlib + NumPy implementations.

Formal Theory vs. Tested Implementation:
  - `kraft_weight` & `kraft_selection_bits`:
      Formally verified telescoping Kraft sum `sum_{t>=1} 1/(t(t+1)) = 1` and anytime FWER <= alpha
      (`inference-time-self-abstraction`: `proofs/PingPongAndFluidCrystal.lean`).
      Python implementation is exact floating-point arithmetic.
  - `kraft_warp_margin_bits`:
      Formally verified Law-2 Zero-Val-Peeking warp accounting: internal train-only search pays 0
      validation multiplicity; only `K_out` crystallized endpoints are gated on unwarped validation
      (`inference-time-self-abstraction`: `proofs/WormholeFluidAndRoleTheory.lean`, Laws 1-3).
  - `effective_candidate_rank` & `kraft_residual_selection_bits`:
      Participation-ratio effective rank `M_eff = (tr G)^2 / ||G||_F^2` and non-double-counting
      residual surcharge subtracting `delta_struct_bits` already paid in Two-Part MDL
      (`adversarial-self-extraction` Phase 6; empirically tested; heuristic correlation correction,
      NOT a substitute for an exact covering-net proof when candidate tails are heavy).
  - `CoveringNetKraftGate`:
      Formally verified epsilon-covering-net union-bound tightening `log2(M) -> log2(N_cov)`
      (`inference-time-self-abstraction`: `proofs/RegimeAndSingularPhaseTheory.lean`, Theorems 15-16).
      Python implementation builds a greedy correlation covering net strictly from feature matrix `X`
      (zero labels).
"""
from __future__ import annotations

import math
from typing import Any, List
import numpy as np


def kraft_weight(t: int) -> float:
    """Universal telescoping Kraft weight `w_t = 1 / (t * (t + 1))`, summing to 1 over t >= 1."""
    t_i = max(1, int(t))
    return 1.0 / float(t_i * (t_i + 1))


def kraft_selection_bits(n_candidates: float, round_step: int, alpha: float = 0.05) -> float:
    """Exact anytime Telescoping Kraft selection surcharge in TOTAL bits:
        `s_t = log2(2 * M_t / (alpha * w_t))`, `w_t = 1 / (t * (t + 1))`.
    """
    return math.log2(
        2.0 * max(float(n_candidates), 1.0) / max(float(alpha) * kraft_weight(round_step), 1e-12)
    )


def kraft_warp_margin_bits(k_out: int, warp_idx: int, alpha_warp: float = 0.05) -> float:
    """Law-2 Zero-Val-Peeking Telescoping Kraft margin for gating `k_out` warp endpoints:
        `tau(k_out, k) = log2(2 * k_out * k * (k + 1) / alpha_warp)`.
    """
    k_o = max(1, int(k_out))
    k = max(1, int(warp_idx))
    a = min(max(float(alpha_warp), 1e-9), 0.999)
    return float(math.log2(2.0 * k_o * k * (k + 1) / a))


def effective_candidate_rank(score_mat: Any) -> float:
    """Participation-ratio effective number of independent candidates `M_eff` in `[1, M]`:
        `M_eff = (tr(G))^2 / ||G||_F^2`,
    where `G` is the normalized correlation matrix of candidate columns `(N, M)`.
    """
    X = np.asarray(score_mat, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] <= 1 or X.shape[0] <= 1:
        return 1.0
    Xc = X - np.mean(X, axis=0, keepdims=True)
    stds = np.std(Xc, axis=0)
    keep = stds > 1e-10
    if int(np.sum(keep)) <= 1:
        return 1.0
    Xn = Xc[:, keep] / stds[keep][None, :]
    G = (Xn.T @ Xn) / float(Xn.shape[0])
    tr = float(np.trace(G))
    frob2 = float(np.sum(G * G))
    if frob2 <= 1e-15:
        return 1.0
    return float(np.clip((tr * tr) / frob2, 1.0, float(X.shape[1])))


def kraft_residual_selection_bits(
    m_eff: float,
    round_step: int,
    delta_struct_bits: float = 0.0,
    alpha: float = 0.05,
) -> float:
    """Non-double-counting Residual Effective-Rank Kraft Surcharge:
        `s_t^res = max(0, log2(2 * M_eff / (alpha * w_t)) - max(0, delta_struct_bits))`.
    """
    full_bits = kraft_selection_bits(m_eff, round_step, alpha=alpha)
    paid_struct = max(0.0, float(delta_struct_bits))
    return max(0.0, full_bits - paid_struct)


class CoveringNetKraftGate:
    """Correlated epsilon-covering-net Kraft guard (Wall 5, Theorems 15-16).

    Compresses an `M`-candidate correlated search space into `N_cov <= M` representative
    indices strictly from unlabeled feature matrix `X` so Kraft selection pays
    `log2(2 * N_cov * k * (k + 1) / alpha)` instead of `log2(M)`.
    """

    def __init__(self, corr_thresh: float = 0.85, alpha: float = 0.05) -> None:
        if not (0.0 < float(corr_thresh) <= 1.0):
            raise ValueError(f"corr_thresh must be in (0, 1], got {corr_thresh}")
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.corr_thresh = float(corr_thresh)
        self.alpha = float(alpha)
        self.rep_indices_: List[int] = []
        self.n_ambient_: int = 0

    def fit_from_features(self, X: Any) -> "CoveringNetKraftGate":
        """Build greedy correlation covering net strictly from feature matrix `X` (zero labels).

        Zero-variance (constant) columns are treated as degenerate and collapsed together
        rather than inflating `N_cov`.
        """
        Xm = np.asarray(X, dtype=np.float64)
        Xc = Xm - np.mean(Xm, axis=0, keepdims=True)
        raw_sd = np.std(Xc, axis=0)
        const_mask = raw_sd <= 1e-12
        sd = np.where(const_mask, 1.0, raw_sd)
        Xn = Xc / sd[None, :]
        corr = (Xn.T @ Xn) / max(len(Xm), 1)
        if np.any(const_mask):
            idx = np.where(const_mask)[0]
            corr[np.ix_(idx, idx)] = 1.0
        np.fill_diagonal(corr, 1.0)
        return self.fit_from_corr(corr)

    def fit_from_corr(self, corr_matrix: Any) -> "CoveringNetKraftGate":
        corr = np.asarray(corr_matrix, dtype=np.float64)
        M = corr.shape[0]
        covered = np.zeros(M, dtype=bool)
        reps: List[int] = []
        for i in range(M):
            if not covered[i]:
                reps.append(i)
                covered[np.abs(corr[i]) >= self.corr_thresh] = True
        self.rep_indices_ = reps
        self.n_ambient_ = M
        return self

    def threshold_bits(self, round_idx: int = 1) -> float:
        """Anytime telescoping Kraft threshold in bits over the covering net."""
        k = max(1, int(round_idx))
        n_cov = max(1, len(self.rep_indices_))
        return float(math.log2(2.0 * n_cov * k * (k + 1) / self.alpha))

    def union_threshold_bits(self, round_idx: int = 1) -> float:
        k = max(1, int(round_idx))
        m = max(1, self.n_ambient_)
        return float(math.log2(2.0 * m * k * (k + 1) / self.alpha))


__all__ = [
    "CoveringNetKraftGate",
    "effective_candidate_rank",
    "kraft_residual_selection_bits",
    "kraft_selection_bits",
    "kraft_warp_margin_bits",
    "kraft_weight",
]
