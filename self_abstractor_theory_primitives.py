"""Consolidated Theory Primitives for Unified Self-Abstractor API.

Pure NumPy/stdlib implementations of the Lean-4-verified primitives across
`inference-time-self-abstraction` (75 theorems) and `music-kolmogorov-wormhole`
(34 theorems), designed as strictly opt-in, composable building blocks that NEVER
alter default `run_self_abstractor(...)` behavior:

  1. `conformal_hypersphere_denoise`: Conformal soft-thresholded hypersphere
     noise-push-out (`l1_soft` | `l2_ball`, WormholeTheory Part 9) to zero
     rectified noise leakage before selection or crystallization.
  2. `UniversalVilleSwitch`: Exact anytime Ville mixture-martingale e-process
     (Wall 2, `RegimeAndSingularPhaseTheory.lean` Theorems 1-6) combining K-regime
     prototypes and causal shadow-TTT predictors with zero time union-bound tax
     (`hard_ville_triggered` & `bayes_shift_weight`).
  3. `SpectralRLCTPhaseSwitch`: Non-isotropic spectral effective-dimension &
     singular Watanabe RLCT Fluid-vs-Crystal phase selector (Wall 6, Theorems 7-14).
  4. `CoveringNetKraftGate`: Correlated epsilon-covering-net Kraft guard
     (Wall 5, Theorems 15-16) tightening naive log2(M) union bounds to log2(N_cov).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _conformal_quantile(samples: np.ndarray, alpha: float) -> float:
    s = np.asarray(samples, dtype=np.float64).ravel()
    n = len(s)
    if n == 0:
        return 0.0
    q = min(1.0, math.ceil((n + 1) * (1.0 - float(alpha))) / float(n))
    return float(np.quantile(s, q, method="higher" if q < 1.0 else "linear"))


def conformal_hypersphere_denoise(
    values: Any,
    null_values: Optional[Any] = None,
    se: Optional[Any] = None,
    alpha: float = 0.05,
    mode: str = "l1_soft",
) -> Dict[str, Any]:
    """Conformal hypersphere noise-push-out (`music-kolmogorov-wormhole` Part 9).

    Zeroes noise inside the conformal `(1 - alpha)` null shell (`l1_soft` per-coordinate
    soft thresholding or `l2_ball` radial shrinkage) while preserving strong signals.
    """
    arr = np.asarray(values, dtype=np.float64)
    orig_shape = arr.shape
    flat = arr.ravel()
    D = len(flat)
    if D == 0:
        return {
            "compressed": arr.copy(),
            "nonzero_mask": np.zeros(orig_shape, dtype=bool),
            "n_zeroed": 0,
            "n_nonzero": 0,
            "compression_ratio": 1.0,
            "tau": 0.0,
        }
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")

    if null_values is not None:
        nv = np.asarray(null_values, dtype=np.float64).reshape(-1, D)
        if mode == "l2_ball":
            tau = max(0.0, _conformal_quantile(np.linalg.norm(nv, axis=1), alpha))
            v_norm = float(np.linalg.norm(flat))
            scale = max(0.0, 1.0 - tau / max(v_norm, 1e-12)) if v_norm > 0.0 else 0.0
            comp = flat * scale
        elif mode == "l1_soft":
            sd = np.maximum(np.std(nv, axis=0), 1e-8)
            z_tau = max(0.0, _conformal_quantile(np.max(np.abs(nv) / sd[None, :], axis=1), alpha))
            tau_vec = z_tau * sd
            comp = np.sign(flat) * np.maximum(0.0, np.abs(flat) - tau_vec)
            tau = float(np.mean(tau_vec))
        else:
            raise ValueError(f"Unknown mode={mode!r}; expected 'l1_soft' or 'l2_ball'")
    elif se is not None:
        se_flat = np.asarray(se, dtype=np.float64).ravel()
        if len(se_flat) == 1:
            se_flat = np.full(D, float(se_flat[0]), dtype=np.float64)
        if len(se_flat) != D:
            raise ValueError(f"se length {len(se_flat)} != values length {D}")
        z_univ = math.sqrt(2.0 * math.log(max(2.0, float(D)) / max(float(alpha), 1e-9)))
        if mode == "l2_ball":
            tau = z_univ * float(np.linalg.norm(se_flat)) / math.sqrt(float(D))
            v_norm = float(np.linalg.norm(flat))
            scale = max(0.0, 1.0 - tau / max(v_norm, 1e-12)) if v_norm > 0.0 else 0.0
            comp = flat * scale
        elif mode == "l1_soft":
            tau_vec = z_univ * se_flat
            comp = np.sign(flat) * np.maximum(0.0, np.abs(flat) - tau_vec)
            tau = float(np.mean(tau_vec))
        else:
            raise ValueError(f"Unknown mode={mode!r}; expected 'l1_soft' or 'l2_ball'")
    else:
        raise ValueError("Provide either `null_values` or `se`.")

    comp_arr = comp.reshape(orig_shape)
    nz = np.abs(comp_arr) > 0.0
    return {
        "compressed": comp_arr,
        "nonzero_mask": nz,
        "n_zeroed": int(D - np.sum(nz)),
        "n_nonzero": int(np.sum(nz)),
        "compression_ratio": float(np.sum(nz)) / float(D),
        "tau": float(tau),
    }


class UniversalVilleSwitch:
    """Exact anytime Ville mixture-martingale e-process for online shift detection (Wall 2).

    Maintains cumulative log-likelihood ratios for `K` strictly causal alternative predictors
    (e.g., Discovery-learned regime prototypes and/or a causal shadow-TTT predictor) against
    the stationary null model `H_0`:

        M_t = sum_{k=1}^K pi_k * prod_{tau=1}^t [ P_k(y_tau | F_{tau-1}) / P_0(y_tau | F_{tau-1}) ].

    Because every `P_k` is `F_{t-1}`-measurable, `E_{H_0}[M_t] == 1` for all `t >= 1`, so
    Ville's inequality guarantees `P_{H_0}(exists t >= 1: M_t >= 1/alpha) <= alpha` with ZERO
    union-bound penalty across time `t`!
    """

    def __init__(self, n_alts: int, prior_weights: Optional[Sequence[float]] = None) -> None:
        if n_alts < 1:
            raise ValueError(f"n_alts must be >= 1, got {n_alts}")
        self.n_alts = int(n_alts)
        if prior_weights is None:
            w = np.full(self.n_alts, 1.0 / self.n_alts, dtype=np.float64)
        else:
            w = np.asarray(prior_weights, dtype=np.float64).ravel()
            if len(w) != self.n_alts or np.any(w <= 0.0):
                raise ValueError("prior_weights must have length n_alts and strictly positive entries")
            w = w / float(np.sum(w))
        self.prior_weights = w
        self.log_prior = np.log(w)
        self.cum_log_lr = np.zeros(self.n_alts, dtype=np.float64)
        self.n_steps = 0
        self.ever_triggered_at_: Optional[int] = None

    def reset(self) -> None:
        self.cum_log_lr[:] = 0.0
        self.n_steps = 0
        self.ever_triggered_at_ = None

    def update_discrete(self, p0_obs: float, alt_p_obs: Sequence[float]) -> float:
        """Update with observed-event probabilities under H_0 and each causal alternative."""
        p0 = max(float(p0_obs), 1e-12)
        pa = np.clip(np.asarray(alt_p_obs, dtype=np.float64).ravel(), 1e-12, 1.0)
        if len(pa) != self.n_alts:
            raise ValueError(f"Expected {self.n_alts} alt probs, got {len(pa)}")
        self.cum_log_lr += np.log(pa) - math.log(p0)
        self.n_steps += 1
        return self.log_martingale_nats()

    def update_gaussian(self, y_obs: float, mu0: float, alt_mus: Sequence[float], sigma0: float) -> float:
        """Update with observed scalar `y_obs` under Gaussian H_0(mu0, sigma0^2) and causal alts."""
        s2 = max(float(sigma0) ** 2, 1e-12)
        ma = np.asarray(alt_mus, dtype=np.float64).ravel()
        if len(ma) != self.n_alts:
            raise ValueError(f"Expected {self.n_alts} alt means, got {len(ma)}")
        ll0 = -((float(y_obs) - float(mu0)) ** 2) / (2.0 * s2)
        lla = -((float(y_obs) - ma) ** 2) / (2.0 * s2)
        self.cum_log_lr += lla - ll0
        self.n_steps += 1
        return self.log_martingale_nats()

    def log_martingale_nats(self) -> float:
        """Current `ln M_t` (nats)."""
        mx = float(np.max(self.cum_log_lr))
        return float(mx + math.log(max(float(np.sum(self.prior_weights * np.exp(self.cum_log_lr - mx))), 1e-300)))

    def log2_martingale_bits(self) -> float:
        return self.log_martingale_nats() / math.log(2.0)

    def hard_ville_triggered(self, alpha: float = 0.02) -> bool:
        """True iff the anytime Ville threshold `M_t >= 1 / alpha` has been crossed."""
        thresh = math.log(1.0 / max(float(alpha), 1e-12))
        if self.log_martingale_nats() >= thresh:
            if self.ever_triggered_at_ is None:
                self.ever_triggered_at_ = self.n_steps
            return True
        return self.ever_triggered_at_ is not None

    def bayes_shift_weight(self, prior_shift: float = 0.02) -> float:
        """Exact causal Bayesian posterior probability of shift `P(H_1 | F_t)`."""
        pi = max(1e-9, min(1.0 - 1e-9, float(prior_shift)))
        log_odds = math.log(pi / (1.0 - pi)) + self.log_martingale_nats()
        return float(1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, log_odds)))))

    def posterior_alt_weights(self) -> np.ndarray:
        """Normalized Bayesian posterior weights across the `K` alternatives inside `H_1`."""
        z = self.log_prior + self.cum_log_lr
        z -= float(np.max(z))
        e = np.exp(z)
        return e / float(np.sum(e))


class SpectralRLCTPhaseSwitch:
    """Anisotropic spectral effective-dimension & singular Watanabe RLCT phase switch (Wall 6).

    Balances the two opposing real-world corrections to Problem 2's isotropic regular boundary:
      - Covariate correlation reduces Fluid's log-det complexity (`d_eff < d`, pulling toward Fluid).
      - Model singularity (`lambda_RLCT < s/2`) reduces Crystal's volume tax (pulling toward Crystal).
    """

    @staticmethod
    def spectral_fluid_complexity(
        X: Any,
        tau2: float,
        sigma2: float = 1.0,
    ) -> Dict[str, float]:
        """Compute exact spectral Fluid complexity `0.5 * sum_j log2(1 + tau^2 * eig_j(X^T X) / sigma^2)`
        and effective dimension `d_eff` relative to a trace-matched isotropic spectrum."""
        Xm = np.asarray(X, dtype=np.float64)
        n, d = Xm.shape
        G = Xm.T @ Xm
        eigvals = np.maximum(np.linalg.eigvalsh(G), 0.0)
        snr_j = (float(tau2) / max(float(sigma2), 1e-12)) * eigvals
        c_spec_bits = 0.5 * float(np.sum(np.log2(1.0 + snr_j)))
        mean_snr = float(np.mean(snr_j)) if d > 0 else 0.0
        c_iso_bits = 0.5 * d * math.log2(1.0 + mean_snr) if d > 0 else 0.0
        d_eff = float(np.sum(np.log1p(snr_j)) / max(math.log1p(mean_snr), 1e-12)) if mean_snr > 0 else 0.0
        return {
            "fluid_spectral_bits": c_spec_bits,
            "fluid_isotropic_bits": c_iso_bits,
            "d_ambient": float(d),
            "d_eff": d_eff,
            "correlation_savings_bits": float(c_iso_bits - c_spec_bits),
        }

    @staticmethod
    def select_phase(
        X: Any,
        s_selected: int,
        tau2_fluid: float,
        sigma2: float = 1.0,
        selection_bits: Optional[float] = None,
        rlct: Optional[float] = None,
        switch_overhead_bits: float = 1.0,
    ) -> Dict[str, Any]:
        """Select between `'fluid'` and `'crystal'` using spectral `d_eff` + optional Watanabe RLCT."""
        Xm = np.asarray(X, dtype=np.float64)
        n, d = Xm.shape
        fl = SpectralRLCTPhaseSwitch.spectral_fluid_complexity(Xm, tau2=tau2_fluid, sigma2=sigma2)
        s = max(0, min(int(s_selected), d))
        if selection_bits is None:
            sel_b = float(math.log2(math.comb(d, s))) if 0 < s < d else 0.0
        else:
            sel_b = float(selection_bits)
        eff_half_dim = float(rlct) if rlct is not None else 0.5 * float(s)
        c_crys_bits = eff_half_dim * math.log2(max(float(n), 2.0)) + sel_b
        c_fl_bits = fl["fluid_spectral_bits"] + float(switch_overhead_bits)
        choice = "fluid" if c_fl_bits < c_crys_bits else "crystal"
        return {
            "choice": choice,
            "fluid_total_bits": c_fl_bits,
            "crystal_total_bits": c_crys_bits,
            "margin_bits": float(c_crys_bits - c_fl_bits),
            "d_eff": fl["d_eff"],
            "effective_rlct": eff_half_dim,
            "selection_bits": sel_b,
        }


class CoveringNetKraftGate:
    """Correlated epsilon-covering-net Kraft guard (Wall 5, Theorems 15-16).

    Compresses an `M`-candidate correlated search space into `N_cov <= M` representative
    indices so Kraft selection pays `log2(2 * N_cov * k * (k+1) / alpha)` instead of `log2(M)`.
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
        """Build greedy correlation covering net strictly from feature matrix `X` (zero labels!)."""
        Xm = np.asarray(X, dtype=np.float64)
        Xc = Xm - np.mean(Xm, axis=0, keepdims=True)
        sd = np.maximum(np.std(Xc, axis=0, keepdims=True), 1e-12)
        Xn = Xc / sd
        corr = (Xn.T @ Xn) / max(len(Xm), 1)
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
    "SpectralRLCTPhaseSwitch",
    "UniversalVilleSwitch",
    "conformal_hypersphere_denoise",
]
