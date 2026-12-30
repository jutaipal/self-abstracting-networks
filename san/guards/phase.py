"""Fluid-vs-Crystal Phase Selection, Spectral Effective Dimension, and 1-Bit Blend Gating.

Pure stdlib + NumPy implementations.

IMPORTANT MATHEMATICAL DISTINCTION (preserved deliberately — NOT conflated!):
  1. `SpectralRLCTPhaseSwitch` (Wall 6, `proofs/RegimeAndSingularPhaseTheory.lean`, Theorems 7-14):
       - Operates on the UNCENTERED Gram matrix `G = X^T X` (eigenvalues scale with `N`).
       - Fluid complexity: `0.5 * sum_j log2(1 + (tau^2 / sigma^2) * eig_j(X^T X))`.
       - Log-det effective dimension: `d_eff = sum_j ln(1 + snr_j) / ln(1 + mean(snr))`.
       - Compares against singular Crystal complexity `rlct * log2(N) + selection_bits`.
  2. `estimate_spectral_deff` (Ridge covariance effective degrees of freedom):
       - Operates on the CENTERED sample covariance `Sigma = (1 / N) * X_c^T X_c`.
       - Computes classical Ridge trace degrees of freedom `sum_j (r * lambda_j) / (1 + r * lambda_j)`
         alongside covariance log-det Schur-concavity savings `0.5 * sum_j log2(1 + r * lambda_j)`.
       - Useful as a sample-size-invariant covariate anisotropy diagnostic; NOT identical to
         `SpectralRLCTPhaseSwitch.spectral_fluid_complexity`!
  3. `crystal_fluid_mdl_gate` (Post-hoc 1-bit + 4-bit quantized validation blend switch):
       - Evaluates `(1 - alpha) * crystal_val + alpha * fluid_val` over a discrete grid of `alpha`
         and charges `switch_overhead_bits + ceil(log2(|grid|))` header bits (default 5 bits).
       - Valid for both binary log-odds (exact Bernoulli NLL bits) and Gaussian regression
         (`0.5 * N * log2(MSE_crystal / MSE_blend)`).
       - Distinct from exact causal Ridge Rissanen complexity in `adversarial_self_extraction/core/fluid_hybrid.py`.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence
import numpy as np


class SpectralRLCTPhaseSwitch:
    """Anisotropic spectral effective-dimension & singular Watanabe RLCT phase switch (Wall 6)."""

    @staticmethod
    def spectral_fluid_complexity(
        X: Any,
        tau2: float,
        sigma2: float = 1.0,
    ) -> Dict[str, float]:
        """Exact Gaussian linear Fluid log-det complexity on uncentered Gram `G = X^T X`:
            `0.5 * sum_j log2(1 + (tau^2 / sigma^2) * eig_j(X^T X))`.
        """
        Xm = np.asarray(X, dtype=np.float64)
        _, d = Xm.shape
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
        """Select between `'fluid'` and `'crystal'` using Gram-matrix spectral `d_eff` + optional RLCT."""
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


def estimate_spectral_deff(
    X: Any,
    tau2_over_sigma2: float = 1.0,
) -> Dict[str, Any]:
    """Centered sample-covariance Ridge effective degrees of freedom & Schur-concavity diagnostic.

    For centered sample covariance `Sigma = (1 / N) * X_c^T X_c` with eigenvalues `lambda_1..lambda_d`
    and SNR `r = tau^2 / sigma^2`:
      - `spectral_d_eff`          = `sum_j (r * lambda_j) / (1 + r * lambda_j)` in `[0, d]`
      - `spectral_logdet_bits`    = `0.5 * sum_j log2(1 + r * lambda_j)`
      - `isotropic_logdet_bits`   = `0.5 * d * log2(1 + r * mean(lambda))`
      - `anisotropy_savings_bits` = `isotropic - spectral >= 0`

    Note: Distinct from `SpectralRLCTPhaseSwitch.spectral_fluid_complexity` (which uses uncentered `X^T X`).
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError(f"X must be 2D with N >= 2 and d >= 1, got shape {arr.shape}")
    N, d = arr.shape
    Xc = arr - np.mean(arr, axis=0, keepdims=True)
    cov = (Xc.T @ Xc) / float(N)
    eigs = np.maximum(np.linalg.eigvalsh(cov), 0.0)
    r = max(1e-12, float(tau2_over_sigma2))
    d_eff = float(np.sum((r * eigs) / (1.0 + r * eigs)))
    spec_bits = float(0.5 * np.sum(np.log2(1.0 + r * eigs)))
    mean_eig = float(np.mean(eigs))
    iso_bits = float(0.5 * d * math.log2(1.0 + r * mean_eig))
    return {
        "nominal_d": int(d),
        "spectral_d_eff": round(d_eff, 4),
        "spectral_logdet_bits": round(spec_bits, 4),
        "isotropic_logdet_bits": round(iso_bits, 4),
        "anisotropy_savings_bits": round(max(0.0, iso_bits - spec_bits), 4),
        "compression_ratio": round(d_eff / float(d), 4),
    }


def crystal_fluid_mdl_gate(
    crystal_val: Any,
    fluid_val: Any,
    y_val: Any,
    switch_overhead_bits: float = 1.0,
    alpha_grid: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
) -> Dict[str, Any]:
    """1-bit Val-MDL Crystal vs. Crystal+Fluid blend switch (+ quantized alpha header).

    - Binary `{0, 1}` targets: interprets inputs as logits and computes exact Bernoulli NLL bits.
    - Continuous regression targets: computes exact Gaussian profile-likelihood gain
      `0.5 * N * log2(MSE_crystal / MSE_blend) - (switch_overhead_bits + ceil(log2(|grid|)))`.
    """
    c = np.asarray(crystal_val, dtype=np.float64).ravel()
    f = np.asarray(fluid_val, dtype=np.float64).ravel()
    y = np.asarray(y_val, dtype=np.float64).ravel()
    uniq = np.unique(y)
    is_binary = len(uniq) <= 2 and all(float(u) in (0.0, 1.0) for u in uniq)
    alpha_bits = math.ceil(math.log2(max(2, len(alpha_grid))))

    if is_binary:
        def _bin_nll_bits(lg: np.ndarray) -> float:
            return float(np.sum(np.logaddexp(0.0, lg) - y * lg)) / math.log(2.0)

        crys_bits = _bin_nll_bits(c)
        best_bits, best_alpha = crys_bits, 0.0
        for a in alpha_grid:
            b = _bin_nll_bits((1.0 - float(a)) * c + float(a) * f)
            if b < best_bits:
                best_bits, best_alpha = b, float(a)
        net_gain = (crys_bits - best_bits) - (float(switch_overhead_bits) + alpha_bits)
        use_fluid = bool(net_gain > 0.0 and best_alpha > 0.0)
        return {
            "task": "binary",
            "use_fluid": use_fluid,
            "alpha": best_alpha if use_fluid else 0.0,
            "crystal_val_bits": round(crys_bits, 2),
            "blend_val_bits": round(best_bits, 2),
            "net_val_mdl_gain_bits": round(net_gain, 2),
        }

    N = max(1, len(y))
    mse_crys = max(float(np.mean((y - c) ** 2)), 1e-12)
    best_mse, best_alpha = mse_crys, 0.0
    for a in alpha_grid:
        blend = (1.0 - float(a)) * c + float(a) * f
        mse_b = max(float(np.mean((y - blend) ** 2)), 1e-12)
        if mse_b < best_mse:
            best_mse, best_alpha = mse_b, float(a)
    raw_gain_bits = 0.5 * float(N) * math.log2(mse_crys / best_mse)
    net_gain = raw_gain_bits - (float(switch_overhead_bits) + alpha_bits)
    use_fluid = bool(net_gain > 0.0 and best_alpha > 0.0)
    return {
        "task": "regression",
        "use_fluid": use_fluid,
        "alpha": best_alpha if use_fluid else 0.0,
        "crystal_val_mse": round(mse_crys, 6),
        "blend_val_mse": round(best_mse, 6),
        "net_val_mdl_gain_bits": round(net_gain, 2),
    }


__all__ = [
    "SpectralRLCTPhaseSwitch",
    "crystal_fluid_mdl_gate",
    "estimate_spectral_deff",
]
