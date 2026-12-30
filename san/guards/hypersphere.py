"""Conformal Hypersphere Noise-Push-Out and Per-Layer Auto-Abstraction Guards.

Pure stdlib + NumPy implementations.

Formal Theory vs. Tested Implementation & Applicability Boundary:
  - `conformal_hypersphere_denoise` / `compress_feature_hypersphere` & `hypersphere_denoise_1edit`:
      Formally verified noise-push-out shell monotonicity and zero-rectification under null
      (`music-kolmogorov-wormhole` Part 9, 34 Lean 4 theorems).
      **EMPIRICAL APPLICABILITY BOUNDARY (Option B audit, 2026-12-30):**
      Conformal `l1_soft` / `1-edit` noise-push-out is intended for **discrete count/excess
      null shells or independent-coordinate estimates** (e.g., PWM/ADM counts, Feature-Keeper
      sparse rules). Blindly applying `l1_soft` shrinkage to **correlated continuous Ridge
      regression weights** degrades held-out predictive power unless gated by Val-MDL rollback.
  - `measure_positional_coupling` & `PerLayerAutoAbstractionGate`:
      Empirically tested Two-Part Val-MDL gate selecting `exact` vs. `pwm` vs. `dyadic`
      representation layers with lossless raw-token pass-through.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple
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
    """Conformal hypersphere noise-push-out (`l1_soft` per-coordinate soft thresholding or
    `l2_ball` radial shrinkage).

    Intended for count/excess null shells or independent coordinate SEs; always Val-MDL-gate
    before applying to correlated continuous regression weights.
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


# Verified alias preserving `feature_keeper` / `autoseed_graph.layer_cake` naming
compress_feature_hypersphere = conformal_hypersphere_denoise


def hypersphere_denoise_1edit(
    obs_counts: Any,
    null_counts: Any,
    is_separate_peak: Optional[Any] = None,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Count-space conformal 1-edit hypersphere noise-push-out:
        `denoised_m = max(0, (obs_m - bg_m) - tau_m)`,
    zeroing rectified `sqrt(B_1)` noise leakage and optional separate-peak collisions.
    """
    obs = np.asarray(obs_counts, dtype=np.float64).ravel()
    nulls = np.asarray(null_counts, dtype=np.float64)
    if nulls.ndim != 2 or nulls.shape[1] != len(obs):
        raise ValueError(f"null_counts must have shape (R, {len(obs)}), got {nulls.shape}")
    _, M = nulls.shape
    if M == 0:
        z = np.zeros(0, dtype=np.float64)
        return {
            "denoised_counts": z,
            "surviving_ids": [],
            "tau_shell": z,
            "z_tau": 0.0,
            "n_zeroed": 0,
            "raw_mean_leaked_mass": 0.0,
            "denoised_mass": 0.0,
        }
    bg_mean = np.mean(nulls, axis=0)
    bg_sd = np.maximum(np.std(nulls, axis=0), 1e-6)
    excess = obs - bg_mean
    null_max_z = np.max((nulls - bg_mean[None, :]) / bg_sd[None, :], axis=1)
    z_tau = max(0.0, _conformal_quantile(null_max_z, alpha))
    tau_shell = z_tau * bg_sd
    denoised = np.maximum(0.0, excess - tau_shell)
    if is_separate_peak is not None:
        denoised = np.where(np.asarray(is_separate_peak, dtype=bool).ravel(), 0.0, denoised)
    surv = [int(i) for i in np.where(denoised > 0.0)[0]]
    return {
        "denoised_counts": denoised,
        "surviving_ids": surv,
        "tau_shell": tau_shell,
        "z_tau": round(z_tau, 4),
        "n_zeroed": int(M - len(surv)),
        "raw_mean_leaked_mass": round(float(np.sum(np.maximum(0.0, excess))), 4),
        "denoised_mass": round(float(np.sum(denoised)), 4),
    }


def _pairwise_mi_bits(col_a: np.ndarray, col_b: np.ndarray, V: int) -> float:
    """Exact empirical mutual information I(X_a; X_b) in bits for discrete tokens in 0..V-1."""
    n = len(col_a)
    if n <= 1:
        return 0.0
    joint = np.bincount(col_a * V + col_b, minlength=V * V).reshape(V, V).astype(np.float64) / float(n)
    pa = joint.sum(axis=1, keepdims=True)
    pb = joint.sum(axis=0, keepdims=True)
    prod = pa * pb
    mask = (joint > 0.0) & (prod > 0.0)
    return float(np.sum(joint[mask] * np.log2(joint[mask] / prod[mask])))


def measure_positional_coupling(
    aligned_windows: Any,
    vocab_size: int,
    n_null: int = 39,
    alpha: float = 0.05,
    seed: int = 0,
) -> Dict[str, Any]:
    """Pure-NumPy column-permutation test of positional independence (validity of product-measure PWM).

    Permuting each column `j = 0..W-1` independently destroys inter-position coupling while
    preserving exact per-position PWM marginals `p_j(x)`.
    """
    W_arr = np.asarray(aligned_windows, dtype=np.int64)
    if W_arr.ndim != 2 or W_arr.shape[0] < 4 or W_arr.shape[1] < 2:
        return {
            "is_coupled": False,
            "peak_mi_bits": 0.0,
            "mi_floor_bits": 0.0,
            "peak_pair": (0, 0),
            "suggested_family": "pwm",
            "n_windows": int(W_arr.shape[0]) if W_arr.ndim == 2 else 0,
        }
    H, W = W_arr.shape
    V = int(vocab_size)
    pairs = [(j, k) for j in range(W) for k in range(j + 1, W)]
    obs_mis = [_pairwise_mi_bits(W_arr[:, j], W_arr[:, k], V) for j, k in pairs]
    best_idx = int(np.argmax(obs_mis))
    peak_mi = float(obs_mis[best_idx])
    peak_pair = pairs[best_idx]

    rng = np.random.default_rng(seed)
    null_max = np.zeros(max(1, int(n_null)), dtype=np.float64)
    perm_buf = W_arr.copy()
    for r in range(len(null_max)):
        for j in range(W):
            perm_buf[:, j] = W_arr[rng.permutation(H), j]
        null_max[r] = max(_pairwise_mi_bits(perm_buf[:, j], perm_buf[:, k], V) for j, k in pairs)

    mi_floor = _conformal_quantile(null_max, alpha)
    is_coupled = bool(peak_mi > mi_floor + 1e-6)
    if not is_coupled:
        suggested = "pwm"
    elif abs(peak_pair[1] - peak_pair[0]) == 1:
        suggested = "exact_coupled"
    else:
        suggested = "dyadic_pair"
    return {
        "is_coupled": is_coupled,
        "peak_mi_bits": round(peak_mi, 4),
        "mi_floor_bits": round(mi_floor, 4),
        "peak_pair": peak_pair,
        "suggested_family": suggested,
        "n_windows": H,
    }


class PerLayerAutoAbstractionGate:
    """Two-Part Val-MDL gate choosing among representation levels (e.g. `exact`, `pwm`, `dyadic`)
    with lossless raw-token pass-through."""

    def __init__(self, min_abstraction_gain_bits: float = 1.0):
        self.min_abstraction_gain_bits = float(min_abstraction_gain_bits)

    def select(
        self,
        candidates: Dict[str, Tuple[float, float]],
        baseline_val_nll_bits: float,
        coupling_info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        scores: Dict[str, Dict[str, float]] = {}
        best_name: Optional[str] = None
        best_mdl = float("inf")
        for name, (val_nll, extra_bits) in candidates.items():
            tot = float(val_nll) + float(extra_bits)
            scores[name] = {
                "val_nll_bits": round(float(val_nll), 3),
                "extra_model_bits": round(float(extra_bits), 3),
                "total_mdl_bits": round(tot, 3),
            }
            if tot < best_mdl:
                best_mdl = tot
                best_name = name

        net_gain = float(baseline_val_nll_bits) - best_mdl
        accepted = bool(net_gain >= self.min_abstraction_gain_bits)
        delta_pwm_vs_exact = None
        if "exact" in scores and "pwm" in scores:
            delta_pwm_vs_exact = round(
                scores["exact"]["total_mdl_bits"] - scores["pwm"]["total_mdl_bits"], 3
            )
        return {
            "chosen": best_name if accepted else None,
            "best_candidate": best_name,
            "accepted": accepted,
            "net_mdl_gain_bits": round(net_gain, 3),
            "delta_pwm_vs_exact_bits": delta_pwm_vs_exact,
            "coupling": coupling_info,
            "scores": scores,
        }


__all__ = [
    "PerLayerAutoAbstractionGate",
    "compress_feature_hypersphere",
    "conformal_hypersphere_denoise",
    "hypersphere_denoise_1edit",
    "measure_positional_coupling",
]
