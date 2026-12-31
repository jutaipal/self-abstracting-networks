"""Mathematical Foundation of Functional Hypersphere Subtraction (FHS).

Generalizes SAN hypersphere subtraction (`san.guards.hypersphere`, F46) from raw count /
feature vectors to functions, latent representations, computational subgraphs, and entire
neural networks evaluated on a common independent probe distribution `mu`.

Core polarization identity for independently estimated functional contributions `g_1, g_2`:
    (||g_1||^2 + ||g_2||^2) / 2 - ||g_1 - g_2||^2 / 2 = <g_1, g_2>.

Extensions implemented with exact algebraic verification:
  1. Multi-replica (`R >= 2`) precision-weighted U-statistic for unequal sample sizes.
  2. Anisotropic cross-covariance operator `C_sig` vs noise ellipsoid `C_noise`, with
     optimal Wiener shrinkage and support-gated (F46 debiased) functional projection.
  3. Exact 2x2 / 3-way factorial variance decomposition separating:
       - Reproducible signal (+ systematic bias)
       - Pure sampling noise (across independent training samples)
       - Pure optimization / seed variance (across random seeds on same sample)
       - Architecture-specific bias (when varying architecture families)
       - Environment-specific confounder bias (when varying training environments)
       - Discrete multimodality / alternative-solution detection
  4. Split-Probe Cross-Validated CCA & Collective-vs-Individual Reproducibility for
     comparing heterogeneous architectures (different widths, depths, activations, topologies)
     and detecting collectively reproducible combinations of individually irreproducible parts.
  5. Single-model recovery approximations when independent retraining is unavailable
     (Gauss-Newton / Fisher data-split influence pseudo-replicas, subnetwork-split
     pseudo-replicas, and validation cross-projection), with explicit scope limits.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np


def _probe_inner(u: np.ndarray, v: np.ndarray, weights: Optional[np.ndarray] = None) -> float:
    """Weighted L^2(mu) inner product <u, v>_mu on probe evaluations."""
    u1 = np.asarray(u, dtype=np.float64).ravel()
    v1 = np.asarray(v, dtype=np.float64).ravel()
    if len(u1) != len(v1):
        raise ValueError(f"Probe vector length mismatch: {len(u1)} vs {len(v1)}")
    if len(u1) == 0:
        return 0.0
    if weights is None:
        return float(np.mean(u1 * v1))
    w = np.asarray(weights, dtype=np.float64).ravel()
    w = w / max(float(np.sum(w)), 1e-15)
    return float(np.sum(w * u1 * v1))


def _conformal_quantile(values: np.ndarray, alpha: float) -> float:
    """Exact finite-sample conformal quantile at level 1 - alpha."""
    v = np.sort(np.asarray(values, dtype=np.float64).ravel())
    n = len(v)
    if n == 0:
        return 0.0
    k = min(n, max(1, int(math.ceil((n + 1) * (1.0 - float(alpha))))))
    return float(v[k - 1])


@dataclass
class FHSPairEstimate:
    """Exact 2-replica Functional Hypersphere Subtraction identity decomposition."""

    avg_energy: float
    noise_half_energy: float
    signal_sq: float
    inner_product: float
    identity_error: float
    snr: float
    reliability: float  # Cosine / split-half reliability <g1, g2> / ((||g1||^2 + ||g2||^2)/2)


def fhs_pair_identity(
    g1: Any,
    g2: Any,
    probe_weights: Optional[Any] = None,
    center: bool = False,
) -> FHSPairEstimate:
    """Evaluate and verify the exact Functional Hypersphere Subtraction identity:

        (||g_1||^2 + ||g_2||^2)/2 - ||g_1 - g_2||^2/2 = <g_1, g_2>.

    Args:
        g1, g2: Evaluations of two independent functional estimates on M common probes.
        probe_weights: Optional nonnegative quadrature/importance weights on the M probes.
        center: If True, subtract the probe mean of each replica before computing
            functional variance (isolates non-constant functional structure).
    """
    a = np.asarray(g1, dtype=np.float64).ravel()
    b = np.asarray(g2, dtype=np.float64).ravel()
    w = None if probe_weights is None else np.asarray(probe_weights, dtype=np.float64).ravel()
    if center:
        if w is None:
            a = a - float(np.mean(a))
            b = b - float(np.mean(b))
        else:
            wn = w / max(float(np.sum(w)), 1e-15)
            a = a - float(np.sum(wn * a))
            b = b - float(np.sum(wn * b))

    e1 = _probe_inner(a, a, w)
    e2 = _probe_inner(b, b, w)
    avg_energy = 0.5 * (e1 + e2)
    diff = a - b
    noise_half = 0.5 * _probe_inner(diff, diff, w)
    signal_sq = avg_energy - noise_half
    inner = _probe_inner(a, b, w)
    ident_err = abs(signal_sq - inner)
    snr = signal_sq / max(noise_half, 1e-15)
    rel = inner / max(avg_energy, 1e-15)
    return FHSPairEstimate(
        avg_energy=float(avg_energy),
        noise_half_energy=float(noise_half),
        signal_sq=float(signal_sq),
        inner_product=float(inner),
        identity_error=float(ident_err),
        snr=float(snr),
        reliability=float(rel),
    )


@dataclass
class FHSMultiReplicaEstimate:
    """Multi-replica (R >= 2) precision-weighted Functional Hypersphere Subtraction."""

    n_replicas: int
    effective_replicas: float
    signal_sq: float
    noise_sq: float
    ensemble_energy: float
    ensemble_residual_noise_sq: float
    ensemble_snr: float
    single_snr: float
    reliability_single: float
    reliability_ensemble: float
    noise_shell_tau: float
    signal_above_shell: bool
    excess_signal_sq: float
    gram_matrix: np.ndarray
    replica_weights: np.ndarray


def fhs_multi_replica(
    G: Any,
    replica_weights: Optional[Any] = None,
    probe_weights: Optional[Any] = None,
    center: bool = False,
    alpha: float = 0.05,
    n_null_draws: int = 200,
    seed: int = 0,
) -> FHSMultiReplicaEstimate:
    """Multi-replica (R >= 2) precision-weighted Functional Hypersphere Subtraction.

    Given `G` of shape `(R, M)` (R independent replicas evaluated on M common probes) and
    optional weights `w` summing to 1 (e.g. `w_r proportional to n_r` or inverse variance
    `1 / sigma_r^2` under unequal sample sizes):

        S2_w = (||g_bar_w||^2 - sum_r w_r^2 ||g_r||^2) / (1 - sum_r w_r^2)
             = (sum_{r != s} w_r w_s <g_r, g_s>) / (1 - sum_r w_r^2)

        N2_w = (sum_r w_r ||g_r - g_bar_w||^2) / (1 - sum_r w_r^2).

    Both estimators are strictly unbiased for ||mu_g||^2 and weighted average noise energy
    even under heteroscedastic / unequal-sample-size replicas whenever E[g_r] = mu_g and
    Cov(eta_r, eta_s) = 0 for r != s.

    Calibrates the finite-sample null noise shell `tau` using sign-flipped replica-difference
    noise surrogates `Delta_{rs} = (g_r - g_s) / sqrt(2)` (which have exact zero signal
    `mu_g - mu_g = 0` and match the exact probe-space noise distribution).
    """
    G_arr = np.asarray(G, dtype=np.float64)
    if G_arr.ndim != 2 or G_arr.shape[0] < 2:
        raise ValueError(f"G must have shape (R >= 2, M), got {G_arr.shape}")
    R, M = G_arr.shape

    if probe_weights is None:
        pw = np.full(M, 1.0 / float(M), dtype=np.float64)
    else:
        pw = np.asarray(probe_weights, dtype=np.float64).ravel()
        if len(pw) != M:
            raise ValueError(f"probe_weights length {len(pw)} != M={M}")
        pw = pw / max(float(np.sum(pw)), 1e-15)

    if center:
        means = G_arr @ pw
        G_work = G_arr - means[:, None]
    else:
        G_work = G_arr

    if replica_weights is None:
        w = np.full(R, 1.0 / float(R), dtype=np.float64)
    else:
        w = np.asarray(replica_weights, dtype=np.float64).ravel()
        if len(w) != R or np.any(w < 0) or float(np.sum(w)) <= 0:
            raise ValueError(f"Invalid replica_weights: {replica_weights}")
        w = w / float(np.sum(w))

    sum_w2 = float(np.sum(w * w))
    denom = max(1.0 - sum_w2, 1e-15)
    r_eff = 1.0 / max(sum_w2, 1e-15)

    # Exact probe-weighted pairwise Gram matrix K_{rs} = <g_r, g_s>_mu
    G_scaled = G_work * np.sqrt(pw)[None, :]
    gram = G_scaled @ G_scaled.T  # (R, R)

    g_bar = w @ G_work
    ens_energy = float(np.sum(pw * (g_bar ** 2)))
    diag_energy = np.diag(gram)

    # Exact polarization / U-statistic identity
    signal_sq = float((ens_energy - float(np.sum((w * w) * diag_energy))) / denom)
    # Weighted noise-hypersphere energy
    diffs = G_work - g_bar[None, :]
    weighted_diff_energy = float(np.sum(w[:, None] * (diffs ** 2) * pw[None, :]))
    noise_sq = float(weighted_diff_energy / denom)

    # Remaining noise energy inside the weighted ensemble mean g_bar
    ens_res_noise = float(sum_w2 * noise_sq)
    avg_energy = float(np.sum(w * diag_energy))
    single_snr = signal_sq / max(noise_sq, 1e-15)
    ens_snr = signal_sq / max(ens_res_noise, 1e-15)
    rel_single = signal_sq / max(avg_energy, 1e-15)
    rel_ens = signal_sq / max(ens_energy, 1e-15)

    # Calibrated noise-shell threshold tau under pure-noise null (S = 0):
    # Construct zero-signal noise surrogates from centered replica residuals
    # e_r = sqrt(R / (R - 1)) * (g_r - g_bar) and evaluate cross-inner-products
    # under independent probe-block Rademacher flips & replica sign flips.
    rng = np.random.default_rng(seed)
    scale_corr = math.sqrt(float(R) / max(float(R - 1), 1.0))
    noise_surr = diffs * scale_corr  # (R, M), zero signal
    null_vals = np.zeros(max(1, int(n_null_draws)), dtype=np.float64)
    # For each null draw, apply independent random sign-flips per replica on probe blocks
    # (destroying any deterministic residual pairing while preserving per-probe noise magnitude)
    n_blocks = max(4, min(32, M // 4))
    block_ids = np.arange(M) * n_blocks // max(M, 1)
    for d_idx in range(len(null_vals)):
        signs = rng.choice((-1.0, 1.0), size=(R, n_blocks))
        # Permute replica assignment per block to decorrelate the sum-to-zero constraint of (g_r - g_bar)
        E_sim = np.empty_like(noise_surr)
        for b_idx in range(n_blocks):
            mask = block_ids == b_idx
            perm = rng.permutation(R)
            E_sim[:, mask] = noise_surr[perm][:, mask] * signs[:, b_idx : b_idx + 1]
        e_bar = w @ E_sim
        e_ens = float(np.sum(pw * (e_bar ** 2)))
        e_diag = np.sum((E_sim ** 2) * pw[None, :], axis=1)
        null_vals[d_idx] = (e_ens - float(np.sum((w * w) * e_diag))) / denom

    # Also enforce analytical asymptotic floor: under independent noise with variance N2,
    # Var(<eta_1, eta_2>) <= N2^2 / M_eff; take max of empirical conformal shell & analytical guard
    tau_emp = max(0.0, _conformal_quantile(null_vals, alpha))
    # Analytical Gaussian standard error of U-statistic under pure noise
    # Var(S2_null) = (2 / (R*(R-1))) * (1/M) * E[(eta_1 * eta_2)^2]
    pair_se = math.sqrt(2.0 / max(r_eff * (r_eff - 1.0) * float(M), 1.0)) * noise_sq
    z_alpha = math.sqrt(2.0 * math.log(max(2.0 / max(alpha, 1e-9), 2.0)))
    tau = max(tau_emp, z_alpha * pair_se)

    excess = max(0.0, signal_sq - tau)
    return FHSMultiReplicaEstimate(
        n_replicas=R,
        effective_replicas=float(r_eff),
        signal_sq=float(signal_sq),
        noise_sq=float(noise_sq),
        ensemble_energy=float(ens_energy),
        ensemble_residual_noise_sq=float(ens_res_noise),
        ensemble_snr=float(ens_snr),
        single_snr=float(single_snr),
        reliability_single=float(rel_single),
        reliability_ensemble=float(rel_ens),
        noise_shell_tau=float(tau),
        signal_above_shell=bool(signal_sq > tau and signal_sq > 1e-12),
        excess_signal_sq=float(excess),
        gram_matrix=gram,
        replica_weights=w,
    )


@dataclass
class FHSAnisotropicResult:
    """Operator-valued anisotropic FHS in a functional basis or feature space."""

    C_sig: np.ndarray          # (P, P) reproducible signal cross-covariance
    C_noise: np.ndarray        # (P, P) anisotropic noise covariance
    wiener_filter: np.ndarray  # (P, P) optimal linear Wiener shrinkage operator A*
    support_mask: np.ndarray   # (P,) bool: coordinates clearing anisotropic noise shell
    snr_per_dim: np.ndarray    # (P,) ensemble SNR per basis coordinate
    denoised_mean_wiener: np.ndarray   # (P,) Wiener-shrunk ensemble coefficients
    denoised_mean_debiased: np.ndarray # (P,) Support-gated F46 debiased coefficients
    raw_mean: np.ndarray       # (P,) Unfiltered ensemble mean coefficients
    n_zeroed: int
    tau_per_dim: np.ndarray


def fhs_anisotropic_operator(
    C_replicas: Any,
    replica_weights: Optional[Any] = None,
    alpha: float = 0.05,
    reg_eps: float = 1e-8,
) -> FHSAnisotropicResult:
    """Operator-valued Anisotropic Functional Hypersphere Subtraction.

    Given `C_replicas` of shape `(R, P)` (representation of R independent functional
    replicas in a P-dimensional orthonormal functional basis, e.g. probe basis, polynomial/
    Fourier basis, or candidate subgraph basis):

      1. Reproducible signal cross-covariance:
           C_sig = (sum_{r != s} w_r w_s c_r c_s^T) / (1 - sum_r w_r^2)
      2. Anisotropic noise covariance ellipsoid:
           C_noise = (sum_r w_r (c_r - c_bar)(c_r - c_bar)^T) / (1 - sum_r w_r^2)
      3. Optimal James-Stein / Wiener functional operator:
           A* = C_sig_+ (C_sig_+ + (sum_r w_r^2) C_noise + reg_eps I)^{-1}
         where C_sig_+ is the positive-semidefinite projection of C_sig.
      4. F46 Support-Gated Debiased Projection:
         Computes exact per-coordinate signal squared `s_j^2 = (C_sig)_{jj}` and ensemble
         noise variance `v_j = (sum_r w_r^2) (C_noise)_{jj}`, applies a Bonferroni/conformal
         noise-shell threshold `tau_j = z_alpha^2 * v_j`, zeroes in-shell noise coordinates
         EXACTLY to 0, and preserves out-of-shell coordinates unbiased (avoiding F46 post-
         transform soft-shrinkage bias!).
    """
    C = np.asarray(C_replicas, dtype=np.float64)
    if C.ndim != 2 or C.shape[0] < 2:
        raise ValueError(f"C_replicas must have shape (R >= 2, P), got {C.shape}")
    R, P = C.shape
    if replica_weights is None:
        w = np.full(R, 1.0 / float(R), dtype=np.float64)
    else:
        w = np.asarray(replica_weights, dtype=np.float64).ravel()
        w = w / max(float(np.sum(w)), 1e-15)

    sum_w2 = float(np.sum(w * w))
    denom = max(1.0 - sum_w2, 1e-15)

    c_bar = w @ C  # (P,)
    diffs = C - c_bar[None, :]  # (R, P)
    C_noise = ((diffs * w[:, None]).T @ diffs) / denom
    C_noise = 0.5 * (C_noise + C_noise.T)

    # Exact identity: c_bar c_bar^T - sum_r w_r^2 c_r c_r^T = sum_{r != s} w_r w_s c_r c_s^T
    C_diag_sum = (C * (w * w)[:, None]).T @ C
    C_sig = (np.outer(c_bar, c_bar) - C_diag_sum) / denom
    C_sig = 0.5 * (C_sig + C_sig.T)

    # PSD projection of C_sig for Wiener filter
    eigvals, eigvecs = np.linalg.eigh(C_sig)
    eigvals_pos = np.maximum(eigvals, 0.0)
    C_sig_psd = (eigvecs * eigvals_pos[None, :]) @ eigvecs.T

    C_ens_noise = sum_w2 * C_noise
    denom_mat = C_sig_psd + C_ens_noise + reg_eps * np.eye(P, dtype=np.float64)
    wiener_filter = C_sig_psd @ np.linalg.pinv(denom_mat)
    denoised_wiener = wiener_filter @ c_bar

    # Coordinate-wise anisotropic noise shell (F46 support-gated debiased subtraction)
    s2_diag = np.diag(C_sig)
    v_ens = np.maximum(np.diag(C_ens_noise), 1e-15)
    snr_dim = s2_diag / v_ens

    # Student-t / universal threshold accounting for finite R and P coordinates
    # Under pure noise, c_bar_j^2 / v_ens_j ~ F(1, R-1). Use conservative finite-R quantile
    # approximated via effective z^2 = 2 * log(2 * P / alpha) * (1 + 2 / max(R - 1, 1))
    z2 = 2.0 * math.log(max(2.0 * float(P) / max(alpha, 1e-9), 2.0))
    finite_r_factor = 1.0 + 1.5 / max(float(R - 1), 1.0)
    tau_dim = (z2 * finite_r_factor) * v_ens
    support_mask = s2_diag > tau_dim
    denoised_debiased = np.where(support_mask, c_bar, 0.0)

    return FHSAnisotropicResult(
        C_sig=C_sig,
        C_noise=C_noise,
        wiener_filter=wiener_filter,
        support_mask=support_mask,
        snr_per_dim=snr_dim,
        denoised_mean_wiener=denoised_wiener,
        denoised_mean_debiased=denoised_debiased,
        raw_mean=c_bar,
        n_zeroed=int(P - np.sum(support_mask)),
        tau_per_dim=tau_dim,
    )


@dataclass
class FHSFactorialDecomposition:
    """Exact algebraic variance decomposition across samples, seeds, architectures & envs."""

    total_energy: float
    reproducible_signal_sq: float     # C_diff_S (or C_diff_E if env_ids supplied)
    sampling_variance: float          # C_same_S - C_diff_S
    optimization_variance: float      # Total - C_same_S
    architecture_bias_sq: Optional[float] = None
    confounder_env_bias_sq: Optional[float] = None
    multimodality_index: float = 0.0  # Excess spectral concentration in same-sample seed residuals
    same_sample_inner: float = 0.0
    diff_sample_inner: float = 0.0
    identity_residual: float = 0.0    # |Total - (Signal + Sampling + Opt + Arch + Env)|


def fhs_factorial_decomposition(
    G: Any,
    sample_ids: Sequence[int],
    seed_ids: Optional[Sequence[int]] = None,
    arch_ids: Optional[Sequence[int]] = None,
    env_ids: Optional[Sequence[int]] = None,
    probe_weights: Optional[Any] = None,
    center: bool = False,
) -> FHSFactorialDecomposition:
    """Decompose total functional energy across a factorial grid of trained models.

    Given `G` of shape `(K, M)` for `K` models indexed by `(sample_id, seed_id, [arch_id], [env_id])`:
      - `T = mean_k ||g_k||^2`
      - `C_same_S = mean_{s_a == s_b, a != b} <g_a, g_b>`  -> E = ||mu||^2 + V_samp
      - `C_diff_S = mean_{s_a != s_b} <g_a, g_b>`          -> E = ||mu||^2
      - `V_samp = C_same_S - C_diff_S`                     (pure data-sampling variance)
      - `V_opt  = T - C_same_S`                            (pure optimization/seed variance)

    Optional extensions:
      - If `arch_ids` has >= 2 architectures:
        `arch_bias_sq = C_{diff_S, same_A} - C_{diff_S, diff_A}` isolates architecture-specific
        reproducible bias vs architecture-invariant reproducible function!
      - If `env_ids` has >= 2 environments:
        `confounder_env_bias_sq = C_{same_E, diff_S} - C_{diff_E}` isolates reproducible
        environment-specific confounders vs cross-environment invariant causal function!

    Also computes `multimodality_index` in `[0, 1]` from the rank-1 concentration of
    within-sample seed residuals `(g_{s,i} - g_bar_s)`: isotropic optimization noise spreads
    eigenvalues evenly, whereas discrete alternative solutions concentrate variance in a
    low-rank bimodal/multimodal gap!
    """
    G_arr = np.asarray(G, dtype=np.float64)
    if G_arr.ndim != 2 or G_arr.shape[0] < 4:
        raise ValueError(f"G must have shape (K >= 4, M), got {G_arr.shape}")
    K, M = G_arr.shape
    s_ids = np.asarray(sample_ids, dtype=np.int64)
    if len(s_ids) != K:
        raise ValueError("sample_ids length must equal K")

    if probe_weights is None:
        pw = np.full(M, 1.0 / float(M), dtype=np.float64)
    else:
        pw = np.asarray(probe_weights, dtype=np.float64).ravel()
        pw = pw / max(float(np.sum(pw)), 1e-15)

    G_work = G_arr - (G_arr @ pw)[:, None] if center else G_arr
    G_scaled = G_work * np.sqrt(pw)[None, :]
    gram = G_scaled @ G_scaled.T  # (K, K)

    total_energy = float(np.mean(np.diag(gram)))
    idx_i, idx_j = np.triu_indices(K, k=1)
    pair_vals = gram[idx_i, idx_j]

    same_s_mask = s_ids[idx_i] == s_ids[idx_j]
    diff_s_mask = ~same_s_mask

    if arch_ids is not None:
        a_ids = np.asarray(arch_ids, dtype=np.int64)
        same_a_mask = a_ids[idx_i] == a_ids[idx_j]
        diff_a_mask = ~same_a_mask
    else:
        same_a_mask = np.ones_like(same_s_mask, dtype=bool)
        diff_a_mask = np.zeros_like(same_s_mask, dtype=bool)

    if env_ids is not None:
        e_ids = np.asarray(env_ids, dtype=np.int64)
        same_e_mask = e_ids[idx_i] == e_ids[idx_j]
        diff_e_mask = ~same_e_mask
    else:
        same_e_mask = np.ones_like(same_s_mask, dtype=bool)
        diff_e_mask = np.zeros_like(same_s_mask, dtype=bool)

    # Restrict same-sample / diff-sample base comparison to matched env & arch when present
    base_same_s = same_s_mask & same_a_mask & same_e_mask
    base_diff_s = diff_s_mask & same_a_mask & same_e_mask

    c_same_s = float(np.mean(pair_vals[base_same_s])) if np.any(base_same_s) else total_energy
    c_diff_s = float(np.mean(pair_vals[base_diff_s])) if np.any(base_diff_s) else c_same_s

    v_opt = total_energy - c_same_s
    v_samp = c_same_s - c_diff_s
    repro_sig = c_diff_s

    arch_bias = None
    if arch_ids is not None and np.any(diff_s_mask & diff_a_mask & same_e_mask):
        c_diff_s_diff_a = float(np.mean(pair_vals[diff_s_mask & diff_a_mask & same_e_mask]))
        arch_bias = float(c_diff_s - c_diff_s_diff_a)
        repro_sig = c_diff_s_diff_a

    env_bias = None
    if env_ids is not None and np.any(diff_e_mask):
        c_diff_e = float(np.mean(pair_vals[diff_e_mask]))
        env_bias = float(c_diff_s - c_diff_e)
        repro_sig = c_diff_e

    # Multimodality / genuine alternative solution index:
    # Within each sample (and same arch/env), compute residual matrix R_s = G_s - mean(G_s).
    # For isotropic noise across m seeds, singular values are flat (top eigenvalue share ~ 1/(m-1)).
    # For 2 distinct alternative modes, top eigenvalue share -> 1.0!
    mode_scores: List[float] = []
    for s_val in np.unique(s_ids):
        mask = s_ids == s_val
        if int(np.sum(mask)) >= 3:
            sub = G_scaled[mask]
            sub_c = sub - np.mean(sub, axis=0, keepdims=True)
            eig = np.linalg.eigvalsh(sub_c @ sub_c.T)
            eig = np.maximum(eig, 0.0)
            tot = float(np.sum(eig))
            if tot > 1e-12:
                m_sub = len(eig)
                top_share = float(np.max(eig)) / tot
                uniform_share = 1.0 / max(float(m_sub - 1), 1.0)
                excess_conc = max(0.0, (top_share - uniform_share) / max(1.0 - uniform_share, 1e-9))
                mode_scores.append(excess_conc)
    multimodality = float(np.mean(mode_scores)) if mode_scores else 0.0

    # Check exact accounting residual
    recon = repro_sig + v_samp + v_opt
    if arch_bias is not None and env_bias is None:
        recon += arch_bias
    elif env_bias is not None and arch_bias is None:
        recon += env_bias
    ident_res = abs(total_energy - recon)

    return FHSFactorialDecomposition(
        total_energy=float(total_energy),
        reproducible_signal_sq=float(repro_sig),
        sampling_variance=float(v_samp),
        optimization_variance=float(v_opt),
        architecture_bias_sq=arch_bias,
        confounder_env_bias_sq=env_bias,
        multimodality_index=float(multimodality),
        same_sample_inner=float(c_same_s),
        diff_sample_inner=float(c_diff_s),
        identity_residual=float(ident_res),
    )


@dataclass
class SplitProbeCCAResult:
    """Split-Probe Cross-Validated Noise-Corrected CCA between arbitrary hidden spaces."""

    train_corrs: np.ndarray
    val_corrs: np.ndarray          # Unbiased cross-validated canonical correlations
    noise_shell_tau: float
    n_reproducible_dims: int
    shared_functions_all: np.ndarray  # (M, k_repro) averaged canonical functions on all probes
    A_proj: np.ndarray             # (d1, k_repro)
    B_proj: np.ndarray             # (d2, k_repro)
    debiased_cka: float            # Unbiased / cross-validated functional subspace similarity


def split_probe_fhs_cca(
    H1: Any,
    H2: Any,
    split_ratio: float = 0.5,
    reg: float = 1e-3,
    max_dims: int = 12,
    alpha: float = 0.05,
    n_perm: int = 80,
    seed: int = 0,
) -> SplitProbeCCAResult:
    """Compare internal hidden activations `H1 (M, d1)` and `H2 (M, d2)` of two networks
    with arbitrary differing widths, depths, neurons, and topologies in function space.

    Eliminates finite-probe CCA overfitting (F03 / F42) via strict probe-splitting:
      - Discovery probes `P1`: fit regularized CCA directions `(A, B)`.
      - Confirmation probes `P2`: evaluate exact cross-inner-products `<H1_P2 a_k, H2_P2 b_k>`
        (unbiased: E[val_corr] = 0 on pure noise regardless of d1, d2!).
      - Calibrate noise shell `tau` by permuting probe rows of H2 on `P2`.
    """
    X1 = np.asarray(H1, dtype=np.float64)
    X2 = np.asarray(H2, dtype=np.float64)
    if X1.ndim != 2 or X2.ndim != 2 or X1.shape[0] != X2.shape[0]:
        raise ValueError(f"H1 {X1.shape} and H2 {X2.shape} must be 2D with equal M")
    M, d1 = X1.shape
    _, d2 = X2.shape

    rng = np.random.default_rng(seed)
    perm_idx = rng.permutation(M)
    m1 = max(10, min(M - 10, int(round(M * split_ratio))))
    i_tr = perm_idx[:m1]
    i_va = perm_idx[m1:]

    # Center strictly using discovery-probe statistics
    mu1 = np.mean(X1[i_tr], axis=0, keepdims=True)
    mu2 = np.mean(X2[i_tr], axis=0, keepdims=True)
    A_tr = X1[i_tr] - mu1
    B_tr = X2[i_tr] - mu2
    A_va = X1[i_va] - mu1
    B_va = X2[i_va] - mu2

    # Whitened regularized CCA on P1
    C11 = (A_tr.T @ A_tr) / float(len(i_tr)) + reg * np.eye(d1)
    C22 = (B_tr.T @ B_tr) / float(len(i_tr)) + reg * np.eye(d2)
    C12 = (A_tr.T @ B_tr) / float(len(i_tr))

    e1, V1 = np.linalg.eigh(C11)
    e2, V2 = np.linalg.eigh(C22)
    inv_sqrt1 = (V1 / np.sqrt(np.maximum(e1, 1e-12))[None, :]) @ V1.T
    inv_sqrt2 = (V2 / np.sqrt(np.maximum(e2, 1e-12))[None, :]) @ V2.T

    T_mat = inv_sqrt1 @ C12 @ inv_sqrt2
    U, s_tr, Vt = np.linalg.svd(T_mat, full_matrices=False)
    k_max = min(max_dims, len(s_tr))
    U = U[:, :k_max]
    V = Vt[:k_max, :].T
    s_tr = s_tr[:k_max]

    W1 = inv_sqrt1 @ U  # (d1, k_max)
    W2 = inv_sqrt2 @ V  # (d2, k_max)

    # Evaluate on independent confirmation probes P2
    Z1_va = A_va @ W1
    Z2_va = B_va @ W2
    val_corrs = np.zeros(k_max, dtype=np.float64)
    for k in range(k_max):
        n1 = float(np.linalg.norm(Z1_va[:, k]))
        n2 = float(np.linalg.norm(Z2_va[:, k]))
        if n1 > 1e-12 and n2 > 1e-12:
            val_corrs[k] = float(np.dot(Z1_va[:, k], Z2_va[:, k]) / (n1 * n2))

    # Calibrate null shell on P2 via row permutations of Z2_va
    null_max = np.zeros(max(1, int(n_perm)), dtype=np.float64)
    Z1_norm = Z1_va / np.maximum(np.linalg.norm(Z1_va, axis=0, keepdims=True), 1e-12)
    Z2_norm = Z2_va / np.maximum(np.linalg.norm(Z2_va, axis=0, keepdims=True), 1e-12)
    for p in range(len(null_max)):
        rp = rng.permutation(len(i_va))
        c_p = np.sum(Z1_norm * Z2_norm[rp], axis=0)
        null_max[p] = float(np.max(c_p))
    tau = max(0.0, _conformal_quantile(null_max, alpha))

    keep = val_corrs > tau
    k_repro = int(np.sum(keep))
    W1_keep = W1[:, keep]
    W2_keep = W2[:, keep]

    # Shared canonical functions on all probes (averaged, unit-variance standardized)
    F1_all = (X1 - mu1) @ W1_keep
    F2_all = (X2 - mu2) @ W2_keep
    if k_repro > 0:
        F1_all = F1_all / np.maximum(np.std(F1_all, axis=0, keepdims=True), 1e-12)
        F2_all = F2_all / np.maximum(np.std(F2_all, axis=0, keepdims=True), 1e-12)
        shared = 0.5 * (F1_all + F2_all)
    else:
        shared = np.zeros((M, 0), dtype=np.float64)

    # Cross-validated debiased CKA: Frobenius inner product of cross-gram on P2
    # using U-statistic centering (Song et al. / Murphy et al. debiased HSIC)
    K1 = A_va @ A_va.T
    K2 = B_va @ B_va.T
    np.fill_diagonal(K1, 0.0)
    np.fill_diagonal(K2, 0.0)
    m_va = float(len(i_va))
    if m_va >= 4:
        def _hsic_unbiased(Ka: np.ndarray, Kb: np.ndarray) -> float:
            s_a = np.sum(Ka, axis=1)
            s_b = np.sum(Kb, axis=1)
            t1 = float(np.sum(Ka * Kb))
            t2 = float(np.sum(Ka) * np.sum(Kb)) / ((m_va - 1.0) * (m_va - 2.0))
            t3 = 2.0 * float(np.dot(s_a, s_b)) / (m_va - 2.0)
            return (t1 + t2 - t3) / (m_va * (m_va - 3.0))

        h12 = _hsic_unbiased(K1, K2)
        h11 = _hsic_unbiased(K1, K1)
        h22 = _hsic_unbiased(K2, K2)
        dcka = float(h12 / math.sqrt(max(h11 * h22, 1e-15))) if h11 > 0 and h22 > 0 else 0.0
    else:
        dcka = 0.0

    return SplitProbeCCAResult(
        train_corrs=s_tr,
        val_corrs=val_corrs,
        noise_shell_tau=float(tau),
        n_reproducible_dims=k_repro,
        shared_functions_all=shared,
        A_proj=W1_keep,
        B_proj=W2_keep,
        debiased_cka=float(np.clip(dcka, -1.0, 1.0)),
    )


def collective_reproducibility_audit(
    component_evals: Any,
    probe_weights: Optional[Any] = None,
    center: bool = True,
) -> Dict[str, Any]:
    """Compare individual vs collective functional reproducibility.

    Given `component_evals` of shape `(R, C, M)` where replica `r` decomposes its output
    into `C` components `h_{r,1}, ..., h_{r,C}` on `M` probes (`g_r = sum_c h_{r,c}`):

      <g_1, g_2> = sum_c <h_{1,c}, h_{2,c}> + sum_{c != c'} <h_{1,c}, h_{2,c'}>.

    When individual components are arbitrarily permuted or split across collinear features,
    `sum_individual_signal_sq` can be small or negative while `collective_signal_sq` is
    large — certifying superadditive collective reproducibility!
    """
    H = np.asarray(component_evals, dtype=np.float64)
    if H.ndim != 3 or H.shape[0] < 2:
        raise ValueError(f"component_evals must have shape (R >= 2, C, M), got {H.shape}")
    R, C, M = H.shape

    indiv_s2 = np.zeros(C, dtype=np.float64)
    indiv_n2 = np.zeros(C, dtype=np.float64)
    for c in range(C):
        est = fhs_multi_replica(H[:, c, :], probe_weights=probe_weights, center=center, n_null_draws=30)
        indiv_s2[c] = est.signal_sq
        indiv_n2[c] = est.noise_sq

    G_sum = np.sum(H, axis=1)  # (R, M)
    coll_est = fhs_multi_replica(G_sum, probe_weights=probe_weights, center=center, n_null_draws=60)
    sum_indiv = float(np.sum(indiv_s2))
    cross_coupling = float(coll_est.signal_sq - sum_indiv)
    superadditivity_ratio = float(coll_est.signal_sq / max(abs(sum_indiv), 1e-12))

    return {
        "individual_signal_sq": indiv_s2,
        "individual_noise_sq": indiv_n2,
        "sum_individual_signal_sq": sum_indiv,
        "collective_signal_sq": float(coll_est.signal_sq),
        "collective_noise_sq": float(coll_est.noise_sq),
        "cross_component_coupling_sq": cross_coupling,
        "collective_exceeds_individual": bool(coll_est.signal_sq > sum_indiv + 1e-9),
        "superadditivity_ratio": superadditivity_ratio,
        "collective_above_shell": coll_est.signal_above_shell,
    }


def single_model_influence_pseudo_replicas(
    feature_fn: Callable[[np.ndarray], np.ndarray],
    readout_weights: np.ndarray,
    readout_bias: float,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_probe: np.ndarray,
    ridge_alpha: float = 1e-2,
    n_splits: int = 2,
    seed: int = 0,
) -> Dict[str, Any]:
    """Single-model FHS via last-layer Gauss-Newton / Ridge-Influence data-split pseudo-replicas.

    When independent retraining of a large neural network is unavailable, we freeze the
    single trained model's representation `phi(x) = feature_fn(x)` (shape `(N, H)`) and
    compute exact closed-form ridge refits / leave-split-out Gauss-Newton perturbations on
    `n_splits` disjoint partitions of `(X_train, y_train)` — costing O(N H^2) milliseconds
    with ZERO neural retraining!

    Honest theoretical scope:
      - CAN subtract readout-level finite-sample noise and overfitted hidden directions.
      - CANNOT subtract representation-level sampling noise baked into `phi(x)` itself
        (for that, true independent-sample retraining is required).
    """
    Phi_tr = np.asarray(feature_fn(X_train), dtype=np.float64)
    Phi_pr = np.asarray(feature_fn(X_probe), dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.float64).ravel()
    N, H = Phi_tr.shape

    # Augment with intercept column
    A_tr = np.column_stack([Phi_tr, np.ones(N, dtype=np.float64)])
    A_pr = np.column_stack([Phi_pr, np.ones(len(Phi_pr), dtype=np.float64)])
    reg_mat = ridge_alpha * np.eye(H + 1, dtype=np.float64)
    reg_mat[-1, -1] = 1e-8  # Do not shrink bias

    rng = np.random.default_rng(seed)
    idx = rng.permutation(N)
    splits = np.array_split(idx, max(2, int(n_splits)))

    pseudo_preds = np.zeros((len(splits), len(Phi_pr)), dtype=np.float64)
    split_weights = np.zeros((len(splits), H + 1), dtype=np.float64)
    for r, s_idx in enumerate(splits):
        As = A_tr[s_idx]
        ys = y_tr[s_idx]
        lhs = (As.T @ As) / float(len(s_idx)) + reg_mat
        rhs = (As.T @ ys) / float(len(s_idx))
        w_r = np.linalg.solve(lhs, rhs)
        split_weights[r] = w_r
        pseudo_preds[r] = A_pr @ w_r

    fhs_est = fhs_multi_replica(pseudo_preds, center=True, seed=seed)
    aniso = fhs_anisotropic_operator(split_weights[:, :H])

    # Denoised single-model readout (Wiener-filtered and debiased support-gated)
    parent_pred = Phi_pr @ np.asarray(readout_weights, dtype=np.float64).ravel() + float(readout_bias)
    b_mean = float(np.mean(split_weights[:, H]))
    wiener_pred = Phi_pr @ aniso.denoised_mean_wiener + b_mean
    debiased_pred = Phi_pr @ aniso.denoised_mean_debiased + b_mean

    return {
        "pseudo_preds": pseudo_preds,
        "fhs_estimate": fhs_est,
        "anisotropic_weights": aniso,
        "parent_probe_pred": parent_pred,
        "wiener_probe_pred": wiener_pred,
        "debiased_probe_pred": debiased_pred,
        "wiener_weights": aniso.denoised_mean_wiener,
        "debiased_weights": aniso.denoised_mean_debiased,
        "bias": b_mean,
    }


def single_model_subnetwork_pseudo_replicas(
    hidden_probe: np.ndarray,
    readout_weights: np.ndarray,
    readout_bias: float,
    seed: int = 0,
) -> FHSMultiReplicaEstimate:
    """Single-model FHS by partitioning hidden neurons into two disjoint halves.

    Measures internal redundancy vs single-neuron idiosyncratic noise WITHOUT access to
    training data or retraining:
        g^{(1)}(x) = 2 * sum_{j in H1} w_j h_j(x) + b
        g^{(2)}(x) = 2 * sum_{j in H2} w_j h_j(x) + b.

    Honest theoretical scope:
      - Subtracts unshared single-neuron memorization/noise.
      - Does NOT subtract training-sample noise shared across both neuron halves.
    """
    H = np.asarray(hidden_probe, dtype=np.float64)
    w = np.asarray(readout_weights, dtype=np.float64).ravel()
    rng = np.random.default_rng(seed)
    perm = rng.permutation(H.shape[1])
    mid = H.shape[1] // 2
    h1, h2 = perm[:mid], perm[mid:]
    scale1 = float(H.shape[1]) / max(float(len(h1)), 1.0)
    scale2 = float(H.shape[1]) / max(float(len(h2)), 1.0)
    g1 = scale1 * (H[:, h1] @ w[h1]) + float(readout_bias)
    g2 = scale2 * (H[:, h2] @ w[h2]) + float(readout_bias)
    return fhs_multi_replica(np.vstack([g1, g2]), center=True, seed=seed)
