"""Adaptive Noise Primitives for Functional Hypersphere Subtraction (`san.fhs.noise_primitives`).

Generalizes the Euclidean Gaussian hypersphere assumption to diverse zero-mean RANDOM noise
characters (distinct from systematic bias):

  1. `gaussian_l2`              — Homoscedastic light-tailed symmetric noise (Euclidean L^2).
  2. `student_t_robust`         — Heavy-tailed / impulsive outlier noise (Huber/Student-t loss,
                                  IRLS crystal readout, Median-of-Means FHS U-statistic, and
                                  proper Student-t log-loss Kraft-MDL gate!).
  3. `heteroscedastic_precision`— Input-dependent variance sigma(x)^2 (learns smooth positive
                                  variance envelope from squared residuals/disagreements ->
                                  precision-weighted Hilbert metric w(x) = 1/(sigma_hat^2(x)+s0^2)
                                  where the exact polarization identity still holds, plus WLS
                                  crystal readout and heteroscedastic Gaussian NLL!).
  4. `skewed_mean_preserving`   — Asymmetric zero-mean noise (strong skewness, moderate tails:
                                  preserves unbiased L^2 conditional mean instead of median-biased
                                  Huber/L1!).
  5. `correlated_field`         — Spatially / input-correlated smooth random-field noise
                                  (high spatial autocorrelation in g_1 - g_2 across neighboring
                                  probes; uses cross-replica consensus target blending & exact
                                  replica-level noise shell so smooth random noise is subtracted!).

All diagnostics and primitive selections are computed strictly from discovery/replica
residuals and confirmed via proper log-likelihood on confirmation data (zero test peeking).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.special import gammaln
from sklearn.linear_model import Ridge

from san.fhs.theory import FHSMultiReplicaEstimate, fhs_multi_replica


def student_t_nll_bits(y: np.ndarray, pred: np.ndarray, nu: float = 3.0) -> float:
    """Proper Student-t negative log-likelihood in bits (scale estimated via MAD)."""
    res = np.asarray(y, dtype=np.float64) - np.asarray(pred, dtype=np.float64)
    n = len(res)
    if n == 0:
        return 0.0
    # Robust scale estimate (consistent for Student-t, immune to 20-sigma spikes!)
    mad = float(np.median(np.abs(res - float(np.median(res)))))
    scale = max(1.4826 * mad, 1e-4)
    # Optimize scale quickly over a tiny log-grid for exact proper NLL
    best_nll = float("inf")
    c_const = gammaln(0.5 * (nu + 1.0)) - gammaln(0.5 * nu) - 0.5 * math.log(nu * math.pi)
    for mult in (0.6, 0.85, 1.0, 1.25, 1.6):
        s = max(scale * mult, 1e-4)
        ll = n * (c_const - math.log(s)) - 0.5 * (nu + 1.0) * float(np.sum(np.log1p((res / s) ** 2 / nu)))
        nll_bits = -ll / math.log(2.0)
        if nll_bits < best_nll:
            best_nll = nll_bits
    return float(best_nll)


def heteroscedastic_nll_bits(y: np.ndarray, pred: np.ndarray, var_hat: np.ndarray) -> float:
    """Proper heteroscedastic Gaussian NLL in bits given predicted local variance `var_hat(x)`."""
    res2 = (np.asarray(y, dtype=np.float64) - np.asarray(pred, dtype=np.float64)) ** 2
    v = np.maximum(np.asarray(var_hat, dtype=np.float64).ravel(), 1e-5)
    # Calibrate global scalar multiplier c on variance so NLL is strictly proper
    c = max(float(np.mean(res2 / v)), 1e-4)
    v_cal = v * c
    nll_nats = 0.5 * float(np.sum(np.log(2.0 * math.pi * v_cal) + res2 / v_cal))
    return float(nll_nats / math.log(2.0))


def gaussian_nll_bits(y: np.ndarray, pred: np.ndarray) -> float:
    mse = max(float(np.mean((y - pred) ** 2)), 1e-12)
    return float(0.5 * len(y) * math.log2(2.0 * math.pi * math.e * mse))


def median_of_means_fhs(
    G: np.ndarray,
    n_blocks: int = 9,
    center: bool = True,
    alpha: float = 0.05,
    seed: int = 0,
) -> Dict[str, Any]:
    """Heavy-tail-safe Median-of-Means (MoM) FHS U-statistic across probe blocks.

    Partitions M probes into B disjoint blocks, computes the exact cross-replica FHS
    inner product S2_b and noise N2_b on each block, and takes the block MEDIAN.
    Achieves sub-Gaussian concentration even when functional errors have heavy tails /
    outliers (e.g. Student-t with nu=2.1)!
    """
    G_arr = np.asarray(G, dtype=np.float64)
    R, M = G_arr.shape
    rng = np.random.default_rng(seed)
    perm = rng.permutation(M)
    B = max(3, min(int(n_blocks), M // 16))
    blocks = np.array_split(perm, B)

    s2_blocks = np.zeros(B, dtype=np.float64)
    n2_blocks = np.zeros(B, dtype=np.float64)
    for b_idx, idx in enumerate(blocks):
        Gb = G_arr[:, idx]
        if center:
            Gb = Gb - np.median(Gb, axis=1, keepdims=True)
        g_bar = np.mean(Gb, axis=0)
        s2_b = (float(np.mean(g_bar ** 2)) - float(np.mean(Gb ** 2)) / float(R)) * (float(R) / float(R - 1))
        n2_b = float(np.sum((Gb - g_bar[None, :]) ** 2)) / float((R - 1) * len(idx))
        s2_blocks[b_idx] = s2_b
        n2_blocks[b_idx] = n2_b

    s2_med = float(np.median(s2_blocks))
    n2_med = float(np.median(n2_blocks))
    # Empirical MAD across blocks gives outlier-proof noise shell!
    mad_s2 = float(np.median(np.abs(s2_blocks - s2_med))) * 1.4826
    z = math.sqrt(2.0 * math.log(max(2.0 / max(alpha, 1e-9), 2.0)))
    # Also require positive majority of blocks (> 75%)
    frac_pos = float(np.mean(s2_blocks > 0.0))
    tau_mom = max(z * mad_s2 / math.sqrt(float(B)), z * math.sqrt(2.0 / max(float(R * (R - 1) * M), 1.0)) * n2_med)
    above = bool(s2_med > tau_mom and frac_pos >= 0.70 and s2_med > 1e-10)
    return {
        "signal_sq_mom": s2_med,
        "noise_sq_mom": n2_med,
        "tau_mom": float(tau_mom),
        "frac_positive_blocks": frac_pos,
        "signal_above_shell": above,
    }


class HeteroscedasticVarianceModel:
    """Lightweight positive log-variance model sigma_hat^2(x) learned from squared residuals.

    Uses linear + quadratic + absolute features of x with strong Ridge regularization on
    log(res^2 + eps) so it captures input-dependent noise envelopes without overfitting!
    """

    def __init__(self, ridge: float = 20.0, floor_ratio: float = 0.08):
        self.ridge = float(ridge)
        self.floor_ratio = float(floor_ratio)
        self.model = Ridge(alpha=self.ridge)
        self.x_mean: Optional[np.ndarray] = None
        self.x_std: Optional[np.ndarray] = None
        self.median_var: float = 1.0
        self.fitted: bool = False
        self.r2_logvar: float = 0.0

    def _feat(self, X: np.ndarray) -> np.ndarray:
        Xn = np.clip((X - self.x_mean) / self.x_std, -5.0, 5.0)
        return np.hstack([Xn, Xn * Xn, np.abs(Xn)])

    def fit(self, X: np.ndarray, sq_residuals: np.ndarray) -> "HeteroscedasticVarianceModel":
        X_arr = np.asarray(X, dtype=np.float64)
        r2 = np.maximum(np.asarray(sq_residuals, dtype=np.float64).ravel(), 1e-6)
        self.x_mean = np.mean(X_arr, axis=0)
        self.x_std = np.maximum(np.std(X_arr, axis=0), 1e-6)
        self.median_var = max(float(np.median(r2)), 1e-4)

        F = self._feat(X_arr)
        # Winsorize extreme impulsive spikes at 80 * median_var when estimating the smooth
        # log-variance envelope so random 15-sigma outliers do not trigger false heteroscedasticity!
        r2_win = np.minimum(r2, 80.0 * self.median_var)
        target = np.log(r2_win + 0.05 * self.median_var)
        # Split-half check to verify genuine heteroscedasticity (prevents overfitting homoscedastic noise!)
        mid = len(X_arr) // 2
        m_tmp = Ridge(alpha=self.ridge).fit(F[:mid], target[:mid])
        pred_h2 = m_tmp.predict(F[mid:])
        ss_res = float(np.sum((target[mid:] - pred_h2) ** 2))
        ss_tot = max(float(np.sum((target[mid:] - float(np.mean(target[mid:]))) ** 2)), 1e-12)
        self.r2_logvar = float(1.0 - ss_res / ss_tot)

        self.model.fit(F, target)
        self.fitted = True
        return self

    def predict_var(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted:
            return np.full(len(X), self.median_var, dtype=np.float64)
        F = self._feat(np.asarray(X, dtype=np.float64))
        lv = np.clip(self.model.predict(F), -8.0, 8.0)
        v = np.exp(lv)
        floor = self.floor_ratio * self.median_var
        return np.maximum(v, floor)

    def precision_weights(self, X: np.ndarray) -> np.ndarray:
        v = self.predict_var(X)
        w = 1.0 / (v + 0.05 * self.median_var)
        return w / max(float(np.mean(w)), 1e-12)


@dataclass
class NoiseCharacterDiagnosis:
    """Autonomous diagnosis of random noise character from discovery/replica residuals."""

    chosen_primitive: str  # "gaussian_l2" | "student_t_robust" | "heteroscedastic_precision" | "skewed_mean_preserving" | "correlated_field"
    excess_kurtosis: float
    skewness: float
    outlier_frac_4mad: float
    tail_asymmetry: float
    hetero_r2_logvar: float
    spatial_autocorr: float
    estimated_nu: float
    variance_model: Optional[HeteroscedasticVarianceModel] = None
    notes: str = ""


def _estimate_spatial_autocorr(X_pts: np.ndarray, err_vec: np.ndarray, max_pts: int = 300) -> float:
    """Compute 1-NN spatial correlation of residuals in standardized input space.

    For i.i.d. pointwise noise, 1-NN correlation is ~0; for a spatially correlated smooth
    random field xi(x) ~ GP, 1-NN correlation is strongly positive (0.35-0.85).
    """
    n = min(len(X_pts), max_pts)
    if n < 12:
        return 0.0
    Xs = np.asarray(X_pts[:n], dtype=np.float64)
    e = np.asarray(err_vec[:n], dtype=np.float64).ravel()
    ec = e - float(np.mean(e))
    sd = float(np.std(ec))
    if sd < 1e-10:
        return 0.0
    Xn = (Xs - np.mean(Xs, axis=0, keepdims=True)) / np.maximum(np.std(Xs, axis=0, keepdims=True), 1e-6)
    D2 = np.sum((Xn[:, None, :] - Xn[None, :, :]) ** 2, axis=2)
    np.fill_diagonal(D2, np.inf)
    nn_idx = np.argmin(D2, axis=1)
    c = float(np.corrcoef(ec, ec[nn_idx])[0, 1])
    return 0.0 if not math.isfinite(c) else c


def correlated_field_fhs_gate(
    G: np.ndarray,
    spatial_autocorr: float,
    replica_weights: Optional[np.ndarray] = None,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Effective-DOF FHS gate for spatially correlated random-field noise (F08/F35 safe).

    Under spatially correlated noise across probes, effective probe DOF is reduced from M to
    M_eff = max(2, M * (1 - rho_sp) / (1 + rho_sp)) AND bounded above by the Hilbert-Schmidt
    effective rank of centered replica differences.
    """
    G_arr = np.asarray(G, dtype=np.float64)
    R, M = G_arr.shape
    Gc = G_arr - np.mean(G_arr, axis=1, keepdims=True)
    if replica_weights is None:
        w = np.full(R, 1.0 / float(R), dtype=np.float64)
    else:
        w = np.asarray(replica_weights, dtype=np.float64).ravel()
        w = w / max(float(np.sum(w)), 1e-15)
    sum_w2 = float(np.sum(w * w))
    denom = max(1.0 - sum_w2, 1e-15)
    r_eff = 1.0 / max(sum_w2, 1e-15)

    g_bar = w @ Gc
    s2 = float((float(np.mean(g_bar ** 2)) - float(np.sum((w * w) * np.mean(Gc ** 2, axis=1)))) / denom)
    diffs = Gc - g_bar[None, :]
    n2 = float(np.sum(w[:, None] * (diffs ** 2)) / (denom * float(M)))

    rho = max(0.0, min(0.92, float(spatial_autocorr)))
    m_eff_rho = max(4.0, float(M) * (1.0 - rho) / (1.0 + rho))
    z_alpha = math.sqrt(2.0 * math.log(max(2.0 / max(alpha, 1e-9), 2.0)))
    tau_corr = z_alpha * math.sqrt(2.0 / max(r_eff * (r_eff - 1.0) * m_eff_rho, 1.0)) * n2
    return {
        "signal_sq": s2,
        "noise_sq": n2,
        "m_eff": m_eff_rho,
        "tau_corr": float(tau_corr),
        "signal_above_shell": bool(s2 > tau_corr and s2 > 1e-10),
    }


def make_fixed_noise_diagnosis(
    primitive: str,
    X_disc: Optional[np.ndarray] = None,
    residuals_disc: Optional[np.ndarray] = None,
    nu: float = 3.0,
) -> NoiseCharacterDiagnosis:
    """Create a fixed NoiseCharacterDiagnosis for controlled ablation arms."""
    var_mod = None
    het_r2 = 0.0
    if primitive == "heteroscedastic_precision" and X_disc is not None and residuals_disc is not None:
        rc = np.asarray(residuals_disc, dtype=np.float64).ravel()
        rc = rc - float(np.mean(rc))
        var_mod = HeteroscedasticVarianceModel(ridge=25.0).fit(X_disc, rc ** 2)
        het_r2 = var_mod.r2_logvar
    return NoiseCharacterDiagnosis(
        chosen_primitive=primitive,
        excess_kurtosis=0.0,
        skewness=0.0,
        outlier_frac_4mad=0.0,
        tail_asymmetry=0.0,
        hetero_r2_logvar=round(float(het_r2), 4),
        spatial_autocorr=0.45 if primitive == "correlated_field" else 0.0,
        estimated_nu=float(nu),
        variance_model=var_mod,
        notes=f"Fixed primitive override: {primitive}",
    )


def diagnose_noise_character(
    X_disc: np.ndarray,
    residuals_disc: np.ndarray,
    splits: Optional[Sequence[np.ndarray]] = None,
) -> NoiseCharacterDiagnosis:
    """Autonomously diagnose the random noise character strictly from discovery OOF residuals
    (zero test peeking!).

    Diagnostic priority (statistically grounded):
      1. Spatially correlated random field (`sp_corr >= 0.22`): checked first because a single
         smooth random field can create spurious local variance ripples (`het_r2 ~ 0.08`) while
         pointwise heteroscedastic noise has `sp_corr ~ 0`.
      2. Heteroscedasticity (`het_r2 >= 0.10`): checked BEFORE marginal kurtosis, because a
         heteroscedastic Gaussian scale mixture naturally exhibits high marginal kurtosis!
      3. Asymmetric skewed zero-mean noise: uses outlier-robust trimmed skewness (winsorized at
         +/-6 MAD) AND one-sided tail asymmetry (`tail_asym >= 0.55`) because raw 3rd-moment
         skewness has infinite variance under Student-t (nu < 6) and misfires on symmetric spikes!
      4. Symmetric heavy-tailed / impulsive outliers (`outlier_frac >= 0.020` or `ex_kurt >= 3.5`):
         uses Student-t / Huber loss, IRLS crystal readout, MoM-FHS, and Student-t NLL.
      5. Otherwise: homoscedastic light-tailed symmetric `gaussian_l2`.
    """
    X_arr = np.asarray(X_disc, dtype=np.float64)
    r = np.asarray(residuals_disc, dtype=np.float64).ravel()
    rc = r - float(np.mean(r))
    med = float(np.median(r))
    mad = max(1.4826 * float(np.median(np.abs(r - med))), 1e-8)

    # 1. Tail & robust asymmetry statistics
    pos_out = float(np.mean((r - med) > 4.0 * mad))
    neg_out = float(np.mean((med - r) > 4.0 * mad))
    outlier_frac = pos_out + neg_out
    tail_asym = abs(pos_out - neg_out) / max(outlier_frac, 1e-8) if outlier_frac > 0.005 else 0.0

    m2 = float(np.mean(rc ** 2))
    m3 = float(np.mean(rc ** 3))
    m4 = float(np.mean(rc ** 4))
    raw_skew = m3 / max(m2 ** 1.5, 1e-12)
    ex_kurt = m4 / max(m2 ** 2, 1e-12) - 3.0

    # Trimmed skewness (winsorized at +/-6 MAD) — immune to single +/-25-sigma Student-t draws!
    r_trim = np.clip(r - med, -6.0 * mad, 6.0 * mad)
    r_tc = r_trim - float(np.mean(r_trim))
    m2_t = float(np.mean(r_tc ** 2))
    m3_t = float(np.mean(r_tc ** 3))
    trim_skew = m3_t / max(m2_t ** 1.5, 1e-12)

    # 2. Spatial / input-correlated random field check (within-split 1-NN correlation!)
    if splits is not None and len(splits) >= 2:
        sp_vals = [_estimate_spatial_autocorr(X_arr[sp], rc[sp], max_pts=300) for sp in splits if len(sp) >= 15]
        sp_corr = float(np.mean(sp_vals)) if sp_vals else _estimate_spatial_autocorr(X_arr, rc, max_pts=300)
    else:
        sp_corr = _estimate_spatial_autocorr(X_arr, rc, max_pts=300)

    # 3. Heteroscedasticity: split-half OOF R^2 of winsorized log(r^2) on X
    var_mod = HeteroscedasticVarianceModel(ridge=25.0).fit(X_arr, rc ** 2)
    het_r2 = var_mod.r2_logvar

    # Estimate Student-t degrees of freedom nu from excess kurtosis
    if ex_kurt > 1.5:
        nu_est = max(2.2, min(8.0, 4.0 + 6.0 / max(ex_kurt, 0.5)))
    else:
        nu_est = 30.0

    # Decision hierarchy:
    is_asymmetric_skew = (
        (abs(trim_skew) >= 0.85 and tail_asym >= 0.55)
        or (abs(trim_skew) >= 1.25 and abs(raw_skew) >= 1.0)
    )
    if sp_corr >= 0.22:
        chosen = "correlated_field"
        note = (
            f"Spatially correlated random-field noise (within-split 1-NN autocorr={sp_corr:.3f}); "
            f"using cross-replica FHS cancellation & effective-DOF noise shell."
        )
    elif het_r2 >= 0.10:
        chosen = "heteroscedastic_precision"
        note = (
            f"Heteroscedastic noise (OOF log-var R2={het_r2:.3f}, raw kurt={ex_kurt:.1f}); "
            f"whitening via precision-weighted Hilbert metric w(x)=1/sigma^2(x)."
        )
    elif is_asymmetric_skew:
        chosen = "skewed_mean_preserving"
        note = (
            f"Skewed zero-mean noise (trim_skew={trim_skew:+.2f}, tail_asym={tail_asym:.2f}); "
            f"keeping mean-unbiased L2 primitive to prevent Huber/L1 median bias."
        )
    elif outlier_frac >= 0.020 or ex_kurt >= 3.5:
        chosen = "student_t_robust"
        note = (
            f"Symmetric heavy-tailed/impulsive noise (kurt={ex_kurt:.1f}, >4MAD={outlier_frac:.3f}, "
            f"tail_asym={tail_asym:.2f}); using Student-t/Huber loss (nu={nu_est:.1f}), IRLS & MoM-FHS."
        )
    else:
        chosen = "gaussian_l2"
        note = (
            f"Homoscedastic symmetric light-tailed noise (kurt={ex_kurt:.2f}, trim_skew={trim_skew:.2f}, "
            f"hetR2={het_r2:.3f}, sp={sp_corr:.2f}); Euclidean L2 hypersphere."
        )

    return NoiseCharacterDiagnosis(
        chosen_primitive=chosen,
        excess_kurtosis=round(float(ex_kurt), 3),
        skewness=round(float(trim_skew), 3),
        outlier_frac_4mad=round(float(outlier_frac), 4),
        tail_asymmetry=round(float(tail_asym), 3),
        hetero_r2_logvar=round(float(het_r2), 4),
        spatial_autocorr=round(float(sp_corr), 4),
        estimated_nu=round(float(nu_est), 2),
        variance_model=var_mod if chosen == "heteroscedastic_precision" else None,
        notes=note,
    )


def fit_crystal_readout_with_primitive(
    graph: Any,
    X: np.ndarray,
    y: np.ndarray,
    primitive: str,
    var_model: Optional[HeteroscedasticVarianceModel] = None,
    ridge: float = 1e-4,
    n_irls: int = 8,
) -> None:
    """Fit `FHSGraph` readout weights using the matched noise primitive!

    - `gaussian_l2` / `skewed_mean_preserving` / `correlated_field`: exact mean-unbiased Ridge.
    - `student_t_robust`: Iteratively Reweighted Least Squares (IRLS) with Student-t (nu=3)
      weights (immune to 15-sigma impulsive spikes!).
    - `heteroscedastic_precision`: Weighted Least Squares (WLS / FGLS) with precision weights
      `w_i = 1 / sigma_hat^2(x_i)` (achieves Gauss-Markov minimum variance!).
    """
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    N = len(y_arr)
    if not graph.nodes:
        graph.weights = np.zeros(0, dtype=np.float64)
        graph.col_means = np.zeros(0, dtype=np.float64)
        graph.col_stds = np.ones(0, dtype=np.float64)
        if primitive == "student_t_robust":
            graph.intercept = float(np.median(y_arr))
        elif primitive == "heteroscedastic_precision" and var_model is not None:
            w = var_model.precision_weights(X)
            graph.intercept = float(np.sum(w * y_arr) / max(float(np.sum(w)), 1e-12))
        else:
            graph.intercept = float(np.mean(y_arr))
        return

    Phi = graph.evaluate_nodes(X)
    mu = np.mean(Phi, axis=0)
    sd = np.maximum(np.std(Phi, axis=0), 1e-8)
    Phi_n = (Phi - mu[None, :]) / sd[None, :]
    K = Phi_n.shape[1]
    A = np.column_stack([Phi_n, np.ones(N, dtype=np.float64)])
    reg = ridge * np.eye(K + 1, dtype=np.float64)
    reg[-1, -1] = 1e-9

    if primitive == "heteroscedastic_precision" and var_model is not None:
        w = var_model.precision_weights(X)
        wn = w / max(float(np.mean(w)), 1e-12)
        Aw = A * wn[:, None]
        theta = np.linalg.solve((Aw.T @ A) / float(N) + reg, (Aw.T @ y_arr) / float(N))
    elif primitive == "student_t_robust":
        # IRLS initialized from median-centered Huber step -> Student-t (nu=3) weights
        theta = np.zeros(K + 1, dtype=np.float64)
        theta[-1] = float(np.median(y_arr))
        nu = 3.0
        for _ in range(n_irls):
            res = y_arr - A @ theta
            s = max(1.4826 * float(np.median(np.abs(res - float(np.median(res))))), 1e-4)
            w = (nu + 1.0) / (nu + (res / s) ** 2)
            wn = w / max(float(np.mean(w)), 1e-12)
            Aw = A * wn[:, None]
            theta = np.linalg.solve((Aw.T @ A) / float(N) + reg, (Aw.T @ y_arr) / float(N))
    else:
        theta = np.linalg.solve((A.T @ A) / float(N) + reg, (A.T @ y_arr) / float(N))

    graph.weights = theta[:K]
    graph.intercept = float(theta[K])
    graph.col_means = mu
    graph.col_stds = sd


def proper_nll_with_primitive(
    y: np.ndarray,
    pred: np.ndarray,
    X: np.ndarray,
    diag: Optional[NoiseCharacterDiagnosis],
) -> float:
    """Evaluate strictly proper NLL in bits matched to the diagnosed noise character.

    For `correlated_field`, applies moderate effective-DOF damping (paired with
    `correlated_field_fhs_gate` on cross-replica probes) so smooth random fields cannot
    trigger false discoveries without starving real mechanisms against structural bits.
    """
    if diag is None:
        return gaussian_nll_bits(y, pred)
    if diag.chosen_primitive == "student_t_robust":
        return student_t_nll_bits(y, pred, nu=diag.estimated_nu)
    if diag.chosen_primitive == "heteroscedastic_precision" and diag.variance_model is not None:
        return heteroscedastic_nll_bits(y, pred, diag.variance_model.predict_var(X))
    if diag.chosen_primitive == "correlated_field":
        rho = max(0.0, min(0.85, float(diag.spatial_autocorr)))
        eff_ratio = max(0.60, 1.0 - 0.45 * rho)
        return eff_ratio * gaussian_nll_bits(y, pred)
    return gaussian_nll_bits(y, pred)
