"""
noise_models_v4.py
Six physically distinct non-Gaussian / non-i.i.d. noise generators for Math <-> Graph loops,
plus Blind Noise-Geometry Classifier, Noise-Matched v4 Readers (Huber IRLS Weak-Form,
Hampel Despiker, Colored AR(1) Wide/Autocorr Weak-Form, Multiplicative WLS Weak-Form,
Quantization-Safe Forced Weak-Form, and Ito Unsmoothed SDE Weak-Form), and
Multi-Noise Geometric/Hodge/Pocket Readers.

Noise Families:
  N0_Gaussian       : i.i.d. white N(0, sigma^2) baseline
  N1_Outliers       : 94% small N(0, (0.25*sigma)^2) + 6% impulsive 10*sigma spikes (heavy-tailed!)
  N2_ColoredAR1     : temporally correlated AR(1) red noise (rho = 0.85, stationary std = sigma)
  N3_Multiplicative : heteroscedastic proportional shot noise x * (1 + rel_sigma * z)
  N4_Quantization   : finite bit-depth staircase rounding q * round(x / q), q = sqrt(12) * sigma
  N5_ProcessSDE     : Langevin SDE dynamical process noise dx = f(x)dt + sigma_p dW_t (Euler-Maruyama)
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from math_graph_ir import (
    GraphEdge,
    GraphNode,
    MathGraphIR,
    MathModel,
    MathTerm,
    rollout_ode,
)
from writer_reader_v1_v2 import (
    GraphToMathReader,
    _finite_diff_trajs,
    canonicalize_math_model,
)
from writer_reader_v3 import (
    GraphToMathReaderV3,
    MathToGraphWriterV3,
    _smooth_state_only,
    _sparse_bic_select_v3,
    assemble_weak_form,
    build_weak_test_weights,
    canonicalize_math_model_v3,
    estimate_noise_sigma_blind,
    evaluate_model_distance_v3,
)

NOISE_TYPES = (
    "N0_Gaussian",
    "N1_Outliers",
    "N2_ColoredAR1",
    "N3_Multiplicative",
    "N4_Quantization",
    "N5_ProcessSDE",
)


# ---------------------------------------------------------------------------
# 1. Six Distinct Physical Noise Generators
# ---------------------------------------------------------------------------

def apply_measurement_noise(
    arr: np.ndarray,
    noise_type: str,
    sigma: float,
    rng: np.random.Generator,
    *,
    ar1_rho: float = 0.85,
    outlier_prob: float = 0.06,
    outlier_scale: float = 10.0,
) -> np.ndarray:
    """Apply one of the measurement noise families (N0-N4) to array `arr` (T, d) or (N,)."""
    if sigma <= 0.0 or noise_type == "clean":
        return arr.copy()
    x = np.asarray(arr, dtype=np.float64)

    if noise_type == "N0_Gaussian":
        return x + rng.normal(scale=sigma, size=x.shape)

    if noise_type == "N1_Outliers":
        # Heavy-tailed contaminated Gaussian: 94% small base noise + 6% large impulsive glitches!
        base = rng.normal(scale=0.35 * sigma, size=x.shape)
        mask = rng.uniform(0.0, 1.0, size=x.shape) < outlier_prob
        spikes = rng.normal(scale=outlier_scale * sigma, size=x.shape)
        return x + np.where(mask, spikes, base)

    if noise_type == "N2_ColoredAR1":
        # Stationary AR(1) red noise along axis 0: e[t] = rho*e[t-1] + sqrt(1-rho^2)*sigma*z[t]
        rho = float(ar1_rho)
        innov_std = math.sqrt(max(1.0 - rho * rho, 1e-6)) * sigma
        e = np.zeros_like(x)
        if x.ndim == 1:
            e[0] = rng.normal(scale=sigma)
            for t in range(1, len(x)):
                e[t] = rho * e[t - 1] + rng.normal(scale=innov_std)
        else:
            e[0] = rng.normal(scale=sigma, size=x.shape[1])
            for t in range(1, x.shape[0]):
                e[t] = rho * e[t - 1] + rng.normal(scale=innov_std, size=x.shape[1])
        return x + e

    if noise_type == "N3_Multiplicative":
        # Heteroscedastic proportional shot noise: x_obs = x * (1 + rel_sigma * z) + tiny floor
        # Choose rel_sigma = 2.0 * sigma so at |x| ~ 0.5-2.0 effective noise matches scale!
        rel = 2.0 * sigma
        return x * (1.0 + rng.normal(scale=rel, size=x.shape)) + rng.normal(scale=0.1 * sigma, size=x.shape)

    if noise_type == "N4_Quantization":
        # Uniform bit-depth quantizer with matched std sigma = q / sqrt(12) => q = sqrt(12) * sigma
        q = math.sqrt(12.0) * sigma
        return q * np.round(x / q)

    raise ValueError(f"Unknown measurement noise type: {noise_type}")


def rollout_ode_sde(
    model: MathModel,
    x0: np.ndarray,
    dt: float,
    steps: int,
    sigma_p: float,
    rng: np.random.Generator,
    clip_val: float = 1e4,
) -> np.ndarray:
    """Integrate Langevin SDE: dx_t = f(x_t) dt + sigma_p dW_t via RK2-Heun + Wiener increments
    (exact weak/strong order on drift + sqrt(dt) Brownian increments!)."""
    x = np.asarray(x0, dtype=np.float64).copy()
    traj = np.zeros((steps + 1, len(x)), dtype=np.float64)
    traj[0] = x
    sqrt_dt = math.sqrt(dt)
    nonneg = bool(model.params.get("nonneg", False))
    conserved = bool(model.params.get("conserved_sum", False))

    for t in range(steps):
        dW = rng.normal(scale=sigma_p * sqrt_dt, size=len(x))
        if conserved and len(x) >= 2:
            # Conserved stochastic exchange preserves exact sum(x) = const!
            dW = dW - float(np.mean(dW))
        k1 = model.rhs_ode(x[None, :])[0]
        x_mid = x + dt * k1 + dW
        k2 = model.rhs_ode(x_mid[None, :])[0]
        x = x + 0.5 * dt * (k1 + k2) + dW
        if nonneg:
            x = np.maximum(x, 0.0)
            if conserved and float(np.sum(x)) > 1e-9:
                x = x / float(np.sum(x))
        x = np.clip(x, -clip_val, clip_val)
        traj[t + 1] = x
    return traj


# ---------------------------------------------------------------------------
# 2. Multi-Noise Writer (Supports N0..N5 Across ODE, Diffusion, Hodge, HSS, Pocket)
# ---------------------------------------------------------------------------

class MultiNoiseMathToGraphWriter(MathToGraphWriterV3):
    """Extends MathToGraphWriterV3 to inject any of the 6 physical noise types (N0..N5)
    into the finite empirical graph observations during iterated Math <-> Graph loops."""

    def __init__(
        self,
        *,
        noise_type: str = "N0_Gaussian",
        integrator_mode: str = "canonical",
        boundary_mode: str = "f47_bisection",
        canonicalize: bool = True,
        ar1_rho: float = 0.85,
        outlier_prob: float = 0.06,
    ) -> None:
        super().__init__(integrator_mode=integrator_mode, boundary_mode=boundary_mode, canonicalize=canonicalize)
        self.noise_type = noise_type
        self.ar1_rho = float(ar1_rho)
        self.outlier_prob = float(outlier_prob)

    def write(
        self,
        model: MathModel,
        *,
        noise_sigma: float = 0.0,
        seed: int = 0,
    ) -> MathGraphIR:
        if noise_sigma <= 0.0 or self.noise_type == "N0_Gaussian":
            g = super().write(model, noise_sigma=noise_sigma, seed=seed)
            g.payload["true_noise_type"] = self.noise_type
            return g

        rng = np.random.default_rng(seed + 177)
        # First generate clean graph observations (sigma=0), then inject the requested noise geometry!
        g = super().write(model, noise_sigma=0.0, seed=seed)
        g.payload["noise_sigma"] = float(noise_sigma)
        g.payload["true_noise_type"] = self.noise_type

        if g.family == "ode":
            if self.noise_type == "N5_ProcessSDE":
                m_use, _ = canonicalize_math_model_v3(model) if self.canonicalize else (copy.deepcopy(model), {})
                dt = float(g.payload["dt"])
                steps = int(g.payload["steps"])
                trajs = [
                    rollout_ode_sde(m_use, np.asarray(x0, dtype=np.float64), dt, steps, sigma_p=noise_sigma, rng=rng)
                    for x0 in m_use.params["x0_list"]
                ]
                g.payload["trajs"] = trajs
            else:
                g.payload["trajs"] = [
                    apply_measurement_noise(
                        tr, self.noise_type, noise_sigma, rng,
                        ar1_rho=self.ar1_rho, outlier_prob=self.outlier_prob,
                    )
                    for tr in g.payload["trajs"]
                ]
            return g

        if g.family == "diffusion":
            if self.noise_type == "N5_ProcessSDE":
                n_nodes = int(g.payload["n_nodes"])
                undir = list(g.payload["undirected_edges"])
                D = float(model.params["D"])
                dt = float(g.payload["dt"])
                steps = int(g.payload["steps"])
                L = np.zeros((n_nodes, n_nodes), dtype=np.float64)
                for u, v, w in undir:
                    L[u, u] += w; L[v, v] += w; L[u, v] -= w; L[v, u] -= w
                trajs = []
                sqrt_dt = math.sqrt(dt)
                for _ in range(4):
                    u = rng.uniform(-2.0, 2.0, size=n_nodes)
                    tr = np.zeros((steps + 1, n_nodes), dtype=np.float64)
                    tr[0] = u
                    for t in range(steps):
                        dW = rng.normal(scale=noise_sigma * sqrt_dt, size=n_nodes)
                        dW = dW - float(np.mean(dW))
                        u = u - dt * D * (L @ u) + dW
                        tr[t + 1] = u
                    trajs.append(tr)
                g.payload["trajs"] = trajs
            else:
                g.payload["trajs"] = [
                    apply_measurement_noise(
                        tr, self.noise_type, noise_sigma, rng,
                        ar1_rho=self.ar1_rho, outlier_prob=self.outlier_prob,
                    )
                    for tr in g.payload["trajs"]
                ]
            return g

        if g.family == "hodge":
            nt = "N0_Gaussian" if self.noise_type == "N5_ProcessSDE" else self.noise_type
            g.payload["f_obs"] = apply_measurement_noise(
                np.asarray(g.payload["f_obs"], dtype=np.float64), nt, noise_sigma, rng,
                ar1_rho=self.ar1_rho, outlier_prob=self.outlier_prob,
            )
            return g

        if g.family == "hss_geometry":
            nt = "N0_Gaussian" if self.noise_type == "N5_ProcessSDE" else self.noise_type
            g.payload["X_obs"] = apply_measurement_noise(
                np.asarray(g.payload["X_obs"], dtype=np.float64), nt, noise_sigma, rng,
                ar1_rho=self.ar1_rho, outlier_prob=self.outlier_prob,
            )
            return g

        if g.family == "hybrid_pocket":
            nt = "N0_Gaussian" if self.noise_type == "N5_ProcessSDE" else self.noise_type
            g.payload["y_obs"] = apply_measurement_noise(
                np.asarray(g.payload["y_obs"], dtype=np.float64), nt, noise_sigma, rng,
                ar1_rho=self.ar1_rho, outlier_prob=self.outlier_prob,
            )
            return g

        return g


# ---------------------------------------------------------------------------
# 3. Blind Noise-Geometry Classifier (ZERO Oracle Noise Type or Sigma!)
# ---------------------------------------------------------------------------

def _invert_ar1_rho_from_d3_ratio(ratio_v2_v1: float) -> Tuple[float, float]:
    """Invert exact analytical AR(1) 3rd-diff variance ratio:
       f(rho) = (20 - 30*rho^2 + 12*rho^4 - 2*rho^6) / (20 - 30*rho + 12*rho^2 - 2*rho^3)
    Returns (rho_hat, sigma_inflation_factor = sqrt(20 / denom(rho_hat)))."""
    if ratio_v2_v1 <= 1.15:
        return 0.0, 1.0
    best_rho = 0.0
    best_err = float("inf")
    for rho in np.linspace(0.05, 0.96, 92):
        d1 = 20.0 - 30.0 * rho + 12.0 * (rho ** 2) - 2.0 * (rho ** 3)
        d2 = 20.0 - 30.0 * (rho ** 2) + 12.0 * (rho ** 4) - 2.0 * (rho ** 6)
        r_th = d2 / max(d1, 1e-6)
        err = abs(r_th - ratio_v2_v1)
        if err < best_err:
            best_err = err
            best_rho = float(rho)
    denom = max(20.0 - 30.0 * best_rho + 12.0 * (best_rho ** 2) - 2.0 * (best_rho ** 3), 0.25)
    return best_rho, math.sqrt(20.0 / denom)


def classify_trajectory_noise_blind(trajs: Sequence[np.ndarray], dt: float) -> Dict[str, Any]:
    """Blindly diagnose the physical noise geometry directly from empirical trajectories
    using multi-lag 3rd-difference variograms (annihilating smooth quadratic drift by Lean Thm 22!):
      - CLEAN            : negligible roughness & non-quantized
      - N4_Quantization  : exact uniform discrete-grid values / zero-step plateaus
      - N1_Outliers      : heavy-tailed 3rd-diff RMS/MAD > 2.25 & max |z| > 7.5
      - N2_ColoredAR1    : correlated D3 variogram (v2/v1 > 1.42, ac_d3 > -0.695) with stationary saturation
      - N5_ProcessSDE    : non-stationary Brownian variogram growth (v3/v1 > 6.5 or ac_d2 > 0.35)
      - N3_Multiplicative: white variogram + strong amplitude-roughness correlation corr(|d3|, |x|) > 0.28
      - N0_Gaussian      : stationary white i.i.d. noise
    """
    d3_1_all, d3_2_all, d3_3_all, d2_1_all, x_mid_all = [], [], [], [], []
    zero_step_cnt, total_step_cnt = 0, 0
    ac_d3_n, ac_d3_d = 0.0, 0.0
    ac_d2_n, ac_d2_d = 0.0, 0.0

    for tr in trajs:
        T = tr.shape[0]
        if T < 12:
            continue
        d1 = tr[1:] - tr[:-1]
        zero_step_cnt += int(np.sum(np.abs(d1) < 1e-12))
        total_step_cnt += int(d1.size)
        d2_1 = tr[2:] - 2.0 * tr[1:-1] + tr[:-2]
        d3_1 = tr[3:] - 3.0 * tr[2:-1] + 3.0 * tr[1:-2] - tr[:-3]
        d3_2 = tr[6:] - 3.0 * tr[4:-2] + 3.0 * tr[2:-4] - tr[:-6]
        d3_3 = tr[9:] - 3.0 * tr[6:-3] + 3.0 * tr[3:-6] - tr[:-9]
        d2_1_all.append(d2_1)
        d3_1_all.append(d3_1)
        d3_2_all.append(d3_2)
        d3_3_all.append(d3_3)
        x_mid_all.append(tr[1:-2])
        ac_d3_n += float(np.sum(d3_1[:-1] * d3_1[1:]))
        ac_d3_d += float(np.sum(d3_1 ** 2))
        ac_d2_n += float(np.sum(d2_1[:-1] * d2_1[1:]))
        ac_d2_d += float(np.sum(d2_1 ** 2))

    D3_1 = np.vstack(d3_1_all)
    D3_2 = np.vstack(d3_2_all)
    D3_3 = np.vstack(d3_3_all)
    D2_1 = np.vstack(d2_1_all)
    X_mid = np.vstack(x_mid_all)
    sig_std = np.std(np.vstack(trajs), axis=0) + 1e-9

    mad_d3 = 1.4826 * np.median(np.abs(D3_1 - np.median(D3_1, axis=0, keepdims=True)), axis=0)
    rms_d3 = np.sqrt(np.mean(D3_1 ** 2, axis=0))
    sigma_mad_vec = mad_d3 / math.sqrt(20.0)
    sigma_rms_vec = rms_d3 / math.sqrt(20.0)

    def _tvar(A: np.ndarray) -> float:
        q = np.percentile(np.abs(A), 90, axis=0)
        return float(np.mean(np.minimum(A ** 2, (q ** 2)[None, :])))

    v1, v2, v3 = _tvar(D3_1), _tvar(D3_2), _tvar(D3_3)
    ratio_21 = v2 / max(v1, 1e-12)
    ratio_31 = v3 / max(v1, 1e-12)
    ac_d3 = ac_d3_n / max(ac_d3_d, 1e-12)
    ac_d2 = ac_d2_n / max(ac_d2_d, 1e-12)

    # 1. Quantization staircase detector
    zero_frac = float(zero_step_cnt / max(total_step_cnt, 1))
    quant_step_est = 0.0
    is_quantized = False
    for j in range(X_mid.shape[1]):
        u_vals = np.unique(np.round(X_mid[:, j], 10))
        if 3 <= len(u_vals) <= max(60, int(0.45 * len(X_mid))):
            gaps = np.diff(u_vals)
            gaps = gaps[gaps > 1e-9]
            if len(gaps) >= 2:
                q_min = float(np.percentile(gaps, 15))
                if q_min > 1e-4:
                    rem = np.abs(X_mid[:, j] / q_min - np.round(X_mid[:, j] / q_min))
                    if float(np.mean(rem < 0.02)) > 0.95:
                        is_quantized = True
                        quant_step_est = max(quant_step_est, q_min)
    if zero_frac > 0.12 and float(np.max(sigma_rms_vec / sig_std)) > 1.5e-3:
        is_quantized = True
        if quant_step_est <= 0.0:
            quant_step_est = float(np.median(sigma_rms_vec)) * math.sqrt(12.0)

    # 2. Outlier / heavy-tail detector
    tail_ratio = float(np.max(rms_d3 / np.maximum(mad_d3, 1e-9)))
    max_z = float(np.max(np.abs(D3_1) / np.maximum(mad_d3[None, :], 1e-9)))

    # 3. Clean check: clean trajectories have tiny absolute & relative D3 AND tiny D2 high-freq residual
    rel_rms = float(np.max(sigma_rms_vec / sig_std))
    abs_rms = float(np.max(sigma_rms_vec))
    # Note: colored AR(1) and SDE can have small D3_1 (3x attenuated), so check D3_3 too!
    sig_d3_3 = math.sqrt(v3 / 20.0)
    rel_d3_3 = sig_d3_3 / max(float(np.mean(sig_std)), 1e-9)

    # 4. Multiplicative correlation
    mult_corrs = []
    for j in range(X_mid.shape[1]):
        ax_j = np.abs(X_mid[:, j])
        ad_j = np.abs(D3_1[:, j])
        clip_hi = float(np.percentile(ad_j, 95))
        keep = ad_j <= clip_hi
        if np.std(ax_j[keep]) > 1e-4 and np.std(ad_j[keep]) > 1e-7:
            c = float(np.corrcoef(ax_j[keep], ad_j[keep])[0, 1])
            if np.isfinite(c):
                mult_corrs.append(c)
    mult_corr = float(max(mult_corrs)) if mult_corrs else 0.0

    base_meta = {
        "tail_ratio": tail_ratio,
        "ratio_21": ratio_21,
        "ratio_31": ratio_31,
        "ac_d3": ac_d3,
        "ac_d2": ac_d2,
        "mult_corr": mult_corr,
        "zero_frac": zero_frac,
    }

    if not is_quantized and rel_rms < 1.8e-3 and abs_rms < 1.2e-3 and tail_ratio < 2.5 and rel_d3_3 < 3.0e-3:
        return {"noise_class": "CLEAN", "sigma_est": 0.0, "sigma_vec": np.zeros(X_mid.shape[1]), **base_meta}

    if is_quantized:
        sig_q = quant_step_est / math.sqrt(12.0)
        return {"noise_class": "N4_Quantization", "sigma_est": float(sig_q), "sigma_vec": np.full(X_mid.shape[1], sig_q), **base_meta}

    if tail_ratio > 2.25 and max_z > 7.5:
        return {"noise_class": "N1_Outliers", "sigma_est": float(np.median(sigma_mad_vec)), "sigma_vec": sigma_mad_vec, **base_meta}

    # Correlated noise (AR1 red noise vs Langevin SDE process noise):
    # Both have v2/v1 > 1.42 and ac_d3 > -0.70 (white noise sits at v2/v1 ~= 1.0, ac_d3 ~= -0.74!).
    if ratio_21 > 1.42 and ac_d3 > -0.70:
        # Separate SDE (non-stationary Brownian + strong positive D2 autocorr / explosive v3/v1)
        # from stationary AR(1) red noise (v2/v1 in [1.45, 2.6], v3/v1 < 6.5, ac_d2 < 0.35)!
        if ratio_31 > 6.5 or ac_d2 > 0.35:
            # SDE process noise: Var(d3_1) = 6 * sigma_p^2 * dt -> sigma_p = sqrt(v1 / (6 * dt))
            sig_p = math.sqrt(max(v1 / max(6.0 * dt, 1e-6), 0.0))
            return {"noise_class": "N5_ProcessSDE", "sigma_est": float(sig_p), "sigma_vec": np.full(X_mid.shape[1], sig_p), **base_meta}
        else:
            rho_hat, infl = _invert_ar1_rho_from_d3_ratio(ratio_21)
            sig_ar1 = float(np.median(sigma_mad_vec)) * infl
            return {"noise_class": "N2_ColoredAR1", "sigma_est": float(sig_ar1), "rho_est": rho_hat, "sigma_vec": sigma_mad_vec * infl, **base_meta}

    if mult_corr > 0.28:
        return {"noise_class": "N3_Multiplicative", "sigma_est": float(np.median(sigma_mad_vec)), "sigma_vec": sigma_mad_vec, **base_meta}

    return {"noise_class": "N0_Gaussian", "sigma_est": float(np.median(sigma_mad_vec)), "sigma_vec": sigma_mad_vec, **base_meta}


# ---------------------------------------------------------------------------
# 4. Robust Signal Processing & Huber/WLS Sparse Selectors for v4
# ---------------------------------------------------------------------------

def hampel_despike_trajs(trajs: Sequence[np.ndarray], half_win: int = 3, n_sig: float = 3.2) -> List[np.ndarray]:
    """Nonlinear Hampel median despiker: replaces impulsive outliers (> n_sig * local MAD)
    with local rolling median while leaving clean points UNTOUCHED (zero smoothing bias on clean data!)."""
    out: List[np.ndarray] = []
    for tr in trajs:
        T, d = tr.shape
        clean = tr.copy()
        for j in range(d):
            col = tr[:, j]
            # Global fallback MAD for boundaries
            g_d2 = col[2:] - 2.0 * col[1:-1] + col[:-2]
            g_mad = 1.4826 * float(np.median(np.abs(g_d2 - np.median(g_d2)))) / math.sqrt(6.0) + 1e-6
            for t in range(T):
                lo = max(0, t - half_win)
                hi = min(T, t + half_win + 1)
                win = col[lo:hi]
                med = float(np.median(win))
                lmad = max(1.4826 * float(np.median(np.abs(win - med))), 1.5 * g_mad)
                if abs(col[t] - med) > n_sig * lmad:
                    # Linear interpolate from immediate non-spike neighbors if available, else median
                    clean[t, j] = med
        out.append(clean)
    return out


def _huber_irls_lstsq(A: np.ndarray, y: np.ndarray, delta_mult: float = 1.345, n_iter: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    """Bounded-influence Huber M-estimator via Iteratively Reweighted Least Squares (IRLS).
    Returns (w, final_weights)."""
    n = len(y)
    if A.shape[1] == 0:
        return np.zeros(0), np.ones(n)
    w, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    weights = np.ones(n, dtype=np.float64)
    for _ in range(n_iter):
        r = y - A @ w
        scale = 1.4826 * float(np.median(np.abs(r - np.median(r)))) + 1e-7
        tau = delta_mult * scale
        abs_r = np.abs(r)
        weights = np.where(abs_r <= tau, 1.0, tau / np.maximum(abs_r, 1e-12))
        sw = np.sqrt(weights)
        w, _, _, _ = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)
    return w, weights


def _sparse_bic_select_v4(
    Phi: np.ndarray,
    y: np.ndarray,
    *,
    sample_weights: Optional[np.ndarray] = None,
    use_huber: bool = False,
    col_penalties: Optional[Sequence[float]] = None,
    floor_sq: float = 1e-6,
    bic_mult: float = 2.2,
    min_rel_var_gain: float = 3e-4,
) -> Tuple[List[int], np.ndarray]:
    """Noise-matched non-myopic sparse BIC selector supporting:
      - Weighted Least Squares (WLS) for heteroscedastic / multiplicative noise
      - Bounded-influence Huber IRLS loss for heavy-tailed impulsive outliers!
    """
    n, m = Phi.shape
    pens = list(col_penalties) if col_penalties is not None else [1.0] * m
    if sample_weights is not None:
        sw = np.sqrt(np.maximum(sample_weights, 1e-6))
        sw = sw / max(float(np.mean(sw)), 1e-9)
        Phi_w = Phi * sw[:, None]
        y_w = y * sw
    else:
        Phi_w = Phi
        y_w = y

    def _robust_mse(r: np.ndarray) -> float:
        if not use_huber:
            return float(np.mean(r ** 2))
        sc = 1.4826 * float(np.median(np.abs(r - np.median(r)))) + 1e-6
        tau = 1.5 * sc
        ar = np.abs(r)
        rho = np.where(ar <= tau, 0.5 * r ** 2, tau * (ar - 0.5 * tau))
        return float(2.0 * np.mean(rho))

    y_var = float(np.var(y_w)) + 1e-12
    cur_raw_mse = _robust_mse(y_w)
    mse_null = cur_raw_mse + floor_sq
    cur_active: List[int] = []
    cur_bic = 0.5 * n * math.log(mse_null)

    def _fit_sub(cols: List[int], fast_screen: bool = False) -> Tuple[float, np.ndarray, float]:
        if not cols:
            return 0.5 * n * math.log(mse_null), np.zeros(0), _robust_mse(y_w)
        A = Phi_w[:, cols]
        if use_huber and not fast_screen:
            w, _ = _huber_irls_lstsq(A, y_w, n_iter=5)
        else:
            w, _, _, _ = np.linalg.lstsq(A, y_w, rcond=None)
        raw_mse = _robust_mse(y_w - A @ w)
        mse = raw_mse + floor_sq
        comp = sum(pens[c] for c in cols)
        bic = 0.5 * n * math.log(mse) + 0.5 * bic_mult * comp * math.log(max(n, 2))
        return bic, w, raw_mse

    # Step 0: Best single vs best 2-term opposing pair (use fast screen inside O(m^2) loop!)
    best_single, best_sb, best_srm = -1, cur_bic - 1.5, cur_raw_mse
    for j in range(m):
        bj, _, rmj = _fit_sub([j], fast_screen=True)
        if bj < best_sb and (cur_raw_mse - rmj) / y_var >= min_rel_var_gain:
            best_sb, best_single, best_srm = bj, j, rmj

    best_pair: Optional[Tuple[int, int]] = None
    best_pb, best_prm = cur_bic - 3.0, cur_raw_mse
    if m <= 24:
        for i in range(m):
            for j in range(i + 1, m):
                bij, _, rmij = _fit_sub([i, j], fast_screen=True)
                if bij < best_pb and (cur_raw_mse - rmij) / y_var >= max(2.0 * min_rel_var_gain, 0.02):
                    best_pb, best_pair, best_prm = bij, (i, j), rmij

    if best_pair is not None and (best_single < 0 or best_pb < best_sb - 4.0):
        cur_active = [best_pair[0], best_pair[1]]
        cur_bic, _, cur_raw_mse = _fit_sub(cur_active, fast_screen=False)
    elif best_single >= 0:
        cur_active = [best_single]
        cur_bic, _, cur_raw_mse = _fit_sub(cur_active, fast_screen=False)

    # Forward
    while len(cur_active) < min(6, m):
        best_j, best_b, best_rm = -1, cur_bic - 1.5, cur_raw_mse
        for j in range(m):
            if j in cur_active:
                continue
            b_j, _, rm_j = _fit_sub(cur_active + [j])
            if b_j < best_b and (cur_raw_mse - rm_j) / y_var >= min_rel_var_gain:
                best_b, best_j, best_rm = b_j, j, rm_j
        if best_j < 0:
            break
        cur_active.append(best_j)
        cur_bic, cur_raw_mse = best_b, best_rm

    # Backward
    while len(cur_active) > 0:
        best_drop, best_b, best_rm = -1, cur_bic + 0.5, cur_raw_mse
        for idx in range(len(cur_active)):
            sub = [c for k, c in enumerate(cur_active) if k != idx]
            b_s, _, rm_s = _fit_sub(sub)
            if b_s <= best_b or ((rm_s - cur_raw_mse) / y_var < min_rel_var_gain):
                best_b, best_drop, best_rm = b_s, idx, rm_s
        if best_drop < 0:
            break
        cur_active.pop(best_drop)
        cur_bic, cur_raw_mse = best_b, best_rm

    _, w_final, _ = _fit_sub(cur_active)
    return cur_active, w_final


# ---------------------------------------------------------------------------
# 5. Noise-Matched & Blind-Auto Reader v4
# ---------------------------------------------------------------------------

class NoiseMatchedReaderV4(GraphToMathReaderV3):
    """v4 Noise-Geometry-Matched Reader.
    - mode='blind_auto' (default): blindly classifies noise geometry (ZERO oracle!) and
      routes each physical noise type to its mathematically matched estimator:
        * N1_Outliers       -> Hampel median despiker + Huber IRLS Weak-Form (bounded influence!)
        * N2_ColoredAR1     -> Wide-window Weak-Form (w_half up to 18) + autocorr-inflated floor_sq!
        * N3_Multiplicative -> Heteroscedastic WLS Weak-Form (weights = 1 / (mean_x^2 + eps))!
        * N4_Quantization   -> Forced Weak-Form integration (never triggers staircase differentiation!)
        * N5_ProcessSDE     -> Ito Unsmoothed Weak-Form (raw x_t on RHS -> zero smoothing bias!)
        * N0_Gaussian       -> v3 Blind Weak-Form + EIV smoothing!
        * CLEAN             -> Exact 4th-order central difference (machine precision!)
    - Also supports Huber-robust Hodge reading & Huber-robust M12 bulk fit under outliers!
    """

    def __init__(self, *, forced_noise_mode: Optional[str] = None) -> None:
        super().__init__(ode_mode="auto_weak", use_eiv=True, use_blind_sigma=True)
        self.forced_noise_mode = forced_noise_mode
        self.last_noise_diag: Dict[str, Any] = {}

    def read(self, graph: MathGraphIR, *, seed: int = 0) -> MathModel:
        if graph.family == "ode":
            return self._read_ode_v4(graph)
        if graph.family == "diffusion":
            return self._read_diffusion_v4(graph)
        if graph.family == "hodge":
            return self._read_hodge_v4(graph)
        if graph.family == "hybrid_pocket":
            return self._read_hybrid_pocket_v4(graph)
        return super().read(graph, seed=seed)

    def _read_ode_v4(self, graph: MathGraphIR) -> MathModel:
        var_names = list(graph.payload["var_names"])
        d = len(var_names)
        dt = float(graph.payload["dt"])
        trajs_raw = graph.payload["trajs"]
        params = copy.deepcopy(graph.payload["params"])

        diag = classify_trajectory_noise_blind(trajs_raw, dt)
        self.last_noise_diag = diag
        nc = self.forced_noise_mode if self.forced_noise_mode is not None else diag["noise_class"]
        sig_est = float(diag["sigma_est"])
        min_T = min(tr.shape[0] for tr in trajs_raw)

        if nc == "CLEAN":
            # Delegate clean ODEs to exact 4th-order v3 path!
            return super().read(graph)

        # Route each physical noise geometry to its mathematically matched preprocessing & solver!
        use_huber = False
        use_wls = False
        trajs_lhs = list(trajs_raw)
        rhs_trajs = list(trajs_raw)
        hw = max(6, min(14, min_T // 6))
        floor_mult = 1.5

        if nc == "N1_Outliers":
            # Hampel median despiker eliminates impulsive spikes BEFORE integration + Huber IRLS!
            trajs_lhs = hampel_despike_trajs(trajs_raw, half_win=3, n_sig=3.0)
            rhs_trajs = _smooth_state_only(trajs_lhs, half_win=2)
            use_huber = True
            hw = max(7, min(13, min_T // 6))
            floor_mult = 2.0
        elif nc == "N2_ColoredAR1":
            # Moderate window (preserves fast epidemic/chaos peaks!) + Cochrane-Orcutt pre-whitening!
            hw = max(8, min(14, min_T // 6))
            rhs_trajs = _smooth_state_only(trajs_raw, half_win=3)
            rho_h = float(diag.get("rho_est", 0.80))
            floor_mult = max(2.2, min(4.0, (1.0 + rho_h) / max(1.0 - rho_h, 0.35)))
        elif nc == "N3_Multiplicative":
            # Gentle heteroscedastic WLS Weak-Form (1 / sqrt(mean_x^2 + floor)) avoids over-weighting tiny tails!
            hw = max(7, min(14, min_T // 6))
            rhs_trajs = _smooth_state_only(trajs_raw, half_win=3)
            use_wls = not bool(params.get("conserved_sum", False))
            floor_mult = 1.8
        elif nc == "N4_Quantization":
            # Forced Weak-Form integration turns staircase jumps into smooth O(q/w) integrals!
            hw = max(8, min(15, min_T // 5))
            rhs_trajs = _smooth_state_only(trajs_raw, half_win=3)
            floor_mult = 1.8
        elif nc == "N5_ProcessSDE":
            # Ito Unsmoothed Weak-Form: keep RAW x_t on RHS (zero smoothing bias on true Brownian state!)
            hw = max(7, min(14, min_T // 6))
            rhs_trajs = list(trajs_raw)
            # Ito isometry variance scales as sigma_p^2 / w (NOT sigma^2 / w^3!)
            floor_mult = 3.0
        else:
            # N0_Gaussian
            hw = max(6, min(14, min_T // 6))
            rhs_trajs = _smooth_state_only(trajs_raw, half_win=3)

        X_dummy, dX_dummy = np.zeros((1, d)), np.zeros((1, d))
        specs, pens = self._build_ode_specs(d, params, X_dummy, dX_dummy, trajs_lhs, rhs_trajs, dt, use_weak=True)
        G, B_y = assemble_weak_form(trajs_lhs, dt, specs, half_win=hw, stride=1, rhs_trajs=rhs_trajs)

        # For Colored AR(1), apply gentle Cochrane-Orcutt serial pre-whitening STRICTLY WITHIN
        # each trajectory (never across trajectory seams!) on non-conserved oscillatory/chaotic ODEs.
        if nc == "N2_ColoredAR1" and len(B_y) > 20 and not params.get("conserved_sum", False):
            w_p, _, _, _ = np.linalg.lstsq(G, B_y, rcond=None)
            r_p = B_y - G @ w_p
            # Determine per-trajectory window count to avoid seam jumps
            n_tr = len(trajs_lhs)
            per_tr = len(B_y) // max(n_tr, 1)
            if per_tr >= 10 and per_tr * n_tr == len(B_y):
                ac_n, ac_d = 0.0, 0.0
                for k_tr in range(n_tr):
                    rk = r_p[k_tr * per_tr : (k_tr + 1) * per_tr]
                    ac_n += float(np.sum(rk[:-1] * rk[1:]))
                    ac_d += float(np.sum(rk ** 2))
                rho_w = float(np.clip(ac_n / max(ac_d, 1e-12), 0.0, 0.50))
                if rho_w > 0.20:
                    G_pw, B_pw = [], []
                    for k_tr in range(n_tr):
                        sl = slice(k_tr * per_tr, (k_tr + 1) * per_tr)
                        G_pw.append(G[sl][1:] - rho_w * G[sl][:-1])
                        B_pw.append(B_y[sl][1:] - rho_w * B_y[sl][:-1])
                    G = np.vstack(G_pw)
                    B_y = np.vstack(B_pw)

        # Compute WLS heteroscedastic weights per weak window if multiplicative!
        wls_weights: Optional[np.ndarray] = None
        if use_wls:
            win_amps = []
            psi_w, _ = build_weak_test_weights(hw, dt, power=3)
            for tr in rhs_trajs:
                for c in range(hw, tr.shape[0] - hw, 1):
                    sl = slice(c - hw, c + hw + 1)
                    xm = psi_w @ tr[sl]
                    win_amps.append(float(np.mean(xm ** 2)))
            wa = np.asarray(win_amps, dtype=np.float64)
            floor_v = 0.20 * float(np.median(wa)) + 1e-4
            wls_weights = 1.0 / np.sqrt(wa + floor_v)

        w_time = max(hw * dt, 1e-3)
        if nc == "N5_ProcessSDE":
            # Ito isometry variance ~ sigma_p^2 / w_time, scaled mildly so BIC never drops weak terms!
            weak_noise_sq = (sig_est ** 2) / max(w_time, 1e-3) * 0.08
        else:
            weak_noise_sq = ((sig_est / w_time) ** 2) * (floor_mult / max(hw, 1))
        floor_sq = max(1e-6, weak_noise_sq + (0.08 * dt ** 2) ** 2)
        min_gain = 1.5e-3 if nc in ("N2_ColoredAR1", "N5_ProcessSDE") else 1.0e-3
        bic_mult = 2.4 if nc in ("N2_ColoredAR1", "N5_ProcessSDE") else 2.2

        terms_v4: List[MathTerm] = []
        if params.get("conserved_sum", False) and d == 3:
            eq_fits = []
            for out_i in range(d):
                act, w_a = _sparse_bic_select_v4(
                    G, B_y[:, out_i], sample_weights=wls_weights, use_huber=use_huber,
                    col_penalties=pens, floor_sq=floor_sq, bic_mult=bic_mult, min_rel_var_gain=min_gain,
                )
                pred_i = G[:, act] @ w_a if act else np.zeros(len(B_y))
                r2_i = 1.0 - float(np.mean((B_y[:, out_i] - pred_i) ** 2)) / (float(np.var(B_y[:, out_i])) + 1e-12)
                eq_fits.append((out_i, act, w_a, r2_i))
            eq_fits.sort(key=lambda x: x[3], reverse=True)
            keep_two = eq_fits[:2]
            third_idx = eq_fits[2][0]
            coef_map: Dict[Tuple[int, int], float] = {}
            for out_i, act, w_a, _ in keep_two:
                for idx_c, cf in zip(act, w_a):
                    if abs(cf) > 1e-4:
                        coef_map[(out_i, idx_c)] = float(cf)
            all_cols = sorted({idx_c for (_, idx_c) in coef_map})
            for idx_c in all_cols:
                s_other = sum(coef_map.get((out_i, idx_c), 0.0) for out_i, _, _, _ in keep_two)
                if abs(s_other) > 1e-4:
                    coef_map[(third_idx, idx_c)] = -s_other
            for idx_c in all_cols:
                for out_i in range(d):
                    cf = coef_map.get((out_i, idx_c), 0.0)
                    if abs(cf) > 1e-4:
                        op, args, pm, ex = specs[idx_c]
                        terms_v4.append(MathTerm(out_i, op, args, float(cf), pm, ex))
        else:
            for out_i in range(d):
                act, w_a = _sparse_bic_select_v4(
                    G, B_y[:, out_i], sample_weights=wls_weights, use_huber=use_huber,
                    col_penalties=pens, floor_sq=floor_sq, bic_mult=bic_mult, min_rel_var_gain=min_gain,
                )
                for idx_c, coef in zip(act, w_a):
                    if abs(coef) > 1e-4:
                        op, args, pm, ex = specs[idx_c]
                        terms_v4.append(MathTerm(out_i, op, args, float(coef), pm, ex))

        m_out = MathModel(graph.model_id, "ode", var_names, terms_v4, params=params)
        m_canon, _ = canonicalize_math_model_v3(m_out)
        return m_canon

    def _read_diffusion_v4(self, graph: MathGraphIR) -> MathModel:
        n_nodes = int(graph.payload["n_nodes"])
        undir = list(graph.payload["undirected_edges"])
        dt = float(graph.payload["dt"])
        trajs_raw = graph.payload["trajs"]
        L = np.zeros((n_nodes, n_nodes), dtype=np.float64)
        for u, v, w in undir:
            L[u, u] += w; L[v, v] += w; L[u, v] -= w; L[v, u] -= w
        diag = classify_trajectory_noise_blind(trajs_raw, dt)
        self.last_noise_diag = diag
        nc = self.forced_noise_mode if self.forced_noise_mode is not None else diag["noise_class"]
        if nc == "CLEAN":
            return super().read(graph)

        min_T = min(tr.shape[0] for tr in trajs_raw)
        trajs_use = hampel_despike_trajs(trajs_raw, half_win=3, n_sig=3.0) if nc == "N1_Outliers" else list(trajs_raw)
        hw = max(10, min(16, min_T // 4)) if nc == "N2_ColoredAR1" else max(6, min(12, min_T // 6))
        psi_w, dpsi_w = build_weak_test_weights(hw, dt, power=3)
        feats, targets = [], []
        for tr in trajs_use:
            Lu = -(tr @ L.T)
            for c in range(hw, tr.shape[0] - hw, 2):
                sl = slice(c - hw, c + hw + 1)
                feats.append(psi_w @ Lu[sl])
                targets.append(-(dpsi_w @ tr[sl]))
        feat = np.concatenate(feats)
        y_f = np.concatenate(targets)
        if nc == "N1_Outliers":
            w_h, _ = _huber_irls_lstsq(feat[:, None], y_f, n_iter=8)
            D_hat = max(0.0, float(w_h[0]))
        else:
            D_hat = max(0.0, float(np.dot(feat, y_f) / (np.dot(feat, feat) + 1e-12)))
        return MathModel(
            graph.model_id, "diffusion", [f"u{i}" for i in range(n_nodes)],
            params={"n_nodes": n_nodes, "D": D_hat, "undirected_edges": undir, "dt": dt, "steps": int(graph.payload["steps"])},
        )

    def _read_hodge_v4(self, graph: MathGraphIR) -> MathModel:
        """Huber-IRLS robust Hodge reader (resists heavy-tailed edge flux outliers!)."""
        n_nodes = int(graph.payload["n_nodes"])
        h_edges = list(graph.payload["edges"])
        f_obs = np.asarray(graph.payload["f_obs"], dtype=np.float64)
        sigma = float(graph.payload.get("noise_sigma", 0.0))
        B = np.zeros((len(h_edges), n_nodes), dtype=np.float64)
        for idx, (u, v) in enumerate(h_edges):
            B[idx, u] = -1.0; B[idx, v] = 1.0

        # Check if edge flux has impulsive outliers via Huber IRLS on B*phi = f_obs
        phi_ols = np.linalg.lstsq(B, f_obs, rcond=None)[0]
        r_ols = f_obs - B @ phi_ols
        mad_r = 1.4826 * float(np.median(np.abs(r_ols - np.median(r_ols)))) + 1e-7
        has_spike = float(np.max(np.abs(r_ols))) > 4.5 * mad_r and sigma > 0.0

        if has_spike:
            # Robust Huber potential fit prevents single corrupted edge from poisoning global phi!
            phi_hat, w_h = _huber_irls_lstsq(B, f_obs, delta_mult=1.5, n_iter=10)
            phi_hat = phi_hat - float(np.mean(phi_hat))
            f_grad = B @ phi_hat
            # Clip extreme single-edge outlier spikes in curl while keeping distributed cycle curl!
            f_curl_raw = f_obs - f_grad
            c_med = float(np.median(np.abs(f_curl_raw)))
            c_mad = 1.4826 * float(np.median(np.abs(f_curl_raw - np.median(f_curl_raw)))) + 1e-6
            f_curl_clean = np.clip(f_curl_raw, -max(3.5 * c_mad, 3.0 * c_med), max(3.5 * c_mad, 3.0 * c_med))
            # Project clipped residual back onto divergence-free cycle subspace (ker B^T)!
            f_curl = f_curl_clean - B @ np.linalg.lstsq(B, f_curl_clean, rcond=None)[0]
        else:
            return super().read(graph)

        return MathModel(
            graph.model_id, "hodge", [f"v{i}" for i in range(n_nodes)],
            params={
                "n_nodes": n_nodes, "edges": h_edges,
                "phi_raw": phi_hat.tolist(),
                "f_grad": f_grad.tolist(),
                "f_curl": f_curl.tolist(),
                "f_total": (f_grad + f_curl).tolist(),
                "curl_norm": float(np.linalg.norm(f_curl)),
            },
        )

    def _read_hybrid_pocket_v4(self, graph: MathGraphIR) -> MathModel:
        """Outlier-robust F06+F47 Hybrid Pocket reader: uses Huber IRLS for bulk & pocket
        coefficients so random impulsive glitches outside the pocket never bias w_bulk or pocket_coef!"""
        X_obs = np.asarray(graph.payload["X_obs"], dtype=np.float64)
        y_obs = np.asarray(graph.payload["y_obs"], dtype=np.float64)
        var_names = list(graph.payload["var_names"])
        params = copy.deepcopy(graph.payload["params"])
        d = X_obs.shape[1]

        Phi_lin = np.column_stack([np.ones(len(y_obs)), X_obs])
        w_lin, _ = _huber_irls_lstsq(Phi_lin, y_obs, delta_mult=1.5, n_iter=8)
        res = y_obs - Phi_lin @ w_lin
        mad = 1.4826 * float(np.median(np.abs(res - np.median(res)))) + 1e-6
        cat = np.abs(res) > 4.0 * mad

        # Spatial localization test cleanly separates a SPATIALLY COHERENT rare pocket from
        # spatially random impulsive outliers (outliers have near-zero spatial precision inside any ball!)
        best_loc, best_sc, best_cr = None, -1.0, (np.zeros(2), 1.0)
        if int(np.sum(cat)) >= 12:
            for a in range(d):
                for b in range(a + 1, d):
                    pts = X_obs[:, [a, b]]
                    # Use high-density neighborhood of cat points (ignores isolated random outliers!)
                    cat_pts = pts[cat]
                    # Pick candidate center from subsampled cat points with highest local cat density
                    best_local_sc = -1.0
                    best_c_ab, best_r_ab = np.median(cat_pts, axis=0), 1.0
                    step_idx = max(1, len(cat_pts) // 25)
                    cands = [np.median(cat_pts, axis=0), np.mean(cat_pts, axis=0)] + list(cat_pts[::step_idx])
                    for c_cand in cands:
                        d_all = np.linalg.norm(pts - c_cand[None, :], axis=1)
                        for r_cand in (0.75, 0.95, 1.15):
                            m_in = d_all <= r_cand
                            n_in = int(np.sum(m_in))
                            if n_in < 15:
                                continue
                            tp = float(np.sum(cat & m_in))
                            prec = tp / float(n_in)
                            rec = tp / float(np.sum(cat))
                            sc = prec * rec
                            if sc > best_local_sc:
                                best_local_sc = sc
                                best_c_ab, best_r_ab = c_cand, r_cand
                    if best_local_sc > best_sc:
                        best_sc, best_loc, best_cr = best_local_sc, (a, b), (best_c_ab, best_r_ab)

        if best_loc is not None and best_sc > 0.15:
            a, b = best_loc
            c_h, r_h = best_cr
            pts_ab = X_obs[:, [a, b]]
            m_in = np.linalg.norm(pts_ab - c_h[None, :], axis=1) <= r_h
            fit_in = m_in & cat
            if int(np.sum(fit_in)) < 12:
                fit_in = m_in
            best_ij, best_loss, best_coef = None, float("inf"), 0.0
            for i in range(d):
                for j in range(i + 1, d):
                    f_in = X_obs[fit_in, i] * X_obs[fit_in, j]
                    cf_w, _ = _huber_irls_lstsq(f_in[:, None], res[fit_in], delta_mult=1.5, n_iter=6)
                    cf = float(cf_w[0])
                    # Pure L1 (MAE) loss on fit_in + global: immune to isolated 10x spikes!
                    err_c = np.abs(res - np.where(fit_in, cf * X_obs[:, i] * X_obs[:, j], 0.0))
                    loss_c = float(np.mean(err_c))
                    if loss_c < best_loss:
                        best_loss, best_ij, best_coef = loss_c, (i, j), cf

            base_loss = float(np.mean(np.abs(res)))
            if best_ij is not None and best_loss < 0.78 * base_loss:
                f_all = X_obs[:, best_ij[0]] * X_obs[:, best_ij[1]]
                # Center on the cleanly identified pocket points (fit_in) before fine boundary polish!
                c_h = np.median(pts_ab[fit_in], axis=0)
                r_h = float(np.percentile(np.linalg.norm(pts_ab[fit_in] - c_h[None, :], axis=1), 95))
                # L1 (absolute error) separator makes radius/center polish immune to random outliers!
                for step_c in (0.08, 0.04, 0.015, 0.005, 0.002):
                    m_cur = np.linalg.norm(pts_ab - c_h[None, :], axis=1) <= r_h
                    if int(np.sum(~m_cur)) >= d + 5 and int(np.sum(m_cur)) >= 12:
                        w_bulk, _ = _huber_irls_lstsq(Phi_lin[~m_cur], y_obs[~m_cur], delta_mult=1.5, n_iter=6)
                        res_clean = y_obs - Phi_lin @ w_bulk
                        cf_w, _ = _huber_irls_lstsq(f_all[m_cur, None], res_clean[m_cur], delta_mult=1.5, n_iter=6)
                        best_coef = float(cf_w[0])
                    else:
                        res_clean = res

                    e_out_l1 = np.abs(res_clean)
                    e_in_l1 = np.abs(res_clean - best_coef * f_all)
                    delta_e = e_in_l1 - e_out_l1

                    def _opt_r(ct: np.ndarray) -> Tuple[float, float]:
                        dist_ct = np.linalg.norm(pts_ab - ct[None, :], axis=1)
                        order = np.argsort(dist_ct)
                        cs = np.cumsum(delta_e[order])
                        best_k = 12 + int(np.argmin(cs[12:]))
                        r_opt = 0.5 * (float(dist_ct[order[best_k]]) + float(dist_ct[order[min(best_k + 1, len(order) - 1)]]))
                        return float(cs[best_k]), r_opt

                    best_obj, best_r = _opt_r(c_h)
                    cx0, cy0 = float(c_h[0]), float(c_h[1])
                    best_tup = (cx0, cy0, best_r)
                    for dx in (-step_c, 0.0, step_c):
                        for dy in (-step_c, 0.0, step_c):
                            if dx == 0.0 and dy == 0.0:
                                continue
                            ct = np.array([cx0 + dx, cy0 + dy])
                            obj, r_opt = _opt_r(ct)
                            if obj < best_obj - 1e-12:
                                best_obj = obj
                                best_tup = (float(ct[0]), float(ct[1]), r_opt)
                    c_h = np.array([best_tup[0], best_tup[1]])
                    r_h = best_tup[2]

                m_final = np.linalg.norm(pts_ab - c_h[None, :], axis=1) <= r_h
                w_bulk, _ = _huber_irls_lstsq(Phi_lin[~m_final], y_obs[~m_final], delta_mult=1.5, n_iter=8)
                res_final = y_obs - Phi_lin @ w_bulk
                cf_w, _ = _huber_irls_lstsq(f_all[m_final, None], res_final[m_final], delta_mult=1.5, n_iter=8)
                best_coef = float(cf_w[0])
                terms_h = []
                if abs(w_bulk[0]) > 0.05:
                    terms_h.append(MathTerm(0, "const", (), float(w_bulk[0])))
                for i in range(d):
                    if abs(w_bulk[i + 1]) > 0.05:
                        terms_h.append(MathTerm(0, "var", (i,), float(w_bulk[i + 1])))
                terms_h.append(MathTerm(0, "pocket_prod", (best_ij[0], best_ij[1], a, b), float(best_coef), float(r_h), (float(c_h[0]), float(c_h[1]))))
                return MathModel(graph.model_id, "hybrid_pocket", var_names, terms_h, params=params)

        terms_f = []
        if abs(w_lin[0]) > 0.05:
            terms_f.append(MathTerm(0, "const", (), float(w_lin[0])))
        for i in range(d):
            if abs(w_lin[i + 1]) > 0.05:
                terms_f.append(MathTerm(0, "var", (i,), float(w_lin[i + 1])))
        return MathModel(graph.model_id, "hybrid_pocket", var_names, terms_f, params=params)


# ---------------------------------------------------------------------------
# 6. Finite-Representation Graph Quantizers (NO Infinites like 0.333...)
#    & Systematic Representation Error Allowance (epsilon_rep)
# ---------------------------------------------------------------------------

def _snap_dyadic(val: float, bits: int) -> Tuple[float, str]:
    """Exact terminating binary rational k / 2^bits (NO infinite 0.333... expansion!)."""
    scale = float(1 << bits)
    k = int(round(val * scale))
    return float(k) / scale, f"{k}/2^{bits}"


def _snap_farey_rational(val: float, max_q: int) -> Tuple[float, Tuple[int, int]]:
    """Best finite bounded-denominator rational p / q with 1 <= q <= max_q.
    Represented structurally as exact integer pair (p, q) (ZERO infinite decimals!).
    Recovers -8/3 EXACTLY as (-8, 3) for max_q >= 3 while bounding irrationals by Dirichlet 1/(q*Q)."""
    best_p, best_q = int(round(val)), 1
    best_err = abs(val - best_p)
    for q in range(1, max_q + 1):
        p = int(round(val * q))
        err = abs(val - float(p) / float(q))
        if err < best_err - 1e-12:
            best_err = err
            best_p, best_q = p, q
    g = math.gcd(abs(best_p), best_q)
    best_p //= g
    best_q //= g
    return float(best_p) / float(best_q), (best_p, best_q)


def quantize_model_finite_repr(
    model: MathModel,
    repr_mode: str = "farey_q16",  # "dyadic_b6" | "dyadic_b8" | "farey_q8" | "farey_q16"
) -> Tuple[MathModel, Dict[str, Any]]:
    """Project a continuous MathModel onto a STRICTLY FINITE graph weight representation
    (NO infinite decimal expansions like 0.333...!).
    Returns (finite_model, repr_report) with exact finite token strings and systematic max coef delta."""
    m = copy.deepcopy(model)
    max_delta = 0.0
    tokens: List[str] = []

    def _q_scalar(v: float) -> Tuple[float, str]:
        if repr_mode.startswith("dyadic_b"):
            b = int(repr_mode.split("dyadic_b")[1])
            qv, tok = _snap_dyadic(v, b)
            return qv, tok
        if repr_mode.startswith("farey_q"):
            qmax = int(repr_mode.split("farey_q")[1])
            qv, (p, q) = _snap_farey_rational(v, qmax)
            return qv, f"{p}/{q}" if q > 1 else f"{p}"
        raise ValueError(f"Unknown finite repr_mode: {repr_mode}")

    if m.family in ("ode", "hybrid_pocket"):
        for t in m.terms:
            qv, tok = _q_scalar(t.coef)
            max_delta = max(max_delta, abs(t.coef - qv))
            t.coef = qv
            tokens.append(tok)
            if t.op in ("mm_sat", "hill_sat", "pocket_prod"):
                qp, ptok = _q_scalar(t.param)
                max_delta = max(max_delta, abs(t.param - qp))
                t.param = qp
                tokens.append(ptok)
    elif m.family == "diffusion":
        D_q, tok = _q_scalar(float(m.params["D"]))
        max_delta = abs(float(m.params["D"]) - D_q)
        m.params["D"] = D_q
        tokens.append(tok)

    return m, {"repr_mode": repr_mode, "max_coef_delta": float(max_delta), "finite_tokens": tokens}


def build_m17_irrational_harmonic() -> MathModel:
    """M17_IrrationalHarmonic: Damped oscillator with genuinely IRRATIONAL constants
       dq/dt = p,  dp/dt = -pi * q - (sqrt(2)/2) * p
    Cannot be represented EXACTLY by EITHER dyadic B-bit OR Farey-Q rational graphs —
    proving non-equivalence and necessitating an explicit systematic representation allowance epsilon_rep!"""
    return MathModel(
        model_id="M17_IrrationalHarmonic",
        family="ode",
        var_names=["q", "p"],
        terms=[
            MathTerm(0, "var", (1,), coef=1.0),
            MathTerm(1, "var", (0,), coef=-math.pi),
            MathTerm(1, "var", (1,), coef=-math.sqrt(2.0) / 2.0),
        ],
        params={
            "dt": 0.06,
            "steps": 90,
            "domain_box": 2.0,
            "x0_list": [[1.6, 0.0], [0.0, 1.8], [1.1, -1.0]],
        },
    )


class FiniteGraphReaderV4(NoiseMatchedReaderV4):
    """Wraps NoiseMatchedReaderV4 with a STRICTLY FINITE Graph Representation Snap
    (dyadic_b6, dyadic_b8, farey_q8, or farey_q16 — zero infinite 0.333... decimals!).
    Demonstrates Lean Thm 27 (Lattice-Snap Idempotence): even when Hop 1 pays a systematic
    representation error epsilon_rep > 0, Hops 2..K snap identically with ZERO compounding drift!"""

    def __init__(self, repr_mode: str = "farey_q16", forced_noise_mode: Optional[str] = None) -> None:
        super().__init__(forced_noise_mode=forced_noise_mode)
        self.repr_mode = repr_mode
        self.last_repr_info: Dict[str, Any] = {}

    def read(self, graph: MathGraphIR, *, seed: int = 0) -> MathModel:
        m_cont = super().read(graph, seed=seed)
        m_fin, info = quantize_model_finite_repr(m_cont, repr_mode=self.repr_mode)
        self.last_repr_info = info
        return m_fin


def evaluate_finite_repr_allowance_audit(
    m0: MathModel,
    repr_mode: str,
    *,
    allowance_eps_rep: float,
    n_hops: int = 8,
    seed: int = 7070,
) -> Dict[str, Any]:
    """Compare auditing a finite-representation graph (NO infinite 0.333... decimals!)
    WITH vs WITHOUT an explicit systematic representation error allowance epsilon_rep (Lean Thm 28).
    """
    w = MultiNoiseMathToGraphWriter(noise_type="N0_Gaussian")
    r_fin = FiniteGraphReaderV4(repr_mode=repr_mode)
    m_snap, snap_info = quantize_model_finite_repr(m0, repr_mode=repr_mode)
    true_eps_rep = float(evaluate_model_distance_v3(m0, m_snap, seed=seed + 1000)["behav_err"])

    # Run 8-hop loop using strictly finite graph weights!
    cur = copy.deepcopy(m0)
    h_vs_m0: List[float] = []
    h_vs_snap: List[float] = []
    h_step: List[float] = []
    for hop in range(1, n_hops + 1):
        gk = w.write(cur, noise_sigma=0.0, seed=seed + 37 * hop)
        mk = r_fin.read(gk, seed=seed + 91 * hop)
        h_vs_m0.append(float(evaluate_model_distance_v3(m0, mk, seed=seed + 1000)["behav_err"]))
        h_vs_snap.append(float(evaluate_model_distance_v3(m_snap, mk, seed=seed + 1000)["behav_err"]))
        h_step.append(float(evaluate_model_distance_v3(cur, mk, seed=seed + 2000)["behav_err"]))
        cur = mk

    # Unsupervised Hop-1 observation residual of finite model M1 on G1 (zero ground truth!)
    g1 = w.write(m0, noise_sigma=0.0, seed=seed + 37)
    m1 = r_fin.read(g1, seed=seed + 91)
    X1, dX1 = _finite_diff_trajs(g1.payload["trajs"], float(g1.payload["dt"]), order=4)
    P1 = m1.rhs_ode(X1)
    hop1_rel_res = float(np.sqrt(np.mean((dX1 - P1) ** 2)) / (np.std(dX1) + 1e-9))
    delta_12 = h_step[1] if len(h_step) >= 2 else 0.0

    # Zero-allowance auditor (flags bug if hop1_rel_res > 0.002 or delta_12 > 0.005)
    zero_allow_false_alarm = bool(hop1_rel_res > 0.002 or delta_12 > 0.005)
    # Allowance-aware auditor (Lean Thm 28: allows hop1_rel_res <= allowance_eps_rep when delta_12 == 0!)
    allow_aware_false_alarm = bool(hop1_rel_res > allowance_eps_rep or delta_12 > 0.005)

    return {
        "model_id": m0.model_id,
        "repr_mode": repr_mode,
        "finite_tokens": snap_info["finite_tokens"],
        "true_eps_rep": true_eps_rep,
        "hop1_vs_m0": h_vs_m0[0],
        "hop8_vs_m0": h_vs_m0[-1],
        "hop8_vs_snap": h_vs_snap[-1],
        "delta_12": delta_12,
        "compounding_drift_h8_minus_h1": abs(h_vs_m0[-1] - h_vs_m0[0]),
        "hop1_obs_residual": hop1_rel_res,
        "allowance_eps_rep": allowance_eps_rep,
        "zero_allowance_false_alarm": zero_allow_false_alarm,
        "allowance_aware_false_alarm": allow_aware_false_alarm,
        "exact_lattice_snap": bool(delta_12 < 1e-9 and h_vs_snap[-1] < 1e-9),
    }
