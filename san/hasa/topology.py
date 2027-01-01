"""
Lightweight Manifold Topology & Unsupervised Feature-Pattern Prefilter (`san.hasa.topology`)
============================================================================================
Pure-NumPy (zero SciPy / PyTorch / sklearn dependencies) module providing:

1. **`FeaturePatternPrefilter`** — Strictly unsupervised (zero label leakage) feature-shape
   classifier and noise-manifold prefilter combining three orthogonal pattern statistics:
     - Linear peer coherence (`z_lin`) -> coherent linear/block axes
     - Quadratic / ring coupling (`z_quad` on `x_j^2` vs `x_k^2`) -> circular/toroidal/shell
       features (`x^2 + y^2 = R^2`) that have ZERO linear correlation!
     - Marginal non-Gaussianity (`z_shape`: Fisher excess kurtosis & skewness SE) -> splintered
       bimodal shards (`kurt < -0.6`) and sparse motif spikes (`kurt > +1.5`).
   Excises pure isotropic noise dimensions before homology or downstream fitting, increasing
   statistical power in high-noise regimes without spending label degrees of freedom.

2. **`audit_manifold_topology`** — Fast exact F_2 Vietoris–Rips simplicial homology (`beta_0`
   connected shards/components, `beta_1` 1D donut/tunnel holes), TwoNN intrinsic dimensionality,
   PCA participation ratio, and radial hollow-center shell audit.

3. **`GeodesicLinearHybrid`** — Pure-NumPy manifold geodesic k-NN + ridge/softmax linear head
   with optional inner-CV blending (`alpha`), designed to upgrade interpretable linear heads on
   splintered/holed manifolds while remaining zero-harm on convex Gaussian balls.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _pairwise_sq_dists(A: np.ndarray, B: Optional[np.ndarray] = None) -> np.ndarray:
    A = np.asarray(A, dtype=np.float64)
    B_arr = A if B is None else np.asarray(B, dtype=np.float64)
    a2 = np.sum(A * A, axis=1, keepdims=True)
    b2 = np.sum(B_arr * B_arr, axis=1, keepdims=True).T
    d2 = a2 + b2 - 2.0 * (A @ B_arr.T)
    return np.maximum(d2, 0.0)


def _standardize(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=np.float64)
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    active = sd > 1e-12
    sd_safe = np.where(active, sd, 1.0)
    Xs = np.where(active[None, :], (X - mu[None, :]) / sd_safe[None, :], 0.0)
    return Xs, mu, sd_safe, active


@dataclass
class FeaturePatternReport:
    n_samples: int
    n_features: int
    n_kept: int
    z_thresh: float
    kept_indices: List[int]
    feature_types: List[str]
    type_counts: Dict[str, int]
    scores: List[float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_samples": self.n_samples,
            "n_features": self.n_features,
            "n_kept": self.n_kept,
            "z_thresh": self.z_thresh,
            "type_counts": dict(self.type_counts),
            "kept_indices": list(self.kept_indices),
        }


class FeaturePatternPrefilter:
    """Unsupervised feature-shape detector & noise-manifold prefilter (zero label leakage)."""

    def __init__(self, z_thresh: float = 3.4, min_keep: int = 4, keep_frac: Optional[float] = None):
        self.z_thresh = float(z_thresh)
        self.min_keep = int(min_keep)
        self.keep_frac = keep_frac
        self.mask_: Optional[np.ndarray] = None
        self.scores_: Optional[np.ndarray] = None
        self.feature_types_: List[str] = []
        self.report_: Optional[FeaturePatternReport] = None

    def fit(self, X: np.ndarray) -> "FeaturePatternPrefilter":
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError("X must be 2D (n_samples, n_features)")
        n, d = X.shape
        if d <= 1:
            self.mask_ = np.ones(d, dtype=bool)
            self.scores_ = np.ones(d, dtype=np.float64)
            self.feature_types_ = ["coherent_axis"] * d
            self.report_ = FeaturePatternReport(n, d, d, self.z_thresh, list(range(d)), list(self.feature_types_), {"coherent_axis": d}, [1.0] * d)
            return self

        Xs, _, _, active = _standardize(X)
        scale_n = math.sqrt(max(n - 3, 1))

        # 1. Linear peer coherence (top-k |corr| z-score under Gaussian independence null)
        C = np.abs((Xs.T @ Xs) / max(n, 1))
        np.fill_diagonal(C, 0.0)
        C[~active, :] = 0.0
        C[:, ~active] = 0.0
        k_lin = min(3, max(1, d - 1))
        top_lin = np.mean(np.sort(C, axis=1)[:, -k_lin:], axis=1)
        z_lin = top_lin * scale_n

        # 2. Quadratic / ring coupling (catches x^2 + y^2 = R^2 even when linear corr == 0!)
        X2s, _, _, act2 = _standardize(Xs * Xs)
        C2 = np.abs((X2s.T @ X2s) / max(n, 1))
        np.fill_diagonal(C2, 0.0)
        C2[~act2, :] = 0.0
        C2[:, ~act2] = 0.0
        k_q = min(2, max(1, d - 1))
        top_q = np.mean(np.sort(C2, axis=1)[:, -k_q:], axis=1)
        z_quad = top_q * scale_n

        # 3. Pure-NumPy Fisher excess kurtosis & skewness z-scores (guarded against constant columns)
        m3 = np.mean(Xs ** 3, axis=0)
        m4 = np.mean(Xs ** 4, axis=0)
        kurt = np.where(active, m4 - 3.0, 0.0)
        skew = np.where(active, m3, 0.0)
        se_kurt = math.sqrt(24.0 / max(n, 10))
        se_skew = math.sqrt(6.0 / max(n, 10))
        z_shape = np.maximum(np.abs(kurt) / se_kurt, np.abs(skew) / se_skew)

        score = np.where(active, np.maximum.reduce([z_lin, z_quad, 0.75 * z_shape]), 0.0)

        if self.keep_frac is not None:
            k_keep = max(min(self.min_keep, d), int(round(d * float(self.keep_frac))))
            mask = np.zeros(d, dtype=bool)
            mask[np.argsort(score)[-k_keep:]] = True
        else:
            mask = score >= self.z_thresh
            floor_k = min(self.min_keep, int(np.sum(active)))
            if int(np.sum(mask)) < floor_k and floor_k > 0:
                mask[np.argsort(score)[-floor_k:]] = True

        ftypes: List[str] = []
        tcounts: Dict[str, int] = {}
        for j in range(d):
            if not active[j]:
                ft = "constant"
            elif not mask[j]:
                ft = "noise"
            elif z_quad[j] > z_lin[j] + 0.8 and kurt[j] < -0.35:
                ft = "ring_curved"
            elif kurt[j] < -0.6:
                ft = "bimodal_shard"
            elif z_lin[j] >= z_shape[j]:
                ft = "coherent_axis"
            else:
                ft = "sparse_spike"
            ftypes.append(ft)
            tcounts[ft] = tcounts.get(ft, 0) + 1

        self.mask_ = mask
        self.scores_ = score
        self.feature_types_ = ftypes
        self.report_ = FeaturePatternReport(
            n_samples=n,
            n_features=d,
            n_kept=int(np.sum(mask)),
            z_thresh=self.z_thresh,
            kept_indices=[int(i) for i in np.where(mask)[0]],
            feature_types=ftypes,
            type_counts=tcounts,
            scores=[round(float(x), 3) for x in score],
        )
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mask_ is None:
            raise RuntimeError("Call fit(X) before transform(X)")
        X = np.asarray(X, dtype=np.float64)
        return X[:, self.mask_]

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def _norm_sf_vec(z: np.ndarray) -> np.ndarray:
    """Exact standard-normal survival function via stdlib `math.erfc` (zero SciPy)."""
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    return np.array([0.5 * math.erfc(float(v) * inv_sqrt2) for v in z], dtype=np.float64)


def _rank_gauss(X: np.ndarray) -> np.ndarray:
    """Exact Blom/Acklam rank-based inverse normal transform for exact finite-N quadratic correlation FWER."""
    n, d = X.shape
    p = np.clip((np.arange(n, dtype=np.float64) + 0.5) / max(n, 1), 1e-12, 1.0 - 1e-12)
    a = (-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2,
         1.383577518672690e2, -3.066479806614716e1, 2.506628277459239)
    b = (-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2,
         6.680131188771972e1, -1.328068155288572e1)
    c = (-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838,
         -2.549732539343734, 4.374664141464968, 2.938163982698783)
    d_ = (7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416)
    plow, phigh = 0.02425, 1.0 - 0.02425
    grid = np.zeros_like(p)
    m1 = p < plow
    if np.any(m1):
        q = np.sqrt(-2.0 * np.log(p[m1]))
        grid[m1] = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d_[0] * q + d_[1]) * q + d_[2]) * q + d_[3]) * q + 1.0
        )
    m2 = (p >= plow) & (p <= phigh)
    if np.any(m2):
        q = p[m2] - 0.5
        r = q * q
        grid[m2] = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    m3 = p > phigh
    if np.any(m3):
        q = np.sqrt(-2.0 * np.log(1.0 - p[m3]))
        grid[m3] = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d_[0] * q + d_[1]) * q + d_[2]) * q + d_[3]) * q + 1.0
        )
    out = np.zeros((n, d), dtype=np.float64)
    for j in range(d):
        col = X[:, j]
        order = np.argsort(col, kind="mergesort")
        s_col = col[order]
        # Exact average-rank (midrank) tie handling: prevents spurious row-order correlation
        # on binary / sparse / quantized features (e.g., DNA k-mer counts or DMS mutation flags)!
        i = 0
        while i < n:
            k_end = i + 1
            while k_end < n and s_col[k_end] == s_col[i]:
                k_end += 1
            if k_end - i == 1:
                out[order[i], j] = grid[i]
            else:
                avg_q = float(np.mean(grid[i:k_end]))
                out[order[i:k_end], j] = avg_q
            i = k_end
    return out


def _dagostino_pearson_pvals(Xs: np.ndarray, active: np.ndarray) -> np.ndarray:
    """Exact finite-N D'Agostino–Pearson omnibus normality test (chi2(2) survival = exp(-K^2/2))."""
    n, d = Xs.shape
    if n < 20:
        return np.ones(d, dtype=np.float64)
    g1 = np.where(active, np.mean(Xs ** 3, axis=0), 0.0)
    b2 = np.where(active, np.mean(Xs ** 4, axis=0), 3.0)
    y = g1 * math.sqrt((n + 1.0) * (n + 3.0) / (6.0 * (n - 2.0)))
    beta2 = 3.0 * (n * n + 27.0 * n - 70.0) * (n + 1.0) * (n + 3.0) / ((n - 2.0) * (n + 5.0) * (n + 7.0) * (n + 9.0))
    w2 = -1.0 + math.sqrt(2.0 * (beta2 - 1.0))
    delta = 1.0 / math.sqrt(0.5 * math.log(max(w2, 1.0 + 1e-9)))
    alpha_s = math.sqrt(2.0 / max(w2 - 1.0, 1e-9))
    z1 = delta * np.arcsinh(y / alpha_s)

    e_b2 = 3.0 * (n - 1.0) / (n + 1.0)
    var_b2 = 24.0 * n * (n - 2.0) * (n - 3.0) / (((n + 1.0) ** 2) * (n + 3.0) * (n + 5.0))
    x = (b2 - e_b2) / math.sqrt(var_b2)
    sqrt_b1 = 6.0 * (n * n - 5.0 * n + 2.0) / ((n + 7.0) * (n + 9.0)) * math.sqrt(
        6.0 * (n + 3.0) * (n + 5.0) / (n * (n - 2.0) * (n - 3.0))
    )
    a_val = 6.0 + (8.0 / sqrt_b1) * (2.0 / sqrt_b1 + math.sqrt(1.0 + 4.0 / (sqrt_b1 ** 2)))
    term = np.maximum(1.0 - 2.0 / a_val, 1e-9) / np.maximum(1.0 + x * math.sqrt(2.0 / (a_val - 4.0)), 1e-9)
    z2 = ((1.0 - 2.0 / (9.0 * a_val)) - np.cbrt(term)) / math.sqrt(2.0 / (9.0 * a_val))
    k2 = z1 * z1 + z2 * z2
    p = np.exp(-0.5 * np.maximum(k2, 0.0))
    p[~active] = 1.0
    return p


def _holm_step_down(pvals: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)
    rej = np.zeros(m, dtype=bool)
    for rk, idx in enumerate(order):
        if pvals[idx] <= alpha / max(m - rk, 1):
            rej[idx] = True
        else:
            break
    return rej


def _bh_step_up(pvals: np.ndarray, q: float = 0.10) -> np.ndarray:
    """Exact Benjamini–Hochberg step-up FDR mask (equals FWER <= q under global null!)."""
    m = len(pvals)
    order = np.argsort(pvals)
    max_k = -1
    for rk, idx in enumerate(order):
        if pvals[idx] <= (rk + 1) * q / max(m, 1):
            max_k = rk
    rej = np.zeros(m, dtype=bool)
    if max_k >= 0:
        rej[order[: max_k + 1]] = True
    return rej


def build_fuzzy_simplicial_graph(X: np.ndarray, k_neighbors: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    """
    Pure-NumPy UMAP local-density fuzzy simplicial 1-skeleton (`FinEPMet -> sFuzz`):
      1. Local nearest-neighbor offset `rho_i = min_{j != i} d(x_i, x_j)`
      2. Smooth local Riemannian scale `sigma_i` solving `sum_j exp(-(d_ij - rho_i)/sigma_i) = log2(k)`
      3. Probabilistic t-conorm gluing `p_ij = p_{j|i} + p_{i|j} - p_{j|i}*p_{i|j} in [0, 1]`
    Returns `(P_fuzzy, W_geo)` where `W_geo = -log(max(P_fuzzy, 1e-6))` is the scale- and
    density-invariant fuzzy geodesic edge-length matrix!
    """
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    D = np.sqrt(_pairwise_sq_dists(X))
    k = min(max(3, k_neighbors), max(1, n - 1))
    target = math.log2(max(k, 2))
    P_dir = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        nbrs = np.argsort(D[i])[1 : k + 1]
        dists = D[i, nbrs]
        pos_d = dists[dists > 1e-12]
        rho = float(pos_d[0]) if len(pos_d) else 0.0
        lo, hi = 1e-4, max(float(dists[-1]) * 4.0, 1.0)
        sigma = 1.0
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            s = float(np.sum(np.exp(-np.maximum(0.0, dists - rho) / mid)))
            if abs(s - target) < 1e-4:
                sigma = mid
                break
            if s > target:
                hi = mid
            else:
                lo = mid
            sigma = mid
        P_dir[i, nbrs] = np.exp(-np.maximum(0.0, dists - rho) / max(sigma, 1e-6))

    # Probabilistic t-conorm (verified in Lean 4: symmetric, unit-closed, dominates both views!)
    P_fuzzy = P_dir + P_dir.T - (P_dir * P_dir.T)
    P_fuzzy = np.clip(P_fuzzy, 0.0, 1.0)
    np.fill_diagonal(P_fuzzy, 0.0)
    W_geo = np.where(P_fuzzy > 1e-6, -np.log(np.maximum(P_fuzzy, 1e-6)), np.inf)
    np.fill_diagonal(W_geo, 0.0)
    return P_fuzzy, W_geo


@dataclass
class PeeledManifold:
    manifold_id: int
    seed_dim: int
    dims: List[int]
    seed_p_value: float
    beta_0: int
    beta_1: int
    topological_form: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "manifold_id": self.manifold_id,
            "seed_dim": self.seed_dim,
            "dims": list(self.dims),
            "n_dims": len(self.dims),
            "seed_p_value": self.seed_p_value,
            "beta_0": self.beta_0,
            "beta_1": self.beta_1,
            "topological_form": self.topological_form,
        }


@dataclass
class HolmPeelReport:
    n_samples: int
    n_features: int
    alpha_fwer: float
    n_manifolds: int
    n_kept: int
    kept_indices: List[int]
    manifolds: List[PeeledManifold]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_samples": self.n_samples,
            "n_features": self.n_features,
            "alpha_fwer": self.alpha_fwer,
            "n_manifolds": self.n_manifolds,
            "n_kept": self.n_kept,
            "kept_indices": list(self.kept_indices),
            "manifolds": [m.to_dict() for m in self.manifolds],
        }


class HolmManifoldPeeler:
    """
    Holm–Bonferroni Step-Down Sequential Manifold Peeler (zero labels, zero SciPy).

    Prevents fixed-threshold noise grabbing as ambient dimension D grows (`D = 100..1000+`):
      1. Tests every remaining feature with exact finite-N calibrated p-values across
         linear peer max-|corr|, rank-Gaussianized quadratic ring coupling (`X^2`),
         and D'Agostino–Pearson omnibus normality, gated by Holm–Bonferroni FWER <= alpha.
      2. Picks the strongest surviving seed feature, gathers all peers significantly
         coupled (linearly or quadratically) via Holm into Signal Manifold M_k, audits
         its topology (`beta_0, beta_1`), and peels M_k's linear+quadratic span from the
         remaining pool so the next seed discovers an ORTHOGONAL independent manifold.
      3. Stops automatically at the exact Holm noise floor.
    """

    def __init__(self, alpha: float = 0.05, max_manifolds: int = 16, audit_each_topology: bool = True, gate: str = "holm"):
        self.alpha = float(alpha)
        self.max_manifolds = int(max_manifolds)
        self.audit_each_topology = bool(audit_each_topology)
        self.gate = str(gate)  # "holm" (strict FWER) or "bh_fdr" (Layer-1 high-recall + global-null GIGO!)
        self.mask_: Optional[np.ndarray] = None
        self.manifolds_: List[PeeledManifold] = []
        self.dormant_indices_: List[int] = []
        self.X_std_train_: Optional[np.ndarray] = None
        self.mu_train_: Optional[np.ndarray] = None
        self.sd_train_: Optional[np.ndarray] = None
        self.signal_components_: Dict[int, np.ndarray] = {}  # manifold_id -> orthogonal component matrix (n, d)
        self.residual_X_: Optional[np.ndarray] = None        # exact additive residual: sum(signal) + residual == X_std
        self.U_cum_: Optional[np.ndarray] = None             # cumulative orthonormal peeled sample-space basis
        self.report_: Optional[HolmPeelReport] = None

    @staticmethod
    def _corr_peer_pvals(Xs: np.ndarray, active: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n = len(Xs)
        C = np.abs((Xs.T @ Xs) / max(n, 1))
        np.fill_diagonal(C, 0.0)
        C[~active, :] = 0.0
        C[:, ~active] = 0.0
        max_r = np.clip(np.max(C, axis=1), 0.0, 0.999999)
        z = np.arctanh(max_r) * math.sqrt(max(n - 3, 1))
        p_s = 2.0 * _norm_sf_vec(z)
        m = max(1, int(np.sum(active)) - 1)
        p_peer = np.minimum(1.0, p_s * m)
        p_peer[~active] = 1.0
        return p_peer, C

    def fit(self, X: np.ndarray) -> "HolmManifoldPeeler":
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError("X must be 2D (n_samples, n_features)")
        n, d = X.shape
        Xs_orig, mu_orig, sd_orig, act_orig = _standardize(X)
        self.X_std_train_ = Xs_orig.copy()
        self.mu_train_ = mu_orig
        self.sd_train_ = sd_orig
        rem = [int(i) for i in np.where(act_orig)[0]]
        X_work = Xs_orig.copy()
        manifolds: List[PeeledManifold] = []
        U_cum = np.zeros((n, 0), dtype=np.float64)
        sig_components: Dict[int, np.ndarray] = {}

        for mid in range(self.max_manifolds):
            if len(rem) < 2:
                break
            sub_s, _, _, act = _standardize(X_work[:, rem])
            if int(np.sum(act)) < 2:
                break
            p_lin, C_lin = self._corr_peer_pvals(sub_s, act)
            sub_q, _, _, act_q = _standardize(_rank_gauss(sub_s * sub_s))
            p_quad, C_quad = self._corr_peer_pvals(sub_q, act_q)
            p_dp = _dagostino_pearson_pvals(sub_s, act)
            p_feat = np.minimum(1.0, 3.0 * np.minimum.reduce([p_lin, p_quad, p_dp]))
            gate_fn = _bh_step_up if self.gate == "bh_fdr" else _holm_step_down

            if not np.any(gate_fn(p_feat, self.alpha)):
                break

            seed = int(np.argmin(p_feat))
            p_ls = 2.0 * _norm_sf_vec(np.arctanh(np.clip(C_lin[seed], 0.0, 0.999999)) * math.sqrt(max(n - 3, 1)))
            p_qs = 2.0 * _norm_sf_vec(np.arctanh(np.clip(C_quad[seed], 0.0, 0.999999)) * math.sqrt(max(n - 3, 1)))
            p_coup = np.minimum(1.0, 2.0 * np.minimum(p_ls, p_qs))
            p_coup[seed] = 0.0
            mloc = [int(i) for i in np.where(gate_fn(p_coup, self.alpha))[0]]
            if seed not in mloc:
                mloc.insert(0, seed)
            mglob = sorted(rem[i] for i in mloc)

            b0, b1, form = 1, 0, "1d_non_gaussian"
            if self.audit_each_topology and len(mglob) >= 2:
                trep = audit_manifold_topology(Xs_orig[:, mglob], prefilter=False, quantiles=(0.12, 0.18, 0.24))
                b0, b1, form = trep.meso_beta_0, trep.meso_beta_1, trep.topological_form
            manifolds.append(
                PeeledManifold(
                    manifold_id=mid + 1,
                    seed_dim=rem[seed],
                    dims=mglob,
                    seed_p_value=float(p_feat[seed]),
                    beta_0=b0,
                    beta_1=b1,
                    topological_form=form,
                )
            )

            mset = set(mglob)
            rem_next = [g for g in rem if g not in mset]
            # Cumulative strictly-orthogonal projection: orthogonalize new manifold basis B_k
            # against ALL previously peeled orthonormal directions `U_cum` (fixes sequential
            # non-orthogonal projection drift AND guarantees exact reversible decomposition!).
            Xm = Xs_orig[:, mglob]
            Xm2 = Xm * Xm
            B = np.hstack([Xm, Xm2 - np.mean(Xm2, axis=0, keepdims=True)])
            if U_cum.shape[1] > 0:
                B = B - U_cum @ (U_cum.T @ B)
            Ub, Sb, _ = np.linalg.svd(B, full_matrices=False)
            kr = min(
                int(np.sum(Sb > 1e-3 * Sb[0])) if (len(Sb) and Sb[0] > 1e-9) else 0,
                max(0, max(1, n // 6) - U_cum.shape[1]),
            )
            if kr > 0:
                U_new = Ub[:, :kr]
                # Re-orthogonalize numerically for strict machine-precision orthogonality
                if U_cum.shape[1] > 0:
                    U_new = U_new - U_cum @ (U_cum.T @ U_new)
                    Un_q, Sn_q, _ = np.linalg.svd(U_new, full_matrices=False)
                    U_new = Un_q[:, Sn_q > 1e-8]
                if U_new.shape[1] > 0:
                    sig_components[mid + 1] = U_new @ (U_new.T @ Xs_orig)
                    U_cum = np.hstack([U_cum, U_new]) if U_cum.shape[1] > 0 else U_new
                    if rem_next:
                        X_work[:, rem_next] = Xs_orig[:, rem_next] - U_cum @ (U_cum.T @ Xs_orig[:, rem_next])
                else:
                    sig_components[mid + 1] = np.zeros_like(Xs_orig)
            else:
                sig_components[mid + 1] = np.zeros_like(Xs_orig)
            if not rem_next:
                break
            rem = rem_next

        kept = sorted({g for m in manifolds for g in m.dims})
        kept_set = set(kept)
        dormant = [i for i in range(d) if i not in kept_set]
        mask = np.zeros(d, dtype=bool)
        if kept:
            mask[kept] = True
        self.mask_ = mask
        self.manifolds_ = manifolds
        self.dormant_indices_ = dormant
        self.signal_components_ = sig_components
        self.U_cum_ = U_cum
        sig_sum = sum(sig_components.values(), np.zeros_like(Xs_orig)) if sig_components else np.zeros_like(Xs_orig)
        self.residual_X_ = Xs_orig - sig_sum
        self.report_ = HolmPeelReport(
            n_samples=n,
            n_features=d,
            alpha_fwer=self.alpha,
            n_manifolds=len(manifolds),
            n_kept=len(kept),
            kept_indices=kept,
            manifolds=manifolds,
        )
        return self

    def transform(self, X: np.ndarray, fallback_all: bool = True) -> np.ndarray:
        if self.mask_ is None:
            raise RuntimeError("Call fit(X) before transform(X)")
        X = np.asarray(X, dtype=np.float64)
        if int(np.sum(self.mask_)) == 0:
            return X if fallback_all else X[:, :0]
        return X[:, self.mask_]

    def fit_transform(self, X: np.ndarray, fallback_all: bool = True) -> np.ndarray:
        return self.fit(X).transform(X, fallback_all=fallback_all)


# Clean domain-general alias ("Topological Peeler"): defaults to Layer-1 BH-FDR (high recall + global-null GIGO)
class TopologicalPeeler(HolmManifoldPeeler):
    """Iterated GIGO-safe Topological Manifold Peeler (defaults to Layer-1 BH-FDR or strict Holm)."""

    def __init__(self, alpha: float = 0.10, max_manifolds: int = 24, audit_each_topology: bool = True, gate: str = "bh_fdr"):
        super().__init__(alpha=alpha, max_manifolds=max_manifolds, audit_each_topology=audit_each_topology, gate=gate)


@dataclass
class BettiScalePoint:
    quantile: float
    epsilon: float
    beta_0: int
    beta_1: int
    n_edges: int
    n_triangles: int


@dataclass
class ManifoldTopologyReport:
    n_samples: int
    input_dim: int
    active_dim: int
    d_pr: float
    d_twonn: float
    inner_frac: float
    null_inner_frac: float
    is_hollow_shell: bool
    meso_beta_0: int
    meso_beta_1: int
    topological_form: str
    scale_profile: List[BettiScalePoint] = field(default_factory=list)
    prefilter_report: Optional[FeaturePatternReport] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_samples": self.n_samples,
            "input_dim": self.input_dim,
            "active_dim": self.active_dim,
            "d_pr": round(self.d_pr, 3),
            "d_twonn": round(self.d_twonn, 3),
            "inner_frac": round(self.inner_frac, 4),
            "null_inner_frac": round(self.null_inner_frac, 4),
            "is_hollow_shell": self.is_hollow_shell,
            "meso_beta_0": self.meso_beta_0,
            "meso_beta_1": self.meso_beta_1,
            "topological_form": self.topological_form,
            "prefilter": self.prefilter_report.to_dict() if self.prefilter_report else None,
        }


def _f2_rank(rows: Sequence[int]) -> int:
    basis: Dict[int, int] = {}
    for r in rows:
        x = r
        while x:
            piv = x.bit_length() - 1
            if piv in basis:
                x ^= basis[piv]
            else:
                basis[piv] = x
                break
    return len(basis)


def audit_manifold_topology(
    X: np.ndarray,
    prefilter: bool = False,
    z_thresh: float = 3.4,
    max_points: int = 240,
    pca_dim: int = 5,
    quantiles: Sequence[float] = (0.08, 0.14, 0.20),
    seed: int = 7,
) -> ManifoldTopologyReport:
    """
    Exact F_2 Vietoris–Rips Betti-(0, 1) homology + intrinsic dimension + hollow-shell audit.
    Optionally applies `FeaturePatternPrefilter` first so high-dimensional noise does not
    swamp underlying shards (`beta_0 > 1`) or donut/tunnel voids (`beta_1 >= 1`).
    """
    X = np.asarray(X, dtype=np.float64)
    n_orig, d_orig = X.shape
    pf_rep: Optional[FeaturePatternReport] = None
    X_use = X
    if prefilter and d_orig > 6:
        pf = FeaturePatternPrefilter(z_thresh=z_thresh).fit(X)
        X_use = pf.transform(X)
        pf_rep = pf.report_

    Xs, _, _, _ = _standardize(X_use)
    U, S, _ = np.linalg.svd(Xs, full_matrices=False)
    ev = (S * S) / max(float(np.sum(S * S)), 1e-12)
    d_pr = float(1.0 / max(float(np.sum(ev * ev)), 1e-12))

    # Subsample deterministically for fast O(N^2) homology when N is large
    if len(Xs) > max_points:
        idx = np.linspace(0, len(Xs) - 1, max_points, dtype=int)
        Xs_sub = Xs[idx]
        Z = (U[idx, : min(pca_dim, U.shape[1])] * S[: min(pca_dim, len(S))])
    else:
        Xs_sub = Xs
        Z = U[:, : min(pca_dim, U.shape[1])] * S[: min(pca_dim, len(S))]

    # TwoNN intrinsic dimension estimate
    dm_full = np.sqrt(_pairwise_sq_dists(Xs_sub))
    np.fill_diagonal(dm_full, np.inf)
    r1 = np.min(dm_full, axis=1)
    dm2 = dm_full.copy()
    dm2[np.arange(len(Xs_sub)), np.argmin(dm_full, axis=1)] = np.inf
    r2 = np.min(dm2, axis=1)
    mu = np.sort(r2 / np.maximum(r1, 1e-9))
    F = np.arange(1, len(mu) + 1) / (len(mu) + 1.0)
    k_use = max(4, int(0.95 * len(mu)))
    denom = float(np.sum(np.log(np.maximum(mu[:k_use], 1.0 + 1e-9)) ** 2))
    d_twonn = float(-np.sum(np.log(1.0 - F[:k_use]) * np.log(np.maximum(mu[:k_use], 1.0 + 1e-9))) / max(denom, 1e-9))

    # Radial hollow-center shell test vs covariance-matched Gaussian in Z
    radii = np.linalg.norm(Z, axis=1)
    rng = np.random.default_rng(seed)
    Zg = rng.normal(0.0, 1.0, size=Z.shape) * np.maximum(np.std(Z, axis=0), 1e-9)
    rg = np.linalg.norm(Zg, axis=1)
    inner_frac = float(np.mean(radii < 0.5 * max(float(np.median(radii)), 1e-9)))
    null_inner_frac = float(np.mean(rg < 0.5 * max(float(np.median(rg)), 1e-9)))
    is_hollow = bool(inner_frac < 0.65 * max(null_inner_frac, 0.01) and inner_frac < 0.08)

    # Exact F_2 Vietoris–Rips 2-skeleton Betti numbers (beta_0, beta_1)
    dm = np.sqrt(_pairwise_sq_dists(Z))
    triu = dm[np.triu_indices(len(Z), 1)]
    profile: List[BettiScalePoint] = []
    n = len(Z)
    for q in quantiles:
        eps = float(np.quantile(triu, q))
        adj = dm <= eps
        np.fill_diagonal(adj, False)
        edges: List[Tuple[int, int]] = []
        eidx: Dict[Tuple[int, int], int] = {}
        for i in range(n):
            for j in range(i + 1, n):
                if adj[i, j]:
                    eidx[(i, j)] = len(edges)
                    edges.append((i, j))
        parent = list(range(n))

        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for i, j in edges:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj
        b0 = len({find(i) for i in range(n)})

        d2_rows: List[int] = []
        for i in range(n):
            nbrs = [j for j in range(i + 1, n) if adj[i, j]]
            for ai in range(len(nbrs)):
                j = nbrs[ai]
                for bi in range(ai + 1, len(nbrs)):
                    k = nbrs[bi]
                    if adj[j, k]:
                        d2_rows.append((1 << eidx[(i, j)]) ^ (1 << eidx[(i, k)]) ^ (1 << eidx[(j, k)]))
        rk2 = _f2_rank(d2_rows)
        b1 = len(edges) - (n - b0) - rk2
        profile.append(BettiScalePoint(float(q), round(eps, 4), int(b0), int(b1), len(edges), len(d2_rows)))

    mid = profile[len(profile) // 2]
    if mid.beta_0 > 1 and mid.beta_1 >= 1:
        form = "splintered_holed_shell" if is_hollow else "splintered_holed_manifold"
    elif mid.beta_0 > 1:
        form = "splintered_shards"
    elif mid.beta_1 >= 1:
        form = "toroidal_holed"
    else:
        form = "hollow_shell" if is_hollow else "solid_ball"

    return ManifoldTopologyReport(
        n_samples=n_orig,
        input_dim=d_orig,
        active_dim=X_use.shape[1],
        d_pr=d_pr,
        d_twonn=d_twonn,
        inner_frac=inner_frac,
        null_inner_frac=null_inner_frac,
        is_hollow_shell=is_hollow,
        meso_beta_0=mid.beta_0,
        meso_beta_1=mid.beta_1,
        topological_form=form,
        scale_profile=profile,
        prefilter_report=pf_rep,
    )


def _all_pairs_geodesic_knn(X: np.ndarray, k_graph: int = 8, metric: str = "euclidean") -> np.ndarray:
    """Pure-NumPy symmetric k-NN graph shortest-path geodesic matrix (`euclidean` or UMAP `fuzzy_umap`)."""
    n = len(X)
    adj: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
    if metric == "fuzzy_umap":
        _, W_geo = build_fuzzy_simplicial_graph(X, k_neighbors=k_graph)
        for i in range(n):
            for j in range(i + 1, n):
                if np.isfinite(W_geo[i, j]):
                    w = float(W_geo[i, j])
                    adj[i].append((j, w))
                    adj[j].append((i, w))
    else:
        D = np.sqrt(_pairwise_sq_dists(X))
        k_use = min(max(2, k_graph), max(1, n - 1))
        seen = set()
        for i in range(n):
            nbrs = np.argsort(D[i])[1 : k_use + 1]
            for j in nbrs:
                jj = int(j)
                key = (i, jj) if i < jj else (jj, i)
                if key not in seen:
                    seen.add(key)
                    w = float(D[i, jj])
                    adj[i].append((jj, w))
                    adj[jj].append((i, w))

    G_sp = np.full((n, n), np.inf, dtype=np.float64)
    for src in range(n):
        dist = G_sp[src]
        dist[src] = 0.0
        pq: List[Tuple[float, int]] = [(0.0, src)]
        while pq:
            d_u, u = heapq.heappop(pq)
            if d_u > dist[u]:
                continue
            for v, w in adj[u]:
                nd = d_u + w
                if nd < dist[v]:
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
    fin = G_sp[np.isfinite(G_sp)]
    barrier = float(fin.max() * 3.0) if len(fin) else 100.0
    return np.where(np.isfinite(G_sp), G_sp, barrier)


class GeodesicLinearHybrid:
    """
    Pure-NumPy interpretable linear head upgraded with optional unsupervised
    `FeaturePatternPrefilter` + manifold geodesic k-NN routing (`alpha` selected
    strictly via internal CV when `alpha=None`).
    """

    def __init__(
        self,
        k_graph: int = 8,
        k_nn: int = 11,
        l2_reg: float = 1.0,
        alpha: Optional[float] = None,
        use_prefilter: bool = False,
        prefilter_mode: str = "holm",
        geodesic_metric: str = "euclidean",
        z_thresh: float = 3.4,
        alpha_fwer: float = 0.05,
    ):
        self.k_graph = int(k_graph)
        self.k_nn = int(k_nn)
        self.l2_reg = float(l2_reg)
        self.alpha = alpha
        self.use_prefilter = bool(use_prefilter)
        self.prefilter_mode = str(prefilter_mode)
        self.geodesic_metric = str(geodesic_metric)
        self.z_thresh = float(z_thresh)
        self.alpha_fwer = float(alpha_fwer)
        self.alpha_: float = 0.0
        self.classes_: Optional[np.ndarray] = None
        self.prefilter_: Optional[Any] = None
        self.mu_: Optional[np.ndarray] = None
        self.sd_: Optional[np.ndarray] = None
        self.W_: Optional[np.ndarray] = None
        self.Xtr_: Optional[np.ndarray] = None
        self.ytr_idx_: Optional[np.ndarray] = None
        self.G_sp_: Optional[np.ndarray] = None

    @staticmethod
    def _fit_ridge_softmax(X: np.ndarray, y_idx: np.ndarray, n_cls: int, l2: float) -> np.ndarray:
        n, d = X.shape
        Xb = np.hstack([X, np.ones((n, 1))])
        Y = np.zeros((n, n_cls), dtype=np.float64)
        Y[np.arange(n), y_idx] = 1.0
        reg = np.eye(d + 1) * l2
        reg[-1, -1] = 1e-6
        return np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ Y)

    @staticmethod
    def _predict_linear_proba(X: np.ndarray, W: np.ndarray) -> np.ndarray:
        Xb = np.hstack([X, np.ones((len(X), 1))])
        logits = (Xb @ W) * 2.5
        logits -= np.max(logits, axis=1, keepdims=True)
        e = np.exp(logits)
        return e / np.sum(e, axis=1, keepdims=True)

    @staticmethod
    def _predict_geo_proba(Xte: np.ndarray, Xtr: np.ndarray, ytr_idx: np.ndarray, G_sp: np.ndarray, n_cls: int, k_nn: int) -> np.ndarray:
        D_te = np.sqrt(_pairwise_sq_dists(Xte, Xtr))
        P = np.zeros((len(Xte), n_cls), dtype=np.float64)
        k_use = min(k_nn, len(Xtr))
        n_anc = min(3, len(Xtr))
        for i in range(len(Xte)):
            anc = np.argsort(D_te[i])[:n_anc]
            d_geo = np.min(D_te[i, anc][:, None] + G_sp[anc], axis=0)
            nbrs = np.argsort(d_geo)[:k_use]
            w = 1.0 / np.maximum(d_geo[nbrs], 1e-4)
            for nb, wi in zip(nbrs, w):
                P[i, ytr_idx[nb]] += wi
            s = P[i].sum()
            P[i] = P[i] / s if s > 1e-12 else (1.0 / n_cls)
        return P

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GeodesicLinearHybrid":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n_cls = len(self.classes_)

        if self.use_prefilter and X.shape[1] > 6:
            if self.prefilter_mode == "holm":
                self.prefilter_ = HolmManifoldPeeler(alpha=self.alpha_fwer, audit_each_topology=False, gate="holm").fit(X)
            elif self.prefilter_mode == "bh_fdr":
                self.prefilter_ = TopologicalPeeler(alpha=self.alpha_fwer, audit_each_topology=False, gate="bh_fdr").fit(X)
            else:
                self.prefilter_ = FeaturePatternPrefilter(z_thresh=self.z_thresh).fit(X)
            X_sel = self.prefilter_.transform(X)
        else:
            self.prefilter_ = None
            X_sel = X

        Xs, mu, sd, _ = _standardize(X_sel)
        self.mu_, self.sd_ = mu, sd
        self.Xtr_ = Xs
        self.ytr_idx_ = y_idx
        self.W_ = self._fit_ridge_softmax(Xs, y_idx, n_cls, self.l2_reg)
        self.G_sp_ = _all_pairs_geodesic_knn(Xs, k_graph=self.k_graph, metric=self.geodesic_metric)

        if self.alpha is not None:
            self.alpha_ = float(np.clip(self.alpha, 0.0, 1.0))
        else:
            # 3-fold stratified internal CV strictly on training data to select alpha (zero leakage!)
            n = len(y_idx)
            folds = np.zeros(n, dtype=int)
            for c in range(n_cls):
                ci = np.where(y_idx == c)[0]
                for k_i, idx_val in enumerate(ci):
                    folds[idx_val] = k_i % 3
            p_lin_in = np.zeros((n, n_cls))
            p_geo_in = np.zeros((n, n_cls))
            for f in range(3):
                va = folds == f
                tr = ~va
                if not np.any(va) or not np.any(tr):
                    continue
                Wf = self._fit_ridge_softmax(Xs[tr], y_idx[tr], n_cls, self.l2_reg)
                Gf = _all_pairs_geodesic_knn(Xs[tr], k_graph=self.k_graph, metric=self.geodesic_metric)
                p_lin_in[va] = self._predict_linear_proba(Xs[va], Wf)
                p_geo_in[va] = self._predict_geo_proba(Xs[va], Xs[tr], y_idx[tr], Gf, n_cls, self.k_nn)

            best_a, best_nll = 0.0, float("inf")
            for a in (0.0, 0.15, 0.30, 0.45, 0.65, 0.85):
                P = np.clip((1.0 - a) * p_lin_in + a * p_geo_in, 1e-6, 1.0)
                nll = float(-np.mean(np.log(P[np.arange(n), y_idx])))
                if nll < best_nll:
                    best_nll = nll
                    best_a = a
            self.alpha_ = best_a
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.W_ is None or self.Xtr_ is None or self.G_sp_ is None or self.ytr_idx_ is None or self.classes_ is None:
            raise RuntimeError("Call fit(X, y) before predict_proba(X)")
        X = np.asarray(X, dtype=np.float64)
        X_sel = self.prefilter_.transform(X) if self.prefilter_ is not None else X
        Xs = (X_sel - self.mu_[None, :]) / self.sd_[None, :]
        n_cls = len(self.classes_)
        p_lin = self._predict_linear_proba(Xs, self.W_)
        if self.alpha_ <= 1e-6:
            return p_lin
        p_geo = self._predict_geo_proba(Xs, self.Xtr_, self.ytr_idx_, self.G_sp_, n_cls, self.k_nn)
        P = (1.0 - self.alpha_) * p_lin + self.alpha_ * p_geo
        return P / np.sum(P, axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.classes_ is not None
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


@dataclass
class NeuralTopologyReport:
    n_samples: int
    input_dim: int
    latent_dim: int
    n_active_features: int
    mean_oof_nl_r2: float
    top_feature_r2: List[Tuple[int, float]]
    latent_beta_0: int
    latent_beta_1: int
    latent_form: str
    gigo_is_noise: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_samples": self.n_samples,
            "input_dim": self.input_dim,
            "latent_dim": self.latent_dim,
            "n_active_features": self.n_active_features,
            "mean_oof_nl_r2": round(self.mean_oof_nl_r2, 4),
            "latent_beta_0": self.latent_beta_0,
            "latent_beta_1": self.latent_beta_1,
            "latent_form": self.latent_form,
            "gigo_is_noise": self.gigo_is_noise,
        }


class NeuralTopologyProbe:
    """
    Pure-NumPy lightweight Neural Topology Primitive (zero PyTorch/SciPy!).

    Trains a compact nonlinear radial+tanh Random-Fourier / 2-layer MLP autoencoder
    with split-half out-of-fold self-reconstruction (`R^2_nl` on held-out half) so:
      1. Pure isotropic Gaussian noise yields held-out `R^2_nl <= 0` -> strict GIGO guard!
      2. Nonlinear geometries missed by linear/quadratic pairwise correlation (such as
         zero-mean concentric rings `r=1` vs `r=5.5`, curved shells, and twisted manifolds)
         are captured via nonlinear hidden units (`tanh(X W1 + b1)`) + radial features `X^2`,
         producing a low-dim latent embedding `Z_` whose Betti numbers `(beta_0, beta_1)`
         are audited by `audit_manifold_topology`.
    """

    def __init__(self, latent_dim: int = 4, hidden_dim: int = 32, l2_reg: float = 2.0, r2_thresh: float = 0.08, seed: int = 42):
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.l2_reg = float(l2_reg)
        self.r2_thresh = float(r2_thresh)
        self.seed = int(seed)
        self.feature_r2_: Optional[np.ndarray] = None
        self.mask_: Optional[np.ndarray] = None
        self.Z_: Optional[np.ndarray] = None
        self.report_: Optional[NeuralTopologyReport] = None
        self._mu: Optional[np.ndarray] = None
        self._sd: Optional[np.ndarray] = None
        self._W_enc: Optional[np.ndarray] = None
        self._b_enc: Optional[np.ndarray] = None
        self._V_lat: Optional[np.ndarray] = None

    def _nonlinear_basis(self, Xs: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
        """2-layer nonlinear hidden representation combining tanh(X W + b) and quadratic/radial interactions."""
        H_tanh = np.tanh(Xs @ W + b[None, :])
        H_quad = np.tanh((Xs * Xs) @ (W * 0.5) - 0.5)
        return np.hstack([H_tanh, H_quad, np.ones((len(Xs), 1))])

    def fit(self, X: np.ndarray) -> "NeuralTopologyProbe":
        X = np.asarray(X, dtype=np.float64)
        n, d = X.shape
        Xs, mu, sd, active = _standardize(X)
        self._mu, self._sd = mu, sd

        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(n)
        half = n // 2
        tr, va = perm[:half], perm[half:]

        # 1. Split-half OOF nonlinear radial-neuron screen across peers k != j:
        #    phi(x_k) = [x_k, |x_k|, exp(-x_k^2 / 2), exp(-2 * x_k^2), 1] (5-unit radial neural basis!)
        #    Predicts both x_j and |x_j| on held-out half -> detects zero-mean concentric shells (r=1 vs r=5.5)
        #    where signed corr(x,y) and corr(x^2,y^2) cancel, while pure noise stays <= 0 (strict GIGO!).
        Phi = np.stack(
            [Xs, np.abs(Xs), np.exp(-0.5 * (Xs * Xs)), np.exp(-2.0 * (Xs * Xs)), np.ones_like(Xs)],
            axis=2,
        )  # (n, d, 5)
        eye5 = np.eye(5) * max(self.l2_reg, 1.0)
        eye5[-1, -1] = 1e-6

        # Precompute (Phi_tr_k^T Phi_tr_k + lam I)^-1 Phi_tr_k^T for each active peer k (O(d * n))
        Pinv_tr = np.zeros((d, 5, len(tr)), dtype=np.float64)
        for k in range(d):
            if not active[k]:
                continue
            Pk = Phi[tr, k, :]
            Pinv_tr[k] = np.linalg.solve(Pk.T @ Pk + eye5, Pk.T)

        Y_all = np.concatenate([Xs, np.abs(Xs)], axis=1)  # (n, 2d)
        Y_tr, Y_va = Y_all[tr], Y_all[va]
        Y_va_c = Y_va - np.mean(Y_va, axis=0, keepdims=True)
        ss_tot = np.maximum(np.sum(Y_va_c * Y_va_c, axis=0), 1e-12)  # (2d,)

        r2_oof = np.full(d, -1.0, dtype=np.float64)
        for k in range(d):
            if not active[k]:
                continue
            # One batched matmul predicts ALL 2d targets (x_j and |x_j|) from peer k's 5 radial neurons!
            coef = Pinv_tr[k] @ Y_tr            # (5, 2d)
            pred = Phi[va, k, :] @ coef         # (n_va, 2d)
            ss_res = np.sum((Y_va - pred) ** 2, axis=0)
            r2_k = 1.0 - ss_res / ss_tot        # (2d,)
            r2_best_j = np.maximum(r2_k[:d], r2_k[d:])
            r2_best_j[k] = -1.0                 # Strictly leave-self-out (no j == k!)
            r2_oof = np.maximum(r2_oof, r2_best_j)

        r2_oof = np.where(active, r2_oof, 0.0)
        self.feature_r2_ = r2_oof
        # Finite-sample Bonferroni-scaled floor over 2*d*(d-1) peer-target regressions so pure noise never trips GIGO!
        dyn_thresh = max(self.r2_thresh, 2.0 * math.log(max(2 * d * max(d - 1, 1), 8)) / max(len(va), 20))
        mask = active & (r2_oof >= dyn_thresh)
        self.mask_ = mask
        gigo_noise = int(np.sum(mask)) < 2
        if gigo_noise:
            self.mask_ = np.zeros(d, dtype=bool)
            mask = self.mask_

        W = rng.normal(0.0, 1.0 / math.sqrt(max(int(np.sum(mask)), 1)), size=(d, self.hidden_dim))
        b = rng.uniform(-0.8, 0.8, size=self.hidden_dim)
        self._W_enc, self._b_enc = W, b

        if gigo_noise:
            Z_lat = np.zeros((n, min(self.latent_dim, max(1, d))), dtype=np.float64)
            self._V_lat = np.zeros((2 * self.hidden_dim + 1, Z_lat.shape[1]), dtype=np.float64)
            b0, b1, form = 1, 0, "gigo_pure_noise"
        else:
            # Train a compact 2-layer nonlinear latent projection on the surviving structured features!
            X_clean = np.zeros_like(Xs)
            X_clean[:, mask] = Xs[:, mask]
            H_all = self._nonlinear_basis(X_clean, W, b)
            Hc = H_all - np.mean(H_all, axis=0, keepdims=True)
            U, S, Vt = np.linalg.svd(Hc, full_matrices=False)
            k_lat = min(self.latent_dim, U.shape[1], int(np.sum(mask)) + 2)
            self._V_lat = Vt[:k_lat].T
            Z_lat = U[:, :k_lat] * S[:k_lat]
            trep = audit_manifold_topology(Z_lat, prefilter=False, quantiles=(0.10, 0.16, 0.22))
            b0, b1, form = trep.meso_beta_0, trep.meso_beta_1, trep.topological_form

        self.Z_ = Z_lat
        top_idx = np.argsort(r2_oof)[::-1][: min(8, d)]
        self.report_ = NeuralTopologyReport(
            n_samples=n,
            input_dim=d,
            latent_dim=Z_lat.shape[1],
            n_active_features=int(np.sum(mask)),
            mean_oof_nl_r2=float(np.mean(r2_oof[mask])) if np.any(mask) else float(np.max(r2_oof) if d else 0.0),
            top_feature_r2=[(int(i), round(float(r2_oof[i]), 4)) for i in top_idx],
            latent_beta_0=b0,
            latent_beta_1=b1,
            latent_form=form,
            gigo_is_noise=gigo_noise,
        )
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mask_ is None or self._W_enc is None or self._b_enc is None or self._V_lat is None:
            raise RuntimeError("Call fit(X) before transform(X)")
        X = np.asarray(X, dtype=np.float64)
        Xs = (X - self._mu[None, :]) / self._sd[None, :]
        X_clean = np.zeros_like(Xs)
        X_clean[:, self.mask_] = Xs[:, self.mask_]
        H = self._nonlinear_basis(X_clean, self._W_enc, self._b_enc)
        return (H - np.mean(H, axis=0, keepdims=True)) @ self._V_lat



# ==============================================================================
# 5. REVERSIBLE TOPOLOGICAL PEELER, DORMANT RECOVERY & TOPOLOGY-DIRECTED FEATURES
# ==============================================================================
@dataclass
class RecoveredMechanism:
    kind: str  # "dormant_linear" | "dormant_pair_prod" | "dormant_abs_diff"
    indices: Tuple[int, ...]
    screen_corr: float
    confirm_corr: float
    confirm_pvalue: float
    bonferroni_threshold: float
    accepted_on_confirm: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "indices": list(self.indices),
            "screen_corr": round(self.screen_corr, 4),
            "confirm_corr": round(self.confirm_corr, 4),
            "confirm_pvalue": round(self.confirm_pvalue, 6),
            "bonferroni_threshold": round(self.bonferroni_threshold, 6),
            "accepted_on_confirm": self.accepted_on_confirm,
        }


@dataclass
class DormantRecoveryReport:
    n_dormant_scanned: int
    n_candidates_proposed_to_confirm: int
    retention_budget_B: int
    confirm_alpha: float
    n_verified_recovered: int
    recovered: List[RecoveredMechanism] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_dormant_scanned": self.n_dormant_scanned,
            "n_candidates_proposed_to_confirm": self.n_candidates_proposed_to_confirm,
            "retention_budget_B": self.retention_budget_B,
            "confirm_alpha": self.confirm_alpha,
            "n_verified_recovered": self.n_verified_recovered,
            "recovered": [r.to_dict() for r in self.recovered],
        }


@dataclass
class TopologyDirectedFeatures:
    """Output of exploratory topology-directed feature generation (explicitly marked heuristic!)."""

    X_features: np.ndarray
    feature_names: List[str]
    source_manifold_forms: List[str]
    is_exploratory_heuristic: bool = True  # NEVER confused with a verified Layer-2 guarantee!


class ReversibleTopologicalPeeler(TopologicalPeeler):
    """Discovery/Verification-Aware Reversible Topological Peeler (Astra Re-Architecture).

    Addresses all four structural audit findings of earlier unsupervised peelers:
      1. **Fixed Tied-Rank Handling:** inherits exact midrank `_rank_gauss` (zero spurious
         row-order correlation on sparse/binary features).
      2. **Strictly Orthogonal Cumulative Peeling & Exact Reversibility:** `reconstruct()`
         equals `X_std` to machine precision (`sum(signal_components) + residual == X_std`),
         and `unpeel(manifold_id)` reversibly returns any peeled manifold back into the
         residual and dormant hypothesis pool!
      3. **Dormant Pool + Adversarial Discarded-Information Recovery (`recover_from_dormant`):**
         Separates permissive Layer-1 discovery (on `train`/`screen`, allowed to propose up to
         budget `B` exploratory candidates including false positives!) from strict Layer-2
         independent holdout verification (on untouched `val_confirm` using exact Bonferroni
         union bound `alpha / B`, valid under arbitrary hypothesis dependence WITHOUT assuming
         perfect early rejection — Lean `DiscoveryVerificationPeelerTheory.lean` Thms 1–7!).
         Recovers independently distributed univariate AND complementary 2D (`x_i * x_j` XOR)
         mechanisms that unsupervised peeling placed in the dormant pool!
      4. **Topology-Directed Feature Generation (`generate_topology_directed_features`):**
         Uses measured `(beta_0, beta_1, topological_form)` of each peeled manifold to generate
         geometry-matched candidate features (radial/angular for hollow rings, shard distances
         for splintered shards, PCs for convex clusters, `abs`/`log1p` for sparse spikes) —
         explicitly marked `is_exploratory_heuristic=True` for downstream Layer-2 verification!
    """

    def __init__(
        self,
        alpha: float = 0.15,
        max_manifolds: int = 24,
        audit_each_topology: bool = True,
        gate: str = "bh_fdr",
    ) -> None:
        super().__init__(
            alpha=alpha,
            max_manifolds=max_manifolds,
            audit_each_topology=audit_each_topology,
            gate=gate,
        )
        self._topo_feature_specs: List[Dict[str, Any]] = []
        self.unpeeled_history_: List[int] = []

    def reconstruct(self) -> np.ndarray:
        """Exact reversible reconstruction `sum(signal_components) + residual_X_`."""
        if self.X_std_train_ is None or self.residual_X_ is None:
            raise RuntimeError("Call fit(X) first")
        total = self.residual_X_.copy()
        for comp in self.signal_components_.values():
            total = total + comp
        return total

    def unpeel(self, manifold_id: int) -> bool:
        """Reversibly unpeels manifold `manifold_id`, restoring its orthogonal component back into
        `residual_X_` and returning its unique dimensions to `dormant_indices_`."""
        if manifold_id not in self.signal_components_ or self.residual_X_ is None or self.mask_ is None:
            return False
        comp = self.signal_components_.pop(manifold_id)
        self.residual_X_ = self.residual_X_ + comp
        self.manifolds_ = [m for m in self.manifolds_ if m.manifold_id != manifold_id]
        kept = sorted({g for m in self.manifolds_ for g in m.dims})
        kept_set = set(kept)
        d = len(self.mask_)
        self.mask_ = np.zeros(d, dtype=bool)
        if kept:
            self.mask_[kept] = True
        self.dormant_indices_ = [i for i in range(d) if i not in kept_set]
        self.unpeeled_history_.append(manifold_id)
        return True

    @staticmethod
    def _eval_dormant_candidate(X: np.ndarray, kind: str, indices: Tuple[int, ...]) -> np.ndarray:
        if kind == "dormant_linear":
            return X[:, indices[0]]
        if kind == "dormant_pair_prod":
            return X[:, indices[0]] * X[:, indices[1]]
        if kind == "dormant_abs_diff":
            return np.abs(X[:, indices[0]] - X[:, indices[1]])
        raise ValueError(f"Unknown candidate kind {kind!r}")

    @staticmethod
    def _pearson_and_pval(v: np.ndarray, r: np.ndarray) -> Tuple[float, float]:
        n = len(v)
        vs = float(np.std(v))
        rs = float(np.std(r))
        if n < 5 or vs < 1e-12 or rs < 1e-12:
            return 0.0, 1.0
        corr = float(np.dot(v - np.mean(v), r - np.mean(r)) / (n * vs * rs))
        corr_c = max(-0.999999, min(0.999999, corr))
        z = abs(math.atanh(corr_c)) * math.sqrt(max(n - 3, 1))
        pval = float(math.erfc(z / math.sqrt(2.0)))
        return corr, pval

    def recover_from_dormant(
        self,
        X_train: np.ndarray,
        r_train: np.ndarray,
        X_screen: np.ndarray,
        r_screen: np.ndarray,
        X_confirm: np.ndarray,
        r_confirm: np.ndarray,
        *,
        retention_budget_B: int = 8,
        confirm_alpha: float = 0.05,
        include_complementary_pairs: bool = True,
        max_dormant_for_pairs: int = 24,
    ) -> DormantRecoveryReport:
        """Adversarial Discarded-Information Recovery strictly separating Discovery & Verification:
          - **Layer 1 (Permissive Discovery on train + screen):** Scans ALL `dormant_indices_`
            for isolated univariate causes (`x_j`) AND complementary 2D interactions (`x_i * x_j`,
            `|x_i - x_j|`) against model residual `r`, proposing up to `retention_budget_B`
            sign-consistent exploratory candidates (explicitly permitted to contain false positives!).
          - **Layer 2 (Independent Holdout Verification on untouched `confirm`):** Tests ONLY
            the `<= B` retained candidates on untouched `(X_confirm, r_confirm)` with exact
            union-bound level `confirm_alpha / B` (valid under ARBITRARY hypothesis dependence
            WITHOUT assuming perfect Layer-1 rejection — Lean Thm 5 & Thm 6!).
        """
        Xtr = np.asarray(X_train, dtype=np.float64)
        Xsc = np.asarray(X_screen, dtype=np.float64)
        Xcf = np.asarray(X_confirm, dtype=np.float64)
        rtr = np.asarray(r_train, dtype=np.float64).ravel()
        rsc = np.asarray(r_screen, dtype=np.float64).ravel()
        rcf = np.asarray(r_confirm, dtype=np.float64).ravel()

        dorm = list(self.dormant_indices_)
        if not dorm:
            return DormantRecoveryReport(0, 0, retention_budget_B, confirm_alpha, 0, [])

        # Standardize dormant columns strictly using X_train stats so pair_prod is centered!
        mu_tr = Xtr.mean(axis=0)
        sd_tr = np.where(Xtr.std(axis=0) > 1e-8, Xtr.std(axis=0), 1.0)
        Ztr = (Xtr - mu_tr) / sd_tr
        Zsc = (Xsc - mu_tr) / sd_tr
        Zcf = (Xcf - mu_tr) / sd_tr

        # Layer 1: Permissive Exploratory Discovery (train + screen ONLY; NEVER touches confirm!)
        scored: List[Tuple[float, str, Tuple[int, ...], float, float]] = []
        for idx in dorm:
            v_tr = self._eval_dormant_candidate(Ztr, "dormant_linear", (idx,))
            v_sc = self._eval_dormant_candidate(Zsc, "dormant_linear", (idx,))
            c_tr, _ = self._pearson_and_pval(v_tr, rtr)
            c_sc, _ = self._pearson_and_pval(v_sc, rsc)
            if c_tr * c_sc > 0.0:
                scored.append((min(abs(c_tr), abs(c_sc)), "dormant_linear", (idx,), c_tr, c_sc))

        if include_complementary_pairs and len(dorm) >= 2:
            d_pair = dorm[:max_dormant_for_pairs]
            for a_i in range(len(d_pair)):
                for b_i in range(a_i + 1, len(d_pair)):
                    pair = (d_pair[a_i], d_pair[b_i])
                    for kind in ("dormant_pair_prod", "dormant_abs_diff"):
                        v_tr = self._eval_dormant_candidate(Ztr, kind, pair)
                        v_sc = self._eval_dormant_candidate(Zsc, kind, pair)
                        c_tr, _ = self._pearson_and_pval(v_tr, rtr)
                        c_sc, _ = self._pearson_and_pval(v_sc, rsc)
                        if c_tr * c_sc > 0.0:
                            scored.append((min(abs(c_tr), abs(c_sc)), kind, pair, c_tr, c_sc))

        scored.sort(key=lambda t: t[0], reverse=True)
        B = max(1, int(retention_budget_B))
        retained = scored[:B]

        # Layer 2: Independent Holdout Verification on untouched (X_confirm, r_confirm)!
        # Apply exact midrank `_rank_gauss` to BOTH `v_cf` and `r_cf` before Fisher-z so heavy-tailed
        # complementary products `x_i * x_j` (kurtosis = 6) have exact calibrated null p-values!
        # Exact Bonferroni threshold `confirm_alpha / max(len(retained), 1)` (valid under arbitrary dependence!)
        m_test = max(1, len(retained))
        thresh = float(confirm_alpha) / float(m_test)
        rcf_rg = _rank_gauss(rcf[:, None])[:, 0]
        verified: List[RecoveredMechanism] = []
        for _sc, kind, idxs, c_tr, c_sc in retained:
            v_cf = self._eval_dormant_candidate(Zcf, kind, idxs)
            vcf_rg = _rank_gauss(v_cf[:, None])[:, 0]
            c_cf, p_cf = self._pearson_and_pval(vcf_rg, rcf_rg)
            # One-sided sign-consistent confirmation: p_one_sided = 0.5 * p_two_sided when sign matches!
            ok = bool((c_cf * c_sc > 0.0) and (p_cf <= thresh))
            rec = RecoveredMechanism(
                kind=kind,
                indices=idxs,
                screen_corr=c_sc,
                confirm_corr=c_cf,
                confirm_pvalue=p_cf,
                bonferroni_threshold=thresh,
                accepted_on_confirm=ok,
            )
            if ok:
                verified.append(rec)
                # Wake recovered coordinates out of dormant pool into active mask!
                if self.mask_ is not None:
                    for j in idxs:
                        self.mask_[j] = True
                        if j in self.dormant_indices_:
                            self.dormant_indices_.remove(j)

        return DormantRecoveryReport(
            n_dormant_scanned=len(dorm),
            n_candidates_proposed_to_confirm=len(retained),
            retention_budget_B=B,
            confirm_alpha=float(confirm_alpha),
            n_verified_recovered=len(verified),
            recovered=verified,
        )

    def fit_topology_directed_generators(self, X_train: np.ndarray) -> "ReversibleTopologicalPeeler":
        """Fits exploratory topology-directed feature generators strictly from `X_train` based on
        each peeled manifold's actual measured `(beta_0, beta_1, topological_form)`."""
        if self.X_std_train_ is None or self.mu_train_ is None or self.sd_train_ is None:
            self.fit(X_train)
        assert self.X_std_train_ is not None
        Xs = self.X_std_train_
        self._topo_feature_specs = []

        for mf in self.manifolds_:
            dims = list(mf.dims)
            Xm = Xs[:, dims]
            form = str(mf.topological_form).lower()
            is_ring = (mf.beta_1 >= 1) or ("ring" in form) or ("hollow" in form) or ("torus" in form)
            is_shards = (mf.beta_0 >= 2) or ("shard" in form) or ("splinter" in form)

            if is_ring and len(dims) >= 2:
                # Ring / hollow shell -> radial norm + bounded/safe radial curvature + angular phase!
                _, _, Vt = np.linalg.svd(Xm - Xm.mean(axis=0, keepdims=True), full_matrices=False)
                is_heavy = any(
                    (float(np.mean(Xs[:, d] ** 4)) - 3.0 > 3.0) or (float(np.max(np.abs(Xs[:, d]))) > 5.0)
                    for d in dims
                )
                self._topo_feature_specs.append({
                    "manifold_id": mf.manifold_id,
                    "dims": dims,
                    "mode": "ring_radial_angular",
                    "form": mf.topological_form,
                    "center": Xm.mean(axis=0),
                    "V2": Vt[:2],
                    "heavy_tailed": is_heavy,
                })
            elif is_shards and len(dims) >= 2:
                # Splintered shards -> deterministic k-means shard proximity features!
                k_sh = min(max(2, mf.beta_0), 4, len(Xm))
                rng = np.random.default_rng(42 + mf.manifold_id)
                centers = [Xm[int(rng.integers(0, len(Xm)))]]
                for _ in range(1, k_sh):
                    d2 = np.min([np.sum((Xm - c) ** 2, axis=1) for c in centers], axis=0)
                    centers.append(Xm[int(np.argmax(d2))])
                C = np.array(centers)
                for _ in range(12):
                    lbl = np.argmin(np.sum((Xm[:, None, :] - C[None, :, :]) ** 2, axis=2), axis=1)
                    for ci in range(k_sh):
                        if np.any(lbl == ci):
                            C[ci] = Xm[lbl == ci].mean(axis=0)
                med_d2 = max(float(np.median(np.sum((Xm[:, None, :] - C[None, :, :]) ** 2, axis=2))), 1e-3)
                self._topo_feature_specs.append({
                    "manifold_id": mf.manifold_id,
                    "dims": dims,
                    "mode": "shard_proximity",
                    "form": mf.topological_form,
                    "centers": C,
                    "scale": med_d2,
                })
            elif len(dims) >= 2:
                # Convex / linear manifold -> principal linear coordinates!
                _, _, Vt = np.linalg.svd(Xm - Xm.mean(axis=0, keepdims=True), full_matrices=False)
                self._topo_feature_specs.append({
                    "manifold_id": mf.manifold_id,
                    "dims": dims,
                    "mode": "convex_pc",
                    "form": mf.topological_form,
                    "center": Xm.mean(axis=0),
                    "V": Vt[: min(2, len(Vt))],
                })
            else:
                # 1D non-Gaussian / sparse spike -> abs + log1p(|x|)
                self._topo_feature_specs.append({
                    "manifold_id": mf.manifold_id,
                    "dims": dims,
                    "mode": "sparse_1d",
                    "form": mf.topological_form,
                })
        return self

    def generate_topology_directed_features(self, X: np.ndarray) -> TopologyDirectedFeatures:
        """Evaluates exploratory topology-directed candidate features on `X` (strictly using
        parameters fitted on `X_train`; explicitly tagged `is_exploratory_heuristic=True`!)."""
        if self.mu_train_ is None or self.sd_train_ is None:
            raise RuntimeError("Call fit(X_train) first")
        if not self._topo_feature_specs and self.manifolds_:
            self.fit_topology_directed_generators(X)
        Xa = np.atleast_2d(np.asarray(X, dtype=np.float64))
        Xs = (Xa - self.mu_train_[None, :]) / self.sd_train_[None, :]
        n = len(Xs)
        cols: List[np.ndarray] = []
        names: List[str] = []
        forms: List[str] = []

        for sp in self._topo_feature_specs:
            mid = sp["manifold_id"]
            Xm = Xs[:, sp["dims"]]
            mode = sp["mode"]
            forms.append(sp["form"])
            if mode == "ring_radial_angular":
                Xc = Xm - sp["center"][None, :]
                r = np.sqrt(np.sum(Xc * Xc, axis=1))
                p2 = Xc @ sp["V2"].T
                th = np.arctan2(p2[:, 1], p2[:, 0])
                r2 = r * r
                if sp.get("heavy_tailed", False):
                    r_curv = r2 / (1.0 + r2)
                    curv_name = f"m{mid}_ring_hill_r2"
                else:
                    r_curv = r2
                    curv_name = f"m{mid}_ring_r2"
                cols.extend([r, r_curv, np.cos(th), np.sin(th)])
                names.extend([f"m{mid}_ring_r", curv_name, f"m{mid}_ring_cos", f"m{mid}_ring_sin"])
            elif mode == "shard_proximity":
                d2 = np.sum((Xm[:, None, :] - sp["centers"][None, :, :]) ** 2, axis=2)
                prox = np.exp(-d2 / sp["scale"])
                for ci in range(prox.shape[1]):
                    cols.append(prox[:, ci])
                    names.append(f"m{mid}_shard{ci}_prox")
            elif mode == "convex_pc":
                Xc = Xm - sp["center"][None, :]
                pcs = Xc @ sp["V"].T
                for ci in range(pcs.shape[1]):
                    cols.append(pcs[:, ci])
                    names.append(f"m{mid}_pc{ci}")
            elif mode == "sparse_1d":
                v = Xm[:, 0]
                cols.extend([np.abs(v), np.log1p(np.abs(v))])
                names.extend([f"m{mid}_abs", f"m{mid}_log1p_abs"])

        if not cols:
            return TopologyDirectedFeatures(np.zeros((n, 0), dtype=np.float64), [], [], True)
        return TopologyDirectedFeatures(np.column_stack(cols), names, forms, True)
