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


def _all_pairs_geodesic_knn(X: np.ndarray, k_graph: int = 8) -> np.ndarray:
    """Pure-NumPy symmetric k-NN graph shortest-path geodesic distance matrix."""
    n = len(X)
    D = np.sqrt(_pairwise_sq_dists(X))
    adj: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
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
        z_thresh: float = 3.4,
    ):
        self.k_graph = int(k_graph)
        self.k_nn = int(k_nn)
        self.l2_reg = float(l2_reg)
        self.alpha = alpha
        self.use_prefilter = bool(use_prefilter)
        self.z_thresh = float(z_thresh)
        self.alpha_: float = 0.0
        self.classes_: Optional[np.ndarray] = None
        self.prefilter_: Optional[FeaturePatternPrefilter] = None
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
        self.G_sp_ = _all_pairs_geodesic_knn(Xs, k_graph=self.k_graph)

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
                Gf = _all_pairs_geodesic_knn(Xs[tr], k_graph=self.k_graph)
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
