"""High-Dimensional Intrinsic Dimensionality & Scale-Crossover Discoverer (`san.hasa.intrinsic_dimension`).

Pure NumPy + `SANSession` (zero torch/scipy). Determines the intrinsic dimensionality `d` of
smooth manifolds, fractals, and scale-dependent rolled-up (Kaluza-Klein) objects embedded in
arbitrary high-dimensional ambient spaces `R^D` (e.g., `D = 20..100+`) using two complementary
methods:
  1. **Local TwoNN Exact Pareto Law** (Facco et al., Sci. Rep. 2017): uses the exact ratio
     `mu_i = r_2(i) / r_1(i)` of 2nd-to-1st nearest-neighbor distances, where `P(mu > t) = t^(-d)`,
     accurately recovering intrinsic dimension up to `d = 20+` and non-integer fractal dimensions
     (Sierpinski `1.585`, Lorenz `~2.06`) while remaining invariant to ambient rotation/embedding.
  2. **SAN Multi-Scale Log-Log Hinge Profile**: fits a Law-2 Kraft-gated `SANSession` to the
     pairwise correlation integral `(log10 r, log10 C(r))` to test whether dimensionality is
     constant across scales or undergoes a statistically confirmed **scale crossover**
     (`d_small -> d_large`, e.g., a compactified cylinder looking 2D up close and 1D from afar).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from san.session import SANSession, SessionBudget


@dataclass
class IntrinsicDimensionReport:
    ambient_dim: int
    n_samples_used: int
    twonn_dim: float
    twonn_ci95: Tuple[float, float]
    twonn_r2: float
    multiscale_d_small: float
    multiscale_d_large: float
    has_scale_crossover: bool
    crossover_radius: Optional[float]
    multiscale_rules: List[str] = field(default_factory=list)
    algebraic_dim: Optional[int] = None
    algebraic_equations: List[str] = field(default_factory=list)


def _chunked_two_nn_ratios(X: np.ndarray, *, chunk_size: int = 512) -> np.ndarray:
    """Exact 1st and 2nd nearest-neighbor distance ratios `mu_i = r2 / r1` in pure NumPy BLAS."""
    n = len(X)
    sq_norms = np.sum(X * X, axis=1)
    r1 = np.empty(n, dtype=np.float64)
    r2 = np.empty(n, dtype=np.float64)
    for s0 in range(0, n, chunk_size):
        s1 = min(n, s0 + chunk_size)
        Xb = X[s0:s1]
        # Exact squared distances: ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b
        d2 = np.maximum(0.0, sq_norms[s0:s1, None] + sq_norms[None, :] - 2.0 * (Xb @ X.T))
        # Mask self-distance
        rows = np.arange(s1 - s0)
        d2[rows, s0 + rows] = np.inf
        # Partial sort for 2 smallest distances (also skip exact duplicate points d2 <= 1e-20)
        d2_clean = np.where(d2 <= 1e-20, np.inf, d2)
        part = np.partition(d2_clean, 1, axis=1)[:, :2]
        p_sorted = np.sort(part, axis=1)
        r1[s0:s1] = np.sqrt(p_sorted[:, 0])
        r2[s0:s1] = np.sqrt(p_sorted[:, 1])
    valid = np.isfinite(r1) & np.isfinite(r2) & (r1 > 1e-12)
    mu = r2[valid] / r1[valid]
    return mu[mu > 1.0 + 1e-12]


def _fit_twonn_pareto(mu: np.ndarray, *, trim_frac: float = 0.06, rng: np.random.Generator) -> Tuple[float, Tuple[float, float], float]:
    """Fit exact Facco TwoNN survival law `-ln(1 - F(mu)) = d * ln(mu)` with 95% bootstrap CI."""
    if len(mu) < 12:
        return 0.0, (0.0, 0.0), 0.0
    mu_s = np.sort(mu)
    n = len(mu_s)
    # Empirical CDF F_i = i / n (strictly < 1)
    F_emp = np.arange(1, n + 1, dtype=np.float64) / float(n + 1)
    n_keep = max(10, int(round(n * (1.0 - trim_frac))))
    x = np.log(mu_s[:n_keep])
    y = -np.log(1.0 - F_emp[:n_keep])
    denom = float(np.dot(x, x)) + 1e-12
    d_hat = float(np.dot(x, y) / denom)
    pred = d_hat * x
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2)) + 1e-12
    r2 = float(1.0 - ss_res / ss_tot)

    # Fast 40-resample bootstrap 95% CI on raw mu values
    boots = np.empty(40, dtype=np.float64)
    for b in range(40):
        mb = np.sort(mu[rng.integers(0, n, size=n)])[:n_keep]
        xb = np.log(mb)
        boots[b] = float(np.dot(xb, y) / (float(np.dot(xb, xb)) + 1e-12))
    lo, hi = float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
    return d_hat, (lo, hi), r2


class IntrinsicDimensionDiscoverer:
    """Discover intrinsic manifold/fractal dimensionality & scale crossovers in `R^D`."""

    def __init__(
        self,
        *,
        max_points: int = 1800,
        trim_frac: float = 0.06,
        crossover_min_delta: float = 0.45,
        seed: int = 42,
    ) -> None:
        self.max_points = int(max_points)
        self.trim_frac = float(trim_frac)
        self.crossover_min_delta = float(crossover_min_delta)
        self.seed = int(seed)

    def discover(
        self,
        X: np.ndarray,
        *,
        include_algebraic: bool = False,
        feature_names: Optional[List[str]] = None,
    ) -> IntrinsicDimensionReport:
        X2 = np.atleast_2d(np.asarray(X, dtype=np.float64))
        n_tot, D = X2.shape
        rng = np.random.default_rng(self.seed)
        if n_tot > self.max_points:
            idx = rng.choice(n_tot, self.max_points, replace=False)
            Xs = X2[idx]
        else:
            Xs = X2

        # 1. Local TwoNN exact Pareto dimension (works for smooth manifolds up to d=20+ & fractals!)
        mu = _chunked_two_nn_ratios(Xs)
        d_twonn, ci95, r2_twonn = _fit_twonn_pareto(mu, trim_frac=self.trim_frac, rng=rng)

        # 2. Multi-scale SAN log-log correlation integral `(log10 r, log10 C(r))` for Kaluza-Klein knees!
        n_pair_pts = min(len(Xs), 700)
        Xp = Xs[rng.choice(len(Xs), n_pair_pts, replace=False)] if len(Xs) > n_pair_pts else Xs
        sq = np.sum(Xp * Xp, axis=1)
        d2 = np.maximum(0.0, sq[:, None] + sq[None, :] - 2.0 * (Xp @ Xp.T))
        iu, ju = np.triu_indices(len(Xp), k=1)
        d_all = np.sqrt(d2[iu, ju])
        d_all = d_all[d_all > 1e-10]

        d_small = d_twonn
        d_large = d_twonn
        has_cross = False
        cross_r: Optional[float] = None
        ms_rules: List[str] = []
        if len(d_all) >= 200:
            r_lo, r_hi = np.quantile(d_all, [0.001, 0.50])
            if r_hi > r_lo * 1.5:
                rs = np.geomspace(r_lo, r_hi, 180)
                Cs = np.array([float(np.mean(d_all < r)) for r in rs])
                mask = Cs > 0.0
                lx = np.log10(rs[mask])[:, None]
                ly = np.log10(Cs[mask])
                if len(lx) >= 40:
                    perm = rng.permutation(len(lx))
                    n_tr_s = int(0.65 * len(lx))
                    sess = SANSession(
                        lx[perm[:n_tr_s]], ly[perm[:n_tr_s]],
                        lx[perm[n_tr_s:]], ly[perm[n_tr_s:]],
                        feature_names=["log10_r"],
                        strategy={"interaction_order": 1, "enable_prune_replace": True},
                        budget=SessionBudget(max_rounds=6),
                        seed=self.seed + 11,
                    )
                    sess.run(max_rounds=6)
                    ms_rules = [f"{w:+.3f}*{sp.feature_id}" for sp, w in zip(sess.active_features, sess.weights_)]
                    # Measure local log-log slopes near small-r and large-r ends of the scaling window
                    x_min, x_max = float(np.min(lx)), float(np.max(lx))
                    span = x_max - x_min
                    xa1, xa2 = x_min + 0.08 * span, x_min + 0.22 * span
                    xb1, xb2 = x_min + 0.72 * span, x_min + 0.90 * span
                    p_ends = sess.predict(np.array([[xa1], [xa2], [xb1], [xb2]])).mean
                    d_small = float((p_ends[1] - p_ends[0]) / max(xa2 - xa1, 1e-8))
                    d_large = float((p_ends[3] - p_ends[2]) / max(xb2 - xb1, 1e-8))
                    # Detect genuine compactification / scale-dependent crossover via SAN hinge knot!
                    hinge_knots = [
                        float(sp.params.get("knot", 0.0))
                        for sp in sess.active_features
                        if sp.kind == "hinge_pos"
                    ]
                    if (hinge_knots or any(sp.kind == "abs" for sp in sess.active_features)) and abs(d_small - d_large) >= self.crossover_min_delta:
                        has_cross = True
                        if hinge_knots:
                            # Choose hinge with largest weight magnitude
                            best_k = max(
                                [(abs(float(w)), float(sp.params.get("knot", 0.0))) for sp, w in zip(sess.active_features, sess.weights_) if sp.kind == "hinge_pos"],
                                key=lambda t: t[0],
                            )[1]
                            cross_r = round(float(10.0 ** best_k), 4)
                        else:
                            cross_r = 1.0

        # 3. Optional algebraic codimension cross-check via Jacobian-deduplicated ImplicitInvariantDiscoverer
        alg_dim: Optional[int] = None
        alg_eqs: List[str] = []
        if include_algebraic and D <= 16 and len(Xs) >= 120:
            from .implicit_law import ImplicitInvariantDiscoverer
            n_tr_a = int(0.65 * len(Xs))
            disc = ImplicitInvariantDiscoverer(min_confirm_r2=0.95, max_rounds=6, rich_primitives=False, seed=self.seed + 23)
            alg = disc.estimate_algebraic_dimension(Xs[:n_tr_a], Xs[n_tr_a:], feature_names=feature_names)
            alg_dim = int(alg["algebraic_dim"])
            alg_eqs = list(alg["equations"])

        return IntrinsicDimensionReport(
            ambient_dim=D,
            n_samples_used=len(Xs),
            twonn_dim=round(d_twonn, 4),
            twonn_ci95=(round(ci95[0], 4), round(ci95[1], 4)),
            twonn_r2=round(r2_twonn, 5),
            multiscale_d_small=round(d_small, 3),
            multiscale_d_large=round(d_large, 3),
            has_scale_crossover=has_cross,
            crossover_radius=cross_r,
            multiscale_rules=ms_rules,
            algebraic_dim=alg_dim,
            algebraic_equations=alg_eqs,
        )


__all__ = [
    "IntrinsicDimensionDiscoverer",
    "IntrinsicDimensionReport",
]
