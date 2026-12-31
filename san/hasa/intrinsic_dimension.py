"""High-Dimensional Intrinsic Dimensionality, Disjoint Chords & Mixture Discoverer (`san.hasa.intrinsic_dimension`).

Pure NumPy + `SANSession` (zero torch/scipy). Determines the intrinsic dimensionality `d` of
smooth manifolds, fractals, scale-dependent rolled-up (Kaluza-Klein) objects, and nested
subspace mixtures embedded in arbitrary high-dimensional ambient spaces `R^D` (`D = 20..1024+`)
using three complementary, fast pure-NumPy estimators:
  1. **Local TwoNN Exact Pareto Law** (Facco et al., Sci. Rep. 2017): uses `mu_i = r_2(i) / r_1(i)`
     where `P(mu > t) = t^(-d)`; strong on smooth manifolds, fractals (`Sierpinski 1.585`,
     `Lorenz ~2.06`), and anisotropic ("thin") manifolds.
  2. **Local Disjoint Chord Angles** (Astra `finite-hasa-certificates` benchmark, `27169cfc`):
     pairs shuffled local-window neighbors into disjoint unit chords `u_i = (x_{2i} - x_{2i+1}) / ||.||`
     and estimates `d_chord = m(m-1) / sum_{i != j} (u_i . u_j)^2` in `< 2 ms` by reusing the
     pairwise distance matrix; eliminates TwoNN's downward finite-sample bias at `d = 15..32+`
     and resists isotropic ambient noise (`3.1` vs `18.5`). Comparing `TwoNN` vs `Chords` also
     diagnoses high-D undersampling (`chords >> twonn`) vs anisotropy (`chords << twonn`).
  3. **SAN Multi-Scale Log-Log Hinge Profile + Hadamard Row-Mixed Spectral Mixture Check**:
     fits `SANSession` to `(log10 r, log10 C(r))` via `np.searchsorted` to detect Kaluza-Klein
     scale crossovers (`d_small -> d_large`), and tests Gram log-eigenvalue drops against
     covariance-preserving block-16 Hadamard row-mixed controls (`(QX)^T(QX) = X^T X`, Astra
     `357766bc`) to flag nested multi-dimension subspace mixtures with ~0% false splits on
     matched single Gaussians.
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
    # Fast Astra-benchmarked fallback & regime diagnostics (0 extra O(N^2) distance builds!)
    local_chord_dim: float = 0.0
    recommended_dim: float = 0.0
    regime_diagnosis: str = "consistent"
    mixture_detected: bool = False
    spectral_block_dims: List[int] = field(default_factory=list)


def _hadamard_16() -> np.ndarray:
    """Fixed 16x16 orthonormal Hadamard matrix (`H @ H.T = I_16`)."""
    H = np.array([[1.0]], dtype=np.float64)
    for _ in range(4):
        H = np.block([[H, H], [H, -H]])
    return H / 4.0


_H16 = _hadamard_16()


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


def _local_disjoint_chord_dim(
    Xp: np.ndarray,
    d2: np.ndarray,
    rng: np.random.Generator,
    *,
    n_anchors: int = 16,
    k_window: int = 96,
) -> float:
    """Fast local disjoint-chord dimension (`< 2 ms`) reusing precomputed `d2` on `Xp`."""
    n = len(Xp)
    k = min(k_window, n)
    if k < 12:
        return 0.0
    n_a = min(n_anchors, n)
    anchors = rng.choice(n, n_a, replace=False)
    ests: List[float] = []
    for a in anchors:
        if k < n:
            nbrs = np.argpartition(d2[a], k - 1)[:k]
        else:
            nbrs = np.arange(n)
        nbrs = rng.permutation(nbrs)
        m2 = (len(nbrs) // 2) * 2
        W = Xp[nbrs[:m2]]
        u = W[0::2] - W[1::2]
        norms = np.linalg.norm(u, axis=1, keepdims=True)
        good = norms[:, 0] > 1e-12
        if int(np.sum(good)) < 4:
            continue
        u = u[good] / norms[good]
        c = u @ u.T
        np.fill_diagonal(c, 0.0)
        m = len(u)
        denom = float(np.sum(c * c))
        if denom > 1e-12:
            ests.append(float(m * (m - 1) / denom))
    return float(np.median(ests)) if ests else 0.0


def _hadamard_spectral_mixture_check(
    Xp: np.ndarray,
    rng: np.random.Generator,
    *,
    max_rank: int = 64,
    n_controls: int = 8,
    min_gap_ratio: float = 1.5,
    min_excess_frac: float = 0.05,
) -> Tuple[bool, List[int]]:
    """Fast dual-Gram spectral cut check gated by covariance-preserving Hadamard row-mixed controls.

    For orthogonal block-16 Hadamard `Q`, `(Q X_val)^T (Q X_val) = X_val^T X_val` identically,
    preserving exact covariance (and exact law of any matched single Gaussian) while destroying
    multi-object subspace mixture structure (`0/8` false splits on matched Gaussians in Astra).
    Runs in `< 4 ms` even at `D = 1,024` via compact `n x n` dual Gram eigendecomposition.
    """
    n_avail = len(Xp)
    n_use = (min(n_avail, 384) // 32) * 32  # guarantees both halves are multiples of 16!
    if n_use < 64:
        return False, []
    perm = rng.permutation(n_avail)[:n_use]
    half = n_use // 2
    X_fit = Xp[perm[:half]]
    X_val = Xp[perm[half:]]
    # Center on X_fit if cloud has a large nonzero mean shift (preserves origin-centered mixtures!)
    mu_fit = np.mean(X_fit, axis=0, keepdims=True)
    rms_c = math.sqrt(float(np.mean((X_fit - mu_fit) ** 2)) + 1e-12)
    if float(np.linalg.norm(mu_fit)) > 2.0 * rms_c * math.sqrt(Xp.shape[1]):
        X_fit = X_fit - mu_fit
        X_val = X_val - mu_fit

    # Compact dual Gram matrix (half x half): O(half^2 * D) matmul + tiny (192x192) eigh (< 2 ms!)
    G = X_fit @ X_fit.T
    evals, evecs = np.linalg.eigh(G)
    evals = evals[::-1]
    evecs = evecs[:, ::-1]
    if evals[0] <= 1e-12:
        return False, []
    R = min(max_rank, half - 1, Xp.shape[1])
    ev = np.maximum(evals[:R], 1e-10 * evals[0])
    drops = np.log(ev[:-1] / ev[1:])
    gap_thr = math.log(min_gap_ratio)
    cand_cuts = [int(k + 1) for k in range(len(drops)) if drops[k] >= gap_thr]
    if not cand_cuts:
        return False, []

    # Orthonormal right singular vectors V (D x R) for strictly positive eigenvalues
    pos_r = int(np.sum(evals[:R] > 1e-10 * evals[0]))
    if pos_r < 2:
        return False, []
    V = (X_fit.T @ evecs[:, :pos_r]) / np.sqrt(evals[:pos_r])[None, :]
    cand_cuts = [k for k in cand_cuts if k < pos_r]
    if not cand_cuts:
        return False, []

    def _prefix_coverage(X_in: np.ndarray) -> np.ndarray:
        P = X_in @ V  # (n_val, pos_r)
        cum_e = np.cumsum(P * P, axis=1)
        tot_e = np.sum(X_in * X_in, axis=1, keepdims=True) + 1e-12
        return cum_e / tot_e

    cov_real = _prefix_coverage(X_val)
    real_fracs = np.array([float(np.mean(cov_real[:, k - 1] >= 0.95)) for k in cand_cuts])

    # Covariance-preserving block-16 Hadamard row-mixed null controls
    n_blk = len(X_val) // 16
    ctrl_fracs = np.zeros((n_controls, len(cand_cuts)), dtype=np.float64)
    for c_i in range(n_controls):
        p_idx = rng.permutation(len(X_val))
        signs = rng.choice((-1.0, 1.0), size=(len(X_val), 1))
        X_shuf = (X_val[p_idx] * signs).reshape(n_blk, 16, -1)
        # Apply orthonormal H16 to each 16-row block: preserves X^T X identically!
        X_mix = np.einsum("ab,nbd->nad", _H16, X_shuf).reshape(len(X_val), -1)
        cov_c = _prefix_coverage(X_mix)
        for ci, k in enumerate(cand_cuts):
            ctrl_fracs[c_i, ci] = float(np.mean(cov_c[:, k - 1] >= 0.95))

    ctrl_mean = np.mean(ctrl_fracs, axis=0)
    surviving = [
        cand_cuts[i]
        for i in range(len(cand_cuts))
        if (real_fracs[i] - ctrl_mean[i]) >= min_excess_frac and (0.05 <= real_fracs[i] <= 0.95)
    ]
    if not surviving:
        return False, []
    # Include terminal effective rank (95% energy of full cloud) if above last surviving cut
    cum_tot = np.cumsum(evals[:pos_r]) / max(float(np.sum(evals)), 1e-12)
    term_r = int(np.searchsorted(cum_tot, 0.95)) + 1
    dims_out = sorted(set(surviving + ([term_r] if term_r > surviving[-1] else [])))
    if len(dims_out) < 2:
        return False, []
    return True, dims_out


class IntrinsicDimensionDiscoverer:
    """Discover intrinsic manifold/fractal dimensionality, scale crossovers & mixtures in `R^D`."""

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

        # 1. Local TwoNN exact Pareto dimension (strong on manifolds, fractals & thin/anisotropic shapes!)
        mu = _chunked_two_nn_ratios(Xs)
        d_twonn, ci95, r2_twonn = _fit_twonn_pareto(mu, trim_frac=self.trim_frac, rng=rng)

        # 2. Fast pairwise distance matrix on Xp (<= 700 pts) shared by C(r) AND local Disjoint Chords!
        n_pair_pts = min(len(Xs), 700)
        Xp = Xs[rng.choice(len(Xs), n_pair_pts, replace=False)] if len(Xs) > n_pair_pts else Xs
        sq = np.sum(Xp * Xp, axis=1)
        d2 = np.maximum(0.0, sq[:, None] + sq[None, :] - 2.0 * (Xp @ Xp.T))
        iu, ju = np.triu_indices(len(Xp), k=1)
        d_all = np.sqrt(d2[iu, ju])
        d_all = d_all[d_all > 1e-10]

        # 2a. Local Disjoint Chord dimension (< 2 ms reusing d2; nails high-D d=15..32+ & noisy clouds!)
        d_chord = _local_disjoint_chord_dim(Xp, d2, rng)

        # 2b. Multi-scale SAN log-log correlation integral `(log10 r, log10 C(r))` via O(N log N) searchsorted!
        d_small = d_twonn
        d_large = d_twonn
        has_cross = False
        cross_r: Optional[float] = None
        ms_rules: List[str] = []
        if len(d_all) >= 200:
            d_sorted = np.sort(d_all)
            r_lo = float(d_sorted[max(0, int(0.001 * len(d_sorted)))])
            r_hi = float(d_sorted[min(len(d_sorted) - 1, int(0.50 * len(d_sorted)))])
            if r_hi > r_lo * 1.5:
                rs = np.geomspace(r_lo, r_hi, 180)
                Cs = np.searchsorted(d_sorted, rs, side="left") / float(len(d_sorted))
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
                    x_min, x_max = float(np.min(lx)), float(np.max(lx))
                    span = x_max - x_min
                    xa1, xa2 = x_min + 0.08 * span, x_min + 0.22 * span
                    xb1, xb2 = x_min + 0.72 * span, x_min + 0.90 * span
                    p_ends = sess.predict(np.array([[xa1], [xa2], [xb1], [xb2]])).mean
                    d_small = float((p_ends[1] - p_ends[0]) / max(xa2 - xa1, 1e-8))
                    d_large = float((p_ends[3] - p_ends[2]) / max(xb2 - xb1, 1e-8))
                    has_knee_feat = any(sp.kind in ("hinge_pos", "abs") for sp in sess.active_features)
                    if has_knee_feat and abs(d_small - d_large) >= self.crossover_min_delta:
                        has_cross = True
                        # Locate the exact knee with maximum slope-change |d^2(log C)/d(log r)^2|
                        grid_x = np.linspace(xa1, xb2, 96)
                        grid_y = sess.predict(grid_x[:, None]).mean
                        slopes = np.diff(grid_y) / np.maximum(np.diff(grid_x), 1e-8)
                        curv = np.abs(np.diff(slopes))
                        best_idx = int(np.argmax(curv)) + 1
                        cross_r = round(float(10.0 ** float(grid_x[best_idx])), 4)

        # 2c. Fast Hadamard row-mixed spectral check (< 4 ms) for nested multi-dimension mixtures
        mix_detected, block_dims = _hadamard_spectral_mixture_check(Xp, rng)

        # Synthesize regime diagnosis & recommended dimension without hiding raw estimators
        rec_dim = d_twonn
        if mix_detected:
            regime = "mixed_subspace_objects_detected"
        elif d_chord > 1.25 * max(d_twonn, 1e-6) and d_twonn >= 6.0:
            rec_dim = d_chord
            regime = "high_d_undersampled_prefer_chords"
        elif d_twonn > 1.60 * max(d_chord, 1e-6) and d_chord > 0.0:
            regime = "anisotropic_or_ambient_noise_disagreement"
        else:
            regime = "consistent"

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
            local_chord_dim=round(d_chord, 4),
            recommended_dim=round(rec_dim, 4),
            regime_diagnosis=regime,
            mixture_detected=mix_detected,
            spectral_block_dims=block_dims,
        )


__all__ = [
    "IntrinsicDimensionDiscoverer",
    "IntrinsicDimensionReport",
]
