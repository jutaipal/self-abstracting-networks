"""Experimental Direction Head for ASA / H-ASA (`san.hasa.experimental_direction`).

Goal-oriented, epistemically transparent Bayesian information-acquisition planner for H-ASA:

  1. **Exact Real-Gaussian Oblique Covariance Updates:**
     Maintains the full posterior covariance `Σ = (Σ_0^{-1} + Σ_m n_m p_m v_m v_m^T)^{-1}` via
     exact rank-1 Sherman–Morrison updates. Real-valued Gaussian expected information gain uses
     the exact `0.5 * log2(det(Λ_after) / det(Λ_before))` scale in bits (one unit observation at
     unit SNR gives 0.5 bit).
  2. **Goal-Oriented Objectives (Attia, Alexanderian & Saibaba, Thm 3.3):**
     Supports both global D-optimal uncertainty reduction (`objective_mode="global_d_opt"`) and
     objective-relevant target reduction given a linear target operator `T ∈ R^{r x K}`:
       - `goal_d_opt`: `0.5 * log2(det(T Σ_0 T^T) / det(T Σ T^T))` (target bits)
       - `goal_variance_reduction`: `tr(T Σ_0 T^T) - tr(T Σ T^T)` (exact Bayes risk / MSE drop)
     This naturally handles target directionality (e.g., predicting `x − y` vs. `x + y`) and
     complementary / future-VOI source pairs that unlock downstream uncertainty reduction together.
  3. **Fair Strategy Competition & Exact Finite-Menu Optimisation:**
     Existing datasets and wet-lab experiments compete jointly on the exact same objective, budget,
     and per-source caps (zero-cost sources are always eligible even at `budget_usd == 0`).
     When the discrete menu is small enough for exact branch-and-bound, the planner finds the exact
     finite optimum; on larger menus, wide, narrow (identical cap), complementary-pair-seeded, and
     cost-agnostic strategies compete fairly without universal dominance assumptions.
  4. **Cross-Fitted, Ridge-Regularized, Null-Calibrated Empirical Projection:**
     `estimate_empirical_projection` / `estimate_empirical_projection_detailed` estimate oblique
     loadings strictly out-of-fold (by independent groups when supplied) with ridge regularization
     and matched permutation null calibration, preventing high-dimensional (`p >= n`) overfitting.
  5. **Epistemic Provenance:**
     Explicitly distinguishes `assumed`, `estimated_cross_fitted`, and `experimentally_demonstrated`
     utility, labeling un-ingested Wave-0 forecasts as planned forecasts rather than verified loads.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from .version import HASA_VERSION

LATENT_FAILURE_AXES: Tuple[str, ...] = (
    "representation_ceiling",
    "within_table_epistasis",
    "antisymmetry_gap",
    "stabilizing_blindness",
    "scaffold_generalization_gap",
    "cross_assay_transfer_gap",
    "buried_core_tail_risk",
    "missing_3d_context",
)

EVIDENCE_LEVELS: Tuple[str, ...] = (
    "assumed",
    "estimated_cross_fitted",
    "experimentally_demonstrated",
)


@dataclass(frozen=True)
class DataTypeSpec:
    """Declarative specification of one data source (existing dataset or wet-lab assay)."""

    name: str
    modality: str
    description: str
    unit_label: str
    unit_cost_usd: float
    setup_cost_usd: float = 0.0
    cycle_days: float = 14.0
    current_coverage: float = 0.0
    half_saturation: float = 10.0
    snr_per_unit: float = 1.0
    max_units_per_wave: int = 50
    diagnostic_affinities: Dict[str, float] = field(default_factory=dict)
    orthogonality_group: str = "general"
    acquisition_kind: str = "wet_lab_experiment"   # "load_existing_dataset" | "wet_lab_experiment"
    available_existing_units: Optional[int] = None
    evidence_level: str = "assumed"                # "assumed" | "estimated_cross_fitted" | "experimentally_demonstrated"
    probe_cost_usd: Optional[float] = None         # Optional cheap exploratory probe cost
    hit_probability: Optional[float] = None        # Optional prior P(discovery succeeds) in (0, 1] for Weitzman horizon ranking
    upside_importance: Optional[float] = None      # Optional payoff/importance V > baseline if discovery succeeds
    horizon_barrier_bits: float = 0.0              # Optional MDL local-minimum barrier height H >= 0 requiring jump/warp

    def projection_vector(self, axes: Sequence[str] = LATENT_FAILURE_AXES) -> np.ndarray:
        """Oblique loading vector `v_m ∈ R^K` onto the latent physical dimensions."""
        return np.array([float(self.diagnostic_affinities.get(ax, 0.0)) for ax in axes], dtype=np.float64)

    def effective_cap(self) -> int:
        """Maximum selectable units for this source under a single wave / menu."""
        if self.acquisition_kind == "load_existing_dataset" and self.available_existing_units is not None:
            return max(0, int(self.available_existing_units))
        return max(0, int(self.max_units_per_wave))

    def cost_for_units(self, units: int) -> float:
        if units <= 0:
            return 0.0
        return float(self.setup_cost_usd) + float(units) * float(self.unit_cost_usd)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "modality": self.modality,
            "acquisition_kind": self.acquisition_kind,
            "evidence_level": self.evidence_level,
            "description": self.description,
            "unit_label": self.unit_label,
            "unit_cost_usd": float(self.unit_cost_usd),
            "setup_cost_usd": float(self.setup_cost_usd),
            "probe_cost_usd": None if self.probe_cost_usd is None else float(self.probe_cost_usd),
            "hit_probability": None if self.hit_probability is None else float(self.hit_probability),
            "upside_importance": None if self.upside_importance is None else float(self.upside_importance),
            "horizon_barrier_bits": float(self.horizon_barrier_bits),
            "cycle_days": float(self.cycle_days),
            "current_coverage": float(self.current_coverage),
            "half_saturation": float(self.half_saturation),
            "snr_per_unit": float(self.snr_per_unit),
            "max_units_per_wave": int(self.max_units_per_wave),
            "available_existing_units": self.available_existing_units,
            "diagnostic_affinities": dict(self.diagnostic_affinities),
            "orthogonality_group": self.orthogonality_group,
        }


@dataclass(frozen=True)
class ModelDiagnosticsForExperiment:
    """Standardized pre-experiment diagnostic state extracted from ASA / H-ASA / Overfit Detector."""

    unexplained_epistemic_var: float
    adversary_rbb_r2: float
    catastrophic_error_rate: float
    buried_core_cat_rate: float = 0.0
    antisymmetry_violation: float = 0.0
    positive_effect_blindness: float = 0.0
    scaffold_familiarity_gap: float = 0.0
    cross_assay_gap: float = 0.0
    missing_3d_structure_frac: float = 0.0
    aleatoric_noise_floor_hit: bool = False
    overfit_flags: Tuple[str, ...] = ()

    def signal_vector(self) -> Dict[str, float]:
        """Map live ASA diagnostics onto normalized [0, 1] prior variance weights across LATENT_FAILURE_AXES."""
        if self.aleatoric_noise_floor_hit:
            return {k: 0.0 for k in LATENT_FAILURE_AXES}
        epist = float(np.clip(self.unexplained_epistemic_var, 0.0, 1.0))
        rbb = float(np.clip(self.adversary_rbb_r2, 0.0, 1.0))
        repr_ceil = float(np.clip(epist * max(0.0, 1.0 - 4.0 * rbb), 0.0, 1.0))
        return {
            "representation_ceiling": repr_ceil,
            "within_table_epistasis": float(np.clip(rbb * 5.0, 0.0, 1.0)),
            "antisymmetry_gap": float(np.clip(self.antisymmetry_violation, 0.0, 1.0)),
            "stabilizing_blindness": float(np.clip(self.positive_effect_blindness, 0.0, 1.0)),
            "scaffold_generalization_gap": float(np.clip(self.scaffold_familiarity_gap * 4.0, 0.0, 1.0)),
            "cross_assay_transfer_gap": float(np.clip(self.cross_assay_gap, 0.0, 1.0)),
            "buried_core_tail_risk": float(np.clip(max(self.buried_core_cat_rate, self.catastrophic_error_rate * 2.0) * 6.0, 0.0, 1.0)),
            "missing_3d_context": float(np.clip(self.missing_3d_structure_frac, 0.0, 1.0)),
        }


@dataclass
class SpectralTargetDirection:
    """One unresolved eigenmode of `Σ`: full signed target vector + human deconfounding advice."""

    rank: int
    eigenvalue: float
    variance_share: float
    confound_kind: str                      # "contrast_confound" | "coupled_blindspot" | "single_axis_blindspot"
    is_oblique_confound: bool
    target_vector: Dict[str, float]         # Non-truncated signed unit eigenvector loadings across all active axes
    advice: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rank": int(self.rank),
            "eigenvalue": float(self.eigenvalue),
            "variance_share": float(self.variance_share),
            "confound_kind": self.confound_kind,
            "is_oblique_confound": bool(self.is_oblique_confound),
            "target_vector": {k: float(v) for k, v in self.target_vector.items()},
            "advice": self.advice,
        }


@dataclass
class EmpiricalProjectionReport:
    """Cross-fitted, ridge-regularized, null-calibrated empirical projection diagnostic."""

    shrunk_loadings: Dict[str, float]
    cross_fitted_loadings: Dict[str, float]
    in_sample_exploratory_loadings: Dict[str, float]
    oof_r2_per_axis: Dict[str, float]
    null_p_value: float
    null_q95_abs_corr: float
    n_rows: int
    n_features: int
    n_splits: int
    evidence_level: str                     # "estimated_cross_fitted"
    recommended_action: str                 # "accept_for_acquisition" | "cheap_exploratory_probe" | "reject_with_reconsider_option"
    frozen_mean: np.ndarray
    frozen_scale: np.ndarray
    frozen_weights: np.ndarray

    def transform(self, X_new: np.ndarray) -> np.ndarray:
        """Apply the frozen training-set projection transform to untouched external rows."""
        C = np.asarray(X_new, dtype=np.float64)
        if C.ndim == 1:
            C = C[:, None]
        Z = (C - self.frozen_mean) / self.frozen_scale
        return Z @ self.frozen_weights

    def to_dict(self) -> Dict[str, Any]:
        return {
            "shrunk_loadings": {k: round(float(v), 5) for k, v in self.shrunk_loadings.items()},
            "cross_fitted_loadings": {k: round(float(v), 5) for k, v in self.cross_fitted_loadings.items()},
            "in_sample_exploratory_loadings": {k: round(float(v), 5) for k, v in self.in_sample_exploratory_loadings.items()},
            "oof_r2_per_axis": {k: round(float(v), 5) for k, v in self.oof_r2_per_axis.items()},
            "null_p_value": round(float(self.null_p_value), 5),
            "null_q95_abs_corr": round(float(self.null_q95_abs_corr), 5),
            "n_rows": int(self.n_rows),
            "n_features": int(self.n_features),
            "n_splits": int(self.n_splits),
            "evidence_level": self.evidence_level,
            "recommended_action": self.recommended_action,
        }


def _make_cv_folds(n: int, n_splits: int, groups: Optional[np.ndarray], seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Deterministic group-aware K-fold indices without external dependencies."""
    rng = np.random.default_rng(seed)
    if groups is not None:
        g = np.asarray(groups)
        uniq = np.unique(g)
        perm_u = rng.permutation(uniq)
        k = max(2, min(int(n_splits), len(uniq)))
        buckets = np.array_split(perm_u, k)
        folds = []
        for b in buckets:
            val_mask = np.isin(g, b)
            tr_idx = np.where(~val_mask)[0]
            val_idx = np.where(val_mask)[0]
            if tr_idx.size > 0 and val_idx.size > 0:
                folds.append((tr_idx, val_idx))
        return folds

    k = max(2, min(int(n_splits), n))
    idx = rng.permutation(n)
    buckets = np.array_split(idx, k)
    folds = []
    for b in buckets:
        val_mask = np.zeros(n, dtype=bool)
        val_mask[b] = True
        tr_idx = np.where(~val_mask)[0]
        val_idx = np.where(val_mask)[0]
        if tr_idx.size > 0 and val_idx.size > 0:
            folds.append((tr_idx, val_idx))
    return folds


def _fit_ridge_direction(X_tr: np.ndarray, R_tr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit scale-invariant ridge-regularized projection weights strictly on training rows.

    Returns `(mean, scale, w_dir, B_ridge)` where `w_dir` is the unit-norm dominant direction
    in standardized `X` space aligned with `R_tr` and `B_ridge` predicts `R_tr` directly.
    """
    n_tr, p = X_tr.shape
    mu = np.mean(X_tr, axis=0)
    sd = np.std(X_tr, axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Z = (X_tr - mu) / sd

    Rc = R_tr - np.mean(R_tr, axis=0, keepdims=True)
    if p == 1:
        # Single column: direction is fixed (+1.0); ridge only predicts R for OOF R²
        denom = float(np.dot(Z[:, 0], Z[:, 0])) + 1.0
        B = (Z.T @ Rc) / denom
        return mu, sd, np.array([1.0], dtype=np.float64), B

    # Automatic ridge penalty scaling with p / n_tr (prevents p >= n interpolation!)
    # Dual / primal Woodbury solve so both p <= n and p > n are fast and numerically stable.
    alpha = max(1.0, float(p)) * max(1.0, float(p) / max(float(n_tr), 1.0))
    if p <= n_tr:
        G = Z.T @ Z + alpha * np.eye(p, dtype=np.float64)
        B = np.linalg.solve(G, Z.T @ Rc)  # (p, K)
    else:
        Kmat = Z @ Z.T + alpha * np.eye(n_tr, dtype=np.float64)
        B = Z.T @ np.linalg.solve(Kmat, Rc)  # (p, K)

    # Fast exact O(p) path when K == 1 (zero SVD overhead, unique sign-consistent ridge direction!)
    if Rc.shape[1] == 1:
        b0 = B[:, 0]
        bn = float(np.linalg.norm(b0))
        if bn <= 1e-12:
            w = np.zeros(p, dtype=np.float64)
            w[0] = 1.0
        else:
            w = b0 / bn
        return mu, sd, w, B

    # Multi-axis (K > 1): extract top residual-aligned direction strictly from training fold
    # using training-only canonical orientation (zero cross-fold leakage!).
    U, s, Vt = np.linalg.svd(B, full_matrices=False)
    if s.size == 0 or float(s[0]) <= 1e-12:
        w = np.zeros(p, dtype=np.float64)
        w[0] = 1.0
    else:
        w = U[:, 0].copy()
        v0 = Vt[0]
        dom_k = int(np.argmax(np.abs(v0)))
        if v0[dom_k] < 0.0:
            w = -w
    return mu, sd, w, B


def estimate_empirical_projection_detailed(
    candidate_signal: np.ndarray,
    residual_axis_matrix: np.ndarray,
    axes: Sequence[str] = LATENT_FAILURE_AXES,
    *,
    groups: Optional[np.ndarray] = None,
    n_splits: int = 5,
    n_null_permutations: int = 64,
    seed: int = 0,
) -> EmpiricalProjectionReport:
    """Cross-fitted, ridge-regularized, null-calibrated empirical projection onto residual axes.

    Estimates projection directions strictly inside training folds, freezes the complete
    transform before evaluating on held-out folds, and calibrates against matched permutations
    so high-dimensional null noise (`p >= n`) shrinks cleanly toward zero rather than reporting
    spurious in-sample squared correlation ~1.0.
    """
    R = np.asarray(residual_axis_matrix, dtype=np.float64)
    if R.ndim != 2 or R.shape[1] != len(axes):
        raise ValueError(f"residual_axis_matrix must have shape (n, {len(axes)}), got {R.shape}")
    C = np.asarray(candidate_signal, dtype=np.float64)
    if C.ndim == 1:
        X = C[:, None]
    elif C.ndim == 2:
        X = C
    else:
        raise ValueError("candidate_signal must be 1D or 2D")
    if X.shape[0] != R.shape[0]:
        raise ValueError(f"Row mismatch: candidate_signal has {X.shape[0]}, residual_axis_matrix has {R.shape[0]}")

    n, p = X.shape
    K = len(axes)
    folds = _make_cv_folds(n, n_splits, groups, seed)

    # Full-fit direction (ONLY used as frozen transform for future external data & exploratory reference)
    mu_full, sd_full, w_full, _ = _fit_ridge_direction(X, R)
    c_in = ((X - mu_full) / sd_full) @ w_full

    # Strict out-of-fold cross-fitting (directions + mean/scale frozen per training fold; ZERO val leakage!)
    c_oof = np.zeros(n, dtype=np.float64)
    R_hat_oof = np.zeros((n, K), dtype=np.float64)
    for tr_idx, val_idx in folds:
        mu_f, sd_f, w_f, B_f = _fit_ridge_direction(X[tr_idx], R[tr_idx])
        Z_val = (X[val_idx] - mu_f) / sd_f
        c_oof[val_idx] = Z_val @ w_f
        R_hat_oof[val_idx] = np.mean(R[tr_idx], axis=0, keepdims=True) + Z_val @ B_f

    def _signed_corrs(vec: np.ndarray, mat: np.ndarray) -> np.ndarray:
        vc = vec - float(np.mean(vec))
        vn = float(np.linalg.norm(vc))
        if vn <= 1e-12:
            return np.zeros(mat.shape[1], dtype=np.float64)
        vu = vc / vn
        res = np.zeros(mat.shape[1], dtype=np.float64)
        for k in range(mat.shape[1]):
            rk = mat[:, k] - float(np.mean(mat[:, k]))
            rn = float(np.linalg.norm(rk))
            res[k] = 0.0 if rn <= 1e-12 else float(np.clip(np.dot(vu, rk / rn), -1.0, 1.0))
        return res

    in_sample_corrs = _signed_corrs(c_in, R)
    oof_corrs = _signed_corrs(c_oof, R)

    # Exact out-of-fold predictive R² per axis
    oof_r2: Dict[str, float] = {}
    for k, ax in enumerate(axes):
        rk = R[:, k]
        ss_tot = float(np.sum((rk - float(np.mean(rk))) ** 2))
        ss_res = float(np.sum((rk - R_hat_oof[:, k]) ** 2))
        oof_r2[ax] = 0.0 if ss_tot <= 1e-12 else float(1.0 - ss_res / ss_tot)

    # Matched permutation null on out-of-fold score vector (respects groups if supplied!)
    # For p > 1, we test ONE-SIDED positive correlation (ridge OOF predictor aligns positively on true
    # signal, never negatively!), preventing random negative noise swings from inflating false positives.
    rng = np.random.default_rng(seed + 104729)
    obs_stat = float(np.max(oof_corrs)) if (p > 1 and K == 1) else (float(np.max(np.abs(oof_corrs))) if K > 0 else 0.0)
    null_stats = np.zeros(max(1, int(n_null_permutations)), dtype=np.float64)
    if groups is not None:
        g = np.asarray(groups)
        uniq = np.unique(g)
        group_rows = [np.where(g == u)[0] for u in uniq]
        for b in range(len(null_stats)):
            perm_g = rng.permutation(len(uniq))
            perm_idx = np.concatenate([group_rows[i] for i in perm_g])[:n]
            sc = _signed_corrs(c_oof, R[perm_idx])
            null_stats[b] = float(np.max(sc)) if (p > 1 and K == 1) else float(np.max(np.abs(sc)))
    else:
        for b in range(len(null_stats)):
            perm_idx = rng.permutation(n)
            sc = _signed_corrs(c_oof, R[perm_idx])
            null_stats[b] = float(np.max(sc)) if (p > 1 and K == 1) else float(np.max(np.abs(sc)))

    p_val = float((1 + int(np.sum(null_stats >= obs_stat - 1e-12))) / (len(null_stats) + 1))
    q95 = float(max(0.0, np.quantile(null_stats, 0.95)))

    # Empirical-Bayes / null-calibrated shrinkage:
    # Requires positive out-of-fold evidence; unconfirmed noise below null q95 shrinks smoothly to 0!
    shrunk: Dict[str, float] = {}
    for k, ax in enumerate(axes):
        r_k = float(oof_corrs[k])
        r2_k = float(oof_r2[ax])
        if p > 1 and r2_k <= 0.0:
            # Multi-column ridge OOF prediction failed to beat the mean -> null!
            shrunk[ax] = 0.0
        elif abs(r_k) <= q95:
            shrunk[ax] = 0.0
        else:
            # Excess-over-null shrinkage factor (attenuates selection optimism without distorting strong signals)
            excess = (r_k * r_k - q95 * q95) / max(r_k * r_k, 1e-12)
            # For p==1 (no feature search across columns), preserve unbiased OOF loading once past null!
            if p == 1 and p_val <= 0.05:
                shrunk[ax] = r_k
            else:
                shrunk[ax] = float(math.copysign(abs(r_k) * math.sqrt(max(0.0, excess)), r_k))

    max_oof_r2 = max(oof_r2.values()) if oof_r2 else 0.0
    max_in_abs = float(np.max(np.abs(in_sample_corrs))) if K > 0 else 0.0
    obs_max_abs = float(np.max(np.abs(oof_corrs))) if K > 0 else 0.0
    if p_val <= 0.05 and (max_oof_r2 > 0.03 or (p == 1 and obs_max_abs > q95)):
        action = "accept_for_acquisition"
    elif p_val <= 0.25 or (p <= 4 and max_in_abs > 0.25):
        action = "cheap_exploratory_probe"
    else:
        action = "reject_with_reconsider_option"

    return EmpiricalProjectionReport(
        shrunk_loadings=shrunk,
        cross_fitted_loadings={ax: float(oof_corrs[k]) for k, ax in enumerate(axes)},
        in_sample_exploratory_loadings={ax: float(in_sample_corrs[k]) for k, ax in enumerate(axes)},
        oof_r2_per_axis=oof_r2,
        null_p_value=p_val,
        null_q95_abs_corr=q95,
        n_rows=n,
        n_features=p,
        n_splits=len(folds),
        evidence_level="estimated_cross_fitted",
        recommended_action=action,
        frozen_mean=mu_full,
        frozen_scale=sd_full,
        frozen_weights=w_full,
    )


def estimate_empirical_projection(
    candidate_signal: np.ndarray,
    residual_axis_matrix: np.ndarray,
    axes: Sequence[str] = LATENT_FAILURE_AXES,
    *,
    groups: Optional[np.ndarray] = None,
    n_splits: int = 5,
    n_null_permutations: int = 64,
    seed: int = 0,
) -> Dict[str, float]:
    """Return cross-fitted, null-calibrated signed oblique loadings `v_m` (safe against `p >= n` null overfit).

    For full diagnostics (`oof_r2_per_axis`, `null_p_value`, `recommended_action`, and frozen
    transform for external data), call `estimate_empirical_projection_detailed`.
    """
    rep = estimate_empirical_projection_detailed(
        candidate_signal,
        residual_axis_matrix,
        axes=axes,
        groups=groups,
        n_splits=n_splits,
        n_null_permutations=n_null_permutations,
        seed=seed,
    )
    return dict(rep.shrunk_loadings)


@dataclass
class PriorUncertaintyTradeoffReport:
    """Exact geometric tradeoff diagnosis (`reasoning_helper/TRADEOFFS.md` + HorizonExplorationTheory Thms 4–5)."""

    common_improvement_margin_gamma: float
    has_simultaneous_improvement: bool
    is_genuine_pareto_tradeoff: bool
    simultaneous_direction: Optional[List[float]]
    prior_directional_derivative: float
    uncertainty_directional_derivative: float
    pareto_tradeoff_slope: Optional[float]
    advice: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "common_improvement_margin_gamma": round(float(self.common_improvement_margin_gamma), 6),
            "has_simultaneous_improvement": bool(self.has_simultaneous_improvement),
            "is_genuine_pareto_tradeoff": bool(self.is_genuine_pareto_tradeoff),
            "simultaneous_direction": None if self.simultaneous_direction is None else [round(float(x), 6) for x in self.simultaneous_direction],
            "prior_directional_derivative": round(float(self.prior_directional_derivative), 6),
            "uncertainty_directional_derivative": round(float(self.uncertainty_directional_derivative), 6),
            "pareto_tradeoff_slope": None if self.pareto_tradeoff_slope is None else round(float(self.pareto_tradeoff_slope), 6),
            "advice": self.advice,
        }


@dataclass
class HorizonOpportunityScore:
    """Weitzman Pandora's Box + Warp-Homotopy score for an uncertain / over-the-horizon opportunity."""

    name: str
    hit_probability: float
    upside_importance: float
    probe_cost: float
    standalone_expected_net_value: float
    weitzman_reservation_index: float
    horizon_barrier_bits: float
    warp_lambda_to_flatten: Optional[float]
    selection_regime: str                   # "sequential_weitzman_index" | "single_shot_expected_value"
    requires_unwarped_independent_gate: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "hit_probability": round(float(self.hit_probability), 5),
            "upside_importance": round(float(self.upside_importance), 5),
            "probe_cost": round(float(self.probe_cost), 5),
            "standalone_expected_net_value": round(float(self.standalone_expected_net_value), 5),
            "weitzman_reservation_index": round(float(self.weitzman_reservation_index), 5),
            "horizon_barrier_bits": round(float(self.horizon_barrier_bits), 5),
            "warp_lambda_to_flatten": None if self.warp_lambda_to_flatten is None else round(float(self.warp_lambda_to_flatten), 5),
            "selection_regime": self.selection_regime,
            "requires_unwarped_independent_gate": bool(self.requires_unwarped_independent_gate),
        }


def diagnose_prior_uncertainty_tradeoff(
    grad_prior: Sequence[float],
    grad_uncertainty: Sequence[float],
    *,
    tol: float = 1e-9,
) -> PriorUncertaintyTradeoffReport:
    """Test whether prior exploitation vs. uncertainty exploration is a genuine Pareto tradeoff or has a joint win.

    Computes the exact common-improvement margin `γ = min_{p ∈ [0, 1]} ||p g_1 + (1 - p) g_2||_2`
    (from `reasoning_helper/TRADEOFFS.md` Lemma 1 and `HorizonExplorationTheory.lean` Thms 4–5):
      - `γ > 0`: NOT on the Pareto frontier -> returns exact steepest unit vector `v* = q / ||q||`
        improving BOTH prior-aligned value AND uncertainty exploration by at least `γ`.
      - `γ == 0` (nonzero antiparallel gradients): genuine irreducible Pareto tradeoff where every
        move gaining uncertainty strictly sacrifices prior value at slope `||g_1|| / ||g_2||`.
    """
    g1 = np.asarray(grad_prior, dtype=np.float64)
    g2 = np.asarray(grad_uncertainty, dtype=np.float64)
    if g1.shape != g2.shape or g1.ndim != 1 or g1.size == 0:
        raise ValueError("grad_prior and grad_uncertainty must be non-empty 1D vectors of equal length")

    n1 = float(np.linalg.norm(g1))
    n2 = float(np.linalg.norm(g2))
    if n1 <= tol or n2 <= tol:
        return PriorUncertaintyTradeoffReport(
            common_improvement_margin_gamma=0.0,
            has_simultaneous_improvement=False,
            is_genuine_pareto_tradeoff=False,
            simultaneous_direction=None,
            prior_directional_derivative=0.0,
            uncertainty_directional_derivative=0.0,
            pareto_tradeoff_slope=None,
            advice="At least one gradient is zero; first-order tradeoff test is degenerate.",
        )

    # Exact minimum-norm point q on segment [g1, g2]: q(p) = g2 + p * (g1 - g2), p ∈ [0, 1]
    diff = g1 - g2
    denom = float(np.dot(diff, diff))
    if denom <= tol * tol:
        p_star = 0.5
    else:
        p_star = float(np.clip(-float(np.dot(g2, diff)) / denom, 0.0, 1.0))
    q = g2 + p_star * diff
    gamma = float(np.linalg.norm(q))

    if gamma > tol:
        v_star = q / gamma
        d1 = float(np.dot(g1, v_star))
        d2 = float(np.dot(g2, v_star))
        return PriorUncertaintyTradeoffReport(
            common_improvement_margin_gamma=gamma,
            has_simultaneous_improvement=True,
            is_genuine_pareto_tradeoff=False,
            simultaneous_direction=[float(x) for x in v_star],
            prior_directional_derivative=d1,
            uncertainty_directional_derivative=d2,
            pareto_tradeoff_slope=None,
            advice=(
                f"Off-Pareto (γ={gamma:.4f} > 0): NO genuine tradeoff yet. Move along `simultaneous_direction` "
                f"to increase BOTH prior-aligned value (+{d1:.4f}) AND uncertainty exploration (+{d2:.4f})."
            ),
        )

    slope = n1 / max(n2, tol)
    return PriorUncertaintyTradeoffReport(
        common_improvement_margin_gamma=0.0,
        has_simultaneous_improvement=False,
        is_genuine_pareto_tradeoff=True,
        simultaneous_direction=None,
        prior_directional_derivative=0.0,
        uncertainty_directional_derivative=0.0,
        pareto_tradeoff_slope=slope,
        advice=(
            f"On Pareto frontier (γ=0, antiparallel gradients, slope={slope:.3f}): genuine irreducible tradeoff "
            f"between prior knowledge and uncertainty exploration. Use Weitzman reservation-price ordering for "
            f"sequential reversible probes or standalone EV for single-shot budgets."
        ),
    )


def rank_horizon_opportunities(
    specs: Sequence[DataTypeSpec],
    *,
    budget_usd: float,
    baseline_value: float = 0.0,
    sequential_reversible: bool = True,
) -> List[HorizonOpportunityScore]:
    """Rank uncertain / over-the-horizon discoveries via exact Weitzman Pandora's Box vs. single-shot EV.

    Formal grounding (`HorizonExplorationTheory.lean` Thms 6–9):
      - **Sequential reversible probes** (budget allows backup after a miss): rank positive-EV
        opportunities by exact Weitzman reservation index `z_i = (V_i - B) - c_i / p_i`.
        Cheap, less-likely, higher-importance probes naturally go FIRST even when their standalone
        EV is lower than a safe incremental option (saving `p_2 * c_1` in expected cost on hit!).
      - **Single-shot budget** (`sequential_reversible=False` or budget too small for >1 probe):
        rank by standalone expected net value `p_i * (V_i - B) - c_i`.
      - Every over-the-horizon jump with `horizon_barrier_bits > 0` reports the exact warp
        complexity discount `λ*` needed to flatten the barrier during exploration, while requiring
        an unwarped independent validation gate before acceptance (Theorem 3).
    """
    eligible: List[Tuple[DataTypeSpec, float, float, float]] = []
    for sp in specs:
        if sp.hit_probability is None or sp.upside_importance is None:
            continue
        p = float(np.clip(sp.hit_probability, 1e-12, 1.0))
        v_net = max(0.0, float(sp.upside_importance) - float(baseline_value))
        c = float(sp.probe_cost_usd) if sp.probe_cost_usd is not None else sp.cost_for_units(1)
        if c <= float(budget_usd) + 1e-9:
            eligible.append((sp, p, v_net, c))

    # Determine whether budget physically permits sequential backup (at least 2 cheapest probes fit)
    costs_sorted = sorted(c for _, _, _, c in eligible)
    can_back_up = sequential_reversible and (len(costs_sorted) >= 2) and (costs_sorted[0] + costs_sorted[1] <= float(budget_usd) + 1e-9)
    regime = "sequential_weitzman_index" if can_back_up else "single_shot_expected_value"

    out: List[HorizonOpportunityScore] = []
    for sp, p, v_net, c in eligible:
        ev = p * v_net - c
        z_idx = v_net - (c / p)
        h_bits = max(0.0, float(sp.horizon_barrier_bits))
        # Warp discount λ* ∈ (0, 1] flattening barrier H when expected residual credit is v_net
        warp_lam = None if h_bits <= 1e-12 else float(np.clip(v_net / (v_net + h_bits), 0.05, 1.0))
        out.append(
            HorizonOpportunityScore(
                name=sp.name,
                hit_probability=p,
                upside_importance=float(sp.upside_importance),
                probe_cost=c,
                standalone_expected_net_value=ev,
                weitzman_reservation_index=z_idx,
                horizon_barrier_bits=h_bits,
                warp_lambda_to_flatten=warp_lam,
                selection_regime=regime,
                requires_unwarped_independent_gate=True,
            )
        )

    if regime == "sequential_weitzman_index":
        # Positive-EV opportunities ranked by Weitzman reservation index z_i = V_net - c / p
        out.sort(key=lambda x: (x.standalone_expected_net_value > 0.0, x.weitzman_reservation_index, x.standalone_expected_net_value), reverse=True)
    else:
        out.sort(key=lambda x: (x.standalone_expected_net_value, x.weitzman_reservation_index), reverse=True)
    return out


@dataclass
class DataTypeUtilityScore:
    """Marginal utility ranking entry for one candidate data source (dataset or wet-lab)."""

    name: str
    modality: str
    acquisition_kind: str
    orthogonality_group: str
    diagnostic_relevance: float
    oblique_projection_energy: float       # Exact v_m^T Σ v_m onto unresolved needed dimensions
    marginal_eig_first_unit: float         # Exact objective gain of 1 unit (bits or target variance drop)
    marginal_utility_per_10k_usd: float
    dominant_drivers: List[str] = field(default_factory=list)
    angle_break_efficiency: float = 1.0    # Exact (v_m^T Σ_cur v_m) / (v_m^T Σ_prior v_m) ∈ [0, 1]
    evidence_level: str = "assumed"
    best_complementary_partner: Optional[str] = None
    complementary_synergy_gain: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "modality": self.modality,
            "acquisition_kind": self.acquisition_kind,
            "evidence_level": self.evidence_level,
            "orthogonality_group": self.orthogonality_group,
            "diagnostic_relevance": round(float(self.diagnostic_relevance), 4),
            "oblique_projection_energy": round(float(self.oblique_projection_energy), 5),
            "angle_break_efficiency": round(float(self.angle_break_efficiency), 4),
            "marginal_eig_first_unit": round(float(self.marginal_eig_first_unit), 5),
            "marginal_utility_per_10k_usd": round(float(self.marginal_utility_per_10k_usd), 5),
            "dominant_drivers": list(self.dominant_drivers),
            "best_complementary_partner": self.best_complementary_partner,
            "complementary_synergy_gain": round(float(self.complementary_synergy_gain), 5),
        }


@dataclass
class ExperimentalAllocation:
    """Allocated units, cost, and expected objective gain for one data source inside a plan."""

    name: str
    modality: str
    acquisition_kind: str
    units: int
    unit_label: str
    wave: int                              # 0 = Existing dataset (planned forecast unless verified); 1 = Wet-lab
    total_cost_usd: float
    expected_eig_bits: float               # Objective gain (exact real Gaussian bits, or target risk drop)
    marginal_eig_at_stop: float
    evidence_level: str = "assumed"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "modality": self.modality,
            "acquisition_kind": self.acquisition_kind,
            "evidence_level": self.evidence_level,
            "units": int(self.units),
            "unit_label": self.unit_label,
            "wave": int(self.wave),
            "total_cost_usd": round(float(self.total_cost_usd), 2),
            "expected_eig_bits": round(float(self.expected_eig_bits), 5),
            "marginal_eig_at_stop": round(float(self.marginal_eig_at_stop), 5),
        }


@dataclass
class ExperimentalPlan:
    """Complete experimental plan with fair strategy comparison and epistemic provenance."""

    mode: str
    budget_usd: Optional[float]
    total_cost_usd: float
    total_expected_eig_bits: float
    n_distinct_modalities: int
    estimated_wall_days: float
    allocations: List[ExperimentalAllocation] = field(default_factory=list)
    wave0_loaded_cost_usd: float = 0.0
    wave0_loaded_eig_bits: float = 0.0
    residual_axis_uncertainty_before: Dict[str, float] = field(default_factory=dict)
    residual_axis_uncertainty_after_wave0: Dict[str, float] = field(default_factory=dict)
    residual_axis_uncertainty_final: Dict[str, float] = field(default_factory=dict)
    target_directions_before_plan: List[SpectralTargetDirection] = field(default_factory=list)
    target_directions_after_wave0: List[SpectralTargetDirection] = field(default_factory=list)
    target_directions_final: List[SpectralTargetDirection] = field(default_factory=list)
    avoid_collinear_warnings: List[str] = field(default_factory=list)
    popper_wedge_baseline_eig_bits: float = 0.0
    wide_over_wedge_eig_gain: float = 0.0
    wide_over_wedge_ratio: float = 1.0
    objective_mode: str = "global_d_opt"
    selected_strategy: str = "exact_finite"
    used_exact_solver: bool = False
    target_variance_before: Optional[float] = None
    target_variance_after: Optional[float] = None
    strategy_scores: Dict[str, float] = field(default_factory=dict)
    evidence_breakdown: Dict[str, int] = field(default_factory=dict)
    rejected_for_reconsideration: List[str] = field(default_factory=list)
    rationale: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hasa_version": HASA_VERSION,
            "mode": self.mode,
            "objective_mode": self.objective_mode,
            "selected_strategy": self.selected_strategy,
            "used_exact_solver": bool(self.used_exact_solver),
            "budget_usd": None if self.budget_usd is None else round(float(self.budget_usd), 2),
            "total_cost_usd": round(float(self.total_cost_usd), 2),
            "total_expected_eig_bits": round(float(self.total_expected_eig_bits), 5),
            "target_variance_before": None if self.target_variance_before is None else round(float(self.target_variance_before), 5),
            "target_variance_after": None if self.target_variance_after is None else round(float(self.target_variance_after), 5),
            "n_distinct_modalities": int(self.n_distinct_modalities),
            "estimated_wall_days": round(float(self.estimated_wall_days), 1),
            "wave0_planned_existing_cost_usd": round(float(self.wave0_loaded_cost_usd), 2),
            "wave0_planned_existing_eig_bits": round(float(self.wave0_loaded_eig_bits), 5),
            "evidence_breakdown": dict(self.evidence_breakdown),
            "strategy_scores": {k: round(float(v), 5) for k, v in self.strategy_scores.items()},
            "rejected_for_reconsideration": list(self.rejected_for_reconsideration),
            "residual_axis_uncertainty_before": {k: round(float(v), 4) for k, v in self.residual_axis_uncertainty_before.items()},
            "residual_axis_uncertainty_after_wave0": {k: round(float(v), 4) for k, v in self.residual_axis_uncertainty_after_wave0.items()},
            "residual_axis_uncertainty_final": {k: round(float(v), 4) for k, v in self.residual_axis_uncertainty_final.items()},
            "target_directions_before_plan": [d.to_dict() for d in self.target_directions_before_plan],
            "target_directions_after_wave0": [d.to_dict() for d in self.target_directions_after_wave0],
            "target_directions_final": [d.to_dict() for d in self.target_directions_final],
            "avoid_collinear_warnings": list(self.avoid_collinear_warnings),
            "allocations": [a.to_dict() for a in self.allocations],
            "narrow_single_source_baseline_score": round(float(self.popper_wedge_baseline_eig_bits), 5),
            "selected_over_narrow_gain": round(float(self.wide_over_wedge_eig_gain), 5),
            "selected_over_narrow_ratio": round(float(self.wide_over_wedge_ratio), 5),
            "rationale": self.rationale,
        }


class ExperimentalDirectionHead:
    """Goal-Oriented, Exact-Finite + Oblique-Projection Experimental Direction Head for ASA / H-ASA."""

    def __init__(
        self,
        data_types: Sequence[DataTypeSpec],
        *,
        current_data_sources: Sequence[DataTypeSpec] = (),
        target_operator: Optional[np.ndarray] = None,
        objective_mode: Optional[str] = None,
        same_group_redundancy_decay: float = 0.65,   # Retained for API backward compat
        min_marginal_eig_bits: float = 0.004,
        exact_search_node_limit: int = 20_000,
        assumed_prior_resistance: float = 0.0,       # Opt-in GIGO resistance in [0, 0.99] discounting unverified `assumed` sources
    ) -> None:
        self.data_types: List[DataTypeSpec] = list(data_types)
        self.current_data_sources: List[DataTypeSpec] = list(current_data_sources)
        self.target_operator: Optional[np.ndarray] = self._normalize_target_operator(target_operator)
        if objective_mode is None:
            self.objective_mode = "goal_d_opt" if self.target_operator is not None else "global_d_opt"
        else:
            if objective_mode not in ("global_d_opt", "goal_d_opt", "goal_variance_reduction"):
                raise ValueError(f"Unsupported objective_mode: {objective_mode}")
            self.objective_mode = objective_mode
        self.same_group_redundancy_decay = float(same_group_redundancy_decay)
        self.min_marginal_eig_bits = float(min_marginal_eig_bits)
        self.exact_search_node_limit = int(exact_search_node_limit)
        self.assumed_prior_resistance = float(np.clip(assumed_prior_resistance, 0.0, 0.99))
        self._source_trust_multipliers: Dict[str, float] = {}

    def update_source_trust(self, source_name: str, predicted_gain: float, realized_gain: float) -> float:
        """Empirical GIGO trust calibration: shrink trust when realized gain falls short of predicted forecast."""
        cur = float(self._source_trust_multipliers.get(source_name, 1.0))
        if predicted_gain <= 1e-12:
            return cur
        ratio = float(np.clip(realized_gain / predicted_gain, 0.05, 1.25))
        new_trust = float(np.clip(0.5 * cur + 0.5 * ratio, 0.05, 1.0))
        self._source_trust_multipliers[source_name] = new_trust
        return new_trust

    @staticmethod
    def _normalize_target_operator(T: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if T is None:
            return None
        arr = np.asarray(T, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != len(LATENT_FAILURE_AXES):
            raise ValueError(f"target_operator must have {len(LATENT_FAILURE_AXES)} columns, got shape {arr.shape}")
        return arr

    def _resolve_objective(
        self,
        target_operator: Optional[np.ndarray],
        objective_mode: Optional[str],
    ) -> Tuple[Optional[np.ndarray], str]:
        T = self.target_operator if target_operator is None else self._normalize_target_operator(target_operator)
        if objective_mode is not None:
            mode = objective_mode
        elif target_operator is not None:
            mode = "goal_d_opt"
        else:
            mode = self.objective_mode
        if mode in ("goal_d_opt", "goal_variance_reduction") and T is None:
            raise ValueError(f"objective_mode='{mode}' requires target_operator")
        return T, mode

    def _init_covariance(
        self,
        diag: ModelDiagnosticsForExperiment,
        current_data_sources: Optional[Sequence[DataTypeSpec]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Build posterior covariance `Σ_cur` conditioned on any already-observed oblique datasets."""
        sig_map = diag.signal_vector()
        w = np.array([float(sig_map.get(ax, 0.0)) for ax in LATENT_FAILURE_AXES], dtype=np.float64)
        Sigma = np.diag(w.copy())
        sources = self.current_data_sources if current_data_sources is None else list(current_data_sources)
        for src in sources:
            n_obs = int(
                src.available_existing_units
                if src.available_existing_units is not None
                else max(0, round(float(src.current_coverage)))
            )
            if n_obs <= 0:
                continue
            v = self._weighted_v(src, w)
            p_base = float(src.snr_per_unit) / max(float(src.half_saturation), 1e-6)
            Sigma = self._sherman_morrison_update(Sigma, v, n_obs, p_base)
        return Sigma, w

    def _effective_unit_precision(self, spec: DataTypeSpec) -> float:
        """Per-unit precision `p_m`, discounted by `assumed_prior_resistance` and empirical trust multiplier."""
        denom = max(float(spec.half_saturation) + float(spec.current_coverage), 1e-6)
        base = float(spec.snr_per_unit) / denom
        trust = float(self._source_trust_multipliers.get(spec.name, 1.0))
        if spec.evidence_level == "assumed" and self.assumed_prior_resistance > 0.0:
            trust *= (1.0 - self.assumed_prior_resistance)
        elif spec.evidence_level == "estimated_cross_fitted" and self.assumed_prior_resistance > 0.0:
            trust *= (1.0 - 0.5 * self.assumed_prior_resistance)
        return base * trust

    def _weighted_v(self, spec: DataTypeSpec, w: np.ndarray) -> np.ndarray:
        """Oblique projection vector masked strictly to active needed axes (`w_k > 0`)."""
        v = spec.projection_vector(LATENT_FAILURE_AXES)
        return np.where(w > 1e-12, v, 0.0)

    def _matrix_eig_gain(self, Sigma: np.ndarray, v: np.ndarray, delta_units: int, unit_prec: float) -> float:
        """Exact real-Gaussian global D-optimal EIG in bits: `0.5 * log2(1 + Δn * p_m * v^T Σ v)`."""
        if delta_units <= 0 or unit_prec <= 0.0:
            return 0.0
        quad = float(v @ Sigma @ v)
        if quad <= 1e-12:
            return 0.0
        return float(0.5 * math.log2(1.0 + float(delta_units) * unit_prec * quad))

    def _objective_step_gain(
        self,
        Sigma: np.ndarray,
        v: np.ndarray,
        delta_units: int,
        unit_prec: float,
        T: Optional[np.ndarray],
        mode: str,
    ) -> Tuple[float, np.ndarray]:
        """Compute exact objective gain (`global_d_opt`, `goal_d_opt`, or `goal_variance_reduction`) and updated `Σ'`."""
        if delta_units <= 0 or unit_prec <= 0.0:
            return 0.0, Sigma
        quad = float(v @ Sigma @ v)
        if quad <= 1e-12:
            return 0.0, Sigma
        Sigma_new = self._sherman_morrison_update(Sigma, v, delta_units, unit_prec)
        if mode == "global_d_opt" or T is None:
            return float(0.5 * math.log2(1.0 + float(delta_units) * unit_prec * quad)), Sigma_new
        if mode == "goal_variance_reduction":
            # Exact closed-form rank-1 trace drop: tr(T Σ T^T) - tr(T Σ' T^T)
            alpha = float(delta_units) * unit_prec
            TSv = T @ (Sigma @ v)
            gain = float((alpha * float(np.dot(TSv, TSv))) / (1.0 + alpha * quad))
            return max(0.0, gain), Sigma_new
        # goal_d_opt: exact 0.5 * log2(det(T Σ T^T) / det(T Σ' T^T))
        S_before = T @ Sigma @ T.T
        S_after = T @ Sigma_new @ T.T
        sign_b, logdet_b = np.linalg.slogdet(0.5 * (S_before + S_before.T) + 1e-15 * np.eye(S_before.shape[0]))
        sign_a, logdet_a = np.linalg.slogdet(0.5 * (S_after + S_after.T) + 1e-15 * np.eye(S_after.shape[0]))
        if sign_b <= 0 or sign_a <= 0:
            return 0.0, Sigma_new
        gain = float(0.5 * (logdet_b - logdet_a) / math.log(2.0))
        return max(0.0, gain), Sigma_new

    def _evaluate_allocation_objective(
        self,
        Sigma_start: np.ndarray,
        specs: Sequence[DataTypeSpec],
        counts: Sequence[int],
        v_list: Sequence[np.ndarray],
        p_list: Sequence[float],
        T: Optional[np.ndarray],
        mode: str,
    ) -> Tuple[float, np.ndarray]:
        """Exact joint objective value for an entire discrete allocation vector `counts`."""
        cur_S = Sigma_start
        tot_gain = 0.0
        for n_i, v_i, p_i in zip(counts, v_list, p_list):
            if n_i > 0:
                g, cur_S = self._objective_step_gain(cur_S, v_i, int(n_i), p_i, T, mode)
                tot_gain += g
        return float(tot_gain), cur_S

    @staticmethod
    def _sherman_morrison_update(Sigma: np.ndarray, v: np.ndarray, delta_units: int, unit_prec: float) -> np.ndarray:
        """Exact rank-1 posterior covariance update after acquiring `delta_units` along oblique vector `v`."""
        if delta_units <= 0 or unit_prec <= 0.0:
            return Sigma
        alpha = float(delta_units) * float(unit_prec)
        Sv = Sigma @ v
        denom = 1.0 + alpha * float(v @ Sv)
        if denom <= 1e-12:
            return Sigma
        Sigma_new = Sigma - (alpha / denom) * np.outer(Sv, Sv)
        return 0.5 * (Sigma_new + Sigma_new.T)

    @staticmethod
    def _axis_uncertainties(Sigma: np.ndarray) -> Dict[str, float]:
        d = np.maximum(np.diag(Sigma), 0.0)
        return {ax: float(d[i]) for i, ax in enumerate(LATENT_FAILURE_AXES)}

    def diagnose_oblique_targets(
        self,
        Sigma: np.ndarray,
        *,
        top_k: int = 3,
    ) -> List[SpectralTargetDirection]:
        """Eigendecompose `Σ` into lossless target vectors (no truncation/rounding) + human advice."""
        evals, evecs = np.linalg.eigh(0.5 * (Sigma + Sigma.T))
        order = np.argsort(evals)[::-1]
        evals = np.maximum(evals[order], 0.0)
        evecs = evecs[:, order]
        tot_var = float(np.sum(evals))
        if tot_var <= 1e-12:
            return []

        out: List[SpectralTargetDirection] = []
        for idx in range(min(int(top_k), len(evals))):
            lam = float(evals[idx])
            if lam <= 1e-9:
                break
            q = evecs[:, idx].copy()
            dom_i = int(np.argmax(np.abs(q)))
            if q[dom_i] < 0.0:
                q = -q
            # Preserve FULL eigenvector across all axes (no thresholding/truncation loss!)
            vec_dict = {LATENT_FAILURE_AXES[i]: float(q[i]) for i in range(len(LATENT_FAILURE_AXES))}
            pos_axes = [LATENT_FAILURE_AXES[i] for i in range(len(q)) if float(q[i]) >= 0.25]
            neg_axes = [LATENT_FAILURE_AXES[i] for i in range(len(q)) if float(q[i]) <= -0.25]
            share = lam / tot_var

            if pos_axes and neg_axes:
                kind = "contrast_confound"
                is_oblique = True
                pos_str = " + ".join(pos_axes[:2])
                neg_str = " + ".join(neg_axes[:2])
                advice = (
                    f"Oblique contrast confound (λ={lam:.3f}, {100.0 * share:.1f}% of remaining uncertainty): "
                    f"current data pins down ({pos_str}) + ({neg_str}) together, leaving the difference "
                    f"({pos_str}) − ({neg_str}) unidentifiable. Do NOT repeat collinear combined assays; "
                    f"break the angle (sin²(ψ−φ)) with a paired differential contrast, a single-axis anchor "
                    f"on one pole, or a cheap differently-angled proxy."
                )
            elif len(pos_axes) >= 2:
                kind = "coupled_blindspot"
                is_oblique = False
                pos_str = " + ".join(pos_axes[:3])
                advice = (
                    f"Coupled unresolved subspace (λ={lam:.3f}, {100.0 * share:.1f}% of remaining uncertainty) "
                    f"across [{pos_str}]. A multi-axis or oblique proxy loading positively on these axes "
                    f"harvests high objective gain per dollar."
                )
            else:
                kind = "single_axis_blindspot"
                is_oblique = False
                dom_ax = LATENT_FAILURE_AXES[dom_i]
                advice = (
                    f"Dominant single-axis residual on `{dom_ax}` (λ={lam:.3f}, {100.0 * share:.1f}% of remaining "
                    f"uncertainty). Any assay or dataset with substantial loading onto `{dom_ax}` resolves it directly."
                )

            out.append(
                SpectralTargetDirection(
                    rank=idx + 1,
                    eigenvalue=lam,
                    variance_share=share,
                    confound_kind=kind,
                    is_oblique_confound=is_oblique,
                    target_vector=vec_dict,
                    advice=advice,
                )
            )
        return out

    def _detect_collinear_traps(
        self,
        Sigma_cur: np.ndarray,
        w: np.ndarray,
        specs: Sequence[DataTypeSpec],
    ) -> List[str]:
        """Flag assays whose diagonal relevance looks high while true oblique `v^T Σ v` collapsed."""
        Sigma_diag = np.diag(np.maximum(np.diag(Sigma_cur), 0.0))
        Sigma_prior = np.diag(w.copy())
        warnings: List[str] = []
        for spec in specs:
            v = self._weighted_v(spec, w)
            prior_q = float(v @ Sigma_prior @ v)
            if prior_q <= 1e-9:
                continue
            true_q = float(v @ Sigma_cur @ v)
            diag_q = float(v @ Sigma_diag @ v)
            eff = true_q / prior_q
            if (diag_q >= 0.12 and true_q < 0.55 * diag_q) or (prior_q >= 0.25 and eff < 0.25):
                warnings.append(
                    f"Avoid collinear repeat `{spec.name}`: angle-break efficiency={100.0 * eff:.1f}% "
                    f"(true v^T Σ v={true_q:.3f} vs naive diagonal={diag_q:.3f}); already covered by current/loaded oblique data."
                )
        return warnings

    def rank_data_types(
        self,
        diag: ModelDiagnosticsForExperiment,
        *,
        Sigma_override: Optional[np.ndarray] = None,
        acquisition_kind_filter: Optional[str] = None,
        current_data_sources: Optional[Sequence[DataTypeSpec]] = None,
        target_operator: Optional[np.ndarray] = None,
        objective_mode: Optional[str] = None,
        include_complementary_synergy: bool = True,
    ) -> List[DataTypeUtilityScore]:
        """Rank candidate sources by exact objective marginal utility (plus optional 2-step pair synergy)."""
        T, mode = self._resolve_objective(target_operator, objective_mode)
        Sigma0, w = self._init_covariance(diag, current_data_sources=current_data_sources)
        Sigma_prior = np.diag(w.copy())
        Sigma = Sigma0 if Sigma_override is None else Sigma_override
        sig_map = diag.signal_vector()

        filtered = [
            s for s in self.data_types
            if acquisition_kind_filter is None or s.acquisition_kind == acquisition_kind_filter
        ]
        v_map = {s.name: self._weighted_v(s, w) for s in filtered}
        p_map = {s.name: self._effective_unit_precision(s) for s in filtered}
        g1_map = {
            s.name: self._objective_step_gain(Sigma, v_map[s.name], 1, p_map[s.name], T, mode)[0]
            for s in filtered
        }

        out: List[DataTypeUtilityScore] = []
        for spec in filtered:
            v = v_map[spec.name]
            p_m = p_map[spec.name]
            proj_energy = float(v @ Sigma @ v)
            prior_energy = float(v @ Sigma_prior @ v)
            angle_eff = float(np.clip(proj_energy / prior_energy, 0.0, 1.0)) if prior_energy > 1e-12 else 0.0
            gain1 = g1_map[spec.name]

            cap = spec.effective_cap()
            pilot_n = min(5, max(1, cap))
            pilot_cost = spec.cost_for_units(pilot_n)
            pilot_gain, _ = self._objective_step_gain(Sigma, v, pilot_n, p_m, T, mode)
            per_10k = float(10_000.0 * pilot_gain / max(pilot_cost, 1e-6))

            # Optional 2-step complementary synergy check: max_j [gain(i, j) - gain(i) - gain(j)]
            best_partner = None
            best_synergy = 0.0
            if include_complementary_synergy and len(filtered) <= 25:
                _, S_i = self._objective_step_gain(Sigma, v, 1, p_m, T, mode)
                for other in filtered:
                    if other.name == spec.name:
                        continue
                    g_j_given_i, _ = self._objective_step_gain(S_i, v_map[other.name], 1, p_map[other.name], T, mode)
                    synergy = (gain1 + g_j_given_i) - (gain1 + g1_map[other.name])
                    if synergy > best_synergy + 1e-9:
                        best_synergy = float(synergy)
                        best_partner = other.name

            diag_res = np.maximum(np.diag(Sigma), 0.0)
            drivers = []
            for i, ax in enumerate(LATENT_FAILURE_AXES):
                score = abs(float(spec.diagnostic_affinities.get(ax, 0.0))) * float(diag_res[i]) * (1.0 if sig_map[ax] > 0 else 0.0)
                if score > 0.02:
                    drivers.append((score, ax))
            drivers.sort(reverse=True)
            rel = float(sum(abs(float(spec.diagnostic_affinities.get(ax, 0.0))) * float(diag_res[i]) for i, ax in enumerate(LATENT_FAILURE_AXES)))

            out.append(
                DataTypeUtilityScore(
                    name=spec.name,
                    modality=spec.modality,
                    acquisition_kind=spec.acquisition_kind,
                    orthogonality_group=spec.orthogonality_group,
                    diagnostic_relevance=rel,
                    oblique_projection_energy=proj_energy,
                    angle_break_efficiency=angle_eff,
                    marginal_eig_first_unit=gain1,
                    marginal_utility_per_10k_usd=per_10k,
                    dominant_drivers=[ax for _, ax in drivers[:3]],
                    evidence_level=spec.evidence_level,
                    best_complementary_partner=best_partner,
                    complementary_synergy_gain=best_synergy,
                )
            )
        out.sort(key=lambda x: (x.marginal_utility_per_10k_usd, x.marginal_eig_first_unit, x.complementary_synergy_gain), reverse=True)
        return out

    def _run_wave0_load_existing(
        self,
        Sigma: np.ndarray,
        w: np.ndarray,
        *,
        budget_cap: Optional[float] = None,
        target_operator: Optional[np.ndarray] = None,
        objective_mode: Optional[str] = None,
    ) -> Tuple[np.ndarray, List[ExperimentalAllocation], float, float, float]:
        """Forecast-only helper for unconstrained Wave-0 existing dataset planning."""
        T, mode = self._resolve_objective(target_operator, objective_mode)
        existing = [s for s in self.data_types if s.acquisition_kind == "load_existing_dataset"]
        if not existing:
            return Sigma, [], 0.0, 0.0, 0.0

        cur_S = Sigma.copy()
        allocs: List[ExperimentalAllocation] = []
        tot_cost = 0.0
        tot_gain = 0.0
        max_days = 0.0
        remaining_specs = list(existing)

        while remaining_specs:
            best = None
            for spec in remaining_specs:
                n_avail = spec.effective_cap()
                if n_avail <= 0:
                    continue
                cost = spec.cost_for_units(n_avail)
                if budget_cap is not None and (tot_cost + cost) > budget_cap + 1e-9:
                    continue
                v = self._weighted_v(spec, w)
                p_m = self._effective_unit_precision(spec)
                gain, _ = self._objective_step_gain(cur_S, v, n_avail, p_m, T, mode)
                if gain < self.min_marginal_eig_bits:
                    continue
                eff = gain / max(cost, 1e-6)
                if best is None or eff > best[0]:
                    best = (eff, spec, n_avail, cost, gain, v, p_m)
            if best is None:
                break
            _, spec, n_avail, cost, gain, v, p_m = best
            cur_S = self._sherman_morrison_update(cur_S, v, n_avail, p_m)
            mg_after, _ = self._objective_step_gain(cur_S, v, 1, p_m, T, mode)
            allocs.append(
                ExperimentalAllocation(
                    name=spec.name,
                    modality=spec.modality,
                    acquisition_kind="load_existing_dataset",
                    evidence_level=spec.evidence_level,
                    units=n_avail,
                    unit_label=spec.unit_label,
                    wave=0,
                    total_cost_usd=cost,
                    expected_eig_bits=gain,
                    marginal_eig_at_stop=mg_after,
                )
            )
            tot_cost += cost
            tot_gain += gain
            max_days = max(max_days, float(spec.cycle_days))
            remaining_specs.remove(spec)

        return cur_S, allocs, tot_cost, tot_gain, max_days

    def _solve_exact_finite(
        self,
        Sigma_start: np.ndarray,
        specs: Sequence[DataTypeSpec],
        v_list: Sequence[np.ndarray],
        p_list: Sequence[float],
        budget_usd: float,
        T: Optional[np.ndarray],
        mode: str,
    ) -> Optional[Tuple[float, List[int]]]:
        """Exact DFS search over feasible discrete allocations when the menu fits within `exact_search_node_limit`."""
        m = len(specs)
        if m == 0:
            return 0.0, []

        # Quick feasibility bound per source
        caps: List[int] = []
        for s in specs:
            cap = s.effective_cap()
            if s.unit_cost_usd > 0.0:
                max_aff = int((budget_usd - s.setup_cost_usd + 1e-9) // s.unit_cost_usd) if budget_usd + 1e-9 >= s.setup_cost_usd else 0
                cap = min(cap, max(0, max_aff))
            elif budget_usd + 1e-9 < s.setup_cost_usd:
                cap = 0
            caps.append(cap)

        # Conservative estimate of Cartesian product size before launching exact DFS
        est_states = 1
        for c in caps:
            est_states *= (c + 1)
            if est_states > self.exact_search_node_limit * 8:
                return None

        best_score = -1.0
        best_cost = float("inf")
        best_counts = [0] * m
        cur_counts = [0] * m
        nodes = 0
        aborted = False

        def dfs(idx: int, rem_b: float, cur_S: np.ndarray, cur_gain: float, cur_cost: float) -> None:
            nonlocal best_score, best_cost, best_counts, nodes, aborted
            if aborted:
                return
            nodes += 1
            if nodes > self.exact_search_node_limit:
                aborted = True
                return
            if idx == m:
                if cur_gain > best_score + 1e-12 or (abs(cur_gain - best_score) <= 1e-12 and cur_cost < best_cost - 1e-9):
                    best_score = cur_gain
                    best_cost = cur_cost
                    best_counts = list(cur_counts)
                return

            spec = specs[idx]
            cap = caps[idx]
            v = v_list[idx]
            p_m = p_list[idx]

            # Always try 0 units first
            cur_counts[idx] = 0
            dfs(idx + 1, rem_b, cur_S, cur_gain, cur_cost)
            if aborted or cap <= 0:
                return

            # Try 1..cap affordable units (skip if zero-cost source adds zero gain)
            for u in range(1, cap + 1):
                c_u = spec.cost_for_units(u)
                if c_u > rem_b + 1e-9:
                    break
                g_u, next_S = self._objective_step_gain(cur_S, v, u, p_m, T, mode)
                if c_u == 0.0 and u < cap and g_u > 0.0:
                    # For zero-cost sources, higher units strictly dominate unless gain stops growing
                    pass
                cur_counts[idx] = u
                dfs(idx + 1, rem_b - c_u, next_S, cur_gain + g_u, cur_cost + c_u)
                if aborted:
                    return
            cur_counts[idx] = 0

        dfs(0, budget_usd, Sigma_start, 0.0, 0.0)
        if aborted:
            return None
        return float(max(0.0, best_score)), best_counts

    def _greedy_fill_from_seed(
        self,
        Sigma_start: np.ndarray,
        specs: Sequence[DataTypeSpec],
        v_list: Sequence[np.ndarray],
        p_list: Sequence[float],
        budget_usd: float,
        T: Optional[np.ndarray],
        mode: str,
        seed_counts: Optional[List[int]] = None,
        cost_normalized: bool = True,
    ) -> Tuple[float, List[int]]:
        """Greedy budget-constrained allocation (cost-normalized or absolute-gain) from optional seed."""
        m = len(specs)
        counts = [0] * m if seed_counts is None else list(seed_counts)
        spent = sum(specs[i].cost_for_units(counts[i]) for i in range(m))
        if spent > budget_usd + 1e-9:
            return -1.0, [0] * m
        tot_gain, cur_S = self._evaluate_allocation_objective(Sigma_start, specs, counts, v_list, p_list, T, mode)

        # First claim any zero-cost positive-gain sources cleanly!
        for i, spec in enumerate(specs):
            cap = spec.effective_cap()
            if counts[i] < cap and spec.setup_cost_usd <= 1e-12 and spec.unit_cost_usd <= 1e-12:
                add_u = cap - counts[i]
                g_u, next_S = self._objective_step_gain(cur_S, v_list[i], add_u, p_list[i], T, mode)
                if g_u > 1e-12:
                    counts[i] += add_u
                    cur_S = next_S
                    tot_gain += g_u

        while True:
            rem = budget_usd - spent
            best_choice = None
            for i, spec in enumerate(specs):
                cap = spec.effective_cap()
                cur_u = counts[i]
                if cur_u >= cap:
                    continue
                v = v_list[i]
                p_m = p_list[i]
                if cur_u == 0:
                    if spec.unit_cost_usd <= 1e-12:
                        if rem + 1e-9 < spec.setup_cost_usd:
                            continue
                        cand_steps = [cap]
                    else:
                        max_aff = int((rem - spec.setup_cost_usd + 1e-9) // spec.unit_cost_usd) if rem + 1e-9 >= spec.setup_cost_usd else 0
                        if max_aff < 1:
                            continue
                        cand_steps = sorted({min(c, max_aff, cap) for c in (1, 3, 5, 8, cap) if min(c, max_aff, cap) >= 1})
                    for step_u in cand_steps:
                        step_cost = spec.cost_for_units(step_u)
                        if step_cost > rem + 1e-9:
                            continue
                        d_gain, _ = self._objective_step_gain(cur_S, v, step_u, p_m, T, mode)
                        if d_gain <= 1e-12:
                            continue
                        score = (d_gain / max(step_cost, 1e-9)) if cost_normalized else d_gain
                        if best_choice is None or score > best_choice[0] + 1e-12:
                            best_choice = (score, i, step_u, step_cost, d_gain)
                else:
                    step_cost = float(spec.unit_cost_usd)
                    if step_cost > rem + 1e-9:
                        continue
                    step_u = 1
                    d_gain, _ = self._objective_step_gain(cur_S, v, 1, p_m, T, mode)
                    if d_gain <= 1e-12:
                        continue
                    score = (d_gain / max(step_cost, 1e-9)) if cost_normalized else d_gain
                    if best_choice is None or score > best_choice[0] + 1e-12:
                        best_choice = (score, i, step_u, step_cost, d_gain)

            if best_choice is None:
                break
            _, idx, step_u, step_cost, d_gain = best_choice
            cur_S = self._sherman_morrison_update(cur_S, v_list[idx], step_u, p_list[idx])
            counts[idx] += step_u
            spent += step_cost
            tot_gain += d_gain

        return float(tot_gain), counts

    def _compute_fair_narrow_baseline(
        self,
        Sigma_start: np.ndarray,
        specs: Sequence[DataTypeSpec],
        v_list: Sequence[np.ndarray],
        p_list: Sequence[float],
        budget_usd: float,
        T: Optional[np.ndarray],
        mode: str,
    ) -> Tuple[float, List[int]]:
        """Best single-source (narrow) allocation under the EXACT same per-source caps & budget."""
        best_gain = 0.0
        best_counts = [0] * len(specs)
        for i, spec in enumerate(specs):
            cap = spec.effective_cap()
            if cap <= 0:
                continue
            if spec.unit_cost_usd <= 1e-12:
                if budget_usd + 1e-9 < spec.setup_cost_usd:
                    continue
                max_u = cap
            else:
                if budget_usd + 1e-9 < spec.setup_cost_usd + spec.unit_cost_usd:
                    continue
                max_u = min(cap, int((budget_usd - spec.setup_cost_usd + 1e-9) // spec.unit_cost_usd))
            if max_u < 1:
                continue
            g, _ = self._objective_step_gain(Sigma_start, v_list[i], max_u, p_list[i], T, mode)
            if g > best_gain + 1e-12:
                best_gain = float(g)
                best_counts = [0] * len(specs)
                best_counts[i] = max_u
        return best_gain, best_counts

    def _compute_popper_wedge_eig(
        self,
        Sigma_start: np.ndarray,
        w: np.ndarray,
        budget_usd: float,
        wet_specs: Sequence[DataTypeSpec],
        target_operator: Optional[np.ndarray] = None,
        objective_mode: Optional[str] = None,
    ) -> float:
        """Backward-compatible helper: fair single-source baseline under identical caps and budget."""
        T, mode = self._resolve_objective(target_operator, objective_mode)
        v_list = [self._weighted_v(s, w) for s in wet_specs]
        p_list = [self._effective_unit_precision(s) for s in wet_specs]
        best_gain, _ = self._compute_fair_narrow_baseline(Sigma_start, wet_specs, v_list, p_list, budget_usd, T, mode)
        return float(best_gain)

    def plan_unconstrained(
        self,
        diag: ModelDiagnosticsForExperiment,
        *,
        marginal_stop_bits: float = 0.0075,
        load_existing_first: bool = True,
        current_data_sources: Optional[Sequence[DataTypeSpec]] = None,
        target_operator: Optional[np.ndarray] = None,
        objective_mode: Optional[str] = None,
    ) -> ExperimentalPlan:
        """Cycle-optimal multi-wave plan without a dollar budget cap (exact objective, fair narrow audit)."""
        T, mode = self._resolve_objective(target_operator, objective_mode)
        Sigma0, w = self._init_covariance(diag, current_data_sources=current_data_sources)
        unc_before = self._axis_uncertainties(Sigma0)
        targets_before = self.diagnose_oblique_targets(Sigma0)
        tvar_before = None if T is None else float(np.trace(T @ Sigma0 @ T.T))

        if diag.aleatoric_noise_floor_hit or float(np.max(w)) <= 1e-9:
            return ExperimentalPlan(
                mode="unconstrained_wide_parallel",
                objective_mode=mode,
                selected_strategy="stop_noise_floor",
                budget_usd=None,
                total_cost_usd=0.0,
                total_expected_eig_bits=0.0,
                target_variance_before=tvar_before,
                target_variance_after=tvar_before,
                n_distinct_modalities=0,
                estimated_wall_days=0.0,
                residual_axis_uncertainty_before=unc_before,
                residual_axis_uncertainty_after_wave0=unc_before,
                residual_axis_uncertainty_final=unc_before,
                rationale="Aleatoric noise floor reached — recommend STOP ($0 spend).",
            )

        if load_existing_first:
            Sigma_post0, w0_allocs, w0_cost, w0_gain, w0_days = self._run_wave0_load_existing(
                Sigma0, w, target_operator=T, objective_mode=mode
            )
        else:
            Sigma_post0, w0_allocs, w0_cost, w0_gain, w0_days = Sigma0.copy(), [], 0.0, 0.0, 0.0
        unc_after0 = self._axis_uncertainties(Sigma_post0)
        targets_after0 = self.diagnose_oblique_targets(Sigma_post0)

        wet_specs = [s for s in self.data_types if s.acquisition_kind != "load_existing_dataset"]
        collinear_warnings = self._detect_collinear_traps(Sigma_post0, w, wet_specs)
        cur_S = Sigma_post0.copy()
        units_alloc: Dict[str, int] = {s.name: 0 for s in wet_specs}
        gain_contrib: Dict[str, float] = {s.name: 0.0 for s in wet_specs}
        v_map = {s.name: self._weighted_v(s, w) for s in wet_specs}
        p_map = {s.name: self._effective_unit_precision(s) for s in wet_specs}

        while True:
            best = None
            for spec in wet_specs:
                if units_alloc[spec.name] >= spec.effective_cap():
                    continue
                mg, _ = self._objective_step_gain(cur_S, v_map[spec.name], 1, p_map[spec.name], T, mode)
                if mg < marginal_stop_bits:
                    continue
                score = mg / (1.0 + 1e-6 * float(spec.unit_cost_usd))
                if best is None or score > best[0]:
                    best = (score, spec, mg)
            if best is None:
                break
            _, chosen, mg = best
            cur_S = self._sherman_morrison_update(cur_S, v_map[chosen.name], 1, p_map[chosen.name])
            units_alloc[chosen.name] += 1
            gain_contrib[chosen.name] += mg

        wet_allocs: List[ExperimentalAllocation] = []
        wet_cost = 0.0
        wet_gain = 0.0
        max_w1_days = 0.0
        for spec in wet_specs:
            u = units_alloc[spec.name]
            if u <= 0:
                continue
            c_m = spec.cost_for_units(u)
            mg_stop, _ = self._objective_step_gain(cur_S, v_map[spec.name], 1, p_map[spec.name], T, mode)
            wet_allocs.append(
                ExperimentalAllocation(
                    name=spec.name,
                    modality=spec.modality,
                    acquisition_kind="wet_lab_experiment",
                    evidence_level=spec.evidence_level,
                    units=u,
                    unit_label=spec.unit_label,
                    wave=1,
                    total_cost_usd=c_m,
                    expected_eig_bits=gain_contrib[spec.name],
                    marginal_eig_at_stop=mg_stop,
                )
            )
            wet_cost += c_m
            wet_gain += gain_contrib[spec.name]
            max_w1_days = max(max_w1_days, float(spec.cycle_days))

        wet_allocs.sort(key=lambda a: a.expected_eig_bits, reverse=True)
        all_allocs = w0_allocs + wet_allocs
        tot_cost = w0_cost + wet_cost
        tot_gain = w0_gain + wet_gain
        tvar_after = None if T is None else float(np.trace(T @ cur_S @ T.T))

        # Fair single-source baseline under identical caps and wet-lab spend
        narrow_wet = self._compute_popper_wedge_eig(Sigma_post0, w, wet_cost, wet_specs, target_operator=T, objective_mode=mode)
        tot_narrow = w0_gain + narrow_wet
        ratio = float(wet_gain / max(narrow_wet, 1e-12)) if narrow_wet > 1e-12 else 1.0

        selected_names = {a.name for a in all_allocs}
        rejected = [s.name for s in self.data_types if s.name not in selected_names]
        ev_counts = {lvl: sum(1 for a in all_allocs if a.evidence_level == lvl) for lvl in EVIDENCE_LEVELS}

        return ExperimentalPlan(
            mode="unconstrained_wide_parallel",
            objective_mode=mode,
            selected_strategy="unconstrained_parallel_threshold",
            used_exact_solver=False,
            budget_usd=None,
            total_cost_usd=tot_cost,
            total_expected_eig_bits=tot_gain,
            target_variance_before=tvar_before,
            target_variance_after=tvar_after,
            n_distinct_modalities=len(all_allocs),
            estimated_wall_days=w0_days + max_w1_days,
            allocations=all_allocs,
            wave0_loaded_cost_usd=w0_cost,
            wave0_loaded_eig_bits=w0_gain,
            residual_axis_uncertainty_before=unc_before,
            residual_axis_uncertainty_after_wave0=unc_after0,
            residual_axis_uncertainty_final=self._axis_uncertainties(cur_S),
            target_directions_before_plan=targets_before,
            target_directions_after_wave0=targets_after0,
            target_directions_final=self.diagnose_oblique_targets(cur_S),
            avoid_collinear_warnings=collinear_warnings,
            popper_wedge_baseline_eig_bits=tot_narrow,
            wide_over_wedge_eig_gain=tot_gain - tot_narrow,
            wide_over_wedge_ratio=ratio,
            strategy_scores={"parallel_wet_gain": wet_gain, "fair_narrow_wet_gain": narrow_wet},
            evidence_breakdown=ev_counts,
            rejected_for_reconsideration=rejected,
            rationale=(
                f"Forecast ({mode}): Wave 0 plans {len(w0_allocs)} existing datasets (${w0_cost:,.0f}, {w0_days:.1f}d, +{w0_gain:.3f}); "
                f"Wave 1 plans {len(wet_allocs)} wet-lab modalities (${wet_cost:,.0f}, {max_w1_days:.0f}d) adding +{wet_gain:.3f} "
                f"vs +{narrow_wet:.3f} for a fair single-source baseline under identical caps ({ratio:.2f}x)."
            ),
        )

    def plan_with_budget(
        self,
        diag: ModelDiagnosticsForExperiment,
        budget_usd: float,
        *,
        load_existing_first: bool = True,
        current_data_sources: Optional[Sequence[DataTypeSpec]] = None,
        target_operator: Optional[np.ndarray] = None,
        objective_mode: Optional[str] = None,
    ) -> ExperimentalPlan:
        """Exact-finite (when tractable) + fair multi-strategy competition under hard budget `budget_usd`.

        Existing datasets and wet-lab sources compete jointly on the exact same objective and budget
        (so expensive low-value existing datasets never cannibalize better wet-lab options, and
        zero-cost sources are always eligible even when `budget_usd == 0`).
        """
        T, mode = self._resolve_objective(target_operator, objective_mode)
        B = float(budget_usd)
        Sigma0, w = self._init_covariance(diag, current_data_sources=current_data_sources)
        unc_before = self._axis_uncertainties(Sigma0)
        targets_before = self.diagnose_oblique_targets(Sigma0)
        tvar_before = None if T is None else float(np.trace(T @ Sigma0 @ T.T))

        if B < -1e-9 or diag.aleatoric_noise_floor_hit or float(np.max(w)) <= 1e-9:
            return ExperimentalPlan(
                mode="budget_constrained_fair_competition",
                objective_mode=mode,
                selected_strategy="stop",
                budget_usd=max(0.0, B),
                total_cost_usd=0.0,
                total_expected_eig_bits=0.0,
                target_variance_before=tvar_before,
                target_variance_after=tvar_before,
                n_distinct_modalities=0,
                estimated_wall_days=0.0,
                residual_axis_uncertainty_before=unc_before,
                residual_axis_uncertainty_after_wave0=unc_before,
                residual_axis_uncertainty_final=unc_before,
                rationale="Noise floor reached or negative budget — recommend STOP.",
            )
        B = max(0.0, B)

        # Eligible sources: include existing datasets when load_existing_first=True, else wet-lab only
        specs = list(self.data_types) if load_existing_first else [
            s for s in self.data_types if s.acquisition_kind != "load_existing_dataset"
        ]
        v_list = [self._weighted_v(s, w) for s in specs]
        p_list = [self._effective_unit_precision(s) for s in specs]

        # 1. Fair single-source (narrow) baseline under identical caps and budget B
        narrow_score, narrow_counts = self._compute_fair_narrow_baseline(Sigma0, specs, v_list, p_list, B, T, mode)

        # 2. Compete exact finite solver (when tractable) + wide + pair-seeded + cost-agnostic + narrow
        strategy_candidates: Dict[str, Tuple[float, List[int]]] = {
            "narrow_single_source": (narrow_score, narrow_counts),
        }
        exact_res = self._solve_exact_finite(Sigma0, specs, v_list, p_list, B, T, mode)
        used_exact = exact_res is not None
        if exact_res is not None:
            strategy_candidates["exact_finite_optimum"] = exact_res
        else:
            # Large menu: run fair competition among wide cost-normalized, cost-agnostic, and pair-seeded!
            strategy_candidates["wide_cost_normalized"] = self._greedy_fill_from_seed(
                Sigma0, specs, v_list, p_list, B, T, mode, cost_normalized=True
            )
            strategy_candidates["greedy_absolute_gain"] = self._greedy_fill_from_seed(
                Sigma0, specs, v_list, p_list, B, T, mode, cost_normalized=False
            )
            # Complementary-pair seeded greedy: test top affordable pairs for enabling synergies!
            best_pair_res: Tuple[float, List[int]] = (-1.0, [0] * len(specs))
            if len(specs) <= 25:
                for i in range(len(specs)):
                    if specs[i].effective_cap() < 1:
                        continue
                    c_i = specs[i].cost_for_units(1)
                    if c_i > B + 1e-9:
                        continue
                    for j in range(i + 1, len(specs)):
                        if specs[j].effective_cap() < 1:
                            continue
                        if c_i + specs[j].cost_for_units(1) > B + 1e-9:
                            continue
                        seed_c = [0] * len(specs)
                        seed_c[i] = 1
                        seed_c[j] = 1
                        # Only expand pairs with positive joint gain
                        g_pair, _ = self._evaluate_allocation_objective(Sigma0, specs, seed_c, v_list, p_list, T, mode)
                        if g_pair > 1e-12:
                            res_p = self._greedy_fill_from_seed(
                                Sigma0, specs, v_list, p_list, B, T, mode, seed_counts=seed_c, cost_normalized=True
                            )
                            if res_p[0] > best_pair_res[0] + 1e-12:
                                best_pair_res = res_p
            if best_pair_res[0] >= 0.0:
                strategy_candidates["complementary_pair_seeded"] = best_pair_res

        # Pick strictly best feasible strategy (prefer lower cost on exact tie; prefer exact solver on exact tie)
        best_strat = "narrow_single_source"
        best_score = -1.0
        best_cost = float("inf")
        best_counts = [0] * len(specs)
        for sname, (sc, cnts) in strategy_candidates.items():
            cost_s = sum(specs[i].cost_for_units(cnts[i]) for i in range(len(specs)))
            if cost_s > B + 1e-9:
                continue
            if sc > best_score + 1e-12 or (
                abs(sc - best_score) <= 1e-12
                and (cost_s < best_cost - 1e-9 or (abs(cost_s - best_cost) <= 1e-9 and sname == "exact_finite_optimum"))
            ):
                best_strat = sname
                best_score = sc
                best_cost = cost_s
                best_counts = cnts

        # Build sequential Wave 0 (planned existing) -> Wave 1 (wet-lab) allocations & covariance trace
        cur_S = Sigma0.copy()
        w0_allocs: List[ExperimentalAllocation] = []
        w0_cost = 0.0
        w0_gain = 0.0
        w0_days = 0.0
        for i, spec in enumerate(specs):
            u = best_counts[i]
            if u <= 0 or spec.acquisition_kind != "load_existing_dataset":
                continue
            g_u, cur_S = self._objective_step_gain(cur_S, v_list[i], u, p_list[i], T, mode)
            mg_after, _ = self._objective_step_gain(cur_S, v_list[i], 1, p_list[i], T, mode)
            c_u = spec.cost_for_units(u)
            w0_allocs.append(
                ExperimentalAllocation(
                    name=spec.name,
                    modality=spec.modality,
                    acquisition_kind="load_existing_dataset",
                    evidence_level=spec.evidence_level,
                    units=u,
                    unit_label=spec.unit_label,
                    wave=0,
                    total_cost_usd=c_u,
                    expected_eig_bits=g_u,
                    marginal_eig_at_stop=mg_after,
                )
            )
            w0_cost += c_u
            w0_gain += g_u
            w0_days = max(w0_days, float(spec.cycle_days))

        Sigma_post0 = cur_S.copy()
        unc_after0 = self._axis_uncertainties(Sigma_post0)
        targets_after0 = self.diagnose_oblique_targets(Sigma_post0)
        wet_specs_all = [s for s in specs if s.acquisition_kind != "load_existing_dataset"]
        collinear_warnings = self._detect_collinear_traps(Sigma_post0, w, wet_specs_all)

        w1_allocs: List[ExperimentalAllocation] = []
        w1_cost = 0.0
        w1_gain = 0.0
        w1_days = 0.0
        for i, spec in enumerate(specs):
            u = best_counts[i]
            if u <= 0 or spec.acquisition_kind == "load_existing_dataset":
                continue
            g_u, cur_S = self._objective_step_gain(cur_S, v_list[i], u, p_list[i], T, mode)
            mg_after, _ = self._objective_step_gain(cur_S, v_list[i], 1, p_list[i], T, mode)
            c_u = spec.cost_for_units(u)
            w1_allocs.append(
                ExperimentalAllocation(
                    name=spec.name,
                    modality=spec.modality,
                    acquisition_kind="wet_lab_experiment",
                    evidence_level=spec.evidence_level,
                    units=u,
                    unit_label=spec.unit_label,
                    wave=1,
                    total_cost_usd=c_u,
                    expected_eig_bits=g_u,
                    marginal_eig_at_stop=mg_after,
                )
            )
            w1_cost += c_u
            w1_gain += g_u
            w1_days = max(w1_days, float(spec.cycle_days))

        w0_allocs.sort(key=lambda a: a.expected_eig_bits, reverse=True)
        w1_allocs.sort(key=lambda a: a.expected_eig_bits, reverse=True)
        all_allocs = w0_allocs + w1_allocs
        tot_cost = w0_cost + w1_cost
        tot_gain = w0_gain + w1_gain
        tvar_after = None if T is None else float(np.trace(T @ cur_S @ T.T))

        ratio = float(tot_gain / max(narrow_score, 1e-12)) if narrow_score > 1e-12 else 1.0
        selected_names = {a.name for a in all_allocs}
        rejected = [s.name for s in self.data_types if s.name not in selected_names]
        ev_counts = {lvl: sum(1 for a in all_allocs if a.evidence_level == lvl) for lvl in EVIDENCE_LEVELS}

        return ExperimentalPlan(
            mode="budget_constrained_fair_competition",
            objective_mode=mode,
            selected_strategy=best_strat,
            used_exact_solver=used_exact,
            budget_usd=B,
            total_cost_usd=tot_cost,
            total_expected_eig_bits=tot_gain,
            target_variance_before=tvar_before,
            target_variance_after=tvar_after,
            n_distinct_modalities=len(all_allocs),
            estimated_wall_days=w0_days + w1_days,
            allocations=all_allocs,
            wave0_loaded_cost_usd=w0_cost,
            wave0_loaded_eig_bits=w0_gain,
            residual_axis_uncertainty_before=unc_before,
            residual_axis_uncertainty_after_wave0=unc_after0,
            residual_axis_uncertainty_final=self._axis_uncertainties(cur_S),
            target_directions_before_plan=targets_before,
            target_directions_after_wave0=targets_after0,
            target_directions_final=self.diagnose_oblique_targets(cur_S),
            avoid_collinear_warnings=collinear_warnings,
            popper_wedge_baseline_eig_bits=narrow_score,
            wide_over_wedge_eig_gain=tot_gain - narrow_score,
            wide_over_wedge_ratio=ratio,
            strategy_scores={k: v[0] for k, v in strategy_candidates.items()},
            evidence_breakdown=ev_counts,
            rejected_for_reconsideration=rejected,
            rationale=(
                f"Budget ${B:,.0f} ({mode}, winner={best_strat}): selected {len(all_allocs)} sources "
                f"(${tot_cost:,.0f}, +{tot_gain:.4f}) vs fair single-source baseline (+{narrow_score:.4f}, ratio={ratio:.3f}x)."
            ),
        )
