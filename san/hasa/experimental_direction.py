"""Experimental Direction Head for ASA / H-ASA (`san.hasa.experimental_direction`).

Treats **loading existing public datasets** and **running new wet-lab experiments** inside one
unified Bayesian D-optimal information-acquisition framework (`wide → think → wide`, F41/F47):

    1. **Baseline Oblique Conditioning (`current_data_sources`):** Already-observed / training
       datasets (often oblique/confounded, e.g., protease stability mixing folding ΔΔG with
       cleavage accessibility, or aPCA mixing stability with cellular degradation) update the
       initial covariance `Σ_cur = (Σ_0^{-1} + Σ_c n_c p_c v_c v_c^T)^{-1}` BEFORE Wave 0.
       This immediately exposes off-diagonal confounds (`A − B`) that diagonal axis errors hide.
    2. **Dual Output — Target Vectors + Plain-English Deconfounding Advice:**
       Eigendecomposes `Σ_cur` into top unresolved target vectors `{(q_j, λ_j)}` (lossless for
       agents / H-ASA / automated dataset search) paired with human-readable deconfounding advice
       and collinear-repeat warnings (exploiting the exact `sin²(ψ − φ)` angle-breaking rule).
    3. **Wave 0 — Load Existing Data FIRST:** Existing datasets (`acquisition_kind="load_existing_dataset"`)
       have tiny curation/compute cost and sub-day latency. Loading them updates `Σ` BEFORE a
       single wet-lab dollar is planned.
    4. **Exact Oblique (Non-Orthogonal) Projection Gain (Matrix Determinant Lemma):**
       Every source has a projection vector `v_m ∈ R^K` (declared or estimated empirically via
       `estimate_empirical_projection`). Non-orthogonal / oblique modalities work naturally whenever
       they project onto unresolved needed dimensions (`v_m^T Σ v_m > 0`):
         `ΔI_m(Δn | Σ) = log2(1 + Δn * p_m * (v_m^T Σ v_m))`.
       Exact Sherman–Morrison updates shrink `Σ` along `v_m`, automatically discounting collinear
       redundancy while rewarding angle-breaking proxies.
    5. **Wide Active Learning Beats Popper Wedges (`MetaLearningTheory.lean` Thm 3):**
       Strictly concave `log2 det` water-filling dominates narrow single-axis Popperian wedges.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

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


@dataclass(frozen=True)
class DataTypeSpec:
    """Declarative specification of one data source (either an existing dataset or a wet-lab assay)."""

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
    # Projection loadings onto LATENT_FAILURE_AXES (oblique/non-orthogonal multi-axis vectors allowed!)
    diagnostic_affinities: Dict[str, float] = field(default_factory=dict)
    orthogonality_group: str = "general"
    acquisition_kind: str = "wet_lab_experiment"   # "load_existing_dataset" | "wet_lab_experiment"
    available_existing_units: Optional[int] = None  # For existing datasets: total units available to load now

    def projection_vector(self, axes: Sequence[str] = LATENT_FAILURE_AXES) -> np.ndarray:
        """Unit-scale oblique loading vector `v_m ∈ R^K` onto the latent physical dimensions."""
        return np.array([float(self.diagnostic_affinities.get(ax, 0.0)) for ax in axes], dtype=np.float64)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "modality": self.modality,
            "acquisition_kind": self.acquisition_kind,
            "description": self.description,
            "unit_label": self.unit_label,
            "unit_cost_usd": float(self.unit_cost_usd),
            "setup_cost_usd": float(self.setup_cost_usd),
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
        """Map live ASA diagnostics onto normalized [0, 1] need weights across LATENT_FAILURE_AXES."""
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
    """One unresolved eigenmode of `Σ`: lossless signed target vector + human deconfounding advice."""

    rank: int
    eigenvalue: float
    variance_share: float
    confound_kind: str                      # "contrast_confound" | "coupled_blindspot" | "single_axis_blindspot"
    is_oblique_confound: bool
    target_vector: Dict[str, float]         # Signed unit eigenvector loadings q_{j,k} for |q| >= 0.05
    advice: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rank": int(self.rank),
            "eigenvalue": round(float(self.eigenvalue), 5),
            "variance_share": round(float(self.variance_share), 4),
            "confound_kind": self.confound_kind,
            "is_oblique_confound": bool(self.is_oblique_confound),
            "target_vector": {k: round(float(v), 4) for k, v in self.target_vector.items()},
            "advice": self.advice,
        }


def estimate_empirical_projection(
    candidate_signal: np.ndarray,
    residual_axis_matrix: np.ndarray,
    axes: Sequence[str] = LATENT_FAILURE_AXES,
) -> Dict[str, float]:
    """Estimate signed oblique projection loadings `v_m` empirically from data/residual geometry.

    Parameters
    ----------
    candidate_signal:
        Shape `(n,)` for a single candidate assay/label vector, or `(n, p)` for a candidate
        feature matrix (in which case we project onto the top residual-aligned linear combination
        via ridge-free SVD so signed oblique couplings are preserved).
    residual_axis_matrix:
        Shape `(n, K)` matrix whose columns correspond to `axes` (e.g., per-sample residual
        indicators or latent mechanism scores across the `K` failure axes).
    """
    R = np.asarray(residual_axis_matrix, dtype=np.float64)
    if R.ndim != 2 or R.shape[1] != len(axes):
        raise ValueError(f"residual_axis_matrix must have shape (n, {len(axes)}), got {R.shape}")
    C = np.asarray(candidate_signal, dtype=np.float64)
    if C.ndim == 1:
        c = C - float(np.mean(C))
    elif C.ndim == 2:
        if C.shape[0] != R.shape[0]:
            raise ValueError(f"Row mismatch: candidate_signal has {C.shape[0]}, residual_axis_matrix has {R.shape[0]}")
        Cc = C - np.mean(C, axis=0, keepdims=True)
        Rc = R - np.mean(R, axis=0, keepdims=True)
        # Orthonormalize C via SVD and take the direction maximally aligned with residual subspace R
        U, s, _ = np.linalg.svd(Cc, full_matrices=False)
        keep = s > 1e-10 * (float(s[0]) if s.size else 1.0)
        if not np.any(keep):
            return {ax: 0.0 for ax in axes}
        Uk = U[:, keep]
        # Top singular vector of Uk^T Rc gives the strongest linear combination in col(C) aligned with R
        Ur, _, _ = np.linalg.svd(Uk.T @ Rc, full_matrices=False)
        c = Uk @ Ur[:, 0]
    else:
        raise ValueError("candidate_signal must be 1D or 2D")

    c_norm = float(np.linalg.norm(c))
    if c_norm <= 1e-12:
        return {ax: 0.0 for ax in axes}
    c_unit = c / c_norm

    out: Dict[str, float] = {}
    for k, ax in enumerate(axes):
        rk = R[:, k] - float(np.mean(R[:, k]))
        r_norm = float(np.linalg.norm(rk))
        if r_norm <= 1e-12:
            out[ax] = 0.0
        else:
            out[ax] = float(np.clip(np.dot(c_unit, rk / r_norm), -1.0, 1.0))
    return out


@dataclass
class DataTypeUtilityScore:
    """Marginal utility ranking entry for one candidate data source (dataset or wet-lab)."""

    name: str
    modality: str
    acquisition_kind: str
    orthogonality_group: str
    diagnostic_relevance: float
    oblique_projection_energy: float       # Exact v_m^T Σ v_m onto unresolved needed dimensions!
    marginal_eig_first_unit: float
    marginal_utility_per_10k_usd: float
    dominant_drivers: List[str] = field(default_factory=list)
    angle_break_efficiency: float = 1.0    # Exact (v_m^T Σ_cur v_m) / (v_m^T Σ_prior v_m) ∈ [0, 1] (~sin²(ψ−φ))!

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "modality": self.modality,
            "acquisition_kind": self.acquisition_kind,
            "orthogonality_group": self.orthogonality_group,
            "diagnostic_relevance": round(float(self.diagnostic_relevance), 4),
            "oblique_projection_energy": round(float(self.oblique_projection_energy), 5),
            "angle_break_efficiency": round(float(self.angle_break_efficiency), 4),
            "marginal_eig_first_unit": round(float(self.marginal_eig_first_unit), 5),
            "marginal_utility_per_10k_usd": round(float(self.marginal_utility_per_10k_usd), 5),
            "dominant_drivers": list(self.dominant_drivers),
        }


@dataclass
class ExperimentalAllocation:
    """Allocated units, cost, and expected D-optimal EIG for one data source inside a plan."""

    name: str
    modality: str
    acquisition_kind: str
    units: int
    unit_label: str
    wave: int                              # 0 = Load existing dataset; 1 = Parallel wet-lab Wave 1; 2 = Refinement
    total_cost_usd: float
    expected_eig_bits: float
    marginal_eig_at_stop: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "modality": self.modality,
            "acquisition_kind": self.acquisition_kind,
            "units": int(self.units),
            "unit_label": self.unit_label,
            "wave": int(self.wave),
            "total_cost_usd": round(float(self.total_cost_usd), 2),
            "expected_eig_bits": round(float(self.expected_eig_bits), 4),
            "marginal_eig_at_stop": round(float(self.marginal_eig_at_stop), 5),
        }


@dataclass
class ExperimentalPlan:
    """Complete load-first + wide active-learning experimental plan with Popper-wedge audit."""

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
    rationale: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "budget_usd": None if self.budget_usd is None else round(float(self.budget_usd), 2),
            "total_cost_usd": round(float(self.total_cost_usd), 2),
            "total_expected_eig_bits": round(float(self.total_expected_eig_bits), 4),
            "n_distinct_modalities": int(self.n_distinct_modalities),
            "estimated_wall_days": round(float(self.estimated_wall_days), 1),
            "wave0_loaded_cost_usd": round(float(self.wave0_loaded_cost_usd), 2),
            "wave0_loaded_eig_bits": round(float(self.wave0_loaded_eig_bits), 4),
            "residual_axis_uncertainty_before": {k: round(float(v), 4) for k, v in self.residual_axis_uncertainty_before.items()},
            "residual_axis_uncertainty_after_wave0": {k: round(float(v), 4) for k, v in self.residual_axis_uncertainty_after_wave0.items()},
            "residual_axis_uncertainty_final": {k: round(float(v), 4) for k, v in self.residual_axis_uncertainty_final.items()},
            "target_directions_before_plan": [d.to_dict() for d in self.target_directions_before_plan],
            "target_directions_after_wave0": [d.to_dict() for d in self.target_directions_after_wave0],
            "target_directions_final": [d.to_dict() for d in self.target_directions_final],
            "avoid_collinear_warnings": list(self.avoid_collinear_warnings),
            "allocations": [a.to_dict() for a in self.allocations],
            "popper_wedge_baseline_eig_bits": round(float(self.popper_wedge_baseline_eig_bits), 4),
            "wide_over_wedge_eig_gain": round(float(self.wide_over_wedge_eig_gain), 4),
            "wide_over_wedge_ratio": round(float(self.wide_over_wedge_ratio), 4),
            "rationale": self.rationale,
        }


class ExperimentalDirectionHead:
    """Exact Matrix-Projection D-Optimal Experimental Direction Head for ASA / H-ASA.

    Mathematical Core:
      - Models the unresolved epistemic uncertainty across `K = 8` latent physical axes as a
        diagonal need-weighted prior covariance `Σ_0 = diag(w_k / (1 + c_0k))`, where `w_k` is
        the live ASA/Overfit-Detector need on axis `k` and `c_0k` reflects existing coverage.
      - Any data source `m` (existing dataset OR new wet-lab experiment) has an **oblique**
        projection vector `v_m ∈ R^K` (weighted by `sqrt(w_k)` on active axes) and per-unit
        effective precision `p_m = snr_m / (half_saturation_m + current_coverage_m)`.
      - Exact D-optimal EIG of adding `Δn` units given current covariance `Σ`:
          `ΔI_m(Δn | Σ) = 0.5 * log2(1 + Δn * p_m * (v_m^T Σ v_m))` (Matrix Determinant Lemma!)
      - Exact Sherman–Morrison covariance update after loading a dataset or adding a batch:
          `Σ' = Σ - (Δn * p_m) * (Σ v_m)(Σ v_m)^T / (1 + Δn * p_m * v_m^T Σ v_m)`.
      - **Consequences:**
          1. Loading existing datasets (`Wave 0`) happens FIRST and shrinks `Σ` along every
             dimension they project onto before a single wet-lab dollar is spent!
          2. Non-orthogonal / oblique proxy data naturally wins whenever `v_m^T Σ v_m` is high
             relative to cost — even if it is correlated with an expensive "pure" modality!
          3. Strictly concave `log2 det` guarantees wide active learning beats narrow Popper wedges!
    """

    def __init__(
        self,
        data_types: Sequence[DataTypeSpec],
        *,
        current_data_sources: Sequence[DataTypeSpec] = (),
        same_group_redundancy_decay: float = 0.65,   # Kept for API backward compat; exact matrix Σ handles overlap!
        min_marginal_eig_bits: float = 0.008,
    ) -> None:
        self.data_types: List[DataTypeSpec] = list(data_types)
        self.current_data_sources: List[DataTypeSpec] = list(current_data_sources)
        self.same_group_redundancy_decay = float(same_group_redundancy_decay)
        self.min_marginal_eig_bits = float(min_marginal_eig_bits)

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
            # Already-observed precision adds linearly in n_obs / half_saturation starting from Σ_0
            p_base = float(src.snr_per_unit) / max(float(src.half_saturation), 1e-6)
            Sigma = self._sherman_morrison_update(Sigma, v, n_obs, p_base)
        return Sigma, w

    def diagnose_oblique_targets(
        self,
        Sigma: np.ndarray,
        *,
        top_k: int = 3,
    ) -> List[SpectralTargetDirection]:
        """Eigendecompose `Σ` into lossless target vectors + human-readable deconfounding advice."""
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
            if lam <= 1e-6:
                break
            q = evecs[:, idx].copy()
            # Canonical sign: make the largest-magnitude component positive
            dom_i = int(np.argmax(np.abs(q)))
            if q[dom_i] < 0.0:
                q = -q
            vec_dict = {
                LATENT_FAILURE_AXES[i]: float(q[i])
                for i in range(len(LATENT_FAILURE_AXES))
                if abs(float(q[i])) >= 0.05
            }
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
                    f"across [{pos_str}]. A wide multi-axis or oblique proxy loading positively on these axes "
                    f"harvests high EIG per dollar."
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
            # Flag either severe saturation vs prior (<25%) OR diagonal illusion (off-diagonals cancel >45%)
            if (diag_q >= 0.12 and true_q < 0.55 * diag_q) or (prior_q >= 0.25 and eff < 0.25):
                warnings.append(
                    f"Avoid collinear repeat `{spec.name}`: angle-break efficiency={100.0 * eff:.1f}% "
                    f"(true v^T Σ v={true_q:.3f} vs naive diagonal={diag_q:.3f}); already covered by current/loaded oblique data."
                )
        return warnings

    @staticmethod
    def _effective_unit_precision(spec: DataTypeSpec) -> float:
        """Per-unit precision `p_m = snr_m / (half_saturation_m + current_coverage_m)`."""
        denom = max(float(spec.half_saturation) + float(spec.current_coverage), 1e-6)
        return float(spec.snr_per_unit) / denom

    def _weighted_v(self, spec: DataTypeSpec, w: np.ndarray) -> np.ndarray:
        """Oblique projection vector masked strictly to active needed axes (`w_k > 0`) without double-weighting `w`."""
        v = spec.projection_vector(LATENT_FAILURE_AXES)
        return np.where(w > 1e-12, v, 0.0)

    def _matrix_eig_gain(self, Sigma: np.ndarray, v: np.ndarray, delta_units: int, unit_prec: float) -> float:
        """Exact Matrix Determinant Lemma gain: 0.5 * log2(1 + Δn * p_m * v^T Σ v)."""
        if delta_units <= 0 or unit_prec <= 0.0:
            return 0.0
        quad = float(v @ Sigma @ v)
        if quad <= 1e-12:
            return 0.0
        # Scale by 2.0 * 0.5 = 1.0 factor so 1 unit of SNR=1 at half-sat yields ~1 bit on a unit-need axis
        return float(math.log2(1.0 + float(delta_units) * unit_prec * quad))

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
        # Symmetrize for numerical stability
        return 0.5 * (Sigma_new + Sigma_new.T)

    @staticmethod
    def _axis_uncertainties(Sigma: np.ndarray) -> Dict[str, float]:
        d = np.maximum(np.diag(Sigma), 0.0)
        return {ax: float(d[i]) for i, ax in enumerate(LATENT_FAILURE_AXES)}

    def rank_data_types(
        self,
        diag: ModelDiagnosticsForExperiment,
        *,
        Sigma_override: Optional[np.ndarray] = None,
        acquisition_kind_filter: Optional[str] = None,
        current_data_sources: Optional[Sequence[DataTypeSpec]] = None,
    ) -> List[DataTypeUtilityScore]:
        """Rank candidate data sources by exact oblique-projection marginal utility given `Σ`."""
        Sigma0, w = self._init_covariance(diag, current_data_sources=current_data_sources)
        Sigma_prior = np.diag(w.copy())
        Sigma = Sigma0 if Sigma_override is None else Sigma_override
        sig_map = diag.signal_vector()

        out: List[DataTypeUtilityScore] = []
        for spec in self.data_types:
            if acquisition_kind_filter is not None and spec.acquisition_kind != acquisition_kind_filter:
                continue
            v = self._weighted_v(spec, w)
            p_m = self._effective_unit_precision(spec)
            proj_energy = float(v @ Sigma @ v)
            prior_energy = float(v @ Sigma_prior @ v)
            angle_eff = float(np.clip(proj_energy / prior_energy, 0.0, 1.0)) if prior_energy > 1e-12 else 0.0
            eig1 = self._matrix_eig_gain(Sigma, v, 1, p_m)
            # Pilot batch for amortized setup comparison
            cap = spec.available_existing_units if (spec.acquisition_kind == "load_existing_dataset" and spec.available_existing_units is not None) else spec.max_units_per_wave
            pilot_n = min(5, max(1, int(cap)))
            pilot_cost = float(spec.setup_cost_usd) + float(pilot_n) * float(spec.unit_cost_usd)
            pilot_eig = self._matrix_eig_gain(Sigma, v, pilot_n, p_m)
            per_10k = float(10_000.0 * pilot_eig / max(pilot_cost, 1e-6))

            # Identify top diagnostic drivers from current residual diagonal * |affinity|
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
                    marginal_eig_first_unit=eig1,
                    marginal_utility_per_10k_usd=per_10k,
                    dominant_drivers=[ax for _, ax in drivers[:3]],
                )
            )
        out.sort(key=lambda x: (x.marginal_utility_per_10k_usd, x.marginal_eig_first_unit), reverse=True)
        return out

    def _run_wave0_load_existing(
        self,
        Sigma: np.ndarray,
        w: np.ndarray,
        *,
        budget_cap: Optional[float] = None,
    ) -> Tuple[np.ndarray, List[ExperimentalAllocation], float, float, float]:
        """Wave 0: Load ALL existing datasets with positive EIG first (before any wet-lab spend!)."""
        existing = [s for s in self.data_types if s.acquisition_kind == "load_existing_dataset"]
        if not existing:
            return Sigma, [], 0.0, 0.0, 0.0

        cur_S = Sigma.copy()
        allocs: List[ExperimentalAllocation] = []
        tot_cost = 0.0
        tot_eig = 0.0
        max_days = 0.0
        remaining_specs = list(existing)

        # Greedily load existing datasets by marginal EIG per dollar, updating Σ via Sherman-Morrison after each!
        while remaining_specs:
            best = None
            for spec in remaining_specs:
                n_avail = int(spec.available_existing_units if spec.available_existing_units is not None else spec.max_units_per_wave)
                if n_avail <= 0:
                    continue
                cost = float(spec.setup_cost_usd) + float(n_avail) * float(spec.unit_cost_usd)
                if budget_cap is not None and (tot_cost + cost) > budget_cap + 1e-9:
                    continue
                v = self._weighted_v(spec, w)
                p_m = self._effective_unit_precision(spec)
                eig = self._matrix_eig_gain(cur_S, v, n_avail, p_m)
                if eig < self.min_marginal_eig_bits:
                    continue
                eff = eig / max(cost, 1.0)
                if best is None or eff > best[0]:
                    best = (eff, spec, n_avail, cost, eig, v, p_m)
            if best is None:
                break
            _, spec, n_avail, cost, eig, v, p_m = best
            cur_S = self._sherman_morrison_update(cur_S, v, n_avail, p_m)
            mg_after = self._matrix_eig_gain(cur_S, v, 1, p_m)
            allocs.append(
                ExperimentalAllocation(
                    name=spec.name,
                    modality=spec.modality,
                    acquisition_kind="load_existing_dataset",
                    units=n_avail,
                    unit_label=spec.unit_label,
                    wave=0,
                    total_cost_usd=cost,
                    expected_eig_bits=eig,
                    marginal_eig_at_stop=mg_after,
                )
            )
            tot_cost += cost
            tot_eig += eig
            max_days = max(max_days, float(spec.cycle_days))
            remaining_specs.remove(spec)

        return cur_S, allocs, tot_cost, tot_eig, max_days

    def plan_unconstrained(
        self,
        diag: ModelDiagnosticsForExperiment,
        *,
        marginal_stop_bits: float = 0.015,
        load_existing_first: bool = True,
        current_data_sources: Optional[Sequence[DataTypeSpec]] = None,
    ) -> ExperimentalPlan:
        """Cycle-optimal Load-First + Wide Parallel Multi-Wave plan without a dollar budget cap."""
        Sigma0, w = self._init_covariance(diag, current_data_sources=current_data_sources)
        unc_before = self._axis_uncertainties(Sigma0)
        targets_before = self.diagnose_oblique_targets(Sigma0)
        if diag.aleatoric_noise_floor_hit or float(np.max(w)) <= 1e-9:
            return ExperimentalPlan(
                mode="unconstrained_wide_parallel",
                budget_usd=None,
                total_cost_usd=0.0,
                total_expected_eig_bits=0.0,
                n_distinct_modalities=0,
                estimated_wall_days=0.0,
                residual_axis_uncertainty_before=unc_before,
                residual_axis_uncertainty_after_wave0=unc_before,
                residual_axis_uncertainty_final=unc_before,
                rationale="F42 anti-tampering: model is at irreducible aleatoric noise floor — recommend STOP ($0 spend).",
            )

        # Stage 0: Load existing public datasets FIRST and update posterior Σ!
        if load_existing_first:
            Sigma_post0, w0_allocs, w0_cost, w0_eig, w0_days = self._run_wave0_load_existing(Sigma0, w)
        else:
            Sigma_post0, w0_allocs, w0_cost, w0_eig, w0_days = Sigma0.copy(), [], 0.0, 0.0, 0.0
        unc_after0 = self._axis_uncertainties(Sigma_post0)
        targets_after0 = self.diagnose_oblique_targets(Sigma_post0)

        # Stage 1: Wide Parallel Wet-Lab Planning strictly on residual posterior Σ_post0!
        wet_specs = [s for s in self.data_types if s.acquisition_kind != "load_existing_dataset"]
        collinear_warnings = self._detect_collinear_traps(Sigma_post0, w, wet_specs)
        cur_S = Sigma_post0.copy()
        units_alloc: Dict[str, int] = {s.name: 0 for s in wet_specs}
        eig_contrib: Dict[str, float] = {s.name: 0.0 for s in wet_specs}
        v_map = {s.name: self._weighted_v(s, w) for s in wet_specs}
        p_map = {s.name: self._effective_unit_precision(s) for s in wet_specs}

        # Exact matrix water-filling until every wet-lab modality's marginal EIG falls below `marginal_stop_bits`!
        while True:
            best = None
            for spec in wet_specs:
                if units_alloc[spec.name] >= spec.max_units_per_wave:
                    continue
                mg = self._matrix_eig_gain(cur_S, v_map[spec.name], 1, p_map[spec.name])
                if mg < marginal_stop_bits:
                    continue
                # Pick highest marginal EIG per unit (with light tie-break on cost)
                score = mg / (1.0 + 1e-6 * float(spec.unit_cost_usd))
                if best is None or score > best[0]:
                    best = (score, spec, mg)
            if best is None:
                break
            _, chosen, mg = best
            cur_S = self._sherman_morrison_update(cur_S, v_map[chosen.name], 1, p_map[chosen.name])
            units_alloc[chosen.name] += 1
            eig_contrib[chosen.name] += mg

        wet_allocs: List[ExperimentalAllocation] = []
        wet_cost = 0.0
        wet_eig = 0.0
        max_w1_days = 0.0
        for spec in wet_specs:
            u = units_alloc[spec.name]
            if u <= 0:
                continue
            c_m = float(spec.setup_cost_usd) + float(u) * float(spec.unit_cost_usd)
            mg_stop = self._matrix_eig_gain(cur_S, v_map[spec.name], 1, p_map[spec.name])
            wet_allocs.append(
                ExperimentalAllocation(
                    name=spec.name,
                    modality=spec.modality,
                    acquisition_kind="wet_lab_experiment",
                    units=u,
                    unit_label=spec.unit_label,
                    wave=1,
                    total_cost_usd=c_m,
                    expected_eig_bits=eig_contrib[spec.name],
                    marginal_eig_at_stop=mg_stop,
                )
            )
            wet_cost += c_m
            wet_eig += eig_contrib[spec.name]
            max_w1_days = max(max_w1_days, float(spec.cycle_days))

        wet_allocs.sort(key=lambda a: a.expected_eig_bits, reverse=True)
        all_allocs = w0_allocs + wet_allocs
        tot_cost = w0_cost + wet_cost
        tot_eig = w0_eig + wet_eig

        # Counterfactual Popper wedge on wet-lab budget (post Wave-0!) vs wide wet-lab plan
        wedge_wet_eig = self._compute_popper_wedge_eig(Sigma_post0, w, wet_cost, wet_specs)
        tot_wedge = w0_eig + wedge_wet_eig
        ratio = float(wet_eig / max(wedge_wet_eig, 1e-9)) if wedge_wet_eig > 0 else 1.0

        return ExperimentalPlan(
            mode="unconstrained_wide_parallel",
            budget_usd=None,
            total_cost_usd=tot_cost,
            total_expected_eig_bits=tot_eig,
            n_distinct_modalities=len(all_allocs),
            estimated_wall_days=w0_days + max_w1_days,
            allocations=all_allocs,
            wave0_loaded_cost_usd=w0_cost,
            wave0_loaded_eig_bits=w0_eig,
            residual_axis_uncertainty_before=unc_before,
            residual_axis_uncertainty_after_wave0=unc_after0,
            residual_axis_uncertainty_final=self._axis_uncertainties(cur_S),
            target_directions_before_plan=targets_before,
            target_directions_after_wave0=targets_after0,
            target_directions_final=self.diagnose_oblique_targets(cur_S),
            avoid_collinear_warnings=collinear_warnings,
            popper_wedge_baseline_eig_bits=tot_wedge,
            wide_over_wedge_eig_gain=tot_eig - tot_wedge,
            wide_over_wedge_ratio=ratio,
            rationale=(
                f"Wave 0 loaded {len(w0_allocs)} existing datasets (${w0_cost:,.0f}, {w0_days:.1f}d, +{w0_eig:.2f}b); "
                f"Wave 1 wide parallel wet-lab across {len(wet_allocs)} modalities (${wet_cost:,.0f}, {max_w1_days:.0f}d) "
                f"adds +{wet_eig:.2f}b vs +{wedge_wet_eig:.2f}b for a matched-cost single-axis Popper wedge ({ratio:.2f}x)."
            ),
        )

    def plan_with_budget(
        self,
        diag: ModelDiagnosticsForExperiment,
        budget_usd: float,
        *,
        load_existing_first: bool = True,
        current_data_sources: Optional[Sequence[DataTypeSpec]] = None,
    ) -> ExperimentalPlan:
        """Exact matrix D-optimal water-filling under hard budget `budget_usd` (Load-First + Wide Wet-Lab)."""
        B = max(0.0, float(budget_usd))
        Sigma0, w = self._init_covariance(diag, current_data_sources=current_data_sources)
        unc_before = self._axis_uncertainties(Sigma0)
        targets_before = self.diagnose_oblique_targets(Sigma0)
        if B <= 0.0 or diag.aleatoric_noise_floor_hit or float(np.max(w)) <= 1e-9:
            return ExperimentalPlan(
                mode="budget_constrained_waterfilling",
                budget_usd=B,
                total_cost_usd=0.0,
                total_expected_eig_bits=0.0,
                n_distinct_modalities=0,
                estimated_wall_days=0.0,
                residual_axis_uncertainty_before=unc_before,
                residual_axis_uncertainty_after_wave0=unc_before,
                residual_axis_uncertainty_final=unc_before,
                rationale="Noise floor reached or zero budget — recommend STOP.",
            )

        # Stage 0: Load existing datasets first within budget B!
        if load_existing_first:
            Sigma_post0, w0_allocs, w0_cost, w0_eig, w0_days = self._run_wave0_load_existing(Sigma0, w, budget_cap=B)
        else:
            Sigma_post0, w0_allocs, w0_cost, w0_eig, w0_days = Sigma0.copy(), [], 0.0, 0.0, 0.0
        unc_after0 = self._axis_uncertainties(Sigma_post0)
        targets_after0 = self.diagnose_oblique_targets(Sigma_post0)

        # Stage 1: Allocate remaining budget across wet-lab modalities via exact matrix marginal-EIG-per-dollar!
        wet_specs = [s for s in self.data_types if s.acquisition_kind != "load_existing_dataset"]
        collinear_warnings = self._detect_collinear_traps(Sigma_post0, w, wet_specs)
        cur_S = Sigma_post0.copy()
        units_alloc: Dict[str, int] = {s.name: 0 for s in wet_specs}
        eig_contrib: Dict[str, float] = {s.name: 0.0 for s in wet_specs}
        v_map = {s.name: self._weighted_v(s, w) for s in wet_specs}
        p_map = {s.name: self._effective_unit_precision(s) for s in wet_specs}
        spent_wet = 0.0
        rem_B_wet = B - w0_cost

        while True:
            rem = rem_B_wet - spent_wet
            best_choice: Optional[Tuple[float, DataTypeSpec, int, float, float]] = None
            for spec in wet_specs:
                cur_u = units_alloc[spec.name]
                if cur_u >= spec.max_units_per_wave:
                    continue
                v = v_map[spec.name]
                p_m = p_map[spec.name]
                if float(v @ cur_S @ v) <= 1e-12:
                    continue
                if cur_u == 0:
                    max_aff = int((rem - spec.setup_cost_usd) // max(spec.unit_cost_usd, 1e-9))
                    if max_aff < 1:
                        continue
                    best_init = None
                    for cand_u in sorted({min(c, max_aff, spec.max_units_per_wave) for c in (1, 3, 5, 8)}):
                        if cand_u < 1:
                            continue
                        c_cost = float(spec.setup_cost_usd) + float(cand_u) * float(spec.unit_cost_usd)
                        c_eig = self._matrix_eig_gain(cur_S, v, cand_u, p_m)
                        c_eff = c_eig / max(c_cost, 1e-9)
                        if best_init is None or c_eff > best_init[0]:
                            best_init = (c_eff, cand_u, c_cost, c_eig)
                    assert best_init is not None
                    eff, step_u, step_cost, d_eig = best_init
                    if d_eig < self.min_marginal_eig_bits * step_u * 0.5:
                        continue
                    if best_choice is None or eff > best_choice[0]:
                        best_choice = (eff, spec, step_u, step_cost, d_eig)
                else:
                    if rem < spec.unit_cost_usd - 1e-9:
                        continue
                    step_u = 1
                    step_cost = float(spec.unit_cost_usd)
                    d_eig = self._matrix_eig_gain(cur_S, v, 1, p_m)
                    if d_eig < self.min_marginal_eig_bits * 0.5:
                        continue
                    eff = d_eig / max(step_cost, 1e-9)
                    if best_choice is None or eff > best_choice[0]:
                        best_choice = (eff, spec, step_u, step_cost, d_eig)

            if best_choice is None:
                break
            _, chosen, step_u, step_cost, d_eig = best_choice
            cur_S = self._sherman_morrison_update(cur_S, v_map[chosen.name], step_u, p_map[chosen.name])
            units_alloc[chosen.name] += step_u
            eig_contrib[chosen.name] += d_eig
            spent_wet += step_cost

        wet_allocs: List[ExperimentalAllocation] = []
        wet_eig = 0.0
        max_w1_days = 0.0
        for spec in wet_specs:
            u = units_alloc[spec.name]
            if u <= 0:
                continue
            c_m = float(spec.setup_cost_usd) + float(u) * float(spec.unit_cost_usd)
            mg_stop = self._matrix_eig_gain(cur_S, v_map[spec.name], 1, p_map[spec.name])
            wet_allocs.append(
                ExperimentalAllocation(
                    name=spec.name,
                    modality=spec.modality,
                    acquisition_kind="wet_lab_experiment",
                    units=u,
                    unit_label=spec.unit_label,
                    wave=1,
                    total_cost_usd=c_m,
                    expected_eig_bits=eig_contrib[spec.name],
                    marginal_eig_at_stop=mg_stop,
                )
            )
            wet_eig += eig_contrib[spec.name]
            max_w1_days = max(max_w1_days, float(spec.cycle_days))

        wet_allocs.sort(key=lambda a: a.expected_eig_bits, reverse=True)
        all_allocs = w0_allocs + wet_allocs
        tot_cost = w0_cost + spent_wet
        tot_eig = w0_eig + wet_eig

        wedge_wet_eig = self._compute_popper_wedge_eig(Sigma_post0, w, rem_B_wet, wet_specs)
        tot_wedge = w0_eig + wedge_wet_eig
        ratio = float(wet_eig / max(wedge_wet_eig, 1e-9)) if wedge_wet_eig > 0 else 1.0

        return ExperimentalPlan(
            mode="budget_constrained_waterfilling",
            budget_usd=B,
            total_cost_usd=tot_cost,
            total_expected_eig_bits=tot_eig,
            n_distinct_modalities=len(all_allocs),
            estimated_wall_days=w0_days + max_w1_days,
            allocations=all_allocs,
            wave0_loaded_cost_usd=w0_cost,
            wave0_loaded_eig_bits=w0_eig,
            residual_axis_uncertainty_before=unc_before,
            residual_axis_uncertainty_after_wave0=unc_after0,
            residual_axis_uncertainty_final=self._axis_uncertainties(cur_S),
            target_directions_before_plan=targets_before,
            target_directions_after_wave0=targets_after0,
            target_directions_final=self.diagnose_oblique_targets(cur_S),
            avoid_collinear_warnings=collinear_warnings,
            popper_wedge_baseline_eig_bits=tot_wedge,
            wide_over_wedge_eig_gain=tot_eig - tot_wedge,
            wide_over_wedge_ratio=ratio,
            rationale=(
                f"Budget ${B:,.0f}: Wave 0 loaded {len(w0_allocs)} existing datasets (${w0_cost:,.0f}, +{w0_eig:.2f}b); "
                f"Wave 1 matrix water-filling across {len(wet_allocs)} wet-lab modalities (${spent_wet:,.0f}) adds "
                f"+{wet_eig:.2f}b vs +{wedge_wet_eig:.2f}b for a matched-budget Popper wedge ({ratio:.2f}x wet-lab gain)."
            ),
        )

    def _compute_popper_wedge_eig(
        self,
        Sigma_start: np.ndarray,
        w: np.ndarray,
        budget_usd: float,
        wet_specs: Sequence[DataTypeSpec],
    ) -> float:
        """Best possible single-modality narrow Popperian wedge under the identical wet-lab budget."""
        best_single = 0.0
        for spec in wet_specs:
            if budget_usd < spec.setup_cost_usd + spec.unit_cost_usd:
                continue
            max_u = min(
                spec.max_units_per_wave * 4,
                int((budget_usd - spec.setup_cost_usd) // max(spec.unit_cost_usd, 1e-9)),
            )
            v = self._weighted_v(spec, w)
            p_m = self._effective_unit_precision(spec)
            eig = self._matrix_eig_gain(Sigma_start, v, max_u, p_m)
            if eig > best_single:
                best_single = eig
        return float(best_single)
