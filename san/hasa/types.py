"""Typed data contracts for H-ASA (Hierarchical Adversarial Self-Abstractor, `san.hasa.types`).

Design Principle:
  **H-ASA separates the Hierarchical outer orchestrator (`H-`) strictly OUTSIDE the inner
  self-abstraction loop (`ASA` / `SANSession`).** Inner ASA modules never import `san.hasa`;
  `san.hasa` treats inner ASA, Parallel EKI pillars, Symmetry/Loss reformulators, and
  Visionary/Red-teamers as pluggable Tier-2 specialists governed by Tier 0's immutable gates.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np


@dataclass(frozen=True)
class MissionSpec:
    """Tier 0 Commander's Intent (*Auftragstaktik*) and inviolable scientific constraints.

    Tier 0 specifies ONLY the objective, the locked scoreboard metrics, physical invariants,
    and immutable Kraft + Overfit Detector acceptance gates. Everything below Tier 0
    (model family, loss, feature table, EKI pillar selection) is replaceable.
    """

    mission_name: str
    objective: str
    primary_metric: str = "mae"                     # "mae" | "mse" | "r2"
    catastrophic_threshold: float = 2.0
    kraft_alpha: float = 0.05
    min_confirm_gain_bits: float = 0.0              # Extra buffer beyond kraft_selection_bits
    max_overfit_flags: Optional[int] = 0            # None = advisory only; 0 = strict clean gate
    hard_block_flags: Tuple[str, ...] = (
        "variant_effect_suppression",
        "ood_uncertainty_inversion",
        "context_blindness_3d",
        "wt_self_mutation_bias",
        "antisymmetry_violation",
        "train_val_overfitting",
    )
    require_zero_self_bias: bool = False
    require_antisymmetry: bool = False
    rbb_high_threshold: float = 0.05                # r_BB >= 5% -> dispatch 2A Inner Symbolic ASA
    rbb_ceiling_threshold: float = 0.035            # r_BB < 3.5% with headroom -> 2B Parallel EKI Scout
    noise_floor_r2_ceiling: float = 0.96
    max_cycles: int = 8
    max_wall_seconds: float = 300.0
    echo_corr_threshold: float = 0.995              # F31 echo-chamber rejection threshold (Lean Thm 4)
    max_q99_degradation: Optional[float] = None     # Optional tail-inflation veto (e.g. 0.10 = max +10% q99)
    student_t_nu: Optional[float] = None            # Optional heavy-tail Student-t residual code length (e.g. 5.0)
    # Standard GIGO / false-theorem guards (lightweight <3 ms/cycle in Tier 0; configurable to 0.0 / False)
    eki_resistance_bits: float = 2.0                # Gentle bit surcharge on unverified external EKI (1x assumed, 0.5x estimated, 0x demonstrated)
    maintain_prior_independent_shadow: bool = True  # Track zero-EKI first-principles-only shadow control in parallel
    enable_active_doubt: bool = True                # Worst-subgroup regression veto vs. shadow + leave-one-out EKI eviction
    max_worst_group_regret_vs_shadow: float = 0.20  # Max relative subgroup MAE degradation vs. prior-independent shadow
    # Out-of-support extreme-tail blowup guard (catches unclipped super-quadratic/exp/pole blowups outside val_confirm)
    enable_oos_tail_guard: bool = True
    oos_stretch_factor: float = 2.5
    max_oos_amplification: float = 10.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mission_name": self.mission_name,
            "objective": self.objective,
            "primary_metric": self.primary_metric,
            "catastrophic_threshold": float(self.catastrophic_threshold),
            "kraft_alpha": float(self.kraft_alpha),
            "min_confirm_gain_bits": float(self.min_confirm_gain_bits),
            "max_overfit_flags": self.max_overfit_flags,
            "hard_block_flags": list(self.hard_block_flags),
            "require_zero_self_bias": bool(self.require_zero_self_bias),
            "require_antisymmetry": bool(self.require_antisymmetry),
            "rbb_high_threshold": float(self.rbb_high_threshold),
            "rbb_ceiling_threshold": float(self.rbb_ceiling_threshold),
            "noise_floor_r2_ceiling": float(self.noise_floor_r2_ceiling),
            "max_cycles": int(self.max_cycles),
            "max_wall_seconds": float(self.max_wall_seconds),
            "echo_corr_threshold": float(self.echo_corr_threshold),
            "max_q99_degradation": self.max_q99_degradation,
            "student_t_nu": self.student_t_nu,
            "eki_resistance_bits": float(self.eki_resistance_bits),
            "maintain_prior_independent_shadow": bool(self.maintain_prior_independent_shadow),
            "enable_active_doubt": bool(self.enable_active_doubt),
            "max_worst_group_regret_vs_shadow": float(self.max_worst_group_regret_vs_shadow),
            "enable_oos_tail_guard": bool(self.enable_oos_tail_guard),
            "oos_stretch_factor": float(self.oos_stretch_factor),
            "max_oos_amplification": float(self.max_oos_amplification),
            "metadata": dict(self.metadata),
        }


@dataclass
class PillarProposal:
    """Candidate prediction model proposed by any Tier-2 worker (2A/2B/2C/2D) or Tier 3."""

    name: str
    role: str                                       # "2A_symbolic_asa" | "2B_parallel_eki_scout" | "2C_symmetry_loss" | "2D_visionary_audit" | "3_consolidate"
    pred_screen: np.ndarray                         # Predictions on val_screen (screening split)
    pred_confirm: np.ndarray                        # Predictions on untouched val_confirm (Tier 0 gate split)
    sigma_screen: Optional[np.ndarray] = None
    sigma_confirm: Optional[np.ndarray] = None
    n_params: int = 1
    struct_bits: float = 8.0
    n_candidates_searched: int = 1
    # Optional physics / memorization probe arrays evaluated by Tier 0's Overfit Detector
    pred_self_mutation: Optional[np.ndarray] = None
    pred_forward: Optional[np.ndarray] = None
    pred_reverse: Optional[np.ndarray] = None
    pred_context_shuffled: Optional[np.ndarray] = None
    # Optional prediction function for untouched locked test vaults (called ONLY by Tier 0!)
    predictor_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None
    sigma_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None
    # Optional within-pillar adversary residual R^2 (r_BB)
    adversary_rbb_r2: Optional[float] = None
    provenance: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ParallelEKIOrthogonalityReport:
    """Exact verification of Lean 4 `ParallelEKITheory` Theorems 1–4 & 6–7 for two pillars."""

    pillar_a: str
    pillar_b: str
    norm_sq_a: float
    norm_sq_b: float
    cross_dot: float
    error_corr: float
    satisfies_submin_theorem: bool                  # Lean Thm 3: <e1, e2> < min(||e1||^2, ||e2||^2)
    is_f31_echo_chamber: bool                       # Lean Thm 4: e2 ~= e1 (zero diversity bonus)
    optimal_weight_a: float
    optimal_weight_b: float
    diversity_gain_mse: float                       # Lean Thm 1: w1*w2*||e1 - e2||^2 / N
    partial_corr_b_given_a: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pillar_a": self.pillar_a,
            "pillar_b": self.pillar_b,
            "norm_sq_a": round(float(self.norm_sq_a), 6),
            "norm_sq_b": round(float(self.norm_sq_b), 6),
            "cross_dot": round(float(self.cross_dot), 6),
            "error_corr": round(float(self.error_corr), 6),
            "satisfies_submin_theorem": bool(self.satisfies_submin_theorem),
            "is_f31_echo_chamber": bool(self.is_f31_echo_chamber),
            "optimal_weight_a": round(float(self.optimal_weight_a), 6),
            "optimal_weight_b": round(float(self.optimal_weight_b), 6),
            "diversity_gain_mse": round(float(self.diversity_gain_mse), 6),
            "partial_corr_b_given_a": round(float(self.partial_corr_b_given_a), 6),
        }


@dataclass
class CandidateEvaluation:
    """Immutable Tier-0 evaluation verdict on `val_confirm` (never editable by Tier 1/2/3)."""

    proposal_name: str
    role: str
    cycle_idx: int
    accepted: bool
    confirm_mae: float
    confirm_mse: float
    confirm_r2: float
    confirm_cat_resistance: float
    confirm_det_auroc: float
    raw_gain_bits: float
    kraft_selection_bits: float
    struct_bits_delta: float
    net_mdl_gain_bits: float
    overfit_verdict: str                            # "clean" | "caution" | "overfit_or_biased"
    overfit_flags: List[str] = field(default_factory=list)
    rejection_reasons: List[str] = field(default_factory=list)
    f45_metrics: Dict[str, Any] = field(default_factory=dict)
    overfit_report: Dict[str, Any] = field(default_factory=dict)
    provenance: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "proposal_name": self.proposal_name,
            "role": self.role,
            "cycle_idx": int(self.cycle_idx),
            "accepted": bool(self.accepted),
            "confirm_mae": round(float(self.confirm_mae), 6),
            "confirm_mse": round(float(self.confirm_mse), 6),
            "confirm_r2": round(float(self.confirm_r2), 6),
            "confirm_cat_resistance": round(float(self.confirm_cat_resistance), 6),
            "confirm_det_auroc": round(float(self.confirm_det_auroc), 6),
            "raw_gain_bits": round(float(self.raw_gain_bits), 6),
            "kraft_selection_bits": round(float(self.kraft_selection_bits), 6),
            "struct_bits_delta": round(float(self.struct_bits_delta), 6),
            "net_mdl_gain_bits": round(float(self.net_mdl_gain_bits), 6),
            "overfit_verdict": self.overfit_verdict,
            "overfit_flags": list(self.overfit_flags),
            "rejection_reasons": list(self.rejection_reasons),
            "provenance": dict(self.provenance),
        }


@dataclass
class DiagnosticState:
    """Live diagnostic vector read by Tier 1 Strategic Meta-Auditor after each outer cycle."""

    cycle_idx: int
    champion_name: Optional[str]
    champion_role: Optional[str]
    champion_confirm_mae: float
    champion_confirm_r2: float
    champion_cat_resistance: float
    adversary_rbb_r2: float                         # Within-pillar nonlinear residual critic R^2
    stall_streak: int
    overfit_verdict: str
    overfit_flags: List[str] = field(default_factory=list)
    available_workers: List[str] = field(default_factory=list)
    unused_eki_pillars: List[str] = field(default_factory=list)
    accepted_pillar_names: List[str] = field(default_factory=list)
    consolidated: bool = False
    symmetry_attempted: bool = False
    visionary_attempted: bool = False
    asa_rounds_run: int = 0
    parallel_eki_runs: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cycle_idx": int(self.cycle_idx),
            "champion_name": self.champion_name,
            "champion_role": self.champion_role,
            "champion_confirm_mae": round(float(self.champion_confirm_mae), 6),
            "champion_confirm_r2": round(float(self.champion_confirm_r2), 6),
            "champion_cat_resistance": round(float(self.champion_cat_resistance), 6),
            "adversary_rbb_r2": round(float(self.adversary_rbb_r2), 6),
            "stall_streak": int(self.stall_streak),
            "overfit_verdict": self.overfit_verdict,
            "overfit_flags": list(self.overfit_flags),
            "unused_eki_pillars": list(self.unused_eki_pillars),
            "accepted_pillar_names": list(self.accepted_pillar_names),
            "consolidated": bool(self.consolidated),
        }


@dataclass(frozen=True)
class Tier1Directive:
    """Mission-command sub-goal issued by Tier 1 Strategic Meta-Auditor (never micromanaging)."""

    cycle_idx: int
    target_worker: str                              # "2A_symbolic_asa" | "2B_parallel_eki_scout" | "2C_symmetry_loss" | "2D_visionary_audit" | "3_consolidate" | "stop_converged"
    rationale: str
    triggered_rules: Tuple[str, ...] = ()
    f43_wall_class: str = "none"
    maturity_phase: str = "bootstrap"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cycle_idx": int(self.cycle_idx),
            "target_worker": self.target_worker,
            "rationale": self.rationale,
            "triggered_rules": list(self.triggered_rules),
            "f43_wall_class": self.f43_wall_class,
            "maturity_phase": self.maturity_phase,
            "metadata": dict(self.metadata),
        }


@dataclass
class HASARunReport:
    """Complete auditable H-ASA execution record (including F12 graveyard of rejected proposals)."""

    mission: MissionSpec
    champion_name: Optional[str]
    champion_role: Optional[str]
    champion_eval: Optional[CandidateEvaluation]
    cycles_completed: int
    wall_seconds: float
    cumulative_candidates_tested: int
    directives: List[Tier1Directive] = field(default_factory=list)
    evaluations: List[CandidateEvaluation] = field(default_factory=list)
    orthogonality_audits: List[ParallelEKIOrthogonalityReport] = field(default_factory=list)
    crystal_name: Optional[str] = None
    fluid_name: Optional[str] = None
    stop_reason: str = ""
    hasa_version: str = ""
    future_directions: Optional[Dict[str, Any]] = None
    prior_independent_shadow_name: Optional[str] = None
    active_doubt_events: List[Dict[str, Any]] = field(default_factory=list)
    # Paired Crystal + Composite delivery metadata & GPU headroom status
    delivery_mode: str = "both"                     # "both" | "crystal_only" | "composite"
    crystal_eval: Optional[CandidateEvaluation] = None
    composite_eval: Optional[CandidateEvaluation] = None
    gpu_status: Optional[Dict[str, Any]] = None
    warnings: List[str] = field(default_factory=list)
    neural_residue_report: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hasa_version": self.hasa_version,
            "mission": self.mission.to_dict(),
            "champion_name": self.champion_name,
            "champion_role": self.champion_role,
            "champion_eval": None if self.champion_eval is None else self.champion_eval.to_dict(),
            "cycles_completed": int(self.cycles_completed),
            "wall_seconds": round(float(self.wall_seconds), 4),
            "cumulative_candidates_tested": int(self.cumulative_candidates_tested),
            "crystal_name": self.crystal_name,
            "fluid_name": self.fluid_name,
            "prior_independent_shadow_name": self.prior_independent_shadow_name,
            "active_doubt_events": list(self.active_doubt_events),
            "delivery_mode": self.delivery_mode,
            "crystal_eval": None if self.crystal_eval is None else self.crystal_eval.to_dict(),
            "composite_eval": None if self.composite_eval is None else self.composite_eval.to_dict(),
            "gpu_status": self.gpu_status,
            "warnings": list(self.warnings),
            "neural_residue_report": self.neural_residue_report,
            "stop_reason": self.stop_reason,
            "directives": [d.to_dict() for d in self.directives],
            "evaluations": [e.to_dict() for e in self.evaluations],
            "orthogonality_audits": [o.to_dict() for o in self.orthogonality_audits],
            "future_directions": self.future_directions,
        }
