"""H-ASA — Hierarchical Adversarial Self-Abstractor (`san.hasa`).

Keeps the **Hierarchical (`H-`) outer orchestration layer strictly OUTSIDE the inner ASA
self-abstraction loop (`SANSession`)**:
  - Tier 0 (`MissionSpec`, `Tier0Gatekeeper`): *Auftragstaktik* Commander's Intent, untouched
    `val_confirm` & locked test vaults, and immutable Kraft MDL + Overfit Detector gates.
  - Tier 1 (`StrategicMetaAuditor`): `reasoning_helper` + Overfit Detector + `r_BB` router.
  - Tier 2 (`SymbolicASAWorker`, `ParallelEKIScoutWorker`, `SymmetryReformulatorWorker`,
    `VisionaryRedTeamWorker`): autonomous specialists operationalizing `ParallelEKITheory.lean`.
  - Tier 3 (`CrystalFluidConsolidator`): bidirectional Crystal <-> Fluid consolidation.
"""
from __future__ import annotations

from .gates import (
    Tier0Gatekeeper,
    check_parallel_eki_orthogonality,
    fit_convex_or_contrast_fusion,
)
from .orchestrator import (
    CrystalFluidConsolidator,
    ExternalEKIPillar,
    HASAOrchestrator,
    ParallelEKIScoutWorker,
    SymbolicASAWorker,
    SymmetryReformulatorWorker,
    VisionaryRedTeamWorker,
    estimate_nonlinear_residual_rbb,
)
from .red_plenty import (
    RedPlentyMixResult,
    RedPlentyPriorMixerWorker,
    apply_kantorovich_mixer,
    fit_kantorovich_oof_mixer,
    kantorovich_optimal_alpha,
    kantorovich_pareto_risk,
    kraft_shadow_price_accept,
    nested_macro_invariant_augment,
)
from .router import StrategicMetaAuditor
from .types import (
    CandidateEvaluation,
    DiagnosticState,
    HASARunReport,
    MissionSpec,
    ParallelEKIOrthogonalityReport,
    PillarProposal,
    Tier1Directive,
)

__all__ = [
    "CandidateEvaluation",
    "CrystalFluidConsolidator",
    "DiagnosticState",
    "ExternalEKIPillar",
    "HASAOrchestrator",
    "HASARunReport",
    "MissionSpec",
    "ParallelEKIOrthogonalityReport",
    "ParallelEKIScoutWorker",
    "PillarProposal",
    "RedPlentyMixResult",
    "RedPlentyPriorMixerWorker",
    "StrategicMetaAuditor",
    "SymbolicASAWorker",
    "SymmetryReformulatorWorker",
    "Tier0Gatekeeper",
    "Tier1Directive",
    "VisionaryRedTeamWorker",
    "apply_kantorovich_mixer",
    "check_parallel_eki_orthogonality",
    "estimate_nonlinear_residual_rbb",
    "fit_convex_or_contrast_fusion",
    "fit_kantorovich_oof_mixer",
    "kantorovich_optimal_alpha",
    "kantorovich_pareto_risk",
    "kraft_shadow_price_accept",
    "nested_macro_invariant_augment",
]
