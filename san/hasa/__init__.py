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
from .pioneer_frontier import (
    FrontierProbePlan,
    PioneerFrontierReport,
    PioneerSurveyorFrontierLoop,
    SymbolicCandidate,
    confirm_frontier_proposals_kraft_mdl,
    deduplicate_shift_shadows,
    fisher_information_speedup,
    is_shift_shadow,
    synthesize_symbolic_frontier_probes,
)
from .tabular_pioneer import (
    TabularNeuralPioneerAdviser,
    TabularPioneerAudit,
)
from .graph_primitives import (
    extract_seed_walk_features,
    extract_whole_graph_features,
    grid_to_graph,
    smiles_to_graph,
)
from .wolfram_fallback import (
    GraphCAResult,
    SparseGraphCAFallback,
    SparseWolfram1DFallback,
    Wolfram1DResult,
    build_2d_moore_adj_matrix,
    prune_1d_wolfram_rules,
    rollout_eca_1d,
    rollout_graph_outer_totalistic,
    walsh_sparsity_1d,
)
from .spatial_2d_primitives import (
    extract_2d_dataset_features,
    extract_2d_field_features,
)
from .implicit_law import (
    DiscoveredInvariant,
    ImplicitInvariantDiscoverer,
)
from .intrinsic_dimension import (
    IntrinsicDimensionDiscoverer,
    IntrinsicDimensionReport,
)
from .red_plenty import (
    RedPlentyMixResult,
    RedPlentyPriorMixerWorker,
    ScopedAbstractionCeilingResult,
    apply_kantorovich_mixer,
    apply_scoped_feature_abstractor,
    fit_kantorovich_oof_mixer,
    fit_scoped_feature_abstractor,
    kantorovich_optimal_alpha,
    kantorovich_pareto_risk,
    kraft_shadow_price_accept,
    nested_macro_invariant_augment,
)
from .reversible_abstractor import (
    ContextAbstractionState,
    ReversibleAbstractorReport,
    KantorovichNovozhilovAbstractor,
)
from .router import StrategicMetaAuditor
from .kantorovich_novozhilov import (
    IADResult,
    NovozhilovPartitionResult,
    RentalSlotDecision,
    dudkin_ershov_iad_solve,
    golshtein_tretyakov_proximal_step,
    kantorovich_rental_slot_gate,
    novozhilov_feedback_cost_partition,
)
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
    "ContextAbstractionState",
    "CrystalFluidConsolidator",
    "DiagnosticState",
    "DiscoveredInvariant",
    "ExternalEKIPillar",
    "FrontierProbePlan",
    "GraphCAResult",
    "HASAOrchestrator",
    "HASARunReport",
    "IADResult",
    "ImplicitInvariantDiscoverer",
    "IntrinsicDimensionDiscoverer",
    "IntrinsicDimensionReport",
    "MissionSpec",
    "NovozhilovPartitionResult",
    "ParallelEKIOrthogonalityReport",
    "ParallelEKIScoutWorker",
    "PillarProposal",
    "PioneerFrontierReport",
    "PioneerSurveyorFrontierLoop",
    "RedPlentyMixResult",
    "RedPlentyPriorMixerWorker",
    "RentalSlotDecision",
    "ReversibleAbstractorReport",
    "KantorovichNovozhilovAbstractor",
    "ScopedAbstractionCeilingResult",
    "SparseGraphCAFallback",
    "SparseWolfram1DFallback",
    "StrategicMetaAuditor",
    "SymbolicASAWorker",
    "SymbolicCandidate",
    "SymmetryReformulatorWorker",
    "TabularNeuralPioneerAdviser",
    "TabularPioneerAudit",
    "Tier0Gatekeeper",
    "Tier1Directive",
    "VisionaryRedTeamWorker",
    "Wolfram1DResult",
    "apply_kantorovich_mixer",
    "apply_scoped_feature_abstractor",
    "build_2d_moore_adj_matrix",
    "check_parallel_eki_orthogonality",
    "confirm_frontier_proposals_kraft_mdl",
    "deduplicate_shift_shadows",
    "dudkin_ershov_iad_solve",
    "estimate_nonlinear_residual_rbb",
    "extract_2d_dataset_features",
    "extract_2d_field_features",
    "extract_seed_walk_features",
    "extract_whole_graph_features",
    "fisher_information_speedup",
    "fit_convex_or_contrast_fusion",
    "fit_kantorovich_oof_mixer",
    "fit_scoped_feature_abstractor",
    "golshtein_tretyakov_proximal_step",
    "grid_to_graph",
    "is_shift_shadow",
    "prune_1d_wolfram_rules",
    "rollout_eca_1d",
    "rollout_graph_outer_totalistic",
    "smiles_to_graph",
    "walsh_sparsity_1d",
    "kantorovich_optimal_alpha",
    "kantorovich_pareto_risk",
    "kantorovich_rental_slot_gate",
    "kraft_shadow_price_accept",
    "nested_macro_invariant_augment",
    "novozhilov_feedback_cost_partition",
    "synthesize_symbolic_frontier_probes",
]
