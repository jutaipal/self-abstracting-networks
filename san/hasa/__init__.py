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

from .adaptive_acquisition import (
    AdaptiveAcquisitionTrace,
    AdaptiveExplorationController,
    SourceAcquisitionRecord,
)
from .director import (
    DIRECTOR_ACTION_SPACE,
    DIRECTOR_FEATURE_NAMES,
    DirectorActionRule,
    DirectorCritic,
    DirectorCriticReport,
    MissionExperience,
    SelfAbstractingDirector,
    extract_director_features,
)
from .experimental_direction import (
    EVIDENCE_LEVELS,
    LATENT_FAILURE_AXES,
    DataTypeSpec,
    DataTypeUtilityScore,
    EmpiricalProjectionReport,
    ExperimentalAllocation,
    ExperimentalDirectionHead,
    ExperimentalPlan,
    HorizonOpportunityScore,
    ModelDiagnosticsForExperiment,
    PriorUncertaintyTradeoffReport,
    SpectralTargetDirection,
    diagnose_prior_uncertainty_tradeoff,
    estimate_empirical_projection,
    estimate_empirical_projection_detailed,
    rank_horizon_opportunities,
)
from .version import (
    HASA_CHANGELOG,
    HASA_VERSION,
    HASA_VERSION_INFO,
    hasa_version_banner,
)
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
    law_of_total_variance_sigma,
)
from .state_potential import (
    AllPairsDataset,
    NeuralStatePotential,
    NuisanceFactorizedModel,
    ResidualArtifactReport,
    SymbolicStatePotential,
    build_all_pairs_site_dataset,
    discover_residual_artifacts_hypersphere,
    infer_tobit_censor_flags,
    tobit_nll_and_grad,
)
from .recursive_runner import (
    DEFAULT_ACTION_COSTS,
    EpisodeOutcome,
    TaskBundle,
    collect_director_training_experience,
    run_policy_arm,
)
from .router import StrategicMetaAuditor
from .specialists import (
    DecoyProbeResult,
    FormulationSpecialist,
    MatchedDecoyRepresentationSpecialist,
    ParetoParentConsolidator,
    ParetoPortfolio,
    SpecialistFeedback,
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
    "AdaptiveAcquisitionTrace",
    "AdaptiveExplorationController",
    "AllPairsDataset",
    "CandidateEvaluation",
    "CrystalFluidConsolidator",
    "DEFAULT_ACTION_COSTS",
    "DIRECTOR_ACTION_SPACE",
    "DIRECTOR_FEATURE_NAMES",
    "DataTypeSpec",
    "DataTypeUtilityScore",
    "DecoyProbeResult",
    "DiagnosticState",
    "DirectorActionRule",
    "DirectorCritic",
    "DirectorCriticReport",
    "EVIDENCE_LEVELS",
    "EmpiricalProjectionReport",
    "EpisodeOutcome",
    "ExperimentalAllocation",
    "ExperimentalDirectionHead",
    "ExperimentalPlan",
    "ExternalEKIPillar",
    "FormulationSpecialist",
    "HASAOrchestrator",
    "HASARunReport",
    "HASA_CHANGELOG",
    "HASA_VERSION",
    "HASA_VERSION_INFO",
    "HorizonOpportunityScore",
    "LATENT_FAILURE_AXES",
    "MatchedDecoyRepresentationSpecialist",
    "MissionExperience",
    "MissionSpec",
    "ModelDiagnosticsForExperiment",
    "NeuralStatePotential",
    "NuisanceFactorizedModel",
    "ParallelEKIOrthogonalityReport",
    "ParallelEKIScoutWorker",
    "ParetoParentConsolidator",
    "ParetoPortfolio",
    "PillarProposal",
    "PriorUncertaintyTradeoffReport",
    "ResidualArtifactReport",
    "SelfAbstractingDirector",
    "SourceAcquisitionRecord",
    "SpecialistFeedback",
    "SpectralTargetDirection",
    "StrategicMetaAuditor",
    "SymbolicASAWorker",
    "SymbolicStatePotential",
    "SymmetryReformulatorWorker",
    "TaskBundle",
    "Tier0Gatekeeper",
    "Tier1Directive",
    "VisionaryRedTeamWorker",
    "build_all_pairs_site_dataset",
    "check_parallel_eki_orthogonality",
    "collect_director_training_experience",
    "diagnose_prior_uncertainty_tradeoff",
    "discover_residual_artifacts_hypersphere",
    "estimate_empirical_projection",
    "estimate_empirical_projection_detailed",
    "estimate_nonlinear_residual_rbb",
    "extract_director_features",
    "fit_convex_or_contrast_fusion",
    "hasa_version_banner",
    "infer_tobit_censor_flags",
    "law_of_total_variance_sigma",
    "rank_horizon_opportunities",
    "run_policy_arm",
    "tobit_nll_and_grad",
]
