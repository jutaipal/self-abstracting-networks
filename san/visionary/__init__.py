"""Stall-Triggered Visionary Escape Solver & Cross-Domain Semantic Composer (`san.visionary`).

Pure stdlib + NumPy standalone specialist module (zero PyTorch, zero `san.hasa` import):
  - `SemanticComposer` (**SC API**): lightweight cross-domain structural composer
    (`nested_inject`, `orthogonal_fuse`, `contrast_peel`) with 7D domain-neutral orthogonality,
    conflict-nesting rules, context-gates, and GIGO coherence checks (`has_formal_guarantee=False`).
    Quickstart (2 lines):
        from san.visionary import SemanticComposer
        bp = SemanticComposer().compose("Inject Yngwie into Moore guitar solo, nested")
  - **Which one should I use?**
      * Cross-domain / natural-language / artistic composition (no numeric `y`) ->
        `san.visionary.SemanticComposer` (`has_formal_guarantee=False`).
      * Certified numeric feature/prior injection on `(X, y)` (DNA, proteins, finance) ->
        `san.hasa.CertifiedResidualInjector` / `san.hasa.inject_certified_residual` (`has_formal_guarantee=True`).
      * Full multi-cycle discovery mission -> `san.hasa.HASAOrchestrator`.
  - `PriorEffortField`, `VisionaryEscapeSolver`, `VisionaryDestructor`, `ThreeCreativityVectors`,
    `SigmaInvControlProjector`, `OrthogonalCraftAxisOperator`, `run_advice_deviation_ladder`,
    `VisionaryAdviser`, and `AdviceDeviationAdviser`.
"""
from __future__ import annotations

from .creativity_vectors import (
    CreativityDecomposition,
    ThreeCreativityVectors,
    ThreeVectorsReport,
)
from .deviation import (
    AdviceDeviationAdviser,
    DeviationReport,
    VALID_DEVIATION_MODES,
    VisionaryAdviser,
    run_advice_deviation_ladder,
)
from .field import PriorEffortField
from .manifold_controls import (
    ControlProjectionResult,
    OrthogonalCraftAxisOperator,
    SigmaInvControlProjector,
)
from .operators import (
    NestedMacroInvariantOperator,
    StereotypicVisionOperator,
    SubtractiveVisionOperator,
    VALID_VISION_MODES,
)
from .semantic_composer import (
    CompositionBlueprint,
    ConflictResolution,
    SemanticComposer,
    StructuralConcept,
)
from .solver import (
    EscapeReport,
    VisionaryDestructor,
    VisionaryDirectionProposer,
    VisionaryEscapeSolver,
    VisionaryJump,
    bessel_ratio_vmf,
    optimal_vmf_kappa,
    sample_beyond_horizon_radius,
    sample_vmf_sphere,
)

__all__ = [
    "AdviceDeviationAdviser",
    "CompositionBlueprint",
    "ConflictResolution",
    "ControlProjectionResult",
    "CreativityDecomposition",
    "DeviationReport",
    "EscapeReport",
    "NestedMacroInvariantOperator",
    "OrthogonalCraftAxisOperator",
    "PriorEffortField",
    "SemanticComposer",
    "SigmaInvControlProjector",
    "StereotypicVisionOperator",
    "StructuralConcept",
    "SubtractiveVisionOperator",
    "ThreeCreativityVectors",
    "ThreeVectorsReport",
    "VALID_DEVIATION_MODES",
    "VALID_VISION_MODES",
    "VisionaryAdviser",
    "VisionaryDestructor",
    "VisionaryDirectionProposer",
    "VisionaryEscapeSolver",
    "VisionaryJump",
    "bessel_ratio_vmf",
    "optimal_vmf_kappa",
    "run_advice_deviation_ladder",
    "sample_beyond_horizon_radius",
    "sample_vmf_sphere",
]
