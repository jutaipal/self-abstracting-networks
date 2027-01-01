"""Stall-Triggered Visionary Escape Solver (`san.visionary`).

Pure stdlib + NumPy optional specialist module unifying:
  - `PriorEffortField`: prior-effort masking, sell-out density gradient `v_sell(z0)`,
    uninhabitable zero-variance constraint filtering, realizable road-less-travelled
    axis weights, negative-PMI forbidden-hole pairs, outward bulge cues, and directional
    prior horizon `H_prior(z0, d)`.
  - `VisionaryEscapeSolver`: ONE stall-triggered escape solver combining beyond-horizon
    (`R >= R_min > H_curr`) sparse (`s in {1, 2, 3} << D`) vague-vision vMF cones,
    forbidden-hole jumps, minimax Warp-11 sparse teleportation (`kappa = 0`), adaptive
    basin-escape escalation (`R <- 2R`), and a Kraft-accounted `VisionaryDestructor`.
  - `VisionaryDirectionProposer`: thin `san.core.FeatureProposer` adapter for ASA.
  - `run_advice_deviation_ladder`: light 4-stage anti-slop ladder (`follow` -> `perturbed`
    -> `orthogonal` + `reverse` -> `out_of_advice` Warp 11) defaulting to `lazy_on_stall`.
  - `VisionaryAdviser` & `AdviceDeviationAdviser`: `san.advisers.Adviser`-compatible
    anti-centroid counterweight and lightweight deviation wrapper for any LLM/human adviser.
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
