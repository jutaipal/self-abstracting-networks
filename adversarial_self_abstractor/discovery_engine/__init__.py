"""Recursive, uncertainty-aware scientific discovery engine extending adversarial-self-abstractor.

Implements the architecture specified in `RECURSIVE_DISCOVERY_DESIGN.md`:
  - `generative_model`: Interpretable generative models P_M(X, Y), operator algebra,
    anti-copying audit, persistent competing hypothesis pool, and 4-way uncertainty decomposition.
  - `discriminator_arena`: Direct Real-vs-Generated adversarial falsification with
    progressive discriminator invention, negative-control calibration, and historical regression bank.
  - `residual_analyzer`: Out-of-fold (OOF) multi-model residual predictors, conditional bias,
    heteroscedasticity, calibration, tail/rare-event diagnostics, and AI-vs-Model quadrant audits.
  - `experimental_design`: Competing-hypothesis divergence + generative input optimization for EIG,
    structured experiment dossiers, and matched-budget active-learning baselines.
  - `controller`: Recursive progress-per-unit-cost decision controller across all 5 actions.
  - `synthetic_benchmark`: Strictly isolated hidden synthetic oracle & independent evaluator
    demonstrating all 6 closed discovery cycles.
"""
from .generative_model import (
    HypothesisPool,
    InterpretableGenerativeModel,
    OperatorTerm,
    UncertaintyDecomposition,
    VarianceTerm,
)
from .discriminator_arena import (
    DiscriminatorArena,
    DiscriminatorResult,
    DynamicResidualTargetedDiscriminator,
    ResidualSpaceNeuralMLPDiscriminator,
)
from .residual_analyzer import (
    ResidualAnalyzer,
    ResidualDiagnosticReport,
)
from .experimental_design import (
    ExperimentDossier,
    ExperimentalDesigner,
    compare_active_learning_baselines,
)
from .controller import (
    ActionType,
    RecursiveDiscoveryController,
    ReusableHoldoutGate,
)

__all__ = [
    "ActionType",
    "DiscriminatorArena",
    "DiscriminatorResult",
    "DynamicResidualTargetedDiscriminator",
    "ExperimentDossier",
    "ExperimentalDesigner",
    "HypothesisPool",
    "InterpretableGenerativeModel",
    "OperatorTerm",
    "RecursiveDiscoveryController",
    "ResidualAnalyzer",
    "ResidualDiagnosticReport",
    "ResidualSpaceNeuralMLPDiscriminator",
    "ReusableHoldoutGate",
    "UncertaintyDecomposition",
    "VarianceTerm",
    "compare_active_learning_baselines",
]
