"""Domain-independent Recursive Signed Autoseed engine and adapters."""
from .engine import (
    FeatureSpaceSpec,
    SignedFeature,
    RelationalRule,
    SignedDiscrepancyResult,
    RecursiveSignedAutoseed,
    MDLResidualModel,
    AdversarialResidualProposer,
    bh_fdr,
)
try:
    from .deeplift_residual_proposer import (
        ResidualCritiqueConv1D,
        ProposedSymbolicFeature,
        DeepLIFTProposalReport,
        DeepLIFTResidualProposer,
        fit_self_abstractor_with_optional_deeplift,
        predict_self_abstractor,
    )
except ImportError:
    pass
