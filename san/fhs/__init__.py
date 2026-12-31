"""Functional Hypersphere Subtraction (`san.fhs`).

Generalizes SAN count-space hypersphere subtraction (`san.guards.hypersphere`, F46) to
functions, hidden representations, computational subgraphs, entire neural networks, and
recursively to SAN's own graph-writing meta-rules.
"""
from san.fhs.theory import (
    FHSAnisotropicResult,
    FHSFactorialDecomposition,
    FHSMultiReplicaEstimate,
    FHSPairEstimate,
    SplitProbeCCAResult,
    collective_reproducibility_audit,
    fhs_anisotropic_operator,
    fhs_factorial_decomposition,
    fhs_multi_replica,
    fhs_pair_identity,
    single_model_influence_pseudo_replicas,
    single_model_subnetwork_pseudo_replicas,
    split_probe_fhs_cca,
)
from san.fhs.operators import (
    FHSGradientOperatorResult,
    FHSHessianOperatorResult,
    compute_model_gradients,
    compute_replica_gradients,
    fhs_functional_anova_main,
    fhs_gradient_cross_covariance,
    fhs_hessian_cross_covariance,
)
from san.fhs.graph import (
    BidirectionalFHSResidual,
    DormantRecord,
    FHSGraph,
    FHSNode,
    MacroDefinition,
)
from san.fhs.discovery import (
    FHSDirector,
    FHSDiscoveryReport,
    FHSSpectralShrinkage,
)
from san.fhs.recursive_meta import (
    DESCRIPTOR_KEYS,
    RecursiveMetaPolicy,
    fit_recursive_meta_fhs,
)

__all__ = [
    "BidirectionalFHSResidual",
    "DESCRIPTOR_KEYS",
    "DormantRecord",
    "FHSAnisotropicResult",
    "FHSDirector",
    "FHSDiscoveryReport",
    "FHSFactorialDecomposition",
    "FHSGradientOperatorResult",
    "FHSGraph",
    "FHSHessianOperatorResult",
    "FHSMultiReplicaEstimate",
    "FHSNode",
    "FHSPairEstimate",
    "FHSSpectralShrinkage",
    "MacroDefinition",
    "RecursiveMetaPolicy",
    "SplitProbeCCAResult",
    "collective_reproducibility_audit",
    "compute_model_gradients",
    "compute_replica_gradients",
    "fhs_anisotropic_operator",
    "fhs_factorial_decomposition",
    "fhs_functional_anova_main",
    "fhs_gradient_cross_covariance",
    "fhs_hessian_cross_covariance",
    "fhs_multi_replica",
    "fhs_pair_identity",
    "fit_recursive_meta_fhs",
    "single_model_influence_pseudo_replicas",
    "single_model_subnetwork_pseudo_replicas",
    "split_probe_fhs_cca",
]
