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
from san.fhs.noise_primitives import (
    HeteroscedasticVarianceModel,
    NoiseCharacterDiagnosis,
    correlated_field_fhs_gate,
    diagnose_noise_character,
    fit_crystal_readout_with_primitive,
    gaussian_nll_bits,
    heteroscedastic_nll_bits,
    heteroscedastic_student_t_nll_bits,
    make_fixed_noise_diagnosis,
    median_of_means_fhs,
    proper_nll_with_primitive,
    student_t_nll_bits,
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
    "HeteroscedasticVarianceModel",
    "MacroDefinition",
    "NoiseCharacterDiagnosis",
    "RecursiveMetaPolicy",
    "SplitProbeCCAResult",
    "collective_reproducibility_audit",
    "compute_model_gradients",
    "compute_replica_gradients",
    "correlated_field_fhs_gate",
    "diagnose_noise_character",
    "fhs_anisotropic_operator",
    "fhs_factorial_decomposition",
    "fhs_functional_anova_main",
    "fhs_gradient_cross_covariance",
    "fhs_hessian_cross_covariance",
    "fhs_multi_replica",
    "fhs_pair_identity",
    "fit_crystal_readout_with_primitive",
    "fit_recursive_meta_fhs",
    "gaussian_nll_bits",
    "heteroscedastic_nll_bits",
    "heteroscedastic_student_t_nll_bits",
    "make_fixed_noise_diagnosis",
    "median_of_means_fhs",
    "proper_nll_with_primitive",
    "single_model_influence_pseudo_replicas",
    "single_model_subnetwork_pseudo_replicas",
    "split_probe_fhs_cca",
    "student_t_nll_bits",
]
