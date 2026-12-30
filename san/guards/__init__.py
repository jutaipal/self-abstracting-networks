"""`san.guards` — Canonical, Optional Statistical & MDL Guards for SAN.

Every guard in this package is strictly optional (no SAN learner is forced to use MDL or
Kraft guards) and carries explicit `THEORY_PROVENANCE` separating formally verified Lean 4
theorems from tested Python numerical implementations and their assumptions.
"""
from __future__ import annotations

from typing import Dict

from .confounder import (
    ConfounderAuditResult,
    audit_channel_attributions,
    bounded_motif_density_bound,
    mask_confounder_channels,
)
from .hypersphere import (
    PerLayerAutoAbstractionGate,
    compress_feature_hypersphere,
    conformal_hypersphere_denoise,
    hypersphere_denoise_1edit,
    measure_positional_coupling,
)
from .kraft import (
    CoveringNetKraftGate,
    effective_candidate_rank,
    kraft_residual_selection_bits,
    kraft_selection_bits,
    kraft_warp_margin_bits,
    kraft_weight,
)
from .phase import (
    SpectralRLCTPhaseSwitch,
    crystal_fluid_mdl_gate,
    estimate_spectral_deff,
)
from .shift import (
    ReversePageCUSUM,
    UniversalVilleShiftGate,
    UniversalVilleSwitch,
    ZeroLabelCollisionRouter,
)

THEORY_PROVENANCE: Dict[str, Dict[str, str]] = {
    "kraft_selection_bits": {
        "status": "lean4_verified_theory_and_tested_python",
        "lean_ref": "inference-time-self-abstraction: proofs/PingPongAndFluidCrystal.lean",
        "assumptions": "Anytime FWER <= alpha via telescoping sum w_t = 1/(t(t+1)); exact union bound over M_t candidates.",
    },
    "kraft_warp_margin_bits": {
        "status": "lean4_verified_theory_and_tested_python",
        "lean_ref": "inference-time-self-abstraction: proofs/WormholeFluidAndRoleTheory.lean (Law 2)",
        "assumptions": "Zero validation peeking during internal warp search; only K_out crystallized endpoints touch validation.",
    },
    "effective_candidate_rank": {
        "status": "tested_python_empirical_heuristic",
        "lean_ref": "adversarial-self-extraction Phase 6 (participation ratio M_eff = (tr G)^2 / ||G||_F^2)",
        "assumptions": "Second-moment correlation proxy for candidate multiplicity; prefer CoveringNetKraftGate when formal covering-net guarantees are required.",
    },
    "CoveringNetKraftGate": {
        "status": "lean4_verified_theory_and_tested_python",
        "lean_ref": "inference-time-self-abstraction: proofs/RegimeAndSingularPhaseTheory.lean (Theorems 15-16)",
        "assumptions": "Greedy correlation covering net built strictly on unlabeled features X (zero label leakage).",
    },
    "UniversalVilleSwitch": {
        "status": "lean4_verified_theory_and_tested_python",
        "lean_ref": "inference-time-self-abstraction: proofs/RegimeAndSingularPhaseTheory.lean (Theorems 1-6)",
        "assumptions": "All K alternative predictors must be strictly causal (F_{t-1}-measurable) and normalized under H_0.",
    },
    "UniversalVilleShiftGate": {
        "status": "verified_k2_wrapper_of_UniversalVilleSwitch",
        "lean_ref": "inference-time-self-abstraction: proofs/RegimeAndSingularPhaseTheory.lean (Theorems 1-6)",
        "assumptions": "Exact K=2 bit-domain specialization of UniversalVilleSwitch.",
    },
    "ReversePageCUSUM": {
        "status": "lean4_verified_theory_and_tested_python",
        "lean_ref": "inference-time-self-abstraction: proofs/ReversibleDynamicAbstraction.lean (Theorems 1-4)",
        "assumptions": "Initialized at 0.0 upon activation (zero backlog from prior tenure T) for O(1) reversion.",
    },
    "ZeroLabelCollisionRouter": {
        "status": "lean4_verified_clash_identity_and_tested_conformal_router",
        "lean_ref": "inference-time-self-abstraction: proofs/WormholeFluidAndRoleTheory.lean (Law 3) + Wall 4",
        "assumptions": "Clean calibration and clean test inputs exchangeable for <= alpha null abstention; zero labels used.",
    },
    "SpectralRLCTPhaseSwitch": {
        "status": "lean4_verified_theory_and_tested_python",
        "lean_ref": "inference-time-self-abstraction: proofs/RegimeAndSingularPhaseTheory.lean (Theorems 7-14)",
        "assumptions": "Uncentered Gram matrix G = X^T X; Gaussian linear Fluid log-det vs. singular Watanabe RLCT Crystal.",
    },
    "estimate_spectral_deff": {
        "status": "tested_python_diagnostic",
        "lean_ref": "Classical Ridge trace degrees of freedom on centered sample covariance Sigma = X_c^T X_c / N",
        "assumptions": "Distinct from SpectralRLCTPhaseSwitch (uses centered covariance / N and trace DoF rather than uncentered Gram log-det).",
    },
    "crystal_fluid_mdl_gate": {
        "status": "tested_python_mdl_gate",
        "lean_ref": "autoseed_graph/layer_cake.py 1-bit switch + 4-bit quantized alpha header",
        "assumptions": "Post-hoc validation blend gating (binary Bernoulli or Gaussian profile likelihood); distinct from causal Ridge Rissanen complexity.",
    },
    "kraft_weight": {
        "status": "lean4_verified_theory_and_tested_python",
        "lean_ref": "inference-time-self-abstraction: proofs/PingPongAndFluidCrystal.lean",
        "assumptions": "Universal telescoping prior weight w_t = 1/(t(t+1)), summing to 1 over t >= 1.",
    },
    "kraft_residual_selection_bits": {
        "status": "tested_python_empirical_heuristic",
        "lean_ref": "adversarial-self-extraction Phase 6 (non-double-counting residual Kraft surcharge)",
        "assumptions": "Subtracts delta_struct_bits already paid inside Two-Part MDL from effective-rank Kraft surcharge.",
    },
    "conformal_hypersphere_denoise": {
        "status": "lean4_verified_theory_and_tested_python",
        "lean_ref": "music-kolmogorov-wormhole: Lean 4 Part 9 (34 theorems)",
        "assumptions": "Intended for count/excess null shells or independent SEs; DO NOT blindly apply to correlated continuous Ridge weights without Val-MDL gating.",
    },
    "compress_feature_hypersphere": {
        "status": "verified_alias_of_conformal_hypersphere_denoise",
        "lean_ref": "music-kolmogorov-wormhole: Lean 4 Part 9 (34 theorems)",
        "assumptions": "Exact alias of conformal_hypersphere_denoise; same applicability boundary applies.",
    },
    "hypersphere_denoise_1edit": {
        "status": "lean4_verified_theory_and_tested_python",
        "lean_ref": "music-kolmogorov-wormhole: Lean 4 Part 9 (count-space 1-edit excess shell)",
        "assumptions": "Non-negative count-space excess subtraction with optional separate-peak collision masking.",
    },
    "PerLayerAutoAbstractionGate": {
        "status": "tested_python_mdl_gate",
        "lean_ref": "adversarial_self_abstractor/feature_keeper.py Two-Part Val-MDL representation selector",
        "assumptions": "Selects exact vs. PWM vs. dyadic representation strictly on held-out Two-Part Val-MDL.",
    },
    "measure_positional_coupling": {
        "status": "tested_python_permutation_test",
        "lean_ref": "Exact column-permutation null preserving per-position PWM marginals",
        "assumptions": "Exchangeable aligned motif windows; detects pairwise inter-position MI above conformal null floor.",
    },
    "ConfounderAuditResult": {
        "status": "tested_python_diagnostic",
        "lean_ref": "signed-recursive-autoseed: proofs/MixerKnowledgeInjectionTheory.lean (Theorems 1-2 motivation)",
        "assumptions": "Frozen audit container returned by audit_channel_attributions.",
    },
    "audit_channel_attributions": {
        "status": "tested_python_diagnostic",
        "lean_ref": "signed-recursive-autoseed: proofs/MixerKnowledgeInjectionTheory.lean (Theorems 1-2 Trojan concentration motivation)",
        "assumptions": "Requires additive/conserving attributions phi (e.g. Exact DeepLIFT Rescale) over declared confounder_channels.",
    },
    "mask_confounder_channels": {
        "status": "tested_python_guard",
        "lean_ref": "signed-recursive-autoseed: confounder channel ablation & causal motif harvesting guard",
        "assumptions": "Assumes caller identifies nuisance/context channels to strip prior to causal feature proposal.",
    },
    "bounded_motif_density_bound": {
        "status": "lean4_verified_theory_and_tested_python",
        "lean_ref": "signed-recursive-autoseed: proofs/MixerKnowledgeInjectionTheory.lean (Theorems 5-6, zero sorry)",
        "assumptions": "Exact sensitivity bound |Delta logit| <= |w_max|*(k/L) for [0,1]-bounded per-position motif densities under k-position splices.",
    },
}

__all__ = [
    "ConfounderAuditResult",
    "CoveringNetKraftGate",
    "PerLayerAutoAbstractionGate",
    "ReversePageCUSUM",
    "SpectralRLCTPhaseSwitch",
    "THEORY_PROVENANCE",
    "UniversalVilleShiftGate",
    "UniversalVilleSwitch",
    "ZeroLabelCollisionRouter",
    "audit_channel_attributions",
    "bounded_motif_density_bound",
    "compress_feature_hypersphere",
    "conformal_hypersphere_denoise",
    "crystal_fluid_mdl_gate",
    "effective_candidate_rank",
    "estimate_spectral_deff",
    "hypersphere_denoise_1edit",
    "kraft_residual_selection_bits",
    "kraft_selection_bits",
    "kraft_warp_margin_bits",
    "kraft_weight",
    "mask_confounder_channels",
    "measure_positional_coupling",
]
