"""SAN Learned Abstraction Retention, Dormant Composition & Sound Certification."""
from .sound_certifier import (
    FixpointCertificate,
    certify_fixpoint_sound,
    get_canonical_adversarial_batch,
)
from .equivalence_and_whole import (
    ExactMDLReport,
    build_corrected_whole_program_library,
    collect_observationally_equivalent_rivals,
    compute_exact_two_part_mdl,
    get_diverse_identifiability_probe_batch,
    infer_slot_kinds,
    instantiate_macro_arbitrary_arity,
)

__all__ = [
    "FixpointCertificate",
    "certify_fixpoint_sound",
    "get_canonical_adversarial_batch",
    "ExactMDLReport",
    "build_corrected_whole_program_library",
    "collect_observationally_equivalent_rivals",
    "compute_exact_two_part_mdl",
    "get_diverse_identifiability_probe_batch",
    "infer_slot_kinds",
    "instantiate_macro_arbitrary_arity",
]
