"""Optional structural priors and search-schedule controls for SAN.

Canonical SAN-level entry point re-exporting `StructurePrior`, `PriorController`,
`SearchSchedule`, and preset registries so non-ASE learners (Predictive ASA, ITSA,
Autoseed bridges, custom algorithms) do not need to import from `adversarial_self_extraction`.

Invariant: `prior=None` (or `StructurePrior()` with all fields unset) is ALWAYS a strict no-op.
"""
from __future__ import annotations

from adversarial_self_extraction.core.priors import (
    MAX_SAFE_WARP,
    MAX_WARP,
    PRIOR_FIELD_STATUS,
    PRIOR_PRESETS,
    PriorController,
    SearchSchedule,
    StructurePrior,
    VALID_NULL_STRATEGIES,
    VALID_STAGES,
    VALID_WARP_TYPES,
    WARP_SCALE_TABLE,
    apply_stage_warp_to_fqw,
    normalize_null_strategy,
    normalize_stage,
    normalize_warp,
    normalize_warp_type,
    rank_proposals_with_prior,
    resolve_ase_config,
    resolve_fqw_kwargs,
)

__all__ = [
    "MAX_SAFE_WARP",
    "MAX_WARP",
    "PRIOR_FIELD_STATUS",
    "PRIOR_PRESETS",
    "PriorController",
    "SearchSchedule",
    "StructurePrior",
    "VALID_NULL_STRATEGIES",
    "VALID_STAGES",
    "VALID_WARP_TYPES",
    "WARP_SCALE_TABLE",
    "apply_stage_warp_to_fqw",
    "normalize_null_strategy",
    "normalize_stage",
    "normalize_warp",
    "normalize_warp_type",
    "rank_proposals_with_prior",
    "resolve_ase_config",
    "resolve_fqw_kwargs",
]
